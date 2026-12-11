"""One URL for several llama-server instances of the same model (here: one per GPU).

    python qwen4_router.py --port 8081 --backend http://127.0.0.1:8091 --backend http://127.0.0.1:8092

- A conversation (same system prompt + first user message) stays on the backend that has its prompt cached,
  unless that backend is full or SPILL requests busier than the least busy one.
- New conversations go to the backend with the lowest in-flight/slots ratio; ties go to the first --backend.
- A backend is skipped after a refused connection or a 503, and while its /health fails, until /health is ok again.
- /health, /slots and /metrics answer for all backends together; everything else is proxied and streamed as is.

All routing state lives in this process: run it as a single uvicorn worker.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass

import anyio
import httpx2
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

log = logging.getLogger("qwen4_router")

# A conversation leaves its backend (and its prompt cache) once that backend has this many more requests in flight
# than the least busy one: re-reading a long prompt elsewhere costs less than decoding behind a queue.
SPILL = 2
MAX_CONVERSATIONS = 10_000
PROMPT_KEY_CHARS = 2000
CHECK_TIMEOUT_S = 3.0
# Never forwarded in either direction; httpx2 and uvicorn set their own framing.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]


@dataclass(eq=False)  # compared by identity, so backends work as set members
class Backend:
    url: str
    healthy: bool = False
    slots: int = 1
    inflight: int = 0

    @property
    def load(self) -> float:
        return self.inflight / max(self.slots, 1)


def conversation_key(body: object) -> str | None:
    """Same value for every turn of one conversation: its system prompt and first user message, or the prompt start."""
    if not isinstance(body, dict):
        return None
    messages = body.get("messages")
    if isinstance(messages, list) and messages:

        def first(*roles: str) -> object:
            return next((m for m in messages if isinstance(m, dict) and m.get("role") in roles), None)

        head: object = [body.get("system"), first("system", "developer"), first("user")]
    elif isinstance(body.get("prompt"), str):
        head = body["prompt"][:PROMPT_KEY_CHARS]
    else:
        return None
    return hashlib.sha256(json.dumps(head, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def merge_metrics(texts: Iterable[str]) -> str:
    """Sum each Prometheus series across backends; comment lines are kept once, in first-seen order."""
    merged: dict[str, float | None] = {}
    for text in texts:
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                merged.setdefault(line, None)
                continue
            series, _, value = line.rpartition(" ")
            try:
                number = float(value)
            except ValueError:
                continue
            merged[series] = (merged.get(series) or 0.0) + number
    lines = [key if value is None else f"{key} {_number(value)}" for key, value in merged.items()]
    return "\n".join(lines) + "\n"


def _number(value: float) -> str:
    return str(int(value)) if value.is_integer() else repr(value)


class Router:
    def __init__(self, urls: Iterable[str]) -> None:
        self.backends = [Backend(url.rstrip("/")) for url in urls]
        self.conversations: OrderedDict[str, Backend] = OrderedDict()

    def pick(self, key: str | None, exclude: Iterable[Backend] = ()) -> tuple[Backend | None, str]:
        """The backend for a request and why: new, sticky, moved, or - (no conversation key)."""
        skip = set(exclude)
        up = [b for b in self.backends if b.healthy and b not in skip]
        if not up:
            return None, "none"
        least = min(up, key=lambda b: b.load)  # min() keeps the first of equals, so the first --backend wins ties
        if key is None:
            return least, "-"
        current = self.conversations.get(key)
        if current in up:
            full = current.inflight >= current.slots and least.inflight < least.slots
            if not full and current.inflight - least.inflight < SPILL:
                self.conversations.move_to_end(key)
                return current, "sticky"
        self.conversations[key] = least
        self.conversations.move_to_end(key)
        while len(self.conversations) > MAX_CONVERSATIONS:
            self.conversations.popitem(last=False)
        return least, "new" if current is None else "moved"

    async def check(self, http: httpx2.AsyncClient, api_key: str | None = None) -> None:
        """One /health pass over all backends; a backend that comes back reports its slot count from /props."""
        await asyncio.gather(*(self._check(backend, http, api_key) for backend in self.backends))

    async def _check(self, backend: Backend, http: httpx2.AsyncClient, api_key: str | None) -> None:
        try:
            ok = (await http.get(f"{backend.url}/health", timeout=CHECK_TIMEOUT_S)).status_code == 200
        except httpx2.HTTPError:
            ok = False
        if ok and not backend.healthy:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            try:
                props = await http.get(f"{backend.url}/props", headers=headers, timeout=CHECK_TIMEOUT_S)
                backend.slots = int(props.json()["total_slots"])
            except (httpx2.HTTPError, ValueError, KeyError, TypeError):
                pass  # keep the old count: routing still works, only the load ratio is rougher
            log.info("%s is up, %d slots", backend.url, backend.slots)
        elif backend.healthy and not ok:
            log.warning("%s is down", backend.url)
        backend.healthy = ok


class RelayResponse(StreamingResponse):
    """Streams an upstream reply unchanged. Always releases the backend and closes the upstream, also when the
    client leaves mid-stream (Starlette then raises ClientDisconnect and skips background tasks)."""

    def __init__(self, upstream: httpx2.Response, done: Callable[[], None]) -> None:
        self._chunks = upstream.aiter_raw()
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}
        super().__init__(self._chunks, status_code=upstream.status_code, headers=headers)
        self._upstream = upstream
        self._done = done

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._done()
            with anyio.CancelScope(shield=True):  # finish closing even while being cancelled
                await self._chunks.aclose()
                await self._upstream.aclose()


def _done(backend: Backend, line: str, started: float, status: int) -> None:
    backend.inflight -= 1
    log.info("%s %d %.1fs", line, status, time.perf_counter() - started)


async def _fan_out(
    http: httpx2.AsyncClient, router: Router, path: str, request: Request
) -> list[tuple[Backend, httpx2.Response]]:
    """GET `path` from every healthy backend with the caller's Authorization; failed answers are left out."""
    headers = {"Authorization": request.headers["authorization"]} if "authorization" in request.headers else {}

    async def get(backend: Backend) -> tuple[Backend, httpx2.Response | None]:
        try:
            return backend, await http.get(backend.url + path, headers=headers, timeout=CHECK_TIMEOUT_S)
        except httpx2.HTTPError:
            return backend, None

    answers = await asyncio.gather(*(get(b) for b in router.backends if b.healthy))
    return [(b, r) for b, r in answers if r is not None and r.status_code == 200]


async def _watch(router: Router, http: httpx2.AsyncClient, api_key: str | None, interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        await router.check(http, api_key)


def create_app(urls: Iterable[str], http: httpx2.AsyncClient | None = None, health_interval: float = 5.0) -> FastAPI:
    router = Router(urls)
    # No read timeout: a reply can stream for many minutes. llama-server applies its own timeouts.
    client = http or httpx2.AsyncClient(
        timeout=httpx2.Timeout(None, connect=5.0),
        limits=httpx2.Limits(max_connections=None, max_keepalive_connections=64),
    )
    api_key = os.environ.get("LLAMA_API_KEY") or None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await router.check(client, api_key)
        watcher = asyncio.create_task(_watch(router, client, api_key, health_interval)) if health_interval > 0 else None
        try:
            yield
        finally:
            if watcher is not None:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            await client.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router = router

    @app.get("/health")
    async def health() -> JSONResponse:
        up = any(b.healthy for b in router.backends)
        backends = [
            {"url": b.url, "healthy": b.healthy, "inflight": b.inflight, "slots": b.slots} for b in router.backends
        ]
        return JSONResponse(
            {"status": "ok" if up else "unavailable", "backends": backends}, status_code=200 if up else 503
        )

    @app.get("/slots")
    async def slots(request: Request) -> JSONResponse:
        merged: list[dict] = []
        for backend, answer in await _fan_out(client, router, "/slots", request):
            with contextlib.suppress(ValueError):
                merged += [{**slot, "backend": backend.url} for slot in answer.json() if isinstance(slot, dict)]
        return JSONResponse(merged)

    @app.get("/metrics")
    async def metrics(request: Request) -> PlainTextResponse:
        texts = [answer.text for _, answer in await _fan_out(client, router, "/metrics", request)]
        return PlainTextResponse(merge_metrics(texts), media_type="text/plain; version=0.0.4")

    @app.api_route("/{path:path}", methods=METHODS)
    async def proxy(request: Request, path: str) -> Response:
        body = await request.body()
        key = None
        if request.method == "POST" and body:
            with contextlib.suppress(ValueError):  # not JSON: route by load only
                key = conversation_key(json.loads(body))
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP]
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        tried: list[Backend] = []
        while True:
            backend, how = router.pick(key, exclude=tried)
            if backend is None:
                log.warning("%s %s -> no healthy backend", request.method, target)
                error = {"code": 503, "message": "no healthy backend", "type": "unavailable_error"}
                return JSONResponse({"error": error}, status_code=503)
            tried.append(backend)
            backend.inflight += 1
            started = time.perf_counter()
            upstream_request = client.build_request(request.method, backend.url + target, headers=headers, content=body)
            try:
                upstream = await client.send(upstream_request, stream=True)
            except (httpx2.ConnectError, httpx2.ConnectTimeout) as exc:
                backend.inflight -= 1
                backend.healthy = False
                log.warning("%s unreachable (%s), trying another backend", backend.url, exc)
                continue
            except httpx2.HTTPError as exc:
                backend.inflight -= 1
                log.warning("%s %s -> %s failed: %s", request.method, target, backend.url, exc)
                error = {"code": 502, "message": f"backend failed: {exc}", "type": "server_error"}
                return JSONResponse({"error": error}, status_code=502)
            except BaseException:
                backend.inflight -= 1
                raise
            if upstream.status_code == 503:  # still loading the model
                backend.inflight -= 1
                backend.healthy = False
                await upstream.aclose()
                log.warning("%s answered 503, trying another backend", backend.url)
                continue
            line = f"{request.method} {target} -> {backend.url} {how}"
            response = RelayResponse(upstream, functools.partial(_done, backend, line, started, upstream.status_code))
            response.headers["x-backend"] = backend.url  # which GPU answered, for brute_force.py and curl -i
            return response

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--backend", action="append", required=True, help="llama-server base URL; repeat it, the first wins ties"
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--health-interval", type=float, default=5.0, help="seconds between /health checks")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # it logs every request, health checks included
    app = create_app(args.backend, health_interval=args.health_interval)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
