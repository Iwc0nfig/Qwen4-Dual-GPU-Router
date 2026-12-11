"""Router tests: two fake llama-servers behind httpx2.MockTransport, no network."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass

import httpx2
import pytest
from starlette.requests import ClientDisconnect

import qwen4_router
from qwen4_router import RelayResponse, Router, conversation_key, create_app, merge_metrics

GPU0, GPU1 = "http://gpu0:8091", "http://gpu1:8092"
CHAT_PATH = "/v1/chat/completions"
SYSTEM = {"role": "system", "content": "You answer questions about Wheelsys."}
USER1 = {"role": "user", "content": "How many rentals are open?"}
ASSISTANT1 = {"role": "assistant", "content": "Let me check."}
USER2 = {"role": "user", "content": "And the closed ones?"}
SSE = [b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n', b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n']


def make_router(*loads: tuple[int, int]) -> Router:
    """A router whose backends are all healthy, with (inflight, slots) per backend."""
    router = Router([f"http://gpu{i}:{8091 + i}" for i in range(len(loads))])
    for backend, (inflight, slots) in zip(router.backends, loads, strict=True):
        backend.healthy, backend.inflight, backend.slots = True, inflight, slots
    return router


# --- conversation key ---------------------------------------------------------------------------------------------


def test_key_is_the_same_for_every_turn_of_a_conversation():
    assert conversation_key({"messages": [USER1]}) == conversation_key({"messages": [USER1, ASSISTANT1, USER2]})
    assert conversation_key({"messages": [SYSTEM, USER1]}) == conversation_key(
        {"messages": [SYSTEM, USER1, ASSISTANT1, {"role": "tool", "content": "42"}, USER2]}
    )


def test_key_includes_a_top_level_system_prompt():
    first = {"system": "Be brief.", "messages": [USER1]}
    later = {"system": "Be brief.", "messages": [USER1, ASSISTANT1, USER2]}
    other = {"system": "Be verbose.", "messages": [USER1]}
    assert conversation_key(first) == conversation_key(later) != conversation_key(other)


def test_key_differs_between_conversations():
    assert conversation_key({"messages": [USER1]}) != conversation_key({"messages": [USER2]})
    assert conversation_key({"messages": [SYSTEM, USER1]}) != conversation_key({"messages": [USER1]})


def test_prompt_key_uses_the_start_of_the_prompt():
    start = "x" * 2000
    assert conversation_key({"prompt": start + "turn one"}) == conversation_key({"prompt": start + "turn two"})
    assert conversation_key({"prompt": "a"}) != conversation_key({"prompt": "b"})


def test_no_key_without_messages_or_prompt():
    assert conversation_key({"content": "tokenize me"}) is None
    assert conversation_key({"messages": []}) is None
    assert conversation_key(["not", "an", "object"]) is None


# --- picking a backend --------------------------------------------------------------------------------------------


def test_new_conversation_goes_to_the_least_busy_backend():
    router = make_router((3, 8), (1, 8))
    assert router.pick("k1") == (router.backends[1], "new")


def test_ties_go_to_the_first_backend():
    router = make_router((0, 8), (0, 8))
    assert router.pick("k1")[0] is router.backends[0]
    assert router.pick(None) == (router.backends[0], "-")


def test_load_is_relative_to_slots():
    router = make_router((4, 16), (3, 8))
    assert router.pick(None)[0] is router.backends[0]


def test_conversation_sticks_while_its_backend_is_not_much_busier():
    router = make_router((0, 8), (0, 8))
    router.pick("k1")
    router.backends[0].inflight = 1  # someone else is generating there
    assert router.pick("k1") == (router.backends[0], "sticky")


def test_conversation_moves_when_its_backend_is_much_busier():
    router = make_router((0, 8), (0, 8))
    router.pick("k1")
    router.backends[0].inflight = qwen4_router.SPILL
    assert router.pick("k1") == (router.backends[1], "moved")
    router.backends[0].inflight = 0
    assert router.pick("k1") == (router.backends[1], "sticky")  # the new backend is remembered


def test_conversation_moves_when_its_backend_is_full():
    router = make_router((0, 2), (0, 8))
    router.pick("k1")
    router.backends[0].inflight, router.backends[1].inflight = 2, 1
    assert router.pick("k1") == (router.backends[1], "moved")


def test_conversation_stays_when_every_backend_is_full():
    router = make_router((0, 2), (0, 2))
    router.pick("k1")
    router.backends[0].inflight, router.backends[1].inflight = 3, 2
    assert router.pick("k1") == (router.backends[0], "sticky")


def test_unhealthy_backends_are_skipped():
    router = make_router((0, 8), (5, 8))
    router.backends[0].healthy = False
    assert router.pick("k1")[0] is router.backends[1]
    router.backends[1].healthy = False
    assert router.pick("k1")[0] is None


def test_conversation_moves_off_a_backend_that_went_down():
    router = make_router((0, 8), (0, 8))
    router.pick("k1")
    router.backends[0].healthy = False
    assert router.pick("k1") == (router.backends[1], "moved")


def test_backends_already_tried_are_excluded():
    router = make_router((0, 8), (0, 8))
    assert router.pick("k1", exclude=[router.backends[0]])[0] is router.backends[1]


def test_conversation_map_forgets_the_oldest(monkeypatch):
    monkeypatch.setattr(qwen4_router, "MAX_CONVERSATIONS", 2)
    router = make_router((0, 8), (0, 8))
    for key in ("k1", "k2", "k3"):
        router.pick(key)
    assert list(router.conversations) == ["k2", "k3"]


# --- health checks ------------------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_check_marks_backends_and_reads_their_slots():
    seen_auth = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.port == 8091 and request.url.path == "/health":
            return httpx2.Response(200, json={"status": "ok"})
        if request.url.port == 8091 and request.url.path == "/props":
            seen_auth.append(request.headers.get("authorization"))
            return httpx2.Response(200, json={"total_slots": 8})
        return httpx2.Response(503, json={"error": {"code": 503, "message": "Loading model"}})

    router = Router([GPU0, GPU1])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        await router.check(http, api_key="secret")
    assert (router.backends[0].healthy, router.backends[0].slots) == (True, 8)
    assert router.backends[1].healthy is False
    assert seen_auth == ["Bearer secret"]


@pytest.mark.anyio
async def test_check_marks_an_unreachable_backend_down():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    router = make_router((0, 8))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        await router.check(http)
    assert router.backends[0].healthy is False


# --- the app ------------------------------------------------------------------------------------------------------


@dataclass
class Seen:
    port: int
    path: str
    query: str
    headers: httpx2.Headers
    body: bytes


class FakeBackends:
    """Two llama-servers: 8091 and 8092. Ports in `down` refuse connections, ports in `loading` answer 503."""

    def __init__(self) -> None:
        self.seen: list[Seen] = []
        self.down: set[int] = set()
        self.loading: set[int] = set()

    async def handler(self, request: httpx2.Request) -> httpx2.Response:
        port = request.url.port
        if port in self.down:
            raise httpx2.ConnectError("connection refused", request=request)
        if port in self.loading:
            return httpx2.Response(503, json={"error": {"code": 503, "message": "Loading model"}})
        body = await request.aread()
        self.seen.append(Seen(port, request.url.path, request.url.query.decode(), request.headers, body))
        if request.url.path == "/slots":
            return httpx2.Response(200, json=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}])
        if request.url.path == "/metrics":
            busy = 1 if port == 8091 else 2
            text = (
                "# HELP llamacpp:requests_processing Number of requests processing.\n"
                "# TYPE llamacpp:requests_processing gauge\n"
                f"llamacpp:requests_processing {busy}\n"
            )
            return httpx2.Response(200, text=text)

        async def stream():
            for chunk in SSE:
                yield chunk

        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=stream())


@contextlib.asynccontextmanager
async def routed(healthy: tuple[bool, bool] = (True, True)):
    fakes = FakeBackends()
    upstream = httpx2.AsyncClient(transport=httpx2.MockTransport(fakes.handler))
    app = create_app([GPU0, GPU1], http=upstream, health_interval=0)
    router = app.state.router
    for backend, ok in zip(router.backends, healthy, strict=True):
        backend.healthy, backend.slots = ok, 8
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://router") as client:
        yield client, router, fakes
    await upstream.aclose()


@pytest.mark.anyio
async def test_reply_is_streamed_unchanged_and_the_backend_released():
    chat = {"stream": True, "messages": [USER1]}
    async with routed() as (client, router, fakes):
        response = await client.post(CHAT_PATH + "?x=1", json=chat, headers={"Authorization": "Bearer k"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-backend"] == GPU0
    assert response.content == b"".join(SSE)
    assert [b.inflight for b in router.backends] == [0, 0]
    seen = fakes.seen[0]
    assert (seen.port, seen.path, seen.query) == (8091, CHAT_PATH, "x=1")
    assert seen.headers["authorization"] == "Bearer k"
    assert seen.headers["host"] == "gpu0:8091"
    assert json.loads(seen.body) == chat


@pytest.mark.anyio
async def test_turns_of_one_conversation_reach_the_same_backend():
    async with routed() as (client, router, fakes):
        await client.post(CHAT_PATH, json={"messages": [USER1]})
        router.backends[0].inflight = 1  # another user is generating on gpu0
        await client.post(CHAT_PATH, json={"messages": [USER2]})
        await client.post(CHAT_PATH, json={"messages": [USER1, ASSISTANT1, USER2]})
        await client.post(CHAT_PATH, json={"messages": [USER2, ASSISTANT1, USER1]})
    assert [s.port for s in fakes.seen] == [8091, 8092, 8091, 8092]


@pytest.mark.anyio
async def test_refused_connection_fails_over_and_marks_the_backend_down():
    async with routed() as (client, router, fakes):
        fakes.down.add(8091)
        response = await client.post(CHAT_PATH, json={"messages": [USER1]})
    assert response.status_code == 200
    assert response.headers["x-backend"] == GPU1
    assert [s.port for s in fakes.seen] == [8092]
    assert router.backends[0].healthy is False
    assert [b.inflight for b in router.backends] == [0, 0]


@pytest.mark.anyio
async def test_backend_answering_503_is_skipped():
    async with routed() as (client, router, fakes):
        fakes.loading.add(8091)
        response = await client.post(CHAT_PATH, json={"messages": [USER1]})
    assert response.status_code == 200
    assert [s.port for s in fakes.seen] == [8092]
    assert router.backends[0].healthy is False


@pytest.mark.anyio
async def test_503_when_no_backend_is_healthy():
    async with routed(healthy=(False, False)) as (client, router, fakes):
        response = await client.post(CHAT_PATH, json={"messages": [USER1]})
        health = await client.get("/health")
    assert response.status_code == 503
    assert health.status_code == 503
    assert fakes.seen == []


@pytest.mark.anyio
async def test_health_lists_every_backend():
    async with routed(healthy=(True, False)) as (client, router, fakes):
        response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert [(b["url"], b["healthy"], b["slots"]) for b in body["backends"]] == [(GPU0, True, 8), (GPU1, False, 8)]


@pytest.mark.anyio
async def test_slots_of_all_backends_are_tagged_with_their_backend():
    async with routed() as (client, router, fakes):
        response = await client.get("/slots", headers={"Authorization": "Bearer k"})
    assert [(s["backend"], s["id"]) for s in response.json()] == [(GPU0, 0), (GPU0, 1), (GPU1, 0), (GPU1, 1)]
    assert {s.headers.get("authorization") for s in fakes.seen} == {"Bearer k"}


@pytest.mark.anyio
async def test_metrics_are_summed_across_backends():
    async with routed() as (client, router, fakes):
        response = await client.get("/metrics")
    lines = response.text.splitlines()
    assert "llamacpp:requests_processing 3" in lines
    assert lines.count("# TYPE llamacpp:requests_processing gauge") == 1


def test_merge_metrics_keeps_label_sets_apart():
    first = 'tokens{slot="0"} 1\ntokens{slot="1"} 2.5\n'
    second = 'tokens{slot="0"} 10\n'
    assert merge_metrics([first, second]).splitlines() == ['tokens{slot="0"} 11', 'tokens{slot="1"} 2.5']


@pytest.mark.anyio
async def test_backend_is_released_when_the_client_disconnects_mid_stream():
    released = []

    async def stream():
        for chunk in SSE:
            yield chunk

    upstream = httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=stream())
    response = RelayResponse(upstream, lambda: released.append(True))

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client went away")

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert released == [True]
    assert upstream.is_closed
