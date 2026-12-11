"""Brute-force test: 8 different prompts sent at the same moment through the router, with Qwen4 thinking at
reasoning_effort "xhigh", to see how the router spreads them over the two GPUs and how fast both answer.

    python brute_force.py                              # router at http://192.168.0.25:8081
    python brute_force.py http://192.168.0.25:8081 --max-tokens 16384

Every 10 s it prints how many prompts run on each GPU and its tokens/s, then one line per prompt and the totals.
Everything, the answers included, is saved to runs/brute_force_<timestamp>.json. Sends LLAMA_API_KEY as a bearer
token if it is set. Which GPU answered comes from the router's x-backend header; an older router leaves it "?".
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import httpx2

GPU_NAMES = {8091: "Blackwell", 8092: "Ada"}  # the router's backends, by port
PROMPTS = [
    "Prove that there are infinitely many primes of the form 4k + 3, then explain why the same proof idea fails "
    "for primes of the form 4k + 1.",
    "Write a Python function that solves any 9x9 Sudoku with constraint propagation and backtracking. Explain how "
    "it works and what its worst case is.",
    "Design a SQL schema for a car rental company with several branches: cars, customers, rentals, one-way returns "
    "to another branch and damage reports. Then write the query for tomorrow's available cars per branch.",
    "100 prisoners must each find their own number among 100 boxes, opening at most 50 boxes each and without "
    "talking once it starts. Explain the strategy that gives them over 30% chance that all succeed, and derive it.",
    "Explain how TCP congestion control works and compare Reno, CUBIC and BBR: how each reacts to loss and delay, "
    "and a network where each one performs badly.",
    "Find all pairs of integers (x, y) with x^2 + y^2 = 2025. Explain the method, not just the answer.",
    "Plan the migration of a large ASP.NET WebForms application on .NET Framework 4.8 to .NET 8: the order of "
    "steps, what can be moved incrementally, and the main risks.",
    "Estimate how many litres of fuel all rental cars in Greece burn in one summer month. State every assumption "
    "and give a range.",
]


@dataclass
class Result:
    index: int
    prompt: str
    gpu: str = "?"
    status: int | None = None
    error: str | None = None
    first_token_s: float | None = None  # seconds after the burst started; thinking counts as a token
    answer_start_s: float | None = None  # first token of the answer, after the thinking
    end_s: float | None = None
    tokens: int = 0  # streamed chunks, replaced by llama-server's own count when it sends one
    decode_tps: float | None = None  # this prompt's decode speed, from llama-server's timings
    finish_reason: str | None = None
    thinking: str = ""
    answer: str = ""


def gpu_name(url: str | None) -> str:
    return GPU_NAMES.get(httpx2.URL(url).port, url) if url else "?"


def read_chunk(result: Result, chunk: dict, now: float, counts: dict[str, int]) -> None:
    if "error" in chunk:
        error = chunk["error"]
        result.error = error.get("message", str(error)) if isinstance(error, dict) else str(error)
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        for field, attr in (("reasoning_content", "thinking"), ("content", "answer")):
            text = delta.get(field)
            if not text:
                continue
            if result.first_token_s is None:
                result.first_token_s = now
            if attr == "answer" and result.answer_start_s is None:
                result.answer_start_s = now
            setattr(result, attr, getattr(result, attr) + text)
            result.tokens += 1
            counts[result.gpu] = counts.get(result.gpu, 0) + 1
        if choice.get("finish_reason"):
            result.finish_reason = choice["finish_reason"]
    timings = chunk.get("timings") or {}
    if timings.get("predicted_per_second") is not None:
        result.decode_tps = timings["predicted_per_second"]
    usage = chunk.get("usage") or {}
    if usage.get("completion_tokens"):
        result.tokens = usage["completion_tokens"]


async def send(
    http: httpx2.AsyncClient, url: str, result: Result, body: dict, t0: float, counts: dict[str, int]
) -> None:
    async with http.stream("POST", f"{url}/v1/chat/completions", json=body) as response:
        result.status = response.status_code
        result.gpu = gpu_name(response.headers.get("x-backend"))
        if response.status_code != 200:
            result.error = (await response.aread()).decode(errors="replace").strip()[:300]
            return
        async for line in response.aiter_lines():
            if line.startswith("data: {"):
                read_chunk(result, json.loads(line[len("data: ") :]), time.perf_counter() - t0, counts)


async def one_prompt(
    http: httpx2.AsyncClient, url: str, index: int, max_tokens: int, effort: str, timeout: float, t0: float,
    counts: dict[str, int],
) -> Result:  # fmt: skip
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": PROMPTS[index]}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    result = Result(index, PROMPTS[index])
    try:
        await asyncio.wait_for(send(http, url, result, body, t0, counts), timeout)
    except asyncio.TimeoutError:
        result.error = f"no end after {timeout:.0f} s"
    except (httpx2.HTTPError, ValueError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.end_s = time.perf_counter() - t0
    return result


async def watch(http: httpx2.AsyncClient, url: str, t0: float, stop: asyncio.Event, rows: list, every: float) -> None:
    """Samples the router's /health: how many prompts each GPU is running."""
    while not stop.is_set():
        row: dict = {"t_s": round(time.perf_counter() - t0, 1)}
        try:
            for backend in (await http.get(f"{url}/health", timeout=5)).json().get("backends", []):
                row[gpu_name(backend["url"])] = backend["inflight"]
        except (httpx2.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            pass  # monitoring must never stop the test
        rows.append(row)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), every)


async def show_progress(
    rows: list, counts: dict[str, int], tasks: list, t0: float, stop: asyncio.Event, every: float,
    log: Callable[[str], None],
) -> None:  # fmt: skip
    last_t, last = 0.0, {}
    while not stop.is_set():
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), every)
        if stop.is_set():
            return
        now = time.perf_counter() - t0
        running = rows[-1] if rows else {}
        parts = []
        for gpu in [k for k in running if k != "t_s"]:
            rate = f", {(counts[gpu] - last.get(gpu, 0)) / (now - last_t):.0f} t/s" if gpu in counts else ""
            parts.append(f"{gpu}: {running[gpu]} running{rate}")
        total = (sum(counts.values()) - sum(last.values())) / (now - last_t)
        done = sum(task.done() for task in tasks)
        log(f"{now:6.0f}s  " + " | ".join(parts + [f"all {total:.0f} t/s", f"{done}/{len(tasks)} done"]))
        last_t, last = now, dict(counts)


def summarize(results: list[Result], rows: list[dict], wall: float) -> dict:
    gpus = {}
    for name in dict.fromkeys([k for row in rows for k in row if k != "t_s"] + [r.gpu for r in results]):
        mine = [r for r in results if r.gpu == name]
        tokens = sum(r.tokens for r in mine)
        end = max((r.end_s or 0.0 for r in mine), default=0.0)
        peaks = [row[name] for row in rows if row.get(name) is not None]
        gpus[name] = {
            "prompts": len(mine),
            "tokens": tokens,
            "tokens_per_s": round(tokens / end, 1) if end else None,
            "peak_running": max(peaks, default=None),
        }
    tokens = sum(r.tokens for r in results)
    return {
        "wall_s": round(wall, 1),
        "tokens": tokens,
        "tokens_per_s": round(tokens / wall, 1) if wall else None,
        "errors": sum(1 for r in results if r.error),
        "gpus": gpus,
    }


async def run(
    url: str, max_tokens: int = 8192, effort: str = "xhigh", timeout: float = 3600.0,
    http: httpx2.AsyncClient | None = None, poll_every: float = 1.0, progress_every: float = 10.0,
    log: Callable[[str], None] = print,
) -> dict:  # fmt: skip
    url = url.rstrip("/").removesuffix("/v1")
    own = http is None
    if http is None:
        key = os.environ.get("LLAMA_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        http = httpx2.AsyncClient(timeout=httpx2.Timeout(None, connect=10.0), headers=headers)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    rows: list[dict] = []
    stop = asyncio.Event()
    watcher = asyncio.create_task(watch(http, url, t0, stop, rows, poll_every))
    tasks = [
        asyncio.create_task(one_prompt(http, url, i, max_tokens, effort, timeout, t0, counts))
        for i in range(len(PROMPTS))
    ]
    printer = asyncio.create_task(show_progress(rows, counts, tasks, t0, stop, progress_every, log))
    try:
        results = await asyncio.gather(*tasks)
    finally:
        stop.set()
        await asyncio.gather(watcher, printer)
        if own:
            await http.aclose()
    wall = max(r.end_s or 0.0 for r in results)
    config = {"url": url, "effort": effort, "max_tokens": max_tokens, "started": started}
    return {
        "config": config,
        "results": [asdict(r) for r in results],
        "timeline": rows,
        "summary": summarize(results, rows, wall),
    }


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f} s"


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def format_report(report: dict) -> str:
    config, summary = report["config"], report["summary"]
    lines = [
        f"Brute force: {len(report['results'])} prompts at once via {config['url']}, "
        f"reasoning_effort={config['effort']}, max_tokens={config['max_tokens']}",
        "",
        "  #  GPU        first token  answer at   tokens  decode t/s     total  finish",
    ]
    for r in report["results"]:
        finish = r["finish_reason"] or ("error" if r["error"] else "-")
        lines.append(
            f"{r['index'] + 1:>3}  {r['gpu']:<9}  {_seconds(r['first_token_s']):>11}"
            f"  {_seconds(r['answer_start_s']):>9}  {r['tokens']:>7,}  {_number(r['decode_tps']):>10}"
            f"  {_seconds(r['end_s']):>8}  {finish}"
        )
    lines += [
        "",
        f"Wall time {summary['wall_s']:.1f} s, {summary['tokens']:,} tokens generated, "
        f"{_number(summary['tokens_per_s'])} t/s for all prompts together",
    ]
    for name, gpu in summary["gpus"].items():
        peak = "?" if gpu["peak_running"] is None else gpu["peak_running"]
        lines.append(
            f"  {name}: {gpu['prompts']} prompts, {gpu['tokens']:,} tokens, {_number(gpu['tokens_per_s'])} t/s, "
            f"at most {peak} running at once"
        )
    errors = [r for r in report["results"] if r["error"]]
    lines.append(f"Errors: {len(errors)}")
    lines += [f"  #{r['index'] + 1}: HTTP {r['status']} {r['error']}" for r in errors]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://192.168.0.25:8081", help="the router (default: %(default)s)")
    ap.add_argument("--max-tokens", type=int, default=8192, help="cap per prompt, thinking included (%(default)s)")
    ap.add_argument("--effort", default="xhigh", choices=["low", "high", "xhigh"], help="reasoning_effort")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per prompt (%(default)s)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "runs"), help="folder for the JSON")
    args = ap.parse_args(argv)
    print(
        f"Sending {len(PROMPTS)} prompts at once to {args.url} "
        f"(reasoning_effort={args.effort}, max_tokens={args.max_tokens})..."
    )
    report = asyncio.run(run(args.url, args.max_tokens, args.effort, args.timeout))
    print()
    print(format_report(report))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"brute_force_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path}")
    return 0 if report["summary"]["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
