"""brute_force.py against a fake router (httpx2.MockTransport), no network."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

from brute_force import PROMPTS, format_report, run

ROUTER = "http://router:8081"
GPU0, GPU1 = "http://127.0.0.1:8091", "http://127.0.0.1:8092"
TIMINGS = {"predicted_n": 3, "predicted_per_second": 30.0, "prompt_n": 20, "prompt_per_second": 400.0}


def sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


class FakeRouter:
    """Answers only once every prompt is in flight at the same time, alternating the two GPUs like the router does.
    `fail` answers that prompt with HTTP 500; `broken` sends an error event in the middle of its stream."""

    def __init__(self, fail: int | None = None, broken: int | None = None) -> None:
        self.bodies: list[dict] = []
        self.all_in = asyncio.Event()
        self.fail = fail
        self.broken = broken

    async def handler(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/health":
            backends = [{"url": url, "healthy": True, "inflight": 4, "slots": 4} for url in (GPU0, GPU1)]
            return httpx2.Response(200, json={"status": "ok", "backends": backends})
        body = json.loads(await request.aread())
        self.bodies.append(body)
        arrival = len(self.bodies) - 1
        if len(self.bodies) == len(PROMPTS):
            self.all_in.set()
        await asyncio.wait_for(self.all_in.wait(), timeout=2)  # sent one by one, the first would wait forever
        prompt = PROMPTS.index(body["messages"][0]["content"])
        if prompt == self.fail:
            return httpx2.Response(500, text="boom")

        async def stream():
            yield sse({"choices": [{"delta": {"reasoning_content": "Let me think."}}]})
            yield sse({"choices": [{"delta": {"reasoning_content": " Done."}}]})
            if prompt == self.broken:
                yield sse({"error": {"code": 500, "message": "Context size has been exceeded."}})
                return
            yield sse({"choices": [{"delta": {"content": "Answer"}}]})
            yield sse({"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": TIMINGS})
            yield sse({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}})
            yield b"data: [DONE]\n\n"

        headers = {"content-type": "text/event-stream", "x-backend": GPU0 if arrival % 2 == 0 else GPU1}
        return httpx2.Response(200, headers=headers, content=stream())


async def burst(fake: FakeRouter, **kwargs) -> dict:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(fake.handler)) as http:
        return await run(ROUTER, max_tokens=1234, http=http, poll_every=0.01, log=lambda line: None, **kwargs)


@pytest.mark.anyio
async def test_sends_every_prompt_at_once_with_extra_high_effort():
    fake = FakeRouter()
    report = await burst(fake)
    assert sorted(b["messages"][0]["content"] for b in fake.bodies) == sorted(PROMPTS)
    assert len(set(PROMPTS)) == len(PROMPTS) == 8
    for body in fake.bodies:
        assert body["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
        assert body["stream"] is True and body["max_tokens"] == 1234
    assert [r["status"] for r in report["results"]] == [200] * 8
    assert {name: g["prompts"] for name, g in report["summary"]["gpus"].items()} == {"Blackwell": 4, "Ada": 4}


@pytest.mark.anyio
async def test_each_result_has_thinking_answer_and_speed():
    report = await burst(FakeRouter())
    result = report["results"][0]
    assert (result["thinking"], result["answer"], result["finish_reason"]) == ("Let me think. Done.", "Answer", "stop")
    assert (result["tokens"], result["decode_tps"]) == (3, 30.0)
    assert 0 <= result["first_token_s"] <= result["answer_start_s"] <= result["end_s"]
    assert report["summary"]["tokens"] == 24
    assert report["summary"]["errors"] == 0


@pytest.mark.anyio
async def test_failures_are_reported_and_the_other_prompts_finish():
    report = await burst(FakeRouter(fail=3, broken=5))
    results = report["results"]
    assert (results[3]["status"], results[3]["error"]) == (500, "boom")
    assert results[5]["error"] == "Context size has been exceeded."
    assert [r["error"] for i, r in enumerate(results) if i not in (3, 5)] == [None] * 6
    assert report["summary"]["errors"] == 2


@pytest.mark.anyio
async def test_peak_running_per_gpu_comes_from_the_router():
    report = await burst(FakeRouter())
    gpus = report["summary"]["gpus"]
    assert (gpus["Blackwell"]["peak_running"], gpus["Ada"]["peak_running"]) == (4, 4)


@pytest.mark.anyio
async def test_report_has_a_line_per_prompt_and_per_gpu():
    text = format_report(await burst(FakeRouter(fail=3)))
    lines = text.splitlines()
    assert [line.split()[0] for line in lines if line.split() and line.split()[0].isdigit()] == [
        str(n) for n in range(1, 9)
    ]  # one row per prompt
    assert sum(line.lstrip().startswith(("Blackwell", "Ada")) for line in lines) == 2  # per-GPU totals
    assert "21 tokens" in text  # 7 answered prompts x 3 tokens
    assert "boom" in text
