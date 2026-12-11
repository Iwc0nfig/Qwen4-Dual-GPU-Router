"""smoke.py against a fake llama-server (httpx2.MockTransport), no network."""

from __future__ import annotations

import base64
import json
import struct

import httpx2

from smoke import CHECKS, make_png, run_checks

TIMINGS = {"prompt_n": 30, "prompt_per_second": 900.0, "predicted_n": 400, "predicted_per_second": 80.0}


def fake_server(tool_call: bool = True, chat_status: int = 200, check_model: bool = False) -> httpx2.Client:
    """Answers each smoke request the way a working Qwen4 llama-server would, and checks what it was sent.
    With check_model, it rejects any model name but its own alias, as llama-server's router mode does."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/health":
            return httpx2.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            props = {"total_slots": 8, "default_generation_settings": {"n_ctx": 262144}, "modalities": {"vision": True}}
            return httpx2.Response(200, json=props)
        assert request.url.path == "/v1/chat/completions"
        if chat_status != 200:
            return httpx2.Response(chat_status, json={"error": {"message": "boom"}})
        body = json.loads(request.content)
        if check_model and body.get("model", "qwen4-35b-a3b") != "qwen4-35b-a3b":
            return httpx2.Response(400, json={"error": {"message": f"model '{body['model']}' not found"}})
        content = body["messages"][0]["content"]
        if "tools" in body:
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            call = {"type": "function", "function": {"name": "get_time", "arguments": '{"city": "Athens"}'}}
            message = {"content": "", "tool_calls": [call]} if tool_call else {"content": "It is noon."}
        elif isinstance(content, list):
            image_url = content[1]["image_url"]["url"]
            assert base64.b64decode(image_url.removeprefix("data:image/png;base64,")) == make_png()
            message = {"content": "Red and blue."}
        elif "17 * 23" in content:
            message = {"content": "391", "reasoning_content": "17 * 23 = 391"}
        else:
            message = {"content": "GPUs run many multiply-adds at once."}
        return httpx2.Response(
            200, json={"choices": [{"message": {"role": "assistant", **message}}], "timings": TIMINGS}
        )

    return httpx2.Client(transport=httpx2.MockTransport(handler), base_url="http://server")


def test_all_checks_pass_against_a_working_server():
    with fake_server() as http:
        results = run_checks(http)
    assert [(name, ok) for name, ok, _ in results] == [(name, True) for name, _ in CHECKS]


def test_missing_tool_call_fails_only_that_check():
    with fake_server(tool_call=False) as http:
        failed = [name for name, ok, _ in run_checks(http) if not ok]
    assert failed == ["tool call"]


def test_a_server_that_rejects_the_old_model_name_fails_only_that_check():
    with fake_server(check_model=True) as http:
        failed = [(name, detail) for name, ok, detail in run_checks(http) if not ok]
    assert [name for name, _ in failed] == ["old model name"]
    assert "400" in failed[0][1]


def test_server_errors_are_reported_as_failures():
    with fake_server(chat_status=500) as http:
        results = {name: (ok, detail) for name, ok, detail in run_checks(http)}
    assert results["health"][0] and results["props"][0]
    chat_checks = ("old model name", "text + thinking", "image", "tool call", "speed")
    assert not any(results[name][0] for name in chat_checks)
    assert "500" in results["speed"][1]


def test_png_is_a_valid_rgb_image_of_the_requested_size():
    png = make_png(64, 32)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert png[12:16] == b"IHDR"
    assert struct.unpack(">IIBB", png[16:26]) == (64, 32, 8, 2)
