"""Quick checks that a Qwen4 llama-server, or the router in front of several, works: the model name clients already
send, text, image, tool call, speed.

    python smoke.py http://192.168.0.25:8081    # through the router: what clients use
    python smoke.py http://192.168.0.25:8091    # one GPU instance

Prints one line per check and exits 1 if any failed. Sends LLAMA_API_KEY as a bearer token if it is set.
Takes about a minute: the text check lets the model think.
"""

from __future__ import annotations

import argparse
import base64
import os
import struct
import sys
import zlib
from collections.abc import Callable

import httpx2

OLD_MODEL = "qwen3.8-flash-next"  # what existing clients send; switching to Qwen4 must not break them
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current local time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def make_png(width: int = 64, height: int = 64) -> bytes:
    """Left half red, right half blue: an image check that needs no imaging library."""
    half = width // 2
    row = b"\x00" + b"\xff\x00\x00" * half + b"\x00\x00\xff" * (width - half)  # leading 0: PNG row filter "none"

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def chat(http: httpx2.Client, content: object, **extra: object) -> dict:
    response = http.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}], **extra})
    response.raise_for_status()
    return response.json()


def check_health(http: httpx2.Client) -> tuple[bool, str]:
    response = http.get("/health")
    return response.status_code == 200, response.text.strip()[:300]


def check_props(http: httpx2.Client) -> tuple[bool, str]:
    response = http.get("/props")
    response.raise_for_status()
    props = response.json()
    n_ctx = props.get("default_generation_settings", {}).get("n_ctx")
    vision = props.get("modalities", {}).get("vision")
    return True, f"slots={props.get('total_slots')} n_ctx={n_ctx} vision={vision}"


def check_old_name(http: httpx2.Client) -> tuple[bool, str]:
    reply = chat(http, "Reply with the word OK.", model=OLD_MODEL, max_tokens=16, **NO_THINKING)
    answer = (reply["choices"][0]["message"].get("content") or "").strip()
    return bool(answer), f"model={OLD_MODEL!r} accepted, answered {answer[:30]!r}"


def check_text(http: httpx2.Client) -> tuple[bool, str]:
    message = chat(http, "What is 17 * 23? Reply with the number only.", max_tokens=4096)["choices"][0]["message"]
    answer = (message.get("content") or "").strip()
    thought = message.get("reasoning_content") or ""
    return "391" in answer and bool(thought), f"answer={answer[:40]!r}, thinking={len(thought)} chars"


def check_image(http: httpx2.Client) -> tuple[bool, str]:
    image = "data:image/png;base64," + base64.b64encode(make_png()).decode()
    content = [
        {"type": "text", "text": "Which two colours are in this image? Answer with the two colour names only."},
        {"type": "image_url", "image_url": {"url": image}},
    ]
    answer = (chat(http, content, max_tokens=64, **NO_THINKING)["choices"][0]["message"].get("content") or "").strip()
    return "red" in answer.lower() and "blue" in answer.lower(), f"answer={answer[:60]!r}"


def check_tool(http: httpx2.Client) -> tuple[bool, str]:
    prompt = "What time is it in Athens right now? Use the get_time tool."
    message = chat(http, prompt, tools=[TIME_TOOL], max_tokens=512, **NO_THINKING)["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return False, f"no tool call, answered {(message.get('content') or '')[:80]!r}"
    function = calls[0]["function"]
    ok = function["name"] == "get_time" and "athens" in function["arguments"].lower()
    return ok, f"{function['name']}({function['arguments']})"


def check_speed(http: httpx2.Client) -> tuple[bool, str]:
    prompt = "Write about 300 words on why GPUs suit neural networks."
    t = chat(http, prompt, max_tokens=512, **NO_THINKING)["timings"]
    detail = (
        f"decode {t['predicted_per_second']:.1f} t/s ({t['predicted_n']} tokens), "
        f"prefill {t['prompt_per_second']:.1f} t/s ({t['prompt_n']} tokens)"
    )
    return t["predicted_n"] >= 100, detail


CHECKS: list[tuple[str, Callable[[httpx2.Client], tuple[bool, str]]]] = [
    ("health", check_health),
    ("props", check_props),
    ("old model name", check_old_name),
    ("text + thinking", check_text),
    ("image", check_image),
    ("tool call", check_tool),
    ("speed", check_speed),
]


def run_checks(http: httpx2.Client) -> list[tuple[str, bool, str]]:
    results = []
    for name, check in CHECKS:
        try:
            ok, detail = check(http)
        except (httpx2.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append((name, ok, detail))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="server root, e.g. http://192.168.0.25:8081")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    args = ap.parse_args(argv)
    key = os.environ.get("LLAMA_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    root = args.url.rstrip("/").removesuffix("/v1")
    with httpx2.Client(base_url=root, headers=headers, timeout=args.timeout) as http:
        results = run_checks(http)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<16} {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
