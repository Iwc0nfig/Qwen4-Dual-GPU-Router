# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Kind: tool
Test: .venv\Scripts\python.exe -m pytest -q

## What this is

Serving Qwen4-35B-A3B with llama.cpp `llama-server` to many users from the LLM server. It has been live since 2026-12-11, starts at boot, and is the only model the server runs.
- **Layout:** one instance per GPU (`deploy/qwen4-gpu0.service`, `deploy/qwen4-gpu1.service`), behind `qwen4_router.py` on :8081, the URL clients always used.
- **Docs:** `README.md` covers starting at boot, operating it, a reinstall from scratch, client notes and troubleshooting. `commands.txt` has the everyday server commands, in Stelios's style.
- **Previous model:** Qwen3.8-Flash-Next is retired. Its model, `qwen38flash.service` (copy in `Desktop\local_agent`) and `~/llama.cpp` stay on the server just in case, but it is never started. The qwen4 units carry `Conflicts=qwen38flash.service`.

## Commands (Windows)

- Setup: `python -m venv .venv` then `.venv\Scripts\python.exe -m pip install -e ".[dev]"`
- Test: `.venv\Scripts\python.exe -m pytest -q` (offline: fake backends through `httpx2.MockTransport`)
- Single test: `.venv\Scripts\python.exe -m pytest -q tests/test_router.py::test_conversation_moves_when_its_backend_is_full`
- Lint/format: `.venv\Scripts\python.exe -m ruff check .` and `... -m ruff format .`
- Smoke check of the live server (HTTP only, ~1 min), only when Stelios asks: `.venv\Scripts\python.exe smoke.py http://192.168.0.25:8081`. Use :8091 or :8092 for one GPU.
- Brute-force test, which Stelios runs: `.venv\Scripts\python.exe brute_force.py`. It sends 8 prompts at once with `reasoning_effort` xhigh, writes `runs\brute_force_<ts>.json`, and takes minutes.

## Code

- `qwen4_router.py` (FastAPI):
  - `conversation_key`: system prompt + first user message.
  - `Router.pick`: sticky, unless the backend is full or `SPILL` busier. A new conversation goes to the lowest in-flight/slots, and ties go to the first backend.
  - `proxy` streams through `RelayResponse`, which releases the backend even when the client disconnects.
  - `Router.check` polls `/health` every 5 s and reads slots from `/props`.
  - `/health`, `/slots` and `/metrics` are merged across backends.
  - Every proxied reply carries an `x-backend` header with the backend URL.
- `brute_force.py`:
  - `run` fires all `PROMPTS` at once (one task each) while `watch` samples the router's `/health`. `x-backend` names the GPU.
  - Per prompt it records the first token, when the answer starts, tokens and decode t/s (from llama-server's `timings`).
  - `summarize` and `format_report` give the per-GPU totals.
- `smoke.py`: health, props, the old model name (`qwen3.8-flash-next`, which existing clients send), text + thinking, image (a generated PNG), tool call, speed.
- `deploy/`: the three systemd units.
- The HTTP library is `httpx2` (Starlette's TestClient and mcp/openai moved to it), not `httpx`.

## The server

- **Machine:** 192.168.0.25, EPYC with 16 vCPUs, 376 GB RAM.
  - GPU 0: RTX PRO 4000 Blackwell 24 GB. Port 8091, `--n-cpu-moe 10`, 5 threads on vCPU 0-4.
  - GPU 1: RTX 4000 SFF Ada 20 GB. Port 8092, `--n-cpu-moe 20`, 10 threads on vCPU 5-14.
- **llama.cpp:** Qwen4 uses `~/llama.cpp-qwen4` (needs build 12969 or newer). `~/llama.cpp` (12465) is the retired Qwen 3.8 build.
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (3 shards) + `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, in `~/models/qwen4-35b-a3b/`.
- **Per instance:** `-c 327680 -np 4 --kv-unified -b 4096 -ub 1024` (one shared 320K pool; a slot can use all of it), q8_0 KV, flash attention, sampling from the model card.
  - Measured 2026-12-11 after a smoke run with an image: Blackwell 23,640 / 24,467 MiB, Ada (`--n-cpu-moe 20`) 19,208 / 20,475 MiB. `-np 8 -ub 4096` ran out of memory.
  - Single-request decode measured by smoke: Blackwell 68 t/s, Ada 52 t/s. Qwen 3.8 did 22.5 t/s.

## Invariants

- **Callers change nothing.** They keep `http://192.168.0.25:8081/v1` and the model name `qwen3.8-flash-next`; both were verified on 2026-12-11. :8081 is the router; 8091/8092 are internal.
- **Qwen4 only.** Don't suggest switching back to Qwen 3.8 or running both.
- **Tests against the server only on request.** On 2026-12-11 Stelios cancelled the planned load test, probes, failover test and layout comparison, then asked for `brute_force.py`, which he runs himself.
  - Don't run `brute_force.py` or `smoke.py` against the server unless he asks.
  - Don't propose other benchmarks.
  - Local pytest stays as normal.
- **No server access:** no SSH, logs or files. Stelios applies the units and runs the commands. Propose changes as edits to `deploy/`, `README.md` and `commands.txt`. From here use only the HTTP API.
- **llama.cpp flags:** give `-ot` once, comma-separated. `--fit` stays off because it aborts when `-ot`/`-ngl`/`--n-cpu-moe` are set. Details are in `.claude/memory/llama-cpp-qwen4-gotchas.md`.
- **One router process:** the router keeps its state in memory, so run a single uvicorn worker.
