<div align="center">

# 🧠 Qwen4 Dual-GPU Router

**One URL · two GPUs · eight parallel conversations**

Serve **Qwen4-35B-A3B** with `llama.cpp` on two different GPUs behind one OpenAI-compatible endpoint,
with routing that keeps each conversation on the GPU that already holds its prompt in cache.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-router-009688?logo=fastapi&logoColor=white)](qwen4_router.py)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-b12969%2B-8A2BE2)](https://github.com/ggml-org/llama.cpp)
[![Model](https://img.shields.io/badge/Qwen4--35B--A3B-Q4__K__M-FF6A00)](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
[![Tests](https://img.shields.io/badge/tests-38%20passing-2EA44F?logo=pytest&logoColor=white)](tests/)
[![systemd](https://img.shields.io/badge/runs%20on-systemd-555555?logo=linux&logoColor=white)](deploy/)

[Architecture](#-architecture) ·
[Performance](#-performance) ·
[Routing](#-how-routing-works) ·
[Using it](#-using-it) ·
[Operating](#-operating-it) ·
[Install](#-install-from-scratch) ·
[Troubleshooting](#-tuning--troubleshooting)

</div>

---

## ✨ At a glance

<table>
<tr>
<td align="center" width="20%"><h3>2</h3>GPUs, one<br><code>llama-server</code> each</td>
<td align="center" width="20%"><h3>8</h3>parallel slots<br>(4 per GPU)</td>
<td align="center" width="20%"><h3>640K</h3>tokens of KV cache<br>(320K per GPU)</td>
<td align="center" width="20%"><h3>~240 t/s</h3>combined decode<br>with 8 prompts at once</td>
<td align="center" width="20%"><h3>0</h3>changes needed<br>on the client side</td>
</tr>
</table>

> [!NOTE]
> **Callers change nothing.** Clients keep `http://192.168.0.25:8081/v1` and can keep sending the old model name
> `qwen3.8-flash-next`, because llama-server ignores the name. Both were verified on the live server on 2026-12-11.

---

## 🧱 Architecture

```mermaid
flowchart LR
    subgraph Clients["👥 Clients"]
        A1["Chat UIs"]
        A2["Agents / scripts"]
        A3["Claude Code, IDEs"]
    end

    subgraph Server["🖥 LLM server · 192.168.0.25 · EPYC 16 vCPU · 376 GB RAM"]
        R["⚡ qwen4-router<br/><b>:8081</b><br/>FastAPI · vCPU 15"]
        subgraph G0["GPU 0 · RTX PRO 4000 Blackwell · 24 GB"]
            S0["llama-server :8091<br/>4 slots · 320K ctx<br/>--n-cpu-moe 10 · vCPU 0-4"]
        end
        subgraph G1["GPU 1 · RTX 4000 SFF Ada · 20 GB"]
            S1["llama-server :8092<br/>4 slots · 320K ctx<br/>--n-cpu-moe 20 · vCPU 5-14"]
        end
        RAM[("🧮 System RAM<br/>early-layer experts<br/>+ per_layer_token_embd")]
    end

    A1 & A2 & A3 -->|"OpenAI API /v1"| R
    R -->|"sticky / least busy"| S0
    R -->|"sticky / least busy"| S1
    S0 -.-> RAM
    S1 -.-> RAM
    R -. "/health every 5 s" .-> S0 & S1
```

| Unit | Hardware | Port | Experts kept in RAM | CPU threads |
|---|---|:---:|---|---|
| `qwen4-router` | none | **8081** (public) | none | vCPU 15, shared with the OS |
| `qwen4-gpu0` | 🟢 RTX PRO 4000 Blackwell · 24 GB | 8091 (internal) | layers 0-9 (`--n-cpu-moe 10`) | 5 · vCPU 0-4 |
| `qwen4-gpu1` | 🔵 RTX 4000 SFF Ada · 20 GB | 8092 (internal) | layers 0-19 (`--n-cpu-moe 20`) | 10 · vCPU 5-14 |

**Model:** [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) Q4_K_M (3 shards)
plus the Q8_0 vision projector (`mmproj`). **Per instance:** `-c 327680 -np 4 --kv-unified -b 4096 -ub 1024`,
q8_0 KV cache and flash attention. The 4 slots share one 320K pool, so a single conversation can use all of it
while the other slots are idle.

---

## 🚀 Performance

<sub>Measured on 2026-12-11 with <code>smoke.py</code> and <code>brute_force.py</code>.</sub>

### One request at a time

| Setup | Decode speed | |
|---|---:|---|
| 🟢 Qwen4 on the Blackwell | **68 t/s** | `████████████████████████████` |
| 🔵 Qwen4 on the Ada | **52 t/s** | `█████████████████████▍` |
| ⚪ Qwen 3.8 Flash Next (retired) | 22.5 t/s | `█████████▎` |

### Eight prompts at once (`reasoning_effort: xhigh`)

| | Blackwell | Ada | Total |
|---|:---:|:---:|:---:|
| Prompts placed by the router | 4 | 4 | 8 |
| Decode speed per prompt | ~33 t/s | 26-30 t/s | |
| Combined throughput | | | **~240 t/s** |
| Errors | 0 | 0 | **0** |

### GPU memory after a smoke run with an image

| GPU | Used | Total | |
|---|---:|---:|---|
| Blackwell | 23,640 MiB | 24,467 MiB | `███████████████████▍` 97% |
| Ada | 19,208 MiB | 20,475 MiB | `██████████████████▊` 94% |

> [!TIP]
> The Ada card has ~4 GB less VRAM, so it keeps 10 more expert layers in RAM and gets twice the CPU threads.
> The result is the same context, the same slot count and nearly the same speed on both cards.

---

## 🔀 How routing works

The router is a small FastAPI app ([`qwen4_router.py`](qwen4_router.py), ~330 lines). Its job is to keep the
**prompt cache hot**: re-reading a 100K-token conversation on the other GPU costs far more than one extra
request in the queue.

```mermaid
flowchart TD
    Q["📨 Request"] --> K{"POST with JSON body?"}
    K -- no --> L["Least busy GPU<br/>(in-flight / slots)"]
    K -- yes --> H["Conversation key =<br/>hash(system prompt + first user message)"]
    H --> S{"Seen before and<br/>its GPU is up?"}
    S -- no --> N["🆕 <b>new</b> → least busy GPU<br/>ties go to the Blackwell"]
    S -- yes --> F{"Its GPU is full, or ≥ 2 more<br/>in flight than the other? (SPILL)"}
    F -- no --> ST["📌 <b>sticky</b> → same GPU<br/>prompt cache reused"]
    F -- yes --> M["↪️ <b>moved</b> → least busy GPU"]
    L & N & ST & M --> E{"GPU refuses the connection<br/>or answers 503 (loading)?"}
    E -- yes --> D["🩺 Mark it down,<br/>send to the other GPU"]
    E -- no --> OK["✅ Stream the reply back<br/>+ <code>x-backend</code> header"]
```

<table>
<tr><th>Feature</th><th>What it does</th></tr>
<tr><td>📌 <b>Sticky conversations</b></td><td>Every turn of a conversation goes to the GPU that has its prompt cached (LRU of 10,000 conversations).</td></tr>
<tr><td>⚖️ <b>Load balancing</b></td><td>New conversations go to the lowest in-flight/slots ratio. A conversation moves only when its GPU is full or 2+ requests busier.</td></tr>
<tr><td>🩺 <b>Failover</b></td><td>A GPU that refuses connections, answers 503 or fails <code>/health</code> gets no traffic until <code>/health</code> is ok again (checked every 5 s).</td></tr>
<tr><td>🌊 <b>Streaming relay</b></td><td>Replies stream back unchanged. The GPU slot is released even when the client disconnects mid-stream.</td></tr>
<tr><td>🏷️ <b><code>x-backend</code> header</b></td><td>Every proxied reply names the GPU that answered. <code>curl -i</code> shows it.</td></tr>
<tr><td>📜 <b>One log line per request</b></td><td><code>POST /v1/chat/completions -> http://127.0.0.1:8091 sticky 200 12.3s</code></td></tr>
</table>

### Endpoints

| Path | Answered by | Returns |
|---|---|---|
| `GET /health` | router | Both backends with `healthy`, `inflight`, `slots`. 503 only when no GPU is up |
| `GET /slots` | both GPUs, merged | Every slot, each tagged with its `backend` |
| `GET /metrics` | both GPUs, merged | Prometheus series summed across GPUs |
| everything else (`/v1/...`, the web UI) | one GPU | Proxied and streamed as is |

---

## 💬 Using it

Any OpenAI-compatible client works. Point it at the router:

```bash
curl http://192.168.0.25:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "qwen3.8-flash-next",
        "messages": [{"role": "user", "content": "Explain MoE models in two sentences."}],
        "chat_template_kwargs": {"reasoning_effort": "low"}
      }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://192.168.0.25:8081/v1", api_key="none")
reply = client.chat.completions.create(
    model="qwen3.8-flash-next",  # any name works; the server reports itself as qwen4-35b-a3b
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

<details>
<summary><b>🧩 Thinking, sampling, images, context: client notes</b></summary>

<br>

| Topic | How |
|---|---|
| **Thinking level** | On by default (`high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}` with `low`, `high` or `xhigh` |
| **Thinking off** | `"chat_template_kwargs": {"enable_thinking": false}` |
| **Sampling** | Server defaults follow the model card's thinking settings: temp 1.0, top_p 0.95, top_k 20, min_p 0. With thinking off, the card recommends temp 0.7, top_p 0.8, presence_penalty 1.5 |
| **Images** | OpenAI `image_url` parts; data URLs work |
| **Context** | Up to 320K tokens for one conversation, but the 4 requests on one card share that pool |

> [!WARNING]
> Don't send `"reasoning_effort": "off"`, `"medium"`, or both thinking fields at once: the chat template rejects them.
> If several long conversations on one card together outgrow the 320K pool, llama-server fails all of them with
> *"Context size has been exceeded"*. Cap a single slot with `--kv-unified-per-slot 163840`.

</details>

---

## 🔧 Operating it

Everything runs as systemd units and starts at boot. The everyday commands are in [`commands.txt`](commands.txt).

```bash
systemctl status qwen4-router qwen4-gpu0 qwen4-gpu1   # are all three up?
curl -s http://127.0.0.1:8081/health                 # both backends "healthy": true
journalctl -u qwen4-router -f                        # one line per request
nvidia-smi
```

<details>
<summary><b>🔁 Start, stop and restart</b></summary>

<br>

```bash
# One GPU only: the other keeps serving :8081 while it reloads (~1 min)
sudo systemctl restart qwen4-gpu0

# Both GPUs: the router stays up and answers 503 until a GPU has loaded
sudo systemctl restart qwen4-gpu0 qwen4-gpu1

# Everything
sudo systemctl stop  qwen4-router qwen4-gpu0 qwen4-gpu1
sudo systemctl start qwen4-gpu0 qwen4-gpu1 qwen4-router

# Change a flag (e.g. --n-cpu-moe), then copy the change back into deploy/
sudo nano /etc/systemd/system/qwen4-gpu0.service
sudo systemctl daemon-reload && sudo systemctl restart qwen4-gpu0

# Deploy a new router version (:8081 pauses ~2 s; conversations start fresh on their next turn)
scp qwen4_router.py wheels@192.168.0.25:qwen4/
sudo systemctl restart qwen4-router
```

</details>

> [!IMPORTANT]
> Run the router as **a single uvicorn worker**: its routing state lives in memory.

---

## 🧪 Testing

| Check | Command | Touches the server? | Time |
|---|---|:---:|---|
| 🧩 **Unit tests** (38): fake backends through `httpx2.MockTransport` | `python -m pytest -q` | ❌ | < 1 s |
| 💨 **Smoke check**: health, props, old model name, thinking, image, tool call, speed | `python smoke.py http://192.168.0.25:8081` | ✅ | ~1 min |
| 🔨 **Brute force**: 8 prompts at once at `xhigh`, live per-GPU progress | `python brute_force.py` | ✅ | minutes |

`brute_force.py` prints prompts running and tokens/s per GPU every 10 s. At the end it prints one row per prompt
(GPU, first token, answer start, tokens, decode speed, finish reason) and the totals per GPU. Everything, the
answers included, is saved to `runs/brute_force_<timestamp>.json`.

<details>
<summary><b>Development setup (Windows)</b></summary>

<br>

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

The HTTP library is **`httpx2`**, not `httpx`: Starlette's TestClient and the mcp/openai packages moved to it.

</details>

---

## 📦 Install from scratch

<details>
<summary><b>Step-by-step reinstall on the server</b> (as user <code>wheels</code>, not root)</summary>

<br>

**1 · Check the hardware**

```bash
nvidia-smi -L                         # index 0 must be the Blackwell, index 1 the Ada
/usr/local/cuda/bin/nvcc --version    # CUDA 12.8 or newer (the Blackwell needs it)
df -h /home/wheels                    # ~35 GB free for the model
```

**2 · Build llama.cpp** (Qwen4 needs build 12969 or newer)

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp-qwen4
cd ~/llama.cpp-qwen4
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build --config Release -j 16 --target llama-server
./build/bin/llama-server --version
```

**3 · Python environment and model** (~33.5 GB)

```bash
mkdir -p ~/qwen4 ~/models/qwen4-35b-a3b
python3 -m venv ~/qwen4/.venv
~/qwen4/.venv/bin/pip install -U pip huggingface_hub fastapi uvicorn httpx2
~/qwen4/.venv/bin/hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" --include "mmproj-Qwen4-35B-A3B-Q8_0.gguf" \
  --local-dir ~/models/qwen4-35b-a3b
```

> [!NOTE]
> Give `--include` once per pattern. `hf` treats a second name after one `--include` as a filename.

**4 · Copy the router** (use `scp`: pasting Python through nano can break the indentation)

```powershell
scp qwen4_router.py smoke.py wheels@192.168.0.25:qwen4/
```

**5 · Install the units from [`deploy/`](deploy/) and enable them at boot**

```bash
sudo nano /etc/systemd/system/qwen4-gpu0.service
sudo nano /etc/systemd/system/qwen4-gpu1.service
sudo nano /etc/systemd/system/qwen4-router.service
sudo systemctl daemon-reload && sudo systemctl start qwen4-router   # also starts both GPU units
sudo systemctl enable qwen4-gpu0 qwen4-gpu1 qwen4-router
journalctl -u qwen4-gpu0 -f    # wait for "server is listening on http://0.0.0.0:8091"
```

</details>

> [!CAUTION]
> In `llama-server`, give `-ot` **once**, comma-separated, and keep `--fit off`: `--fit` aborts when
> `-ot`, `-ngl` or `--n-cpu-moe` are set.

---

## 🩹 Tuning & troubleshooting

<details>
<summary><b>Symptom → fix</b></summary>

<br>

| Symptom | Fix |
|---|---|
| Clients sending `qwen3.8-flash-next` get "model not found" (e.g. after a llama.cpp update) | `--alias qwen4-35b-a3b,qwen3.8-flash-next` in both GPU units |
| `failed to allocate compute pp buffers` at start | Lower `-ub` (1024 → 512) or `-c` |
| Out of GPU memory loading the model or on an image | Raise `--n-cpu-moe` by 2 (each layer frees ~440 MB) |
| `per_layer_token_embd` fails with `--load-mode dio` | Use `--load-mode auto` (mmap) |
| q8_0 KV cache rejected | Drop `-ctk`/`-ctv` (f16), then halve `-c` or raise `--n-cpu-moe` |
| `no kernel image is available for execution on the device` | Rebuild with `-DCMAKE_CUDA_ARCHITECTURES="89;120"` |
| Decode drops below 1 t/s while the GPU idles | Memory compaction (`kcompactd0`) on the host |
| One conversation shouldn't take the whole pool | `--kv-unified-per-slot 163840` (half of the 320K) |

Harmless startup warnings: `direct depthwise conv not supported` and `no API key is set`.

</details>

---

## 📁 Project layout

```text
qwen4/
├── qwen4_router.py          ⚡ the router: sticky routing, failover, merged /health /slots /metrics
├── smoke.py                 💨 one-minute end-to-end check of a server or the router
├── brute_force.py           🔨 8 concurrent xhigh prompts, per-GPU report
├── commands.txt             📋 everyday server commands
├── deploy/
│   ├── qwen4-gpu0.service   🟢 llama-server on the Blackwell, :8091
│   ├── qwen4-gpu1.service   🔵 llama-server on the Ada, :8092
│   └── qwen4-router.service ⚡ the router on :8081
├── tests/                   🧪 38 offline tests (fake backends via httpx2.MockTransport)
└── runs/                    📊 brute-force results (JSON)
```

---

<details>
<summary><b>🪦 About Qwen 3.8 Flash Next (retired)</b></summary>

<br>

Qwen4 replaced Qwen 3.8 Flash Next on 2026-12-11 and roughly tripled single-request decode speed (22.5 → 68 t/s).
The old model, its `qwen38flash.service` and its llama.cpp build (`~/llama.cpp`, b12465) stay on the server but
are never started. The qwen4 units carry `Conflicts=qwen38flash.service`, so the two setups can never run at the
same time.

</details>

<div align="center">
<br>
<sub>Built with <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> · <a href="https://fastapi.tiangolo.com">FastAPI</a> · <a href="https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF">Qwen4-35B-A3B</a></sub>
</div>
