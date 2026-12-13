# Qwen4-35B-A3B Fable 5 Coding on Kaggle T4 ×2 → OpenCode Desktop

Run [`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF)
on Kaggle's free dual T4 GPUs (30 GB VRAM total), serve it with `llama.cpp`, and
use it as a normal model inside OpenCode Desktop over an HTTPS tunnel.

No API keys, no rented GPUs, no local hardware. Two notebook cells, one config
file, and you are chatting with a 35B mixture-of-experts coding model.

---

## Why not Ollama?

`Qwen4-35B-A3B` is not just a single GGUF file. It uses an **external
Per-Layer Engram (PLE) lookup table**: a ~20.5B parameter n-gram table
(`engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`, ~11.5 GB) that has to be
attached separately while the ~22 GB `Q4_K_M` main quant is loaded.

| | Ollama | llama.cpp (`llama-server`) |
| --- | --- | --- |
| Load the 22 GB `Q4_K_M` weights | ✅ | ✅ |
| Attach the external `--ple` engram table | ❌ no flag, no Modelfile escape hatch | ✅ `--ple <file>` |
| Multi-GPU weight split | ✅ | ✅ `--split-mode layer` |
| mmap the 11.5 GB engram from disk/RAM | ❌ | ✅ |
| OpenAI-compatible `/v1` endpoint | ✅ | ✅ |
| Jinja chat template + tool calling | partial | ✅ `--jinja` |

`ollama pull` only accepts one GGUF. Without the engram table the model either
fails to load or runs with degraded quality, so `llama-server` built from
source is the supported path here.

---

## Architecture

```mermaid
flowchart LR
    A["OpenCode Desktop<br/>(your machine)"] -->|"HTTPS: /v1/chat/completions"| B["Pinggy Tunnel<br/>https://*.pinggy.link"]
    B -->|"SSH reverse tunnel on :443"| C["Kaggle notebook<br/>llama-server 0.0.0.0:8080"]
    C -->|"--split-mode layer, -ngl 99"| D["T4 GPU 0<br/>~11 GB weights + KV cache"]
    C -->|"--split-mode layer, -ngl 99"| E["T4 GPU 1<br/>~11 GB weights + KV cache"]
    F["/tmp/models<br/>Q4_K_M ≈ 22 GB<br/>engram IQ4_NL ≈ 11.5 GB"] -.->|"mmap + --ple"| C
```

Everything inside Kaggle runs on a single free notebook:

| Resource | Value |
| --- | --- |
| Accelerator | `GPU T4 x2` (2 × 16 GB, 30 GB usable) |
| System RAM | ~29 GB |
| Ephemeral disk | `/tmp` ≈ 2 TB (`/kaggle/working` is capped at ~20 GB) |
| Session length | up to 12 h, ~30 GPU-hours/week quota |
| Cost | $0 |

Loading math: ~22 GB of `Q4_K_M` weights are split layer-wise across both T4s,
leaving roughly 7–8 GB of VRAM for a q8_0 KV cache at 32k context plus compute
buffers. The 11.5 GB engram table is **memory-mapped from `/tmp`**, so it lives
in the page cache / system RAM instead of eating VRAM.

---

## Demo

![Qwen4-35B-A3B Fable Coding running in OpenCode Desktop](./assets/opencode-demo.png)

> **Note:** the distilled model occasionally roleplays as *Fable 5* in chat —
> above it claims a 1M-token context window and Anthropic lineage. That is a
> distillation artifact, not what is running. The server is actually serving
> `Q4_K_M` at the configured **32,768-token context on Kaggle T4 ×2**, while
> tool calls, file edits, and web search all work normally through
> `--jinja`.

---

## Quick start

### 0. Prerequisites

- A Kaggle account with **phone verification** (required for internet access).
- OpenCode Desktop installed locally.
- Nothing else — no local Python, no CUDA, no model downloads.

### 1. Create the Kaggle notebook

1. Go to **kaggle.com → Create → Notebook**.
2. Open **Session options → Accelerator → `GPU T4 x2`**.
3. Turn **Internet → On**.
4. Set **Persistence → Files only** is fine; `/tmp` is what we use.

### 2. Run the server cell

Paste the whole of [`kaggle_server_setup.py`](./kaggle_server_setup.py) into the
first cell and run it. It will:

- verify both T4s with `nvidia-smi`;
- clone `ggml-org/llama.cpp` and build `llama-server` with CUDA
  (`-DGGML_CUDA=ON`, sm_75, `-j 2`);
- download the `Q4_K_M` quant plus the engram file (bundled in the model repo if
  present, otherwise `unsloth/Qwen4-35B-A3B-GGUF` → `IQ4_NL`) to `/tmp/models`;
- start `llama-server` detached and poll `/v1/models` until it answers.

First run takes roughly 20–35 minutes (compile + ~33 GB download + model load).
Later sessions reuse nothing — Kaggle wipes `/tmp` — but the build itself is
cached only within a session, so expect the same timeline each time you start
fresh.

Sanity check in a new cell:

```python
!curl -s http://127.0.0.1:8080/v1/models | head -c 400
```

Expected: a JSON object whose `data[0].id` is `qwen4-fable`.

### 3. Open the HTTPS tunnel

Paste [`start_tunnel.py`](./start_tunnel.py) into the next cell and run it.
It spawns:

```bash
ssh -p 443 -o StrictHostKeyChecking=no -o ServerAliveInterval=30 \
    -R0:localhost:8080 free@a.pinggy.io
```

…reads the public URL from `/tmp/tunnel.log`, and prints:

```text
OpenCode baseURL : https://rnxyz-12-34-56-78.a.free.pinggy.link/v1
```

### 4. Point OpenCode at it

Copy [`opencode.example.jsonc`](./opencode.example.jsonc) to
`%APPDATA%\opencode\opencode.jsonc` (Windows) or
`~/.config/opencode/opencode.jsonc` (Linux/macOS), then replace
`https://YOUR-PINGGY-SUBDOMAIN.pinggy.link/v1` with the URL from step 3.

The important bits:

| Key | Value | Why |
| --- | --- | --- |
| `npm` | `@ai-sdk/openai-compatible` | `llama-server` speaks the OpenAI API |
| `apiKey` | `local` | any non-empty string; the server has no auth |
| `timeout` | `900000` | T4s take minutes on long agentic turns |
| `chunkTimeout` | `900000` | same, but between streamed chunks |
| model id | `qwen4-fable` | must equal `--alias` |
| `limit.context` | `32768` | matches `-c 32768` |
| `limit.output` | `8192` | cap for a single reply; prompt + reply must fit in 32,768 |

Restart OpenCode Desktop (or run `/reload` if available) and pick
**Kaggle Qwen4 Fable → Qwen4-35B-A3B Fable Coding** in the model selector.
Enjoy a $0 coding agent.

### 5. When the tunnel dies

Free Pinggy tunnels expire after **~60 minutes**: requests start failing with
connection errors while the Kaggle notebook is still healthy. Re-run the tunnel
cell from step 3 and paste the new `baseURL` into `opencode.jsonc`. The model
stays loaded — no rebuild, no re-download.

---

## Repository layout

```text
.
├── assets/
│   └── opencode-demo.png     # screenshot of the model inside OpenCode Desktop
├── kaggle_server_setup.py    # cell 1: build llama.cpp, fetch weights, serve API
├── start_tunnel.py           # cell 2: Pinggy HTTPS tunnel + baseURL printer
├── opencode.example.jsonc    # OpenCode provider template (placeholders only)
├── LICENSE                   # MIT
└── README.md
```

---

## The flags that make this work

```bash
llama-server \
  -m /tmp/models/<model>-Q4_K_M.gguf \
  --ple /tmp/models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  -ngl 99 --split-mode layer \
  -c 32768 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn auto \
  --host 0.0.0.0 --port 8080 \
  --jinja --alias qwen4-fable
```

- `--ple` attaches the external engram table and mmaps it instead of copying it
  into VRAM.
- `--split-mode layer` splits transformer layers across both T4s; `-ngl 99`
  offloads every layer.
- `--cache-type-k/v q8_0` roughly halves KV-cache VRAM; quantized V cache
  requires flash attention, hence `--flash-attn auto`.
- `--jinja` renders the model's real chat template and emits proper `tool_calls`
  — without it OpenCode receives tool syntax as plain prose and stalls.
- `--alias qwen4-fable` sets the model id returned by `/v1/models`, which must
  match the key in `opencode.jsonc`.

---

## Troubleshooting

| Symptom | Root cause | Fix |
| --- | --- | --- |
| CMake: `Target "ggml-cuda" ... CUDA::cuda_driver not found` | Kaggle images lack the CUDA driver library CMake probes for | Configure with `-DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs` (already in the script) |
| Build killed: `cc1plus: out of memory` / `signal 9` | ~29 GB system RAM, parallel C++ compilation | Build with `-j 2` (and `CMAKE_BUILD_PARALLEL_LEVEL=2`); retry builds from the same `build/` dir |
| `OSError: Background processes not supported` | Kaggle's IPython kernel blocks shell `&` | Start `llama-server` and `ssh` with `subprocess.Popen(..., start_new_session=True)` |
| `No space left on device` during download | `/kaggle/working` is capped at ~20 GB | Download to `/tmp/models` (≈2 TB free) |
| `https://…pinggy.link` stops responding after ~1 h | Free Pinggy tunnel lifetime is 60 minutes | Re-run `start_tunnel.py`, update `baseURL`; the server keeps running |
| OpenCode shows tool calls as raw text / `Failed to parse tool call` | Chat template or tool handling missing | Ensure `--jinja` is passed and the model id matches `--alias` |
| OpenCode aborts with `AbortError` / stream timeout on long turns | Default stream timeouts are too short for T4 throughput | Set `"timeout": 900000` and `"chunkTimeout": 900000` in the provider options |
| `CUDA error: out of memory` while loading | 32k KV cache + compute buffers exceed 30 GB | Drop to `-c 16384`, keep `q8_0` KV, or add `--cache-type-v q8_0` with FA on |
| `/v1/models` never answers | Server still mmapping 33 GB or crashed | `!tail -40 /tmp/llama-server.log` for the real error |
| Model "knows" fewer tokens than it claims | Distillation roleplay ("I have 1M context") | Trust `limit.context: 32768`; the server enforces it |
| `404` from the tunnel on `/v1/...` | Pinggy browser warning page or stale URL | Use the newest URL, keep the `/v1` suffix, pass `X-Pinggy-No-Screen: 1` in curl tests |

---

## Limits and gotchas

- **Public endpoint.** The Pinggy URL has no authentication: anyone who learns
  it can spend your Kaggle GPU. Do not post tunnel URLs, and stop the notebook
  when you are done.
- **Ephemeral everything.** `/tmp` is wiped when the session ends; you rebuild
  and re-download each session.
- **Kaggle quotas.** Sessions stop at 12 h and the account shares ~30
  GPU-hours/week across all notebooks. A Pinggy restart is cheap; a Kaggle
  restart is not.
- **Speed.** This is a 3B-active MoE on two T4s over the public internet —
  perfectly usable for agentic coding, but expect GitHub-Copilot-style
  interactivity, not instant completions. Long refactors can take minutes.
- **Quality.** The distilled build is tuned for coding; it can drift into
  roleplay in casual chat (see the demo note). Ask concrete engineering
  questions and it stays on task.

---

## Credits

- Model: [banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF), engram table from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- Inference: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- Compute: [Kaggle notebooks](https://www.kaggle.com/code)
- Tunnel: [Pinggy](https://pinggy.io)
- Client: [OpenCode](https://opencode.ai)

## License

[MIT](./LICENSE)
