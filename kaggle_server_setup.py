#!/usr/bin/env python3
"""Build llama.cpp and serve Qwen4-35B-A3B-Fable-5-Coding on Kaggle (GPU T4 x2).

Paste this file into a single Kaggle notebook cell and run it. The script:

1. Verifies that two T4 GPUs are visible.
2. Clones and builds ``llama-server`` with CUDA support (compute capability 7.5),
   working around Kaggle's missing ``CUDA::cuda_driver`` CMake target.
3. Downloads the ``Q4_K_M`` quant of
   ``banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`` plus the
   ~11.5 GB Per-Layer Engram (``--ple``) table into ``/tmp/models`` — never
   ``/kaggle/working``, which is capped at ~20 GB.
4. Starts ``llama-server`` on ``0.0.0.0:8080`` in the background using
   ``subprocess.Popen(..., start_new_session=True)``, the only reliable way to
   spawn a daemon from Kaggle's IPython kernel, and polls ``/v1/models`` until
   the model is loaded.

Run ``start_tunnel.py`` in a second cell afterwards to get a public HTTPS URL
for OpenCode Desktop.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAIN_REPO = "banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF"
ENGRAM_FALLBACK_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
ENGRAM_FALLBACK_FILE = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
QUANT_PREFERENCE = "Q4_K_M"

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_SRC = Path("/tmp/llama.cpp")
LLAMA_BUILD_DIR = LLAMA_SRC / "build"
SERVER_BIN = LLAMA_BUILD_DIR / "bin" / "llama-server"

MODEL_DIR = Path("/tmp/models")
SERVER_LOG = Path("/tmp/llama-server.log")

HOST = "0.0.0.0"
PORT = 8080
ALIAS = "qwen4-fable"
CONTEXT = 32768
FLASH_ATTN = "auto"  # required for quantized (q8_0) KV cache on T4
READY_TIMEOUT = 1800.0  # seconds; loading ~33 GB from disk can take a while


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    """Print a timestamped line (flush immediately so Kaggle streams it)."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(cmd: list[str], **kwargs) -> None:
    """Run a command, echoing it first, and raise on failure."""
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, **kwargs)


def tail(path: Path, lines: int = 40) -> str:
    """Return the last ``lines`` lines of a text file, or '' if missing."""
    if not path.exists():
        return ""
    content = path.read_text(errors="replace").splitlines()
    return "\n".join(content[-lines:])


# ---------------------------------------------------------------------------
# Step 1 — environment checks
# ---------------------------------------------------------------------------


def check_gpus() -> None:
    """Abort early unless exactly two NVIDIA GPUs (free T4 x2) are visible."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "nvidia-smi failed — set Settings > Accelerator to 'GPU T4 x2' "
            "in the Kaggle notebook and restart the session."
        )

    gpus = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    log("Detected GPUs:")
    for index, gpu in enumerate(gpus):
        log(f"  [{index}] {gpu}")
    if len(gpus) < 2:
        raise RuntimeError(
            f"Expected 2 GPUs, found {len(gpus)}. Pick 'GPU T4 x2' as accelerator."
        )


def ensure_dependencies() -> None:
    """Make sure huggingface_hub and a recent cmake are available."""
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-input",
            "huggingface_hub",
        ]
    )
    if shutil.which("cmake") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "cmake"])


# ---------------------------------------------------------------------------
# Step 2 — build llama-server
# ---------------------------------------------------------------------------


def build_llama_server() -> None:
    """Clone llama.cpp and build only the ``llama-server`` target with CUDA."""
    if SERVER_BIN.exists():
        log(f"Reusing existing binary: {SERVER_BIN}")
        return

    if not LLAMA_SRC.exists():
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                LLAMA_REPO,
                str(LLAMA_SRC),
            ]
        )

    # -DGGML_CUDA_NO_VMM=ON avoids the driver-API VMM code path that makes
    #   CMake look for CUDA::cuda_driver, which Kaggle does not ship.
    # -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs points CMake at the
    #   driver stubs so the (unused) driver library still resolves.
    # -DCMAKE_CUDA_ARCHITECTURES=75 targets T4 / Turing (sm_75).
    env = os.environ.copy()
    env.setdefault("CUDA_HOME", "/usr/local/cuda")
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = "2"  # keep cc1plus under ~29 GB RAM

    run(
        [
            "cmake",
            "-S",
            str(LLAMA_SRC),
            "-B",
            str(LLAMA_BUILD_DIR),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_NO_VMM=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs",
        ],
        env=env,
    )

    # -j 2 is deliberate: Kaggle gives ~29 GB of system RAM and a wider build
    # spawns enough cc1plus processes to get OOM-killed mid-compile.
    run(
        [
            "cmake",
            "--build",
            str(LLAMA_BUILD_DIR),
            "--config",
            "Release",
            "-j",
            "2",
            "--target",
            "llama-server",
        ],
        env=env,
    )

    if not SERVER_BIN.exists():
        raise RuntimeError(f"Build finished but {SERVER_BIN} is missing.")
    log(f"Built {SERVER_BIN}")


# ---------------------------------------------------------------------------
# Step 3 — download model weights
# ---------------------------------------------------------------------------


def repo_gguf_files(repo_id: str) -> list[str]:
    """List every .gguf file (including nested paths) in a HF repo."""
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id=repo_id)
    return [f for f in files if f.lower().endswith((".gguf", ".gguf_file"))]


def is_engram_file(name: str) -> bool:
    """True for the external Per-Layer Engram / PLE lookup table."""
    lowered = name.lower()
    return "engram" in lowered or "/ple" in lowered or "ple-" in lowered


def pick_main_quant(files: list[str]) -> str:
    """Choose the Q4_K_M main quant, falling back to any other GGUF."""
    weights = [f for f in files if not is_engram_file(f)]
    preferred = [
        f
        for f in weights
        if QUANT_PREFERENCE.lower() in f.lower()
        and f.lower().endswith((".gguf", ".gguf_file"))
    ]
    if preferred:
        # Prefer the shortest name: "Qwen4-35B-A3B-...-Q4_K_M.gguf" over split shards.
        return sorted(preferred, key=len)[0]
    if weights:
        return sorted(weights, key=len)[0]
    raise RuntimeError(f"No GGUF weights found in {MAIN_REPO}.")


def pick_bundled_engram(files: list[str]) -> str | None:
    """Return a bundled engram/PLE file from the model repo, if present."""
    candidates = [f for f in files if is_engram_file(f)]
    return candidates[0] if candidates else None


def download_model() -> tuple[Path, Path]:
    """Download the main quant and the engram table into /tmp/models."""
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    files = repo_gguf_files(MAIN_REPO)
    main_file = pick_main_quant(files)
    engram_file = pick_bundled_engram(files)
    engram_repo = MAIN_REPO

    if engram_file is None:
        # Most mirrors omit the 11.5 GB engram table; unsloth ships it.
        log(
            f"No engram/PLE file in {MAIN_REPO}; "
            f"using {ENGRAM_FALLBACK_REPO}:{ENGRAM_FALLBACK_FILE}"
        )
        engram_repo = ENGRAM_FALLBACK_REPO
        engram_file = ENGRAM_FALLBACK_FILE

    log(f"Main weights : {MAIN_REPO} :: {main_file}")
    log(f"Engram (--ple): {engram_repo} :: {engram_file}")

    main_path = Path(
        hf_hub_download(
            repo_id=MAIN_REPO,
            filename=main_file,
            local_dir=str(MODEL_DIR),
        )
    )
    engram_path = Path(
        hf_hub_download(
            repo_id=engram_repo,
            filename=engram_file,
            local_dir=str(MODEL_DIR),
        )
    )

    for label, path in (("weights", main_path), ("engram", engram_path)):
        size_gb = path.stat().st_size / 1024**3
        log(f"Downloaded {label}: {path} ({size_gb:.1f} GiB)")
    return main_path, engram_path


# ---------------------------------------------------------------------------
# Step 4 — run llama-server in the background
# ---------------------------------------------------------------------------


def server_url() -> str:
    """Base URL of the OpenAI-compatible API on loopback."""
    return f"http://127.0.0.1:{PORT}/v1"


def is_ready() -> bool:
    """True once /v1/models answers with valid JSON."""
    try:
        with urllib.request.urlopen(f"{server_url()}/models", timeout=5) as reply:
            return reply.status == 200 and bool(json.loads(reply.read().decode()))
    except (urllib.error.URLError, ValueError, OSError):
        return False


def start_server(main_path: Path, engram_path: Path) -> None:
    """Launch llama-server detached from the IPython kernel."""
    if is_ready():
        log(f"llama-server already answering on {server_url()}")
        return

    args = [
        str(SERVER_BIN),
        "-m",
        str(main_path),  # Q4_K_M weights, split across both T4s
        "--ple",
        str(engram_path),  # external Per-Layer Engram table, mmap'ed from /tmp
        "-ngl",
        "99",
        "--split-mode",
        "layer",
        "-c",
        str(CONTEXT),
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--flash-attn",
        FLASH_ATTN,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--jinja",
        "--alias",
        ALIAS,
    ]

    log("Starting: " + " ".join(args))
    log_file = open(SERVER_LOG, "w", buffering=1)  # line-buffered, no pipes to fill

    # start_new_session=True is what makes this work inside Kaggle: IPython
    # forbids shell "&" with OSError: Background processes not supported, but
    # Popen with its own session is accepted and survives the cell returning.
    process = subprocess.Popen(
        args,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    time.sleep(5)
    if process.poll() is not None:
        log(tail(SERVER_LOG))
        raise RuntimeError(
            f"llama-server exited early with code {process.returncode}. "
            f"See {SERVER_LOG}."
        )
    log(f"llama-server started (pid {process.pid}), logging to {SERVER_LOG}")
    return process


def wait_until_ready(timeout: float = READY_TIMEOUT) -> None:
    """Poll /v1/models until the model is loaded or ``timeout`` expires."""
    log(f"Waiting for model load (up to {int(timeout)} s) ...")
    deadline = time.time() + timeout
    last_note = 0.0
    while time.time() < deadline:
        if is_ready():
            log("Model is loaded and the API is responding.")
            return
        if time.time() - last_note > 30:
            log("  ... still loading (weights mmap + CUDA context init)")
            last_note = time.time()
        time.sleep(2)
    raise TimeoutError(
        f"llama-server did not become ready within {int(timeout)} s. "
        f"Last log lines:\n{tail(SERVER_LOG)}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    check_gpus()
    ensure_dependencies()
    build_llama_server()
    main_path, engram_path = download_model()
    start_server(main_path, engram_path)
    wait_until_ready()

    log("=" * 68)
    log(f"llama-server ready at {server_url()}")
    log(f"Model alias : {ALIAS}")
    log(f"Context     : {CONTEXT:,} tokens (q8_0 KV cache)")
    log(f"Logs        : {SERVER_LOG}")
    log("Next        : run start_tunnel.py in the next cell for an HTTPS URL.")
    log("=" * 68)


if __name__ == "__main__":
    main()
