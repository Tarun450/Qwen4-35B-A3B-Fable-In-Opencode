#!/usr/bin/env python3
"""Expose the Kaggle llama-server over HTTPS with a free Pinggy SSH tunnel.

Run this in the cell right after ``kaggle_server_setup.py``. It:

1. Kills any tunnel left over from a previous run.
2. Spawns ``ssh -p 443 ... -R0:localhost:8080 free@a.pinggy.io`` with
   ``subprocess.Popen(..., start_new_session=True)`` — Kaggle's IPython kernel
   rejects trailing ``&`` with *OSError: Background processes not supported*.
3. Parses the Pinggy public URL out of ``/tmp/tunnel.log``.
4. Prints the exact ``baseURL`` value to paste into ``opencode.jsonc``.

Free Pinggy tunnels expire after ~60 minutes and the SSH process exits; just
re-run this cell and update ``baseURL`` with the new URL.
"""

from __future__ import annotations

import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SERVER_LOG = Path("/tmp/llama-server.log")
TUNNEL_LOG = Path("/tmp/tunnel.log")
URL_FILE = Path("/tmp/tunnel_url.txt")

SSH_COMMAND = [
    "ssh",
    "-p",
    "443",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "ServerAliveInterval=30",
    "-R0:localhost:8080",
    "free@a.pinggy.io",
]

# Pinggy gives out URLs such as
#   https://rnxyz-12-34-56-78.a.free.pinggy.link
URL_PATTERN = re.compile(r"https://[A-Za-z0-9._-]+\.pinggy\.(?:link|online)")
ANSI_ESCAPE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")

READY_TIMEOUT = 90.0  # seconds to wait for the URL to appear in the log


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    """Print a timestamped line, flushed immediately."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def stop_previous_tunnel() -> None:
    """Terminate a stale Pinggy SSH process so the new URL is unambiguous."""
    result = subprocess.run(
        ["pgrep", "-f", "a.pinggy.io"],
        capture_output=True,
        text=True,
    )
    pids = [pid for pid in result.stdout.split() if pid.isdigit()]
    if not pids:
        return

    log(f"Stopping previous tunnel process(es): {', '.join(pids)}")
    subprocess.run(["kill", *pids], capture_output=True)
    time.sleep(2)
    subprocess.run(["pkill", "-9", "-f", "a.pinggy.io"], capture_output=True)


def read_url() -> str | None:
    """Parse the first HTTPS tunnel URL out of the log, ignoring ANSI codes."""
    if not TUNNEL_LOG.exists():
        return None
    text = ANSI_ESCAPE.sub("", TUNNEL_LOG.read_text(errors="replace"))
    match = URL_PATTERN.search(text)
    return match.group(0) if match else None


def start_tunnel() -> str:
    """Spawn the SSH tunnel and return the public HTTPS base URL."""
    if not SERVER_LOG.exists():
        log(f"Warning: {SERVER_LOG} not found — run the server cell first.")

    stop_previous_tunnel()
    log("Starting: " + " ".join(SSH_COMMAND))
    log_file = open(TUNNEL_LOG, "w", buffering=1)

    # Detached session: the kernel only needs the tunnel to survive the cell.
    subprocess.Popen(
        SSH_COMMAND,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    deadline = time.time() + READY_TIMEOUT
    while time.time() < deadline:
        url = read_url()
        if url:
            return url
        time.sleep(1)

    log("Tunnel log so far:")
    log(TUNNEL_LOG.read_text(errors="replace"))
    raise TimeoutError(
        f"No Pinggy URL appeared in {TUNNEL_LOG} within {int(READY_TIMEOUT)} s."
    )


def health_check(base_url: str) -> None:
    """Best-effort check that the tunnel reaches llama-server."""
    try:
        request = urllib.request.Request(
            f"{base_url}/models",
            headers={"X-Pinggy-No-Screen": "1"},  # skip Pinggy's browser warning
        )
        with urllib.request.urlopen(request, timeout=20) as reply:
            if reply.status == 200:
                log("Tunnel health check passed (HTTP 200 on /v1/models).")
                return
            log(f"Tunnel responded with HTTP {reply.status}.")
    except (urllib.error.URLError, OSError) as error:
        log(f"Health check failed ({error}); the URL may still work in OpenCode.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    url = start_tunnel()
    base_url = f"{url}/v1"

    health_check(base_url)

    URL_FILE.write_text(base_url + "\n")

    log("=" * 68)
    log("Pinggy tunnel is live.")
    log(f"OpenCode baseURL : {base_url}")
    log("=" * 68)
    log("Paste this into opencode.jsonc (provider.options):")
    log(
        """
  "options": {
    "baseURL": "%s",
    "apiKey": "local",
    "timeout": 900000,
    "chunkTimeout": 900000
  }
"""
        % base_url
    )
    log("Free Pinggy tunnels expire after ~60 minutes.")
    log("When requests start failing, re-run this cell and update baseURL.")


if __name__ == "__main__":
    main()
