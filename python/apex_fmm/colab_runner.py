# SPDX-License-Identifier: MIT
"""Secure Google Colab Ultra GPU Bridge (`K4`, `K6`, D8 hardened).
Wraps `google-colab-cli` with immediate VM teardown, expanded env denylist,
3-Tier GPU guard (Tier 2 A100/H100/G4 requires verified Tier 1 marker or allow_tier2),
and strict OAuth token scrubbing across stdout/stderr/timeouts.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

TIER1_GPUS = frozenset({"T4", "L4"})
TIER2_GPUS = frozenset({"G4", "A100", "H100"})
ALLOWED_GPUS = TIER1_GPUS | TIER2_GPUS
_DENY_ENV_SUBSTRS = (
    "TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "AUTH", "PRIVATE_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
)
_SECRET_PATTERNS = (
    re.compile(r"(ya29\.[A-Za-z0-9\-_]+)"),
    re.compile(r"(1//[A-Za-z0-9\-_]+)"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-_.~+/]+=*)", re.IGNORECASE),
    re.compile(r'("(?:access_token|refresh_token|client_secret|password|private_key)"\s*:\s*")([^"]+)(")'),
)


def scrub_secrets(text: str) -> str:
    """Scrub any OAuth token / Bearer / credential before returning JSON or logs (`K4`)."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub(r"\1[REDACTED]\3", cleaned) if pat.groups == 3 else pat.sub("[REDACTED]", cleaned)
    return cleaned


def safe_subprocess_env() -> dict[str, str]:
    """Strip all credential/token/secret env vars from child processes (`D8`, `K4`)."""
    return {k: v for k, v in os.environ.items() if not any(sub in k.upper() for sub in _DENY_ENV_SUBSTRS)}


def find_colab_bin() -> str | None:
    """Locate `colab` executable in PATH or ~/.local/bin without inspecting token files."""
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    return str(candidate) if candidate.is_file() else None


def colab_status(timeout_s: float = 20.0) -> dict[str, Any]:
    """Query Colab CLI balance/status safely (0 CCU spent, scrubbed output, safe env)."""
    bin_path = find_colab_bin()
    if not bin_path:
        return {"available": False, "error": "colab CLI not found on PATH"}
    try:
        proc = subprocess.run(
            [bin_path, "usage"], capture_output=True, text=True, timeout=timeout_s,
            env=safe_subprocess_env(), check=False,
        )
        return {
            "available": proc.returncode == 0,
            "returncode": proc.returncode,
            "summary": scrub_secrets((proc.stdout or proc.stderr).strip()),
        }
    except Exception as exc:
        return {"available": False, "error": scrub_secrets(str(exc))}


def _bundle_gpu_script(script: Path) -> Path:
    """Bundle sibling gpu_kernels/*.py, *.cu, and *.h into an ephemeral temp dir on remote VM (`D8`)."""
    siblings = [p for p in script.parent.iterdir() if p.is_file() and p != script and p.suffix in {".py", ".cu", ".h"}]
    if not siblings:
        return script
    encoded = {p.name: base64.b64encode(p.read_bytes()).decode("ascii") for p in sorted(siblings)}
    preamble = (
        "import base64, pathlib, sys, tempfile\n"
        f"_FILES = {encoded!r}\n"
        "_DIR = pathlib.Path(tempfile.mkdtemp(prefix='apex_fmm_'))\n"
        "for _n, _b in _FILES.items(): (_DIR / _n).write_bytes(base64.b64decode(_b))\n"
        "sys.path.insert(0, str(_DIR))\n"
    )
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", prefix="apex_colab_", delete=False, encoding="utf-8")
    tmp.write(preamble + "\n" + script.read_text(encoding="utf-8"))
    tmp.close()
    return Path(tmp.name)


def colab_run_script(
    script_path: str | Path, gpu: str = "L4", script_args: list[str] | None = None,
    timeout_s: float = 300.0, allow_tier2: bool = False,
) -> dict[str, Any]:
    """Execute GPU script on fresh Colab VM with IMMEDIATE teardown and 3-Tier Quota Guard (`D8`)."""
    gpu_norm = gpu.upper().strip()
    if gpu_norm not in ALLOWED_GPUS:
        raise ValueError(f"Unsupported GPU '{gpu}'. Allowed: {sorted(ALLOWED_GPUS)}")
    script = Path(script_path).resolve()
    if not script.is_file():
        raise FileNotFoundError(f"GPU script not found: {script}")
    if gpu_norm in TIER2_GPUS and not allow_tier2:
        base = script.parents[1] if len(script.parents) >= 2 else script.parent
        marker = base / "benchmarks" / "results" / "tier1_verified.json"
        if not marker.is_file():
            raise PermissionError(f"3-Tier Guard: '{gpu_norm}' requires {marker.name} or allow_tier2=True")
    bin_path = find_colab_bin()
    if not bin_path:
        raise RuntimeError("colab CLI not installed")
    bundled = _bundle_gpu_script(script)
    try:
        cmd = [bin_path, "run", "--gpu", gpu_norm, "--timeout", str(int(timeout_s)), str(bundled), *(script_args or [])]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 60.0, env=safe_subprocess_env(), check=False)
        return {
            "gpu": gpu_norm, "script": script.name, "returncode": proc.returncode,
            "stdout": scrub_secrets(proc.stdout), "stderr": scrub_secrets(proc.stderr), "teardown": "immediate",
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "gpu": gpu_norm, "script": script.name, "returncode": 124,
            "stdout": scrub_secrets(str(exc.stdout or "")),
            "stderr": scrub_secrets(f"TimeoutExpired after {timeout_s}s: {exc.stderr or ''}"),
            "teardown": "timeout",
        }
    finally:
        if bundled != script:
            bundled.unlink(missing_ok=True)
