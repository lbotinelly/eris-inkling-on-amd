"""Provenance and SHA-256 artifact manifest helpers for benchmark runs."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CACHE = _REPO_ROOT / "work" / ".sha256_cache.json"
_SAFE_ENV_PREFIXES = ("GGML_CUDA_", "INKLING", "HIP_", "ROCM_")
_SAFE_LLAMA_ENV = frozenset(
    {
        "LLAMA_ARG_CTX_SIZE",
        "LLAMA_ARG_N_PARALLEL",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_BATCH",
        "LLAMA_ARG_UBATCH",
        "LLAMA_ARG_N_GPU_LAYERS",
        "LLAMA_ARG_CACHE_RAM",
        "LLAMA_ARG_NO_WARMUP",
        "LLAMA_CACHE",
        "LLAMA_LOG_COLORS",
    }
)
_SECRET_KEY_RE = re.compile(r"(KEY|TOKEN|SECRET|PASS|AUTH|CREDENTIAL|COOKIE)", re.I)
_SENSITIVE_CLI_FLAGS = frozenset({"--api-key", "--api-key-file", "--hf-token", "--bearer-token"})


def file_sha256(path: Path) -> str:
    """Compute full SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_cached(path: Path | None, cache_path: Path = _DEFAULT_CACHE) -> str | None:
    """Compute or return cached full SHA-256 keyed by (resolved_path, size, mtime_ns)."""
    if path is None or not path.exists():
        return None
    resolved = path.resolve()
    st = resolved.stat()
    cache_key = f"{resolved}|{st.st_size}|{st.st_mtime_ns}"

    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if cache_key in cache:
        return cache[cache_key]

    digest = file_sha256(resolved)
    cache[cache_key] = digest
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except OSError:
        pass
    return digest


def _git_head(start_dir: Path) -> str | None:
    cur = start_dir.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "-C", str(candidate), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0:
                    return proc.stdout.strip()
            except OSError:
                return None
            break
    return None


def _git_dirty(start_dir: Path) -> bool | None:
    cur = start_dir.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "-C", str(candidate), "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0:
                    return bool(proc.stdout.strip())
            except OSError:
                return None
            break
    return None


def filter_relevant_env(env: dict[str, str]) -> dict[str, str]:
    """Return only allowlisted benchmark-control variables, never secrets or API keys."""
    out: dict[str, str] = {}
    for k, v in sorted(env.items()):
        if _SECRET_KEY_RE.search(k):
            continue
        if k.startswith(_SAFE_ENV_PREFIXES) or k in _SAFE_LLAMA_ENV:
            out[k] = v
    return out


def sanitize_command(command: list[str] | None) -> tuple[list[str] | None, bool]:
    """Redact credential-bearing CLI flags and report whether authentication flags were set."""
    if command is None:
        return None, False
    sanitized: list[str] = []
    auth_configured = False
    redact_next = False
    for arg in command:
        if redact_next:
            sanitized.append("<REDACTED>")
            redact_next = False
            continue
        if "=" in arg:
            flag, _, _val = arg.partition("=")
            if flag in _SENSITIVE_CLI_FLAGS:
                sanitized.append(f"{flag}=<REDACTED>")
                auth_configured = True
                continue
        if arg in _SENSITIVE_CLI_FLAGS:
            sanitized.append(arg)
            auth_configured = True
            redact_next = True
            continue
        sanitized.append(arg)
    return sanitized, auth_configured


def collect_provenance(
    *,
    exe_path: Path,
    model_path: Path | None = None,
    draft_path: Path | None = None,
    command: list[str] | None = None,
    env: dict[str, str] | None = None,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Collect a complete, reproducible artifact + environment provenance block."""
    version_text: str | None = None
    if exe_path.exists():
        try:
            vp = subprocess.run([str(exe_path), "--version"], capture_output=True, text=True, env=env, timeout=15)
            version_text = (vp.stdout + "\n" + vp.stderr).strip() or None
        except (OSError, subprocess.TimeoutExpired):
            version_text = None

    raw_env = env or {}
    env_has_auth = bool(raw_env.get("LLAMA_API_KEY") or raw_env.get("LLAMA_ARG_API_KEY"))
    sanitized_cmd, cmd_has_auth = sanitize_command(command)

    return {
        "repo_git_head": _git_head(repo_root),
        "repo_git_dirty": _git_dirty(repo_root),
        "engine_git_head": _git_head(exe_path),
        "engine_git_dirty": _git_dirty(exe_path),
        "executable": str(exe_path),
        "executable_sha256": file_sha256_cached(exe_path),
        "executable_version": version_text,
        "model_path": str(model_path) if model_path is not None else None,
        "model_sha256": file_sha256_cached(model_path),
        "draft_path": str(draft_path) if draft_path is not None else None,
        "draft_sha256": file_sha256_cached(draft_path),
        "command": sanitized_cmd,
        "authentication_configured": env_has_auth or cmd_has_auth,
        "relevant_env": filter_relevant_env(raw_env),
    }
