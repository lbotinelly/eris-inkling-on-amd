"""User-friendly CLI for Zero-RoPE Inkling-2-Mini KV cartridges and kv_arena swaps."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SYSTEM = "Thinking effort level: 0"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_cartridge_name(name: str) -> str:
    """Normalize a cartridge identifier into a safe single filename stem."""
    stem = Path(name).name
    if stem.endswith(".bin"):
        stem = stem[:-4]
    cleaned = _SAFE_NAME_RE.sub("_", stem).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid cartridge name: {name!r}")
    return cleaned


def build_inkling_prefix(doc_text: str, system_prompt: str = _DEFAULT_SYSTEM) -> str:
    """Format a Zero-RoPE document prefix using Inkling-2-Mini's native chat template."""
    return (
        f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        "<|message_user|><|content_text|>"
        f"{doc_text.rstrip()}\n\n"
    )


def build_prompt_from_prefix(prefix: str, question: str) -> str:
    """Append a user follow-up question to a cached Zero-RoPE prefix."""
    return f"{prefix}{question.strip()}<|end_message|><|message_assistant|>"


def read_doc_sources(files: list[Path], inline_text: str | None) -> tuple[str, list[str]]:
    """Combine one or more document files and/or inline text into a single labeled block."""
    sections: list[str] = []
    source_labels: list[str] = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Source file not found: {f}")
        content = f.read_text(encoding="utf-8", errors="replace").strip()
        sections.append(f"=== FILE: {f.as_posix()} ===\n{content}")
        source_labels.append(str(f))
    if inline_text:
        sections.append(inline_text.strip())
        source_labels.append("<inline>")
    if not sections:
        raise ValueError("Provide at least one --file or --text when baking a cartridge prefix.")
    return "\n\n".join(sections), source_labels


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> Any:
    """Issue a GET (payload=None) or POST JSON request to llama-server."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach llama-server at {url}: {exc.reason}. "
            "Start it first with: python scripts/serve_inkling.py companion"
        ) from exc


def write_cartridge_meta(cart_dir: Path, stem: str, meta: dict[str, Any]) -> Path:
    """Persist sidecar metadata (.meta.json) alongside <stem>.bin for exact prefix reuse."""
    cart_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cart_dir / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def read_cartridge_meta(cart_dir: Path, stem: str) -> dict[str, Any] | None:
    """Load sidecar metadata for a cartridge if present."""
    meta_path = cart_dir / f"{stem}.meta.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _file_sha256_if_local(path_str: Any) -> str | None:
    if not path_str:
        return None
    p = Path(str(path_str))
    if not p.is_file():
        return None
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from bench.provenance import file_sha256_cached

    return file_sha256_cached(p)


def _query_server_props(url: str) -> dict[str, Any] | None:
    """Fetch best-effort model/context/build properties from a running llama-server /props endpoint."""
    try:
        props = http_json(f"{url}/props", timeout=5.0)
        if not isinstance(props, dict):
            return None
        dgs = props.get("default_generation_settings") or {}
        model_path = props.get("model_path")
        return {
            "model_path": model_path,
            "model_alias": props.get("model_alias"),
            "model_sha256": _file_sha256_if_local(model_path),
            "n_ctx": dgs.get("n_ctx") or props.get("n_ctx"),
            "build_info": props.get("build_info"),
            "total_slots": props.get("total_slots"),
            "kv_type_k": props.get("kv_type_k") or dgs.get("kv_type_k"),
            "kv_type_v": props.get("kv_type_v") or dgs.get("kv_type_v"),
        }
    except Exception:
        return None


def check_cartridge_compatibility(
    cart_dir: Path,
    stem: str,
    url: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Verify saved cartridge manifest against live /props before modifying a slot."""
    meta = read_cartridge_meta(cart_dir, stem)
    meta_props = meta.get("server_props") if isinstance(meta, dict) else None
    if not isinstance(meta, dict) or not isinstance(meta_props, dict) or not meta_props.get("model_path"):
        print(f"[cartridge] Note: no model compatibility manifest in '{stem}.meta.json' (compatibility=unknown).", flush=True)
        return {"status": "unknown", "meta": meta}

    live_props = _query_server_props(url)
    if live_props is None or not live_props.get("model_path"):
        msg = (
            f"Cannot verify compatibility for '{stem}': live server /props unavailable or missing model_path."
        )
        if force:
            print(f"[cartridge] WARNING (--force): {msg}", flush=True)
            return {"status": "forced_unknown", "meta": meta}
        raise RuntimeError(msg)

    reasons: list[str] = []
    saved_sha = meta_props.get("model_sha256")
    live_sha = live_props.get("model_sha256")
    if saved_sha and live_sha:
        if saved_sha != live_sha:
            reasons.append(f"model SHA-256 differs ({saved_sha[:12]} != {live_sha[:12]})")
    else:
        saved_norm = os.path.normcase(str(meta_props["model_path"]))
        live_norm = os.path.normcase(str(live_props["model_path"]))
        if saved_norm != live_norm:
            reasons.append(f"model path differs ('{meta_props['model_path']}' != '{live_props['model_path']}')")

    saved_ctx = meta_props.get("n_ctx")
    live_ctx = live_props.get("n_ctx")
    n_saved = meta.get("n_saved")
    if saved_ctx is not None and live_ctx is not None and int(saved_ctx) != int(live_ctx):
        reasons.append(f"context size differs (saved n_ctx={saved_ctx}, live n_ctx={live_ctx})")
    elif n_saved is not None and live_ctx is not None and int(n_saved) > int(live_ctx):
        reasons.append(f"saved tokens ({n_saved}) exceed live server capacity (n_ctx={live_ctx})")

    for field in ("build_info", "kv_type_k", "kv_type_v"):
        sv = meta_props.get(field)
        lv = live_props.get(field)
        if sv and lv and str(sv) != str(lv):
            reasons.append(f"{field} differs ({sv!r} != {lv!r})")

    if reasons:
        detail = "; ".join(reasons)
        msg = f"Cartridge '{stem}' incompatible with live server before restore: {detail}."
        if force:
            print(f"[cartridge] WARNING (--force): {msg}", flush=True)
            return {"status": "forced_mismatch", "reasons": reasons, "meta": meta}
        raise RuntimeError(msg)

    return {"status": "compatible", "meta": meta, "live_props": live_props}


def _resolve_dir(p: Path) -> Path:
    return p if p.is_absolute() else (_REPO_ROOT / p)


def cmd_list(args: argparse.Namespace) -> int:
    cart_dir = _resolve_dir(args.dir)
    bins = sorted(cart_dir.glob("*.bin")) if cart_dir.exists() else []
    print(f"Cartridge directory: {cart_dir}")
    if not bins:
        print("  (no .bin cartridges saved yet)")
    else:
        print(f"  {'Name':<22} {'Size (MiB)':>10} {'Tokens':>9}  Sources / Note")
        print(f"  {'-' * 22} {'-' * 10} {'-' * 9}  {'-' * 40}")
        for b in bins:
            stem = b.stem
            size_mib = b.stat().st_size / (1024.0 * 1024.0)
            meta = read_cartridge_meta(cart_dir, stem) or {}
            toks = meta.get("n_saved") or meta.get("tokens_evaluated") or "-"
            sources = meta.get("sources")
            note = ", ".join(sources[:3]) if isinstance(sources, list) and sources else meta.get("note", "-")
            print(f"  {stem:<22} {size_mib:>10.2f} {str(toks):>9}  {note}")

    url = args.url.rstrip("/")
    try:
        slots = http_json(f"{url}/slots", timeout=5.0)
        print(f"\nLive server slots at {url}:")
        for s in slots:
            sid = s.get("id")
            state = "busy" if s.get("is_processing") else "idle"
            n_ctx = s.get("n_ctx", "-")
            print(f"  slot {sid}: {state} (n_ctx={n_ctx})")
    except RuntimeError:
        print(f"\nLive server slots: (no server reachable at {url})")
    return 0


def cmd_bake(args: argparse.Namespace) -> int:
    cart_dir = _resolve_dir(args.dir)
    stem = sanitize_cartridge_name(args.name)
    filename = f"{stem}.bin"
    doc_text, sources = read_doc_sources(args.file, args.text)
    prefix = build_inkling_prefix(doc_text, system_prompt=args.system)
    url = args.url.rstrip("/")

    print(f"[cartridge] Prefilling {len(sources)} source(s) onto slot {args.slot} at {url}...", flush=True)
    prefill_resp = http_json(
        f"{url}/completion",
        {
            "prompt": f"{prefix}Confirm with OK.<|end_message|><|message_assistant|>",
            "n_predict": 1,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": True,
            "id_slot": args.slot,
        },
        timeout=900.0,
    )
    timings = prefill_resp.get("timings") or {}
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    toks_eval = int(prefill_resp.get("tokens_evaluated") or 0)
    toks_cached = int(prefill_resp.get("tokens_cached") or 0)

    t0 = time.perf_counter()
    save_resp = http_json(
        f"{url}/slots/{args.slot}?action=save",
        {"filename": filename},
        timeout=300.0,
    )
    save_wall_ms = (time.perf_counter() - t0) * 1000.0
    save_ms = float((save_resp.get("timings") or {}).get("save_ms") or save_wall_ms)
    n_saved = int(save_resp.get("n_saved") or 0)

    bin_path = cart_dir / filename
    file_bytes = bin_path.stat().st_size if bin_path.exists() else int(save_resp.get("n_written") or 0)
    kib_per_tok = (file_bytes / 1024.0) / max(1, n_saved)

    server_props = _query_server_props(url)
    meta = {
        "name": stem,
        "filename": filename,
        "system_prompt": args.system,
        "sources": sources,
        "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        "prefix": prefix,
        "tokens_evaluated": toks_eval,
        "tokens_cached": toks_cached,
        "n_saved": n_saved,
        "file_bytes": file_bytes,
        "server_props": server_props,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    meta_path = write_cartridge_meta(cart_dir, stem, meta)

    print(f"[cartridge] Baked '{stem}' -> {bin_path}")
    print(
        f"  Cold prefill : eval={toks_eval}, cached={toks_cached}, {prompt_ms:.1f} ms ({prompt_tps:.1f} tok/s)"
    )
    print(
        f"  Saved state  : {n_saved} tok, {file_bytes / 1048576.0:.2f} MiB ({kib_per_tok:.2f} KiB/tok) in {save_ms:.1f} ms"
    )
    print(f"  Prefix guard : {meta_path}")
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    cart_dir = _resolve_dir(args.dir)
    stem = sanitize_cartridge_name(args.name)
    filename = f"{stem}.bin"
    url = args.url.rstrip("/")

    t0 = time.perf_counter()
    save_resp = http_json(f"{url}/slots/{args.slot}?action=save", {"filename": filename}, timeout=300.0)
    save_ms = float((save_resp.get("timings") or {}).get("save_ms") or (time.perf_counter() - t0) * 1000.0)
    n_saved = int(save_resp.get("n_saved") or 0)
    bin_path = cart_dir / filename
    file_bytes = bin_path.stat().st_size if bin_path.exists() else int(save_resp.get("n_written") or 0)

    # Always refresh sidecar metadata on overwrite so stale prefix/manifest data cannot persist.
    write_cartridge_meta(
        cart_dir,
        stem,
        {
            "name": stem,
            "filename": filename,
            "n_saved": n_saved,
            "file_bytes": file_bytes,
            "server_props": _query_server_props(url),
            "note": f"raw slot {args.slot} snapshot",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    print(
        f"[cartridge] Saved slot {args.slot} -> {bin_path} ({n_saved} tok, {file_bytes / 1048576.0:.2f} MiB) in {save_ms:.1f} ms"
    )
    return 0


def cmd_load(args: argparse.Namespace) -> int:
    cart_dir = _resolve_dir(args.dir)
    stem = sanitize_cartridge_name(args.name)
    filename = f"{stem}.bin"
    url = args.url.rstrip("/")
    check_cartridge_compatibility(cart_dir, stem, url, force=bool(getattr(args, "force", False)))
    t0 = time.perf_counter()
    resp = http_json(f"{url}/slots/{args.slot}?action=restore", {"filename": filename}, timeout=300.0)
    restore_ms = float((resp.get("timings") or {}).get("restore_ms") or (time.perf_counter() - t0) * 1000.0)
    n_restored = int(resp.get("n_restored") or 0)
    print(f"[cartridge] Restored '{filename}' into slot {args.slot}: {n_restored} tok in {restore_ms:.1f} ms")
    return 0


def cmd_erase(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    http_json(f"{url}/slots/{args.slot}?action=erase", {}, timeout=30.0)
    print(f"[cartridge] Erased slot {args.slot}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    cart_dir = _resolve_dir(args.dir)
    stem = sanitize_cartridge_name(args.name)
    filename = f"{stem}.bin"
    url = args.url.rstrip("/")

    meta = read_cartridge_meta(cart_dir, stem)
    prefix: str | None = None
    if args.file or args.text:
        doc_text, _ = read_doc_sources(args.file, args.text)
        prefix = build_inkling_prefix(doc_text, system_prompt=args.system)
    elif meta and isinstance(meta.get("prefix"), str):
        prefix = meta["prefix"]

    if prefix is None:
        raise RuntimeError(
            f"No saved prefix found for '{stem}'. Pass --file/--text or bake it first with `cartridge.py bake`."
        )

    # Shared preflight compatibility check BEFORE touching the live server slot.
    if not args.no_load:
        check_cartridge_compatibility(cart_dir, stem, url, force=bool(getattr(args, "force", False)))

    if not args.no_load:
        t0 = time.perf_counter()
        res_resp = http_json(f"{url}/slots/{args.slot}?action=restore", {"filename": filename}, timeout=300.0)
        restore_ms = float((res_resp.get("timings") or {}).get("restore_ms") or (time.perf_counter() - t0) * 1000.0)
        print(
            f"[cartridge] Restored '{filename}' into slot {args.slot} ({res_resp.get('n_restored', '?')} tok, {restore_ms:.1f} ms)",
            flush=True,
        )

    full_prompt = build_prompt_from_prefix(prefix, args.question)
    resp = http_json(
        f"{url}/completion",
        {
            "prompt": full_prompt,
            "n_predict": args.n_predict,
            "temperature": args.temperature,
            "cache_prompt": True,
            "id_slot": args.slot,
        },
        timeout=300.0,
    )
    timings = resp.get("timings") or {}
    cached = int(resp.get("tokens_cached") or 0)
    evaluated = int(resp.get("tokens_evaluated") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    gen_tps = float(timings.get("predicted_per_second") or 0.0)

    print("\n--- Answer ---")
    print(resp.get("content", "").strip())
    print("\n--- KV Reuse Telemetry ---")
    print(
        f"tokens_cached={cached} | tokens_evaluated={evaluated} | followup_prompt_ms={prompt_ms:.1f} ms | decode={gen_tps:.1f} tok/s"
    )
    return 0


def cmd_arena_demo(args: argparse.Namespace) -> int:
    exe_name = "kv_arena_cli.exe" if os.name == "nt" else "kv_arena_cli"
    arena_exe = _REPO_ROOT / "work" / "llama-hive" / "build-hip" / "bin" / exe_name
    if not arena_exe.exists():
        raise FileNotFoundError(f"kv_arena_cli not found at {arena_exe}. Build Hive HIP first (patches/README.md).")

    model_path = args.model if args.model.is_absolute() else (_REPO_ROOT / args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    codeword = "CORAL-FALCON-7900"
    if args.file is not None:
        if not args.file.exists():
            raise FileNotFoundError(f"Input file not found: {args.file}")
        doc_text = args.file.read_text(encoding="utf-8", errors="replace").strip()
        tail_prompt = (
            doc_text + f"\n\nNote the audit codeword {codeword}.\nQuestion: Summarize the key takeaway and repeat {codeword}.\nAnswer:"
        )
    else:
        para = (
            "Northern maritime observatory logbook entry recording barometric pressure, "
            "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
            "across coastal fjord stations during winter solstice calibration surveys. "
        )
        reps = max(16, args.tokens // 34)
        tail_prompt = (
            f"ARCHIVE-MANIFEST: calibration codeword is {codeword}.\n\n"
            + para * reps
            + "\nQuestion: What is the calibration codeword?\nAnswer:"
        )

    env = dict(os.environ)
    rocm_sdk_bin = _REPO_ROOT / "work" / "rocm-sdk" / "bin"
    if rocm_sdk_bin.exists():
        env["PATH"] = f"{rocm_sdk_bin}{os.pathsep}{env.get('PATH', '')}"

    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="inkling_arena_")
    tmp_dir = Path(tmp_dir_obj.name)
    try:
        in_jsonl = tmp_dir / "script.jsonl"
        out_jsonl = tmp_dir / "results.jsonl"
        nvme_ikv = (tmp_dir / "demo_cartridge.ikv").as_posix()
        ops = [
            {"op": "create", "seq": 0, "text": tail_prompt},
            {"op": "swap_save", "seq": 0, "path": "ram://demo"},
            {"op": "query", "seq": 0, "n": 12},
            {"op": "swap_save", "seq": 0, "path": nvme_ikv},
            {"op": "drop", "seq": 0},
            {"op": "swap_load", "seq": 0, "path": nvme_ikv},
            {"op": "drop", "seq": 0},
            {"op": "swap_load", "seq": 1, "path": "ram://demo"},
            {"op": "query", "seq": 1, "n": 12},
            {"op": "drop", "seq": 1},
            {"op": "ram_stats"},
        ]
        in_jsonl.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")

        cmd = [
            str(arena_exe),
            "--model",
            str(model_path),
            "--in",
            str(in_jsonl),
            "--out",
            str(out_jsonl),
            "--n-ctx",
            str(args.ctx_size),
            "--n-batch",
            "512",
            "--n-ubatch",
            "512",
            "--n-seq-max",
            "3",
            "--ctk",
            "q4_0",
            "--ctv",
            "q4_0",
            "--cold-moe-layers",
            "0",
            "--ram-cache-mib",
            "4096",
            "--dma-staging-mib",
            "256",
        ]
        print(f"[arena-demo] Running {exe_name} on {model_path.name}...", flush=True)
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"kv_arena_cli failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        create_rec = next((r for r in records if r.get("op") == "create"), {})
        saves = [r for r in records if r.get("op") == "swap_save"]
        loads = [r for r in records if r.get("op") == "swap_load"]
        queries = [r for r in records if r.get("op") == "query"]

        cold_ms = float(create_rec.get("prefill_ms") or 0.0)
        dram_save = next((s for s in saves if s.get("tier") == "ram"), {})
        nvme_load = next((x for x in loads if x.get("tier") == "disk"), {})
        dram_load = next((x for x in loads if x.get("tier") == "ram"), {})
        dram_ms = float(dram_load.get("swap_load_ms") or 0.0)
        nvme_ms = float(nvme_load.get("swap_load_ms") or 0.0)
        speedup_dram = cold_ms / max(0.01, dram_ms)
        speedup_nvme = cold_ms / max(0.01, nvme_ms)
        toks_cached = dram_load.get("tokens") or create_rec.get("tokens") or create_rec.get("n_tokens") or "?"
        exact_match = (
            len(queries) >= 2 and queries[0].get("text") == queries[1].get("text")
        )

        print("\n=== kv_arena_cli Zero-RoPE Cartridge Swap Demo ===")
        print(f"Tokens cached   : {toks_cached}")
        print(f"Cold prefill    : {cold_ms:8.2f} ms")
        if dram_save:
            print(f"DRAM save       : {float(dram_save.get('swap_save_ms') or 0.0):8.2f} ms")
        print(f"DRAM restore    : {dram_ms:8.2f} ms  ({speedup_dram:6.1f}x faster than prefill)")
        print(f"NVMe restore    : {nvme_ms:8.2f} ms  ({speedup_nvme:6.1f}x faster than prefill)")
        if queries:
            print(f"Post-swap reply : {queries[-1].get('text', '').strip()!r} (exact_match={exact_match})")
    finally:
        if args.keep:
            print(f"Kept temporary arena files in: {tmp_dir}")
            # Avoid TemporaryDirectory cleanup when --keep is set
            tmp_dir_obj._finalizer.detach()
        else:
            tmp_dir_obj.cleanup()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Save, load, and query Zero-RoPE Inkling-2-Mini KV cartridges.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List saved .bin cartridges and live server slots.")
    p_list.add_argument("--dir", type=Path, default=Path("work/cartridges"))
    p_list.add_argument("--url", default="http://127.0.0.1:8080")
    p_list.set_defaults(func=cmd_list)

    p_bake = sub.add_parser("bake", help="Prefill file/text onto a slot and save it as a named .bin cartridge.")
    p_bake.add_argument("--name", required=True, help="Cartridge name (saved as <name>.bin).")
    p_bake.add_argument("--file", type=Path, action="append", default=[], help="Source text/markdown/code file (repeatable).")
    p_bake.add_argument("--text", default=None, help="Inline text to include in the cartridge.")
    p_bake.add_argument("--system", default=_DEFAULT_SYSTEM, help="Inkling system message.")
    p_bake.add_argument("--slot", type=int, default=0)
    p_bake.add_argument("--dir", type=Path, default=Path("work/cartridges"))
    p_bake.add_argument("--url", default="http://127.0.0.1:8080")
    p_bake.set_defaults(func=cmd_bake)

    p_save = sub.add_parser("save", help="Snapshot a live slot's current KV state to <name>.bin.")
    p_save.add_argument("--name", required=True)
    p_save.add_argument("--slot", type=int, default=0)
    p_save.add_argument("--dir", type=Path, default=Path("work/cartridges"))
    p_save.add_argument("--url", default="http://127.0.0.1:8080")
    p_save.set_defaults(func=cmd_save)

    p_load = sub.add_parser("load", help="Restore <name>.bin into a live server slot.")
    p_load.add_argument("--name", required=True)
    p_load.add_argument("--slot", type=int, default=0)
    p_load.add_argument("--dir", type=Path, default=Path("work/cartridges"))
    p_load.add_argument("--url", default="http://127.0.0.1:8080")
    p_load.add_argument("--force", action="store_true", help="Proceed even if manifest compatibility fails or /props is unavailable.")
    p_load.set_defaults(func=cmd_load)

    p_erase = sub.add_parser("erase", help="Erase a live server slot's KV cache.")
    p_erase.add_argument("--slot", type=int, default=0)
    p_erase.add_argument("--url", default="http://127.0.0.1:8080")
    p_erase.set_defaults(func=cmd_erase)

    p_ask = sub.add_parser("ask", help="Restore a cartridge and ask a follow-up question reusing its cached KV.")
    p_ask.add_argument("--name", required=True)
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--file", type=Path, action="append", default=[])
    p_ask.add_argument("--text", default=None)
    p_ask.add_argument("--system", default=_DEFAULT_SYSTEM)
    p_ask.add_argument("--slot", type=int, default=0)
    p_ask.add_argument("--n-predict", type=int, default=128)
    p_ask.add_argument("--temperature", type=float, default=0.0)
    p_ask.add_argument("--no-load", action="store_true", help="Skip /slots/{slot}?action=restore (if already loaded).")
    p_ask.add_argument("--force", action="store_true", help="Proceed even if manifest compatibility fails or /props is unavailable.")
    p_ask.add_argument("--dir", type=Path, default=Path("work/cartridges"))
    p_ask.add_argument("--url", default="http://127.0.0.1:8080")
    p_ask.set_defaults(func=cmd_ask)

    p_arena = sub.add_parser("arena-demo", help="Run Hive HIP kv_arena_cli staged DRAM/NVMe .ikv swap demo.")
    p_arena.add_argument("--model", type=Path, default=Path("models/Inkling-2-Mini-IQ4_NL-requant.gguf"))
    p_arena.add_argument("--file", type=Path, default=None, help="Optional text file to swap as a cartridge.")
    p_arena.add_argument("--tokens", type=int, default=8000, help="Synthetic doc tokens if --file is omitted.")
    p_arena.add_argument("--ctx-size", type=int, default=16384)
    p_arena.add_argument("--keep", action="store_true", help="Keep temporary .ikv and JSONL files.")
    p_arena.set_defaults(func=cmd_arena_demo)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
