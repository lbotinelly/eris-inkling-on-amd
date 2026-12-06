"""Render Markdown benchmark comparison tables from results/rung*.json into docs/results.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _find_bench_row(rows: list[dict[str, Any]], n_prompt: int, n_gen: int, n_depth: int) -> str:
    for r in rows:
        if r.get("n_prompt") == n_prompt and r.get("n_gen") == n_gen and r.get("n_depth") == n_depth:
            ts = r.get("avg_ts")
            if ts is not None:
                return f"{ts:.2f}"
    return "—"


def _find_batch_row(rows: list[dict[str, Any]], npl: int) -> str:
    for r in rows:
        if r.get("pl") == npl or r.get("n_parallel") == npl or r.get("npl") == npl:
            for k in ("speed_tg", "avg_ts_decode", "t_tg_avg", "tg_ts", "avg_ts", "ts_tg"):
                if r.get(k) is not None:
                    return f"{float(r[k]):.2f}"
            if r.get("tg") and r.get("pl") and r.get("t_tg"):
                return f"{(float(r['tg']) * float(r['pl'])) / float(r['t_tg']):.2f}"
    return "—"


def _format_needle_summary(needle: dict[str, Any], cold_ttft: dict[str, Any]) -> str:
    parts: list[str] = []
    for label, res in needle.items():
        ttft = cold_ttft.get(label, {}).get("mean_prompt_ms")
        if isinstance(ttft, (int, float)):
            parts.append(f"`{label}`: {res.get('passed', 0)}/{res.get('total', 0)} ({ttft / 1000.0:.2f}s)")
        else:
            parts.append(f"`{label}`: {res.get('passed', 0)}/{res.get('total', 0)}")
    return "<br>".join(parts) if parts else "—"


def _format_effective_decode(d: dict[str, Any]) -> str:
    t2 = d.get("tier2_throughput", {})
    srv = t2.get("t2_server_decode")
    if isinstance(srv, dict) and srv.get("predicted_per_second") is not None:
        return f"{float(srv['predicted_per_second']):.2f} (server)"
    eng = t2.get("t2_engine_bench")
    if isinstance(eng, dict) and eng.get("decode_tok_s") is not None:
        return f"{float(eng['decode_tok_s']):.2f} (engine)"
    prose = d.get("tier1_parity", {}).get("t1c_long_prose", {})
    if prose.get("predicted_per_second") is not None:
        return f"{float(prose['predicted_per_second']):.2f} (prose)"
    return "—"


def _format_parity_cell(t1a: dict[str, Any]) -> tuple[str, str]:
    ref = t1a.get("vs_reference")
    if isinstance(ref, dict) and ref.get("total_tokens"):
        match_str = f"{ref.get('greedy_matches', '—')}/{ref.get('total_tokens', '—')}"
        kl_val = ref.get("step0_mean_kl") if ref.get("step0_mean_kl") is not None else ref.get("mean_kl")
        kl_str = f"{kl_val:.3e}" if isinstance(kl_val, (int, float)) else "—"
        return match_str, kl_str
    ct = t1a.get("check_tokens")
    if isinstance(ct, dict):
        spec = t1a.get("check_spec")
        spec_note = f" + spec {'OK' if spec.get('passed') else 'FAIL'}" if isinstance(spec, dict) else ""
        return f"{ct.get('matched', '—')}/{ct.get('total', '—')} (haiku{spec_note})", "—"
    return "—", "—"


def render_markdown(results_dir: Path) -> str:
    files = sorted(results_dir.glob("rung*.json"))
    all_docs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    runs = [d for d in all_docs if "tier1_parity" in d]
    cartridge_runs = [d for d in all_docs if d.get("meta", {}).get("kind") == "cartridge_slot_cache"]
    hive_cart_runs = [d for d in all_docs if d.get("meta", {}).get("kind") == "hive_cartridges"]

    lines: list[str] = [
        "# Measured Benchmark Results (`RX 7900 XTX`, `gfx1100`)",
        "",
        "Auto-generated from `results/rung*.json` by `python bench/render_results.py`.",
        "",
        "## Tier 2 — Throughput & Batch Scaling (`tok/s`)",
        "",
        "| Run ID | Backend | KV | `pp512` | `pp2048` | `pp4096` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `tg128 @ 32k` | `tg128 @ 64k` | `tg128 @ 128k` | `B=1 / B=4 / B=8` | Effective Decode |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for d in runs:
        meta = d["meta"]
        t2 = d["tier2_throughput"]
        t2a = t2.get("t2a_llama_bench", [])
        t2b = t2.get("t2b_batched_bench", [])
        b1 = _find_batch_row(t2b, 1)
        b4 = _find_batch_row(t2b, 4)
        b8 = _find_batch_row(t2b, 8)
        batch_cell = f"`{b1} / {b4} / {b8}`" if any(x != "—" for x in (b1, b4, b8)) else "—"

        pp512 = _find_bench_row(t2a, 512, 0, 0)
        if pp512 == "—" and isinstance(t2.get("t2_engine_bench"), dict) and t2["t2_engine_bench"].get("prefill_tok_s") is not None:
            pp512 = f"{float(t2['t2_engine_bench']['prefill_tok_s']):.2f} (p23)"

        lines.append(
            "| `{run}` | `{be}` | `{kv}` | {pp512} | {pp2048} | {pp4096} | {tg0} | {tg4k} | {tg16k} | {tg32k} | {tg64k} | {tg128k} | {batch} | {eff} |".format(
                run=meta["run_id"],
                be=meta["backend"],
                kv=meta["kv_type"],
                pp512=pp512,
                pp2048=_find_bench_row(t2a, 2048, 0, 0),
                pp4096=_find_bench_row(t2a, 4096, 0, 0),
                tg0=_find_bench_row(t2a, 0, 128, 0),
                tg4k=_find_bench_row(t2a, 0, 128, 4096),
                tg16k=_find_bench_row(t2a, 0, 128, 16384),
                tg32k=_find_bench_row(t2a, 0, 128, 32768),
                tg64k=_find_bench_row(t2a, 0, 128, 65536),
                tg128k=_find_bench_row(t2a, 0, 128, 131072),
                batch=batch_cell,
                eff=_format_effective_decode(d),
            )
        )

    lines.extend(
        [
            "",
            "## Tier 1 & Tier 3 — Parity, Needle Recall, Cold TTFT, Anti-Looping & Resource Envelope",
            "",
            "| Run ID | Greedy Match | Mean KL | Needle Recall (Cold TTFT) | Prose `near_dup8` (`exact`) | Peak Ded. VRAM (`Delta`) | Min Free VRAM | Peak Shared Spill (`Delta`) | Peak RSS |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )

    for d in runs:
        meta = d["meta"]
        t1 = d["tier1_parity"]
        t2c = d["tier2_throughput"]["t2c_cold_prefill_ttft"]
        t3 = d["tier3_resources"]

        match_str, kl_str = _format_parity_cell(t1["t1a_prompts"])
        needle_str = _format_needle_summary(t1.get("t1b_needle", {}), t2c)
        prose = t1["t1c_long_prose"]
        prose_str = f"{prose.get('near_dup8', '—')} ({prose.get('exact_dup8', '—')})"

        lines.append(
            f"| `{meta['run_id']}` | `{match_str}` | `{kl_str}` | {needle_str} | `{prose_str}` | "
            f"{t3.get('peak_dedicated_vram_mib', 0):.0f} MiB (+{t3.get('delta_vram_mib', 0):.0f}) | "
            f"{t3.get('min_free_vram_mib', 0):.0f} MiB | "
            f"{t3.get('peak_shared_gpu_mem_mib', 0):.0f} MiB (+{t3.get('delta_shared_gpu_mem_mib', 0):.0f}) | "
            f"{t3.get('peak_host_rss_mib', 0):.0f} MiB |"
        )

    if cartridge_runs:
        lines.extend(
            [
                "",
                "## Cartridge & Slot-Cache Benchmarks (Warm-State Reuse)",
                "",
                "| Run ID | Case | Cold TTFT (`tok/s`) | Save (`ms`, `KiB/tok`) | RAM Restore (`ms`, `Speedup`) | Disk Restore Total (`ms`, `Speedup`) | Greedy Exact Match | Needle (`Cold/RAM/Disk`) |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for d in cartridge_runs:
            run_id = d["meta"]["run_id"]
            for c in d.get("cases", []):
                pass_str = f"{'PASS' if c.get('cold_answer_pass') else 'FAIL'}/{'PASS' if c.get('ram_answer_pass') else 'FAIL'}/{'PASS' if c.get('disk_answer_pass') else 'FAIL'}"
                lines.append(
                    "| `{run}` | `{lbl}` ({tok} tok) | {cold_ms:.1f} ms ({cold_tps:.1f}) | {save_ms:.1f} ms ({kib:.2f} KiB/t) | {ram_ms:.1f} ms ({ram_x:.1f}x) | {disk_ms:.1f} ms ({disk_x:.1f}x) | `{exact}` | `{passes}` |".format(
                        run=run_id,
                        lbl=c.get("label", "?"),
                        tok=c.get("cold_tokens_evaluated", 0),
                        cold_ms=float(c.get("cold_prompt_ms") or 0.0),
                        cold_tps=float(c.get("cold_prompt_tok_s") or 0.0),
                        save_ms=float(c.get("save_ms") or 0.0),
                        kib=float(c.get("kib_per_token") or 0.0),
                        ram_ms=float(c.get("ram_restore_prompt_ms") or 0.0),
                        ram_x=float(c.get("ram_speedup_vs_cold") or 0.0),
                        disk_ms=float(c.get("disk_total_ttft_ms") or 0.0),
                        disk_x=float(c.get("disk_speedup_vs_cold") or 0.0),
                        exact="YES" if c.get("exact_continuation_match") else "NO",
                        passes=pass_str,
                    )
                )

    if hive_cart_runs:
        for d in hive_cart_runs:
            wht = d.get("wht_kv4", {})
            ps = wht.get("page_scan", {})
            s256 = ps.get("256k", {})
            s1m = ps.get("1m", {})
            lines.extend(
                [
                    "",
                    f"## `WHT-KV4` Codec, HIP Page Scan, `kv_arena` Swaps & 3.12M Pool (`{d['meta']['run_id']}`)",
                    "",
                    f"- **Global `WHT-KV4` footprint:** `{wht.get('global_passes', {}).get('kv_kib_per_token', 8.25):.2f} KiB/tok` | **Tiered-SWA:** `{wht.get('tiered_swa', {}).get('payload_mib', 26.25):.2f} MiB` (vs `160 MiB` FP16)",
                    f"- **HIP 2-bit Page Scan (`gfx1100`, `cuda={s256.get('cuda')}`):** `256k = {float(s256.get('ms') or 0):.3f} ms`, `1M = {float(s1m.get('ms') or 0):.3f} ms` (needle rank `1` at `10/50/90%`)",
                    "",
                    "| Variant | Bytes/vec | Attn Cosine | Output Logit KL | Top-1 Match |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for v in wht.get("variants", []):
                lines.append(
                    f"| `{v.get('name')}` | {v.get('bytes_per_vec')} | {float(v.get('attention_cosine') or 0):.5f} | {float(v.get('output_logit_kl') or 0):.5f} | `{v.get('top1_match')}` |"
                )
            swaps = d.get("kv_arena_swaps", [])
            if swaps:
                lines.extend(
                    [
                        "",
                        "| Arena Swap Case | Tokens | Cold Prefill | DRAM Save | DRAM Load (`Speedup`) | NVMe Load | Exact Match | Needle |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for s in swaps:
                    if "error" in s:
                        lines.append(f"| `{s.get('label')}` | — | — | — | ERROR | — | — | — |")
                        continue
                    nv_s = f"{float(s['nvme_load_ms']):.2f} ms" if s.get("nvme_load_ms") is not None else "—"
                    lines.append(
                        f"| `{s.get('label')}` | {s.get('n_tokens')} | {float(s.get('prefill_ms') or 0):.1f} ms | "
                        f"{float(s.get('swap_save_dram_ms') or 0):.2f} ms | "
                        f"{float(s.get('dram_load_ms') or 0):.2f} ms ({s.get('dram_speedup_vs_cold_prefill')}x) | "
                        f"{nv_s} | `{s.get('greedy_exact_continuation')}` | `{s.get('needle_recalled')}` |"
                    )
            pool = d.get("two_tier_pool_3m", {})
            if pool:
                lines.extend(
                    [
                        "",
                        f"- **3.12M Two-Tier Warm Pool (`{pool.get('unique_tokens', 0):,}` unique tokens):** "
                        f"Tier-1 DRAM `{pool.get('tier1_mib')} MiB` ({pool.get('tier1_pages')} pages), "
                        f"Tier-2 NVMe `{pool.get('tier2_mib')} MiB` ({pool.get('tier2_pages')} pages), "
                        f"Dedup hits `{pool.get('dedup_hits')}`, "
                        f"`240k DRAM swap = {pool.get('swap_240k_dram_ms')} ms`, "
                        f"`100k NVMe swap = {pool.get('swap_100k_nvme_ms')} ms`, "
                        f"`240k NVMe swap = {pool.get('swap_240k_nvme_ms')} ms`, "
                        f"Reconstruction `{pool.get('needle_reconstruction_pct')}%`.",
                    ]
                )

    lines.extend(
        [
            "",
            "## External Published Reference Context (Different Hardware & Configs)",
            "",
            "| Reference | Hardware / OS | Model / Backend | Published Numbers |",
            "|---|---|---|---|",
            "| **Eris (`Eriskii/erisinky`)** | Apple M5 Pro (48 GB unified, macOS) | `Inkling-2-Mini-Q4_K_M.gguf` (`erisinky` Metal 4) | Stock dense: `63 tok/s` decode, `2,200 tok/s` prefill; `--fast` Turbo: `88–136 tok/s` |",
            "| **President Goku (`construct-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `Inkling-2-Mini-IQ4_NL.gguf` (`llama.cpp` CUDA) | Stock `llama.cpp`: `56.5 tok/s` (`B=1` 4k); Patched `0001–0003`: `92.58 tok/s` (`B=1`), `313.7 tok/s` (`B=8`) |",
            "| **Jake / `dave-9000ish` (`erisinky#12`)** | RX 6750 XT (`gfx1031`, 12 GB, Linux ROCm 7.13) | `FF1024-Healed-Q2_K` (`erisinky` vs `llama.cpp`) | `erisinky` ROCm: `78.4–89.6 tok/s` decode / `259.2 tok/s` prefill vs `llama.cpp` ROCm: `56.3 tok/s` decode |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    md = render_markdown(root / "results")
    out_path = root / "docs" / "results.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Rendered {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
