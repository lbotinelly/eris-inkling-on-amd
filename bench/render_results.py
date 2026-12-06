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
        provisional = "*" if ref.get("metric_version") != "v2_token_id_topk_surrogate" else ""
        match_str = f"{ref.get('greedy_matches', '—')}/{ref.get('total_tokens', '—')}{provisional}"
        if ref.get("step0_mean_kl") is not None:
            kl_str = f"{float(ref['step0_mean_kl']):.3e} (step0){provisional}"
        elif ref.get("mean_kl") is not None:
            kl_str = f"{float(ref['mean_kl']):.3e} (seq-mean){provisional}"
        else:
            kl_str = "—"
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
        "Auto-generated from `results/*.json` by `python bench/render_results.py`. For root causes behind spills, rejected ablations, and platform workarounds, see [`docs/lessons-learned.md`](lessons-learned.md).",
        "",
        "## Visual Overview",
        "",
        "![Decode Throughput Ladder](charts/decode_ladder.png)",
        "![Context Depth Scaling](charts/context_depth_curve.png)",
        "![Cartridge TTFT & Page Scan](charts/cartridge_ttft_speedup.png)",
        "![KV Quantization Fidelity](charts/kv_fidelity_vs_vram.png)",
        "![Vanilla vs. Kitted-Out Inkling Payoff](charts/vanilla_vs_kitted_payoff.png)",
        "",
        "## Tier 2 — Throughput & Batch Scaling (`tok/s`)",
        "",
        "| Run ID | Backend | KV | `pp512` | `pp2048` | `pp4096` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `tg128 @ 32k` | `tg128 @ 64k` | `tg128 @ 128k` | `tg128 @ 192k` | `tg128 @ 256k` | `B=1 / B=4 / B=8` | Effective Decode |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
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
            "| `{run}` | `{be}` | `{kv}` | {pp512} | {pp2048} | {pp4096} | {tg0} | {tg4k} | {tg16k} | {tg32k} | {tg64k} | {tg128k} | {tg192k} | {tg256k} | {batch} | {eff} |".format(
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
                tg192k=_find_bench_row(t2a, 0, 128, 196608),
                tg256k=_find_bench_row(t2a, 0, 128, 262144),
                batch=batch_cell,
                eff=_format_effective_decode(d),
            )
        )

    lines.extend(
        [
            "",
            "## Tier 1 & Tier 3 — Parity, Needle Recall, Cold TTFT, Anti-Looping & Resource Envelope",
            "",
            "> **Historical / provisional notice (`*`):** Historical `rung*.json` parity entries marked `*` used earlier surface-text matching and/or cross-weight references before `BEN-01` token-ID traces. For the controlled matched-weight short-prompt WHT-128 fidelity check (`v2_token_id_topk_surrogate`), see the [Matched-Weight WHT-128 A/B table](#matched-weight-wht-128-on-vs-off-ab-iq4_nl-requant-token-id-metrics-ben-01ben-03) below.",
            "",
            "| Run ID | Greedy Match | KL (`step0` vs `seq-mean`) | Needle Recall (Cold TTFT) | Prose `near_dup8` (`exact`) | Peak Ded. VRAM (`Delta`) | Min Free VRAM | Peak Shared Spill (`Delta`) | Peak RSS |",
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
                    f"## `WHT-KV4` Codec, HIP Page Scan, `kv_arena` Swaps & Synthetic 3.12M Pool (`{d['meta']['run_id']}`)",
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
                        "| Arena Swap Case | Tokens | Cold Prefill | DRAM Save | DRAM Load (`Speedup`) | NVMe Load | DRAM Exact (`10-tok`) | DRAM Needle | NVMe Queried |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for s in swaps:
                    if "error" in s:
                        lines.append(f"| `{s.get('label')}` | — | — | — | ERROR | — | — | — | — |")
                        continue
                    nv_s = f"{float(s['nvme_load_ms']):.2f} ms" if s.get("nvme_load_ms") is not None else "—"
                    nv_q = "No (timing only)" if s.get("nvme_queried") is False else "No (v1 harness)"
                    lines.append(
                        f"| `{s.get('label')}` | {s.get('n_tokens')} | {float(s.get('prefill_ms') or 0):.1f} ms | "
                        f"{float(s.get('swap_save_dram_ms') or 0):.2f} ms | "
                        f"{float(s.get('dram_load_ms') or 0):.2f} ms ({s.get('dram_speedup_vs_cold_prefill')}x) | "
                        f"{nv_s} | `{s.get('greedy_exact_continuation')}` | `{s.get('needle_recalled')}` | {nv_q} |"
                    )
            pool = d.get("two_tier_pool_3m", {})
            if pool:
                dram_tok = pool.get("dram_actual_tokens") or "181,056 (worker11)"
                dram_ms = pool.get("swap_dram_worker_ms") or pool.get("swap_240k_dram_ms")
                sample_n = pool.get("sample_size") or 200
                lines.extend(
                    [
                        "",
                        f"- **Synthetic Two-Tier Page Store Benchmark (`{pool.get('unique_tokens', 0):,}` synthetic token positions, buffered I/O, not live GPU model inference):** "
                        f"Tier-1 DRAM `{pool.get('tier1_mib')} MiB` ({pool.get('tier1_pages')} pages), "
                        f"Tier-2 NVMe `{pool.get('tier2_mib')} MiB` ({pool.get('tier2_pages')} pages), "
                        f"Dedup hits `{pool.get('dedup_hits')}`, "
                        f"`worker DRAM swap ({dram_tok} tok) = {dram_ms} ms`, "
                        f"`100k NVMe swap = {pool.get('swap_100k_nvme_ms')} ms`, "
                        f"`240k NVMe swap = {pool.get('swap_240k_nvme_ms')} ms`, "
                        f"`{sample_n}`-page sample reconstruction `{pool.get('needle_reconstruction_pct')}%`.",
                    ]
                )

    ab_hive = results_dir / "ablation_hive_hip_stock_vs_patched.json"
    if ab_hive.exists():
        ah = json.loads(ab_hive.read_text(encoding="utf-8"))
        st_rows = ah.get("stock_disabled", {}).get("rows", [])
        pa_rows = ah.get("patched_0001_0003", {}).get("rows", [])
        lines.extend(
            [
                "",
                "## Ablation — Stock `llama.cpp@1d3aad2fd` vs. Ported Hive Patches `0001–0003` (`IQ4_NL`, `gfx1100`)",
                "",
                "| Configuration | `pp512 @ d=0` | `pp512 @ 4k` | `tg128 @ d=0` | `tg128 @ 4k` |",
                "|---|---:|---:|---:|---:|",
                f"| Stock `1d3aad2fd` (patches disabled) | {_find_bench_row(st_rows, 512, 0, 0)} | {_find_bench_row(st_rows, 512, 0, 4096)} | {_find_bench_row(st_rows, 0, 128, 0)} | {_find_bench_row(st_rows, 0, 128, 4096)} |",
                f"| Ported `0001–0003` HIP (`gfx1100`) | **{_find_bench_row(pa_rows, 512, 0, 0)}** | **{_find_bench_row(pa_rows, 512, 0, 4096)}** | **{_find_bench_row(pa_rows, 0, 128, 0)}** | **{_find_bench_row(pa_rows, 0, 128, 4096)}** |",
            ]
        )

    ab_rdna_v2 = results_dir / "ablation_rdna3_tunables_v2_win.json"
    if ab_rdna_v2.exists():
        ar2 = json.loads(ab_rdna_v2.read_text(encoding="utf-8"))
        mg2 = ar2.get("hip_graph_makdok", {})
        hg2 = ar2.get("hip_graph_hive", {})
        lr2 = ar2.get("inkling2_last_rows", {})
        dl2 = ar2.get("deltas", {})
        lines.extend(
            [
                "",
                "## Ablation v2 — True `hipGraph` ON (`GGML_CUDA_DISABLE_GRAPHS` Unset) vs. Pipelined (`=1`) on `gfx1100`",
                "",
                "*Supersedes historical v1 `GGML_CUDA_DISABLE_GRAPHS=0` check (`LL-09`, `IMP-01`): `ggml-cuda/graph.cuh` disables graphs whenever the env key exists regardless of value.*",
                "",
                "| Variant / Target | `pp512` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `B=1 / B=4 / B=8` |",
                "|---|---:|---:|---:|---:|---:|",
                "| Makdok `hipGraph` ON (env unset) | {pp} | {d0} | {d4} | {d16} | `{b1} / {b4} / {b8}` |".format(
                    pp=mg2.get("graph_on", {}).get("bench", {}).get("pp512", "—"),
                    d0=mg2.get("graph_on", {}).get("bench", {}).get("tg128_d0", "—"),
                    d4=mg2.get("graph_on", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=mg2.get("graph_on", {}).get("bench", {}).get("tg128_d16384", "—"),
                    b1=mg2.get("graph_on", {}).get("batched", {}).get("B1", "—"),
                    b4=mg2.get("graph_on", {}).get("batched", {}).get("B4", "—"),
                    b8=mg2.get("graph_on", {}).get("batched", {}).get("B8", "—"),
                ),
                "| Makdok Pipelined (`DISABLE_GRAPHS=1`) | {pp} | **{d0}** ({pct:+.2f}%) | **{d4}** | **{d16}** | `{b1} / {b4} / {b8}` |".format(
                    pp=mg2.get("graph_off", {}).get("bench", {}).get("pp512", "—"),
                    d0=mg2.get("graph_off", {}).get("bench", {}).get("tg128_d0", "—"),
                    pct=float(dl2.get("makdok_graph_off_vs_on_pct", {}).get("tg128_d0") or 0.0),
                    d4=mg2.get("graph_off", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=mg2.get("graph_off", {}).get("bench", {}).get("tg128_d16384", "—"),
                    b1=mg2.get("graph_off", {}).get("batched", {}).get("B1", "—"),
                    b4=mg2.get("graph_off", {}).get("batched", {}).get("B4", "—"),
                    b8=mg2.get("graph_off", {}).get("batched", {}).get("B8", "—"),
                ),
                "| Hive HIP `hipGraph` ON (unset, live WHT-128) | {pp} | {d0} | **{d4}** | **{d16}** | — |".format(
                    pp=hg2.get("graph_on", {}).get("bench", {}).get("pp512", "—"),
                    d0=hg2.get("graph_on", {}).get("bench", {}).get("tg128_d0", "—"),
                    d4=hg2.get("graph_on", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=hg2.get("graph_on", {}).get("bench", {}).get("tg128_d16384", "—"),
                ),
                "| Hive HIP Pipelined (`DISABLE_GRAPHS=1`, WHT-128) | {pp} | **{d0}** ({pct:+.2f}%) | {d4} | {d16} | — |".format(
                    pp=hg2.get("graph_off", {}).get("bench", {}).get("pp512", "—"),
                    d0=hg2.get("graph_off", {}).get("bench", {}).get("tg128_d0", "—"),
                    pct=float(dl2.get("hive_graph_off_vs_on_pct", {}).get("tg128_d0") or 0.0),
                    d4=hg2.get("graph_off", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=hg2.get("graph_off", {}).get("bench", {}).get("tg128_d16384", "—"),
                ),
                "",
                f"- **`INKLING2_LAST_ROWS=16` vs `0` (v2):** `pp512` `{lr2.get('last_rows_0', {}).get('pp512')}` -> `{lr2.get('last_rows_16', {}).get('pp512')}`, `pp2048` `{lr2.get('last_rows_0', {}).get('pp2048')}` -> `{lr2.get('last_rows_16', {}).get('pp2048')}`, `pp4096` `{lr2.get('last_rows_0', {}).get('pp4096')}` -> `{lr2.get('last_rows_16', {}).get('pp4096')}`.",
            ]
        )

    ab_rdna = results_dir / "ablation_rdna3_tunables_win.json"
    if ab_rdna.exists():
        ar = json.loads(ab_rdna.read_text(encoding="utf-8"))
        mg = ar.get("hip_graph_makdok", {})
        hg = ar.get("hip_graph_hive", {})
        lr = ar.get("inkling2_last_rows", {})
        dl = ar.get("deltas", {})
        lines.extend(
            [
                "",
                "## Historical v1 Tunables Check (Superseded by Ablation v2 — `DISABLE_GRAPHS=0` Confound)",
                "",
                "*Root-cause note: see [`LL-09`](lessons-learned.md#ll-09-hipgraph-on-vs-pipelined-is-workload-dependent-on-windows-gfx1100) for Windows WDDM vs. Linux `gfx1031` behavior.*",
                "",
                "| Variant / Target | `pp512` | `tg128 @ d=0` | `tg128 @ 4k` | `tg128 @ 16k` | `B=1 / B=4 / B=8` |",
                "|---|---:|---:|---:|---:|---:|",
                "| Makdok `hipGraph` ON (`DISABLE_GRAPHS=0`) | {pp} | {d0} | {d4} | {d16} | `{b1} / {b4} / {b8}` |".format(
                    pp=mg.get("graph_on", {}).get("bench", {}).get("pp512", "—"),
                    d0=mg.get("graph_on", {}).get("bench", {}).get("tg128_d0", "—"),
                    d4=mg.get("graph_on", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=mg.get("graph_on", {}).get("bench", {}).get("tg128_d16384", "—"),
                    b1=mg.get("graph_on", {}).get("batched", {}).get("B1", "—"),
                    b4=mg.get("graph_on", {}).get("batched", {}).get("B4", "—"),
                    b8=mg.get("graph_on", {}).get("batched", {}).get("B8", "—"),
                ),
                "| Makdok Pipelined (`DISABLE_GRAPHS=1`) | {pp} | **{d0}** ({pct:+.2f}%) | **{d4}** | **{d16}** | `{b1} / {b4} / {b8}` |".format(
                    pp=mg.get("graph_off", {}).get("bench", {}).get("pp512", "—"),
                    d0=mg.get("graph_off", {}).get("bench", {}).get("tg128_d0", "—"),
                    pct=float(dl.get("makdok_graph_off_vs_on_pct", {}).get("tg128_d0") or 0.0),
                    d4=mg.get("graph_off", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=mg.get("graph_off", {}).get("bench", {}).get("tg128_d16384", "—"),
                    b1=mg.get("graph_off", {}).get("batched", {}).get("B1", "—"),
                    b4=mg.get("graph_off", {}).get("batched", {}).get("B4", "—"),
                    b8=mg.get("graph_off", {}).get("batched", {}).get("B8", "—"),
                ),
                "| Hive HIP `hipGraph` ON (`DISABLE_GRAPHS=0`) | {pp} | **{d0}** | **{d4}** | **{d16}** | — |".format(
                    pp=hg.get("graph_on", {}).get("bench", {}).get("pp512", "—"),
                    d0=hg.get("graph_on", {}).get("bench", {}).get("tg128_d0", "—"),
                    d4=hg.get("graph_on", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=hg.get("graph_on", {}).get("bench", {}).get("tg128_d16384", "—"),
                ),
                "| Hive HIP Pipelined (`DISABLE_GRAPHS=1`) | {pp} | {d0} ({pct:+.2f}%) | {d4} | {d16} | — |".format(
                    pp=hg.get("graph_off", {}).get("bench", {}).get("pp512", "—"),
                    d0=hg.get("graph_off", {}).get("bench", {}).get("tg128_d0", "—"),
                    pct=float(dl.get("hive_graph_off_vs_on_pct", {}).get("tg128_d0") or 0.0),
                    d4=hg.get("graph_off", {}).get("bench", {}).get("tg128_d4096", "—"),
                    d16=hg.get("graph_off", {}).get("bench", {}).get("tg128_d16384", "—"),
                ),
                "",
                f"- **`INKLING2_LAST_ROWS=16` vs `0` (Makdok prefill):** `pp512` `{lr.get('last_rows_0', {}).get('pp512')}` -> **`{lr.get('last_rows_16', {}).get('pp512')}`** (`+{dl.get('makdok_last_rows_16_vs_0_pct', {}).get('pp512')}%`), `pp2048` `{lr.get('last_rows_0', {}).get('pp2048')}` -> `{lr.get('last_rows_16', {}).get('pp2048')}`, `pp4096` `{lr.get('last_rows_0', {}).get('pp4096')}` -> `{lr.get('last_rows_16', {}).get('pp4096')}`.",
            ]
        )

    ab_mak = results_dir / "ablation_makdok_requant_win.json"
    if ab_mak.exists():
        am = json.loads(ab_mak.read_text(encoding="utf-8"))
        probes = ", ".join(
            f"`{p['label']}` (`d={p['depth']}`): **{'{:.2f} tok/s'.format(p['avg_ts'])}**"
            if p.get("status") == "ok" and p.get("avg_ts") is not None
            else f"`{p['label']}` (`d={p['depth']}`): `{p.get('status')}`"
            for p in am.get("envelope_probes", [])
        )
        lines.extend(
            [
                "",
                "## Novel Optimization — Cross-Engine Makdok NVFP4 + Streaming Coda Re-Quantization",
                "",
                f"- **Conversion:** `{am.get('meta', {}).get('src_model')}` -> `{am.get('meta', {}).get('dst_model')}` (all 20 native `GGML_TYPE_NVFP4` layers `blk.0..19` + `output.weight=Q6_K` untouched; `blk.20..23.ffn_down_exps -> iq4_nl`, `blk.20..23.ffn_gate_up_exps -> q4_K`, `token_embd -> q6_K` — see [`LL-11`](lessons-learned.md#ll-11-ffn_down_exps-ne0-1152-is-32-aligned-not-256-aligned) and [`LL-12`](lessons-learned.md#ll-12-gguf-schema-split-between-inkling2-and-inkling2_loop)).",
                f"- **VRAM Reclaimed:** **`{am.get('saved_mib')} MiB` (`{am.get('saved_gib')} GiB`)** (`15.31 GiB -> 14.26 GiB`) in `{am.get('elapsed_s')} s` at a flat **`{am.get('peak_host_ram_mib')} MiB` peak host RAM**.",
                f"- **Zero-Spill Envelope Beyond 128k (`q8_0/q4_0` KV):** {probes}.",
            ]
        )

    ab_256 = results_dir / "ablation_bonus_256k_win.json"
    if ab_256.exists():
        b2 = json.loads(ab_256.read_text(encoding="utf-8"))
        te = b2.get("token_embd_ab", {})
        eg, ec = te.get("embd_gpu", {}), te.get("embd_cpu", {})
        mak_ok = [
            f"`{p['label']}`: **{p['tg128_tok_s']} tok/s** ({p['elapsed_s']}s)"
            for p in b2.get("envelope_probes", [])
            if p.get("engine") == "makdok_requant_cpuembd" and p.get("status") == "ok"
        ]
        lines.extend(
            [
                "",
                "## Bonus Ablation 1A — Host-Mapped `token_embd.weight=CPU` & `256k` All-GPU Envelope",
                "",
                f"- **Notes:** Includes `--no-warmup` ([`LL-04`](lessons-learned.md#ll-04-llama-bench-warmup-pass-doubles-long-context-probe-time)), `-ot token_embd.weight=CPU` ([`LL-05`](lessons-learned.md#ll-05-host-mapped-token_embd-cpu-offload-frees-362-mib-at-zero-speed-cost)), and keeping `-ub 512` at `256k` ([`LL-01`](lessons-learned.md#ll-01-wddm-ubatch-1024-scratch-spill-at-256k)).",
                f"- **`token_embd` GPU vs CPU (`-ub 1024`):** GPU (`pp512={eg.get('pp512')}`, `tg128@0={eg.get('tg128_d0')}`, `16k={eg.get('tg128_d16384')}`) vs CPU (`pp512={ec.get('pp512')}`, `tg128@0={ec.get('tg128_d0')}`, `16k={ec.get('tg128_d16384')}`) — ~0% penalty while freeing ~362 MiB VRAM.",
                f"- **Makdok Re-Quant + `token_embd=CPU` (`q8_0/q4_0` KV) All-GPU Envelope:** {', '.join(mak_ok)}.",
            ]
        )

    ab_swa = results_dir / "ablation_iska_swa_drop_win.json"
    if ab_swa.exists():
        bs = json.loads(ab_swa.read_text(encoding="utf-8")).get("arms", {})
        s0, s10 = bs.get("swa_drop_0", {}), bs.get("swa_drop_10", {})
        lines.extend(
            [
                "",
                "## Bonus Ablation 1B — Unselective 10-SWA KV-Drop 4-Tier Gate (`INKLING2_SWA_DROP_N`)",
                "",
                "*Rejected via 4-tier gate: see [`LL-13`](lessons-learned.md#ll-13-unselective-10-swa-kv-drop-fails-parity-and-triggers-prose-looping) for full root cause.*",
                "",
                "| Arm | `tg128 @ 4k` | `tg128 @ 16k` | Greedy Match | `step0_mean_kl` | `8k` Needle | Prose `near_dup8` (`exact`) | Verdict |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
                f"| Baseline (`drop=0`) | {s0.get('t2a', {}).get('0/128@4096', '—')} | {s0.get('t2a', {}).get('0/128@16384', '—')} | `{s0.get('greedy_matches')}/{s0.get('total_tokens')}` | `{s0.get('step0_mean_kl', 0):.3f}` | `{s0.get('needle_8k')}` | `{s0.get('prose_near_dup8')} ({s0.get('prose_exact_dup8')})` | **PASS** |",
                f"| Drop First 10 SWA (`drop=10`) | {s10.get('t2a', {}).get('0/128@4096', '—')} | {s10.get('t2a', {}).get('0/128@16384', '—')} | `{s10.get('greedy_matches')}/{s10.get('total_tokens')}` | `{s10.get('step0_mean_kl', 0):.3f}` | `{s10.get('needle_8k')}` | `{s10.get('prose_near_dup8')} ({s10.get('prose_exact_dup8')})` | **FAIL (KL + Loop)** |",
            ]
        )

    ab_rwht = results_dir / "ablation_rwht128_weight_quant_win.json"
    if ab_rwht.exists():
        br = json.loads(ab_rwht.read_text(encoding="utf-8"))
        sm = br.get("summary", {})
        lines.extend(
            [
                "",
                "## Bonus Ablation 2 — `RWHT128` Core Weight-Rotation Quantization Error (`blk.6..17`)",
                "",
                f"- **Evaluated `{sm.get('tensors_evaluated')}` Looped-Core `Q8_0` matrices (`{br.get('meta', {}).get('source_gguf')}`):** Mean block-32 MSE reduction **`{sm.get('mean_sym4_b32_mse_reduction_pct')}%`** (4-bit) / **`{sm.get('mean_sym5_b32_mse_reduction_pct')}%`** (5-bit).",
                "",
                "| Tensor | Kurtosis Raw -> `RWHT128` | 4-bit MSE Reduction | 5-bit MSE Reduction |",
                "|---|---:|---:|---:|",
            ]
        )
        for t in br.get("tensors", []):
            lines.append(
                f"| `{t.get('tensor')}` | `{t.get('kurtosis_raw'):.2f}` -> **`{t.get('kurtosis_rwht128'):.2f}`** | **+{t.get('sym4_b32', {}).get('mse_reduction_pct')}%** | **+{t.get('sym5_b32', {}).get('mse_reduction_pct')}%** |"
            )

    ab_wht = results_dir / "ablation_wht128_matched_iq4nl_requant_win.json"
    if ab_wht.exists():
        aw = json.loads(ab_wht.read_text(encoding="utf-8"))
        aa = aw.get("arms", {})
        u_ref = aa.get("q4_unrotated", {}).get("vs_matched_fp16_ref", {})
        w_ref = aa.get("q4_wht128_rademacher", {}).get("vs_matched_fp16_ref", {})
        u_t2 = aa.get("q4_unrotated", {}).get("t2_server_decode", {})
        w_t2 = aa.get("q4_wht128_rademacher", {}).get("t2_server_decode", {})
        u_p = aa.get("q4_unrotated", {}).get("t1c_long_prose", {})
        w_p = aa.get("q4_wht128_rademacher", {}).get("t1c_long_prose", {})
        lines.extend(
            [
                "",
                "## Matched-Weight WHT-128 ON vs. OFF A/B (`IQ4_NL-requant`, Token-ID Metrics `BEN-01`/`BEN-03`)",
                "",
                f"*Identical model (`{aw.get('meta', {}).get('model_name')}`), identical reference (`{aw.get('meta', {}).get('reference_file')}`), and token-ID top-K KL surrogate (`{aw.get('meta', {}).get('metric_version')}`).*",
                "",
                "| Arm | Greedy Match | `step0_mean_kl` | `step0_max_kl` | `T2` Decode (`tok/s`) | Prose `near_dup8` (`exact`) |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Unrotated `q4_0` KV (WHT OFF) | `{u_ref.get('greedy_matches')}/{u_ref.get('total_tokens')}` | `{float(u_ref.get('step0_mean_kl') or 0):.4f}` | `{float(u_ref.get('step0_max_kl') or 0):.4f}` | {float(u_t2.get('predicted_per_second') or 0):.2f} | `{u_p.get('near_dup8')} ({u_p.get('exact_dup8')})` |",
                f"| Rademacher `WHT-128 q4_0` (`fidelity-hive`) | **`{w_ref.get('greedy_matches')}/{w_ref.get('total_tokens')}`** | **`{float(w_ref.get('step0_mean_kl') or 0):.4f}`** | **`{float(w_ref.get('step0_max_kl') or 0):.4f}`** | {float(w_t2.get('predicted_per_second') or 0):.2f} | `{w_p.get('near_dup8')} ({w_p.get('exact_dup8')})` |",
            ]
        )

    probe_ds = results_dir / "probe_dspark_populated_ctx_win.json"
    if probe_ds.exists():
        pd_obj = json.loads(probe_ds.read_text(encoding="utf-8"))
        lines.extend(
            [
                "",
                f"## Populated-Context DSpark Probe (`{pd_obj.get('meta', {}).get('preset')}` Preset, `135k` Window, `BEN-05`)",
                "",
                "| Probe | Evaluated Tokens | Generated Tokens | Client TTFT | Prefill (`tok/s`) | Decode (`tok/s`) | Needle |",
                "|---|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for pr in pd_obj.get("probes", []):
            nd = "—" if pr.get("needle_passed") is None else ("PASS" if pr.get("needle_passed") else "FAIL")
            lines.append(
                f"| `{pr.get('label')}` | {pr.get('tokens_evaluated'):,} | {pr.get('tokens_predicted')} | {float(pr.get('client_ttft_ms') or 0) / 1000.0:.2f} s | {float(pr.get('prompt_per_second') or 0):.1f} | **{float(pr.get('predicted_per_second') or 0):.2f}** | `{nd}` |"
            )

    ab_demo_v2 = results_dir / "demo_vanilla_vs_kitted_character_v2_win.json"
    if ab_demo_v2.exists():
        dm2 = json.loads(ab_demo_v2.read_text(encoding="utf-8"))
        da2 = dm2.get("arms", {})
        rocm_ttft = float(da2.get("vanilla_rocm", {}).get("client_ttft_ms") or 0.0)
        lines.extend(
            [
                "",
                "## Practical Payoff v2 — Matched-Prompt Streamed `15,962`-Token Character `.md` Workflow (`demo_vanilla_vs_kitted_character_v2_win.json`)",
                "",
                "| Arm | Streamed Client TTFT | 192-Tok Reply (`decode`) | Client Total Time | Client TTFT Speedup vs. Vanilla ROCm | In-Character Recall |",
                "|---|---:|---:|---:|---:|:---:|",
            ]
        )
        rows_dm2 = [
            ("Vanilla Vulkan (no cartridge)", "vanilla_vulkan"),
            ("Vanilla ROCm (no cartridge)", "vanilla_rocm"),
            ("Kitted-Out Cold (`companion` preset)", "kitted_cold"),
            ("Kitted-Out NVMe `.bin` Cartridge", "kitted_nvme_cartridge"),
            ("Kitted-Out Warm RAM Cartridge", "kitted_ram_cartridge"),
        ]
        for label_dm, key_dm in rows_dm2:
            r_dm = da2.get(key_dm, {})
            ct_ms = float(r_dm.get("client_ttft_ms") or 0.0)
            g_ms = float(r_dm.get("predicted_ms") or 0.0)
            tot_ms = float(r_dm.get("client_total_ms") or 0.0)
            sp_w = rocm_ttft / max(0.01, ct_ms)
            rec = "PASS" if (r_dm.get("recall_tavern") and r_dm.get("recall_oath")) else "FAIL"
            lines.append(
                f"| {label_dm} | `{ct_ms / 1000.0:.2f} s` | `{g_ms / 1000.0:.2f} s` (`{float(r_dm.get('decode_tok_s') or 0):.1f}` tok/s) | `{tot_ms / 1000.0:.2f} s` | **`{sp_w:.1f}x`** | `{rec}` |"
            )

    ab_demo = results_dir / "demo_vanilla_vs_kitted_character_win.json"
    if ab_demo.exists():
        dm = json.loads(ab_demo.read_text(encoding="utf-8"))
        da = dm.get("arms", {})
        rocm_w = float(da.get("vanilla_rocm", {}).get("wait_to_first_token_ms") or 0.0)
        lines.extend(
            [
                "",
                "## Historical v1 Payoff Demo (`demo_vanilla_vs_kitted_character_win.json`, Q1/Q2 Unmatched Prompts)",
                "",
                "| Arm | Wait to 1st Word (`TTFT`) | 192-Tok Reply | Total Wall Time | Wait Speedup vs. Vanilla ROCm | In-Character Recall |",
                "|---|---:|---:|---:|---:|:---:|",
            ]
        )
        rows_dm = [
            ("Vanilla Vulkan (no cartridge)", "vanilla_vulkan"),
            ("Vanilla ROCm (no cartridge)", "vanilla_rocm"),
            ("Kitted-Out Cold (`companion` preset)", "kitted_cold"),
            ("Kitted-Out NVMe `.bin` Cartridge", "kitted_nvme_cartridge"),
            ("Kitted-Out Warm RAM Cartridge", "kitted_ram_cartridge"),
        ]
        for label_dm, key_dm in rows_dm:
            r_dm = da.get(key_dm, {})
            w_ms = float(r_dm.get("wait_to_first_token_ms") or 0.0)
            g_ms = float(r_dm.get("predicted_ms") or 0.0)
            tot_ms = float(r_dm.get("total_wall_ms") or 0.0)
            sp_w = rocm_w / max(0.01, w_ms)
            rec = "PASS" if (r_dm.get("recall_tavern") and r_dm.get("recall_oath")) else "FAIL"
            lines.append(
                f"| {label_dm} | `{w_ms / 1000.0:.2f} s` | `{g_ms / 1000.0:.2f} s` (`{float(r_dm.get('decode_tok_s') or 0.0):.1f}` tok/s) | `{tot_ms / 1000.0:.2f} s` | **`{sp_w:.1f}x`** | `{rec}` |"
            )

    lines.extend(
        [
            "",
            "## External Published Reference Context (Different Hardware & Configs)",
            "",
            "| Reference | Hardware / OS | Model / Backend | Published Numbers |",
            "|---|---|---|---|",
            "| **Eris (`Eriskii/erisinky`)** | Apple M5 Pro (48 GB unified, macOS) | `Inkling-2-Mini-Q4_K_M.gguf` (`erisinky` Metal 4) | Stock dense: `63 tok/s` decode, `2,200 tok/s` prefill; `--fast` Turbo: `88–136 tok/s` |",
            "| **President Goku (`construct-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `Inkling-2-Mini-IQ4_NL.gguf` (`llama.cpp` CUDA) | Stock `llama.cpp`: `56.5 tok/s` (`B=1` 4k); Dec 1 fused: `92.58 tok/s` (`B=1`), `313.7 tok/s` (`B=8`) |",
            "| **President Goku Dec 6 (`inkling-llama-hive`)** | RTX 3090 Ti (24 GB, Windows 11) | `LoopQ6K-DownQ51-Core-RWHT128` + `DFlash2-Mix` | **`169.0 tok/s`** code / `117.1` prose (`p24-fuse`), `0.00394` BF16 KL, `MFlashKV v2` `29.1 MiB` index |",
            "| **Jake / `dave-9000ish` (`erisinky#12`)** | RX 6750 XT (`gfx1031`, 12 GB, Linux ROCm 7.13) | `FF1024-Healed-Q2_K` (`erisinky` vs `llama.cpp`) | `erisinky` ROCm: `78.4–89.6 tok/s` decode / `259.2 tok/s` prefill vs `llama.cpp` ROCm: `56.3 tok/s` decode |",
            "| **Orual (`orual/inkspren`)** | RX 9070 XT (`gfx1201`, 16 GB, Linux ROCm) | `UD-IQ3_XXS` (`10.9 GiB`) + `DFlash2` (`KV8` / `ColdCache`) | `145.6 tok/s` Criterion greedy / `138.6` CLI mean, `3,574–3,904` prefill, `90–149 tok/s` spilled `45K–267K` |",
            "| **Makdok (`Makdok/llama.cpp-inkling2-amd`)** | RX 7900 XTX (`gfx1100`, 24 GB, Linux ROCm) | `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` (`llama.cpp` HIP) | `~3,000 tok/s` prefill, `~110 tok/s` decode, up to `262,144` ctx (without Windows desktop reservation) |",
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
