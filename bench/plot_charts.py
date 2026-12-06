"""Generate publication-grade comparison charts in docs/charts/*.png from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "docs" / "charts"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _bench_ts(doc: dict[str, Any], n_prompt: int, n_gen: int, n_depth: int) -> float | None:
    for r in doc.get("tier2_throughput", {}).get("t2a_llama_bench", []):
        if r.get("n_prompt") == n_prompt and r.get("n_gen") == n_gen and r.get("n_depth") == n_depth:
            if r.get("avg_ts") is not None:
                return float(r["avg_ts"])
    return None


def _batch_ts(doc: dict[str, Any], pl: int) -> float | None:
    for r in doc.get("tier2_throughput", {}).get("t2b_batched_bench", []):
        if (r.get("pl") or r.get("n_parallel") or r.get("npl")) == pl:
            if r.get("speed_tg") is not None:
                return float(r["speed_tg"])
    return None


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": "#0F172A",
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "font.family": "DejaVu Sans",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def plot_decode_ladder() -> Path:
    r0v = _load("rung0_vanilla_llama_vulkan_win.json")
    r0r = _load("rung0_vanilla_llama_rocm_win.json")
    r05a = _load("rung0_5a_llama_rocm_q4kv_win.json")
    r05b = _load("rung0_5b_llama_rocm_dspark_win.json")
    r1d = _load("rung1d_erisinky_hip_slow_vram18_win.json")
    r2a = _load("rung2a_makdok_hip_f16kv_win.json")
    r2b = _load("rung2b_makdok_hip_q8k_q4v_win.json")
    r2c = _load("rung2c_makdok_hip_dspark_win.json")
    r3a = _load("rung3a_hive_hip_0001_0003_f16kv_win.json")
    r4a = _load("rung4a_hive_hip_requant_win.json")
    r5a = _load("rung5a_hybrid_makdok_requant_131k_win.json")
    r5b = _load("rung5b_hybrid_makdok_requant_dspark_131k_win.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(left=0.175, right=0.97, top=0.84, bottom=0.13, wspace=0.40)

    # Left: Our Measured RX 7900 XTX Optimization Ladder (single-stream vs batched B=8)
    labels = [
        "Rung 1d: erisinky HIP\n(Q4_K_M, engine bench)",
        "Rung 3a: Hive HIP 0001-0003\n(IQ4_NL, f16 KV)",
        "Rung 4a: Hive HIP Requant\n(WHT-128 q4_0, 131k fit)",
        "Rung 0b: Vanilla Vulkan\n(Q4_K_M, f16 KV)",
        "Rung 0.5a: Vanilla ROCm\n(Q4_K_M, q4_0 KV)",
        "Rung 0a: Vanilla ROCm\n(Q4_K_M, f16 KV)",
        "Rung 2b: Makdok HIP\n(NVFP4-UD, q8/q4 KV)",
        "Rung 5a: Hybrid Requant\n(NVFP4+Coda, 160k fit)",
        "Rung 2a: Makdok HIP\n(NVFP4-UD, f16 KV)",
    ]
    b1_vals = [
        r1d["tier2_throughput"]["t2_engine_bench"]["decode_tok_s"],
        _bench_ts(r3a, 0, 128, 0) or 0.0,
        _bench_ts(r4a, 0, 128, 0) or 0.0,
        _bench_ts(r0v, 0, 128, 0) or 0.0,
        _bench_ts(r05a, 0, 128, 0) or 0.0,
        _bench_ts(r0r, 0, 128, 0) or 0.0,
        _bench_ts(r2b, 0, 128, 0) or 0.0,
        _bench_ts(r5a, 0, 128, 0) or 0.0,
        _bench_ts(r2a, 0, 128, 0) or 0.0,
    ]
    b8_vals = [
        0.0,
        _batch_ts(r3a, 8) or 0.0,
        _batch_ts(r4a, 8) or 0.0,
        _batch_ts(r0v, 8) or 0.0,
        _batch_ts(r05a, 8) or 0.0,
        _batch_ts(r0r, 8) or 0.0,
        _batch_ts(r2b, 8) or 0.0,
        _batch_ts(r5a, 8) or 0.0,
        _batch_ts(r2a, 8) or 0.0,
    ]

    y = np.arange(len(labels))
    h = 0.36
    bars_b1 = ax1.barh(y - h / 2, b1_vals, height=h, color="#0284C7", label="Single-stream (B=1 / tg128 @ d=0)")
    bars_b8 = ax1.barh(y + h / 2, b8_vals, height=h, color="#0F766E", label="Batched aggregate (B=8)")

    for bar, v in zip(bars_b1, b1_vals):
        if v > 0:
            ax1.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0369A1")
    for bar, v in zip(bars_b8, b8_vals):
        if v > 0:
            ax1.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F766E")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 445)
    ax1.set_xlabel("Tokens / sec (tok/s)")
    ax1.set_title("Local RX 7900 XTX (gfx1100, Windows 11): B=1 & B=8 Ladder")
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    # Right: Speculative Server Decode + External Published References
    ext_labels = [
        "Goku Vanilla CUDA\n(RTX 3090 Ti, IQ4_NL)*",
        "Jake PR#10 ROCm\n(RX 6750 XT, Q2_K Linux)*",
        "Goku Patched CUDA\n(RTX 3090 Ti, IQ4_NL)*",
        "Makdok Linux Ref\n(RX 7900 XTX, ~110 typ)*",
        "Eris Turbo Metal\n(Apple M5 Pro, speculative)*",
        "Orual inkspren ROCm\n(RX 9070 XT, IQ3 Linux)*",
        "Goku Dec 6 LoopQ6K+DFlash2\n(RTX 3090 Ti, 17.74 GiB)*",
        "OUR Rung 0.5b: ROCm+DSpark\n(61-tok prompt, 65k win)",
        "OUR Rung 5b: Hybrid+DSpark\n(61-tok prompt, 135k win)",
        "OUR Rung 2c: Makdok+DSpark\n(61-tok prompt, 65k win)",
        "Goku B=8 CUDA\n(RTX 3090 Ti, IQ4_NL)*",
        "OUR Rung 5a: B=8 Hybrid\n(RX 7900 XTX, 160k fit)",
    ]
    ext_vals = [
        56.5,
        89.56,
        92.58,
        110.0,
        136.0,
        138.62,
        169.0,
        float(r05b["tier2_throughput"]["t2_server_decode"]["predicted_per_second"]),
        float(r5b["tier2_throughput"]["t2_server_decode"]["predicted_per_second"]),
        float(r2c["tier2_throughput"]["t2_server_decode"]["predicted_per_second"]),
        313.7,
        float(_batch_ts(r5a, 8) or 0.0),
    ]
    is_ours = [False, False, False, False, False, False, False, True, True, True, False, True]
    colors = ["#2563EB" if o else "#94A3B8" for o in is_ours]
    y2 = np.arange(len(ext_labels))
    bars2 = ax2.barh(y2, ext_vals, height=0.62, color=colors, edgecolor="#334155", linewidth=0.5)
    for bar, o, v in zip(bars2, is_ours, ext_vals):
        if not o:
            bar.set_hatch("//")
        ax2.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1E3A8A" if o else "#475569")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ext_labels)
    ax2.set_xlim(0, 445)
    ax2.set_xlabel("Tokens / sec (tok/s)")
    ax2.set_title("Speculative Decode & External Refs*", fontsize=12)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    p_ours = mpatches.Patch(facecolor="#2563EB", edgecolor="#334155", label="Measured Locally (RX 7900 XTX, Win 11)")
    p_ext = mpatches.Patch(facecolor="#94A3B8", edgecolor="#334155", hatch="//", label="Published Ref* (Diff HW/OS/Quant)")
    ax2.legend(handles=[p_ours, p_ext], loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    fig.suptitle("Inkling-2-Mini Decode Throughput Progression on AMD RX 7900 XTX vs. Community References", fontsize=15, fontweight="bold", y=0.96)
    fig.text(
        0.5,
        0.02,
        "*External published refs from diff HW/OS/quants (docs/research/community-sweep.md). Peak DSpark bars use a 61-tok prompt; companion populated DSpark decodes 104.9 (8k), 103.9 (32k), 91.0 (64k), 81.8 (96k). Rung 6 = 55.5 @ 256k.",
        ha="center",
        fontsize=8.1,
        color="#475569",
    )

    out = CHARTS / "decode_ladder.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_context_depth_curve() -> Path:
    r0v = _load("rung0_vanilla_llama_vulkan_win.json")
    r0r = _load("rung0_vanilla_llama_rocm_win.json")
    r05a = _load("rung0_5a_llama_rocm_q4kv_win.json")
    r2a = _load("rung2a_makdok_hip_f16kv_win.json")
    r2b = _load("rung2b_makdok_hip_q8k_q4v_win.json")
    r4a = _load("rung4a_hive_hip_requant_win.json")
    r5a = _load("rung5a_hybrid_makdok_requant_131k_win.json")
    r6 = _load("rung6_makdok_requant_cpuembd_longctx_win.json")
    mak_req = _load("ablation_makdok_requant_win.json")

    def _series(doc: dict[str, Any], depths: list[int]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for d in depths:
            v = _bench_ts(doc, 0, 128, d)
            if v is not None:
                xs.append(d / 1024.0)
                ys.append(v)
        return xs, ys

    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.83, bottom=0.14)

    all_d = [0, 4096, 16384, 32768, 65536, 131072, 196608, 262144]

    x_r0v, y_r0v = _series(r0v, all_d)
    x_r0r, y_r0r = _series(r0r, all_d)
    x_r05, y_r05 = _series(r05a, all_d)
    x_r2a, y_r2a = _series(r2a, all_d)
    x_r2b, y_r2b = _series(r2b, all_d)
    x_r4a, y_r4a = _series(r4a, all_d)
    x_r5a, y_r5a = _series(r5a, all_d)
    for pr in mak_req.get("envelope_probes", []):
        if pr.get("status") == "ok" and pr.get("avg_ts") is not None:
            x_r5a.append(float(pr["depth"]) / 1024.0)
            y_r5a.append(float(pr["avg_ts"]))
    x_r6, y_r6 = _series(r6, all_d)

    ax.plot(x_r6, y_r6, "-D", lw=2.8, ms=7.0, color="#1D4ED8", label="Rung 6: Hybrid Re-quant + CPU embeddings (q8/q4 KV) — measured to 256k")
    ax.plot(x_r5a, y_r5a, "-o", lw=2.4, ms=7.0, color="#0284C7", label="Rung 5a: Hybrid Re-quant (q8/q4 KV) — measured to 160k")
    ax.plot(x_r2a, y_r2a, "-s", lw=2.0, ms=6.0, color="#38BDF8", label="Rung 2a: Makdok HIP (h6-lbf16, f16 KV, capped @ 20k)")
    ax.plot(x_r2b, y_r2b, "--^", lw=2.2, ms=6.5, color="#DC2626", label="Rung 2b: Makdok Un-Requantized (h6-lbf16, q8/q4 KV) — WDDM spill @ 128k!")
    ax.plot(x_r05, y_r05, "-d", lw=2.0, ms=5.8, color="#D97706", label="Rung 0.5a: Vanilla ROCm (Q4_K_M, unrotated q4_0 KV)")
    ax.plot(x_r0r, y_r0r, "-v", lw=2.0, ms=5.8, color="#64748B", label="Rung 0a: Vanilla ROCm (Q4_K_M, f16 KV, capped @ 20k)")
    ax.plot(x_r4a, y_r4a, "-P", lw=2.3, ms=6.8, color="#0F766E", label="Rung 4a: Hive HIP Port (IQ4_NL-requant + WHT-128 q4_0 + GQA-3)")
    ax.plot(x_r0v, y_r0v, ":x", lw=2.0, ms=6.8, color="#9333EA", label="Rung 0b: Vanilla Vulkan (Q4_K_M, f16 KV)")

    # Key annotations with clean spacing up to 256k
    ax.annotate(
        "Rung 5a @ 128k: 72.85 tok/s\n(35.9x faster than Rung 2b)",
        xy=(128.0, _bench_ts(r5a, 0, 128, 131072)),
        xytext=(76.0, 90.0),
        fontsize=8.4,
        fontweight="bold",
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0F9FF", ec="#0284C7", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.3),
    )
    ax.annotate(
        "Rung 5a @ 160k:\n71.51 tok/s",
        xy=(160.0, 71.51),
        xytext=(153.0, 88.0),
        fontsize=8.4,
        fontweight="bold",
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0F9FF", ec="#0284C7", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.3),
    )
    ax.annotate(
        "Rung 6 @ 262,144 depth: 55.53 tok/s\nCPU-mapped embeddings\nShared-memory growth over run: ~170 MiB",
        xy=(256.0, _bench_ts(r6, 0, 128, 262144)),
        xytext=(158.0, 39.0),
        fontsize=8.6,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#1D4ED8", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.4),
    )
    ax.annotate(
        "Rung 2b WDDM spill cliff\n(2.03 tok/s, +1,797 MiB shared)",
        xy=(128.0, 2.03),
        xytext=(50.0, 13.0),
        fontsize=8.4,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=1),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
    )
    ax.annotate(
        "Rung 4a Hive @ 128k:\n51.01 tok/s (3.5 GiB free)",
        xy=(128.0, _bench_ts(r4a, 0, 128, 131072)),
        xytext=(136.0, 22.0),
        fontsize=8.4,
        fontweight="bold",
        color="#115E59",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec="#0F766E", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.3),
    )

    ax.set_xlim(-6, 272)
    ax.set_xticks([0, 32, 64, 96, 128, 160, 192, 224, 256])
    ax.set_xticklabels(["0k", "32k", "64k", "96k", "128k", "160k", "192k", "224k", "256k"])
    ax.set_ylim(-2, 128)
    ax.set_xlabel("KV Context Depth (1k = 1,024 tokens)")
    ax.set_ylabel("Decode Throughput tg128 (tok/s)")
    ax.set_title("Historical Context-Depth Capacity & Throughput (Windows 11, RX 7900 XTX, 24 GB VRAM)", pad=12)
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    fig.text(
        0.5,
        0.025,
        "Measured on Windows 11 with active desktop (~3.8 GiB VRAM baseline). Depths >= 65,536 run in isolated subprocesses to eliminate WDDM reallocation fragmentation.\n"
        "Separate later retrieval test (not plotted): 3/3 passkeys at ~240,000 actual input tokens.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )

    out = CHARTS / "context_depth_curve.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_cartridge_ttft_speedup() -> Path:
    r2d = _load("rung2d_makdok_slot_cartridge_win.json")
    v2_path = RESULTS / "rung4b_hive_cartridges_v2_win.json"
    r4b = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else _load("rung4b_hive_cartridges_hip_win.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14, wspace=0.25)

    # Left: Log-scale TTFT / state-load comparison across 8k slot, 32k slot, 32k arena, 100k arena
    c8, c32 = r2d["cases"][0], r2d["cases"][1]
    a32, a100 = r4b["kv_arena_swaps"][0], r4b["kv_arena_swaps"][1]

    groups = [
        "Makdok Slot 8k\n(7,289 tok)",
        "Makdok Slot 32k\n(28,691 tok)",
        "kv_arena 32k\n(40,501 tok)",
        "kv_arena 100k\n(126,501 tok)",
    ]
    cold_ms = [c8["cold_prompt_ms"], c32["cold_prompt_ms"], a32["prefill_ms"], a100["prefill_ms"]]
    disk_ms = [c8["disk_total_ttft_ms"], c32["disk_total_ttft_ms"], a32["nvme_load_ms"], a100["nvme_load_ms"]]
    ram_ms = [c8["ram_restore_prompt_ms"], c32["ram_restore_prompt_ms"], a32["dram_load_ms"], a100["dram_load_ms"]]

    x = np.arange(len(groups))
    w = 0.25
    b_cold = ax1.bar(x - w, cold_ms, width=w, color="#64748B", label="Cold Prefill")
    b_disk = ax1.bar(x, disk_ms, width=w, color="#D97706", label="Warm Disk / NVMe State Load")
    b_ram = ax1.bar(x + w, ram_ms, width=w, color="#059669", label="Warm RAM / Pinned DRAM Restore")

    for bars, clr, is_ram in [(b_cold, "#334155", False), (b_disk, "#B45309", False), (b_ram, "#047857", True)]:
        for i, bar in enumerate(bars):
            v = bar.get_height()
            lbl = f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}ms"
            if is_ram:
                sp = cold_ms[i] / v
                lbl += f"\n({sp:.0f}x)"
            ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.15, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=clr)

    ax1.set_yscale("log")
    ax1.set_ylim(20, 480000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Prefill vs. State-Load Latency (ms, log scale)")
    ax1.set_title("Model-Backed Prefill vs. State-Load Latency")
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.3)

    # Right: Native HIP WHT-KV4 Page Scan + Synthetic TwoTierWhtPool Storage Ops
    wht = r4b["wht_kv4"]
    pool = r4b["two_tier_pool_3m"]
    dram_tok_s = f"{int(round((pool.get('dram_actual_tokens') or 181056) / 1000.0))}k"
    dram_ms = pool.get("swap_dram_worker_ms") or pool["swap_240k_dram_ms"]
    scan_labels = [
        "WHT-KV4 HIP Scan\n256k tokens (4,096 pg)",
        "Eris Metal Ref*\n256k page scan",
        "WHT-KV4 HIP Scan\n1M tokens (8,192 pg)",
        f"[Synthetic Pool] DRAM\n({dram_tok_s} worker11 tok)",
        "[Synthetic Pool] NVMe\n(100k orch0 buffered)",
        "[Synthetic Pool] NVMe\n(240k orch0 buffered)",
    ]
    scan_vals = [
        wht["page_scan"]["256k"]["ms"],
        1.6,
        wht["page_scan"]["1m"]["ms"],
        dram_ms,
        pool["swap_100k_nvme_ms"],
        pool["swap_240k_nvme_ms"],
    ]
    scan_colors = ["#0284C7", "#94A3B8", "#0284C7", "#059669", "#D97706", "#D97706"]
    y2 = np.arange(len(scan_labels))
    bars2 = ax2.barh(y2, scan_vals, height=0.56, color=scan_colors, edgecolor="#334155", linewidth=0.5)
    bars2[1].set_hatch("//")
    for i, (bar, v) in enumerate(zip(bars2, scan_vals)):
        if i >= 3:
            bar.set_hatch("..")
        ax2.text(v * 1.18, bar.get_y() + bar.get_height() / 2, f"{v:.2f} ms", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax2.set_xscale("log")
    ax2.set_xlim(0.7, 1600)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(scan_labels)
    ax2.set_xlabel("Latency (ms, log scale)")
    ax2.set_title("HIP WHT-KV4 Page Scan & Synthetic Page Store")
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Info callout inside ax2 bottom-right
    info_txt = (
        f"Synthetic Pool ({pool['unique_tokens']:,} tok, buf I/O)\n"
        f"- WHT-KV4 Global: {wht['global_passes']['kv_kib_per_token']:.2f} KiB/tok\n"
        f"- Tiered SWA: {wht['tiered_swa']['payload_mib']:.2f} MiB (vs 160 MiB FP16)\n"
        f"- 200-pg sample recon: {pool['needle_reconstruction_pct']:.0f}% | Rank: #1"
    )
    ax2.text(
        0.97,
        0.06,
        info_txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="#64748B", lw=0.9),
    )

    fig.suptitle("Zero-RoPE KV Cartridges on AMD RX 7900 XTX: Arena State Loads & Synthetic Page Store", fontsize=14.0, fontweight="bold", y=0.95)
    fig.text(
        0.5,
        0.02,
        "*Eris Metal ref from eriskii.net/research/inkling-ikv. Arena DRAM checks 10-tok exactness (NVMe timed without query). Dotted bars = Python synthetic page store (not GPU inference).",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )

    out = CHARTS / "cartridge_ttft_speedup.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_kv_fidelity_vs_vram() -> Path:
    r2b = _load("rung2b_makdok_hip_q8k_q4v_win.json")
    r3b = _load("rung3b_hive_hip_wht128_q4kv_gqa3_win.json")
    r4a = _load("rung4a_hive_hip_requant_win.json")
    r4b = _load("rung4b_hive_cartridges_hip_win.json")
    r5a = _load("rung5a_hybrid_makdok_requant_131k_win.json")
    wht_ab_path = RESULTS / "ablation_wht128_matched_iq4nl_requant_win.json"
    wht_ab = json.loads(wht_ab_path.read_text(encoding="utf-8")) if wht_ab_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.0, 1.0]})
    fig.subplots_adjust(left=0.175, right=0.98, top=0.81, bottom=0.14, wspace=0.45)

    # Left: Matched-Weight WHT-128 Token-ID A/B + Historical Step-0 Top-K KL Surrogates
    configs: list[tuple[str, dict[str, Any]]] = []
    colors: list[str] = []
    if wht_ab is not None:
        configs.append(("MATCHED WHT-128 ON\n(IQ4_NL-requant, token-ID)", wht_ab["arms"]["q4_wht128_rademacher"]["vs_matched_fp16_ref"]))
        configs.append(("MATCHED WHT OFF (q4_0)\n(IQ4_NL-requant, token-ID)", wht_ab["arms"]["q4_unrotated"]["vs_matched_fp16_ref"]))
        colors.extend(["#059669", "#DC2626"])
    configs.extend([
        ("Rung 4a: Hive WHT-128\nq4_0 (diff weights vs ref)*", r4a["tier1_parity"]["t1a_prompts"]["vs_reference"]),
        ("Rung 3b: Hive WHT-128\nq4_0 (matched IQ4_NL)*", r3b["tier1_parity"]["t1a_prompts"]["vs_reference"]),
        ("Rung 5a: Hybrid Makdok\nq8/q4 (coda requant)*", r5a["tier1_parity"]["t1a_prompts"]["vs_reference"]),
        ("Rung 2b: Makdok Stock\nq8/q4 (un-requantized)*", r2b["tier1_parity"]["t1a_prompts"]["vs_reference"]),
    ])
    colors.extend(["#10B981", "#0D9488", "#2563EB", "#D97706"])

    names = [c[0] for c in configs]
    kls = [float(c[1]["step0_mean_kl"]) for c in configs]
    matches = [float(c[1]["greedy_match_rate"]) * 100.0 for c in configs]

    y = np.arange(len(names))
    bars = ax1.barh(y, kls, height=0.55, color=colors, edgecolor="#334155", linewidth=0.5)
    for bar, kl, m in zip(bars, kls, matches):
        ax1.text(kl + 0.012, bar.get_y() + bar.get_height() / 2, f"KL={kl:.4f} ({m:.1f}% greedy)", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#0F172A")

    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.86)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.set_xlabel("Step-0 Top-K KL Surrogate vs. FP16-KV Ref (Lower is Better)")
    ax1.set_title("Matched WHT-128 A/B & Historical Step-0 Top-K KL", fontsize=11.5)
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Offline WHT-KV4 Cartridge Codec Ablation from ikv_wht_cli.exe
    variants = r4b["wht_kv4"]["variants"]
    pretty = {
        "q4_0": "Stock Q4_0\n(72 B/vec, unrotated)",
        "wht_kv4": "WHT-KV4\n(66 B/vec, 8.25 KiB/t)",
        "wht_kv4_dc": "WHT-KV4 + DC_mean\n(sink fold err 5.3e-15)",
        "wht_tiered_swa": "WHT-KV4 + Tiered SWA\n(26.25 MiB SWA tail)",
        "wht_combined": "Full WHT-KV4 Combined\n(DC_mean + Tiered SWA)",
    }
    v_labels = [pretty.get(v["name"], v["name"]) for v in variants]
    v_kls = [float(v["output_logit_kl"]) for v in variants]
    v_cos = [float(v["attention_cosine"]) for v in variants]
    v_colors = ["#DC2626", "#0284C7", "#0D9488", "#059669", "#047857"]

    y2 = np.arange(len(v_labels))
    bars2 = ax2.barh(y2, v_kls, height=0.55, color=v_colors, edgecolor="#334155", linewidth=0.5)
    base_kl = v_kls[0]
    for i, (bar, kl, cos) in enumerate(zip(bars2, v_kls, v_cos)):
        if i == 0:
            txt = f"KL={kl:.5f}  (cos={cos:.4f})"
        else:
            red = (1.0 - kl / base_kl) * 100.0
            txt = f"KL={kl:.5f}  (-{red:.0f}% KL)"
        ax2.text(kl + 0.0003, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F172A")

    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.0255)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(v_labels)
    ax2.set_xlabel("Output Logit KL vs. FP16 Global Attention (Lower is Better)")
    ax2.set_title("WHT-KV4 Cartridge Codec Ablation (Real Weights)", fontsize=12)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("WHT-128: Matched Live-KV Fidelity and Offline Cartridge Codec Results", fontsize=14, fontweight="bold", y=0.95)
    fig.text(
        0.5,
        0.02,
        "Left: Top two bars use matched IQ4_NL-requant weights + token-ID KL (-24.1% step0 KL from WHT-128). *Historical provisional runs used string keys/cross-weight refs. Right: ikv_wht_cli codec.",
        ha="center",
        fontsize=8.1,
        color="#475569",
    )

    out = CHARTS / "kv_fidelity_vs_vram.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_vanilla_vs_kitted_payoff() -> Path:
    demo_v2 = RESULTS / "demo_vanilla_vs_kitted_character_v2_win.json"
    demo = json.loads(demo_v2.read_text(encoding="utf-8")) if demo_v2.exists() else _load("demo_vanilla_vs_kitted_character_win.json")
    r0r = _load("rung0_vanilla_llama_rocm_win.json")
    r05a = _load("rung0_5a_llama_rocm_q4kv_win.json")
    r2c = _load("rung2c_makdok_hip_dspark_win.json")
    r5a = _load("rung5a_hybrid_makdok_requant_131k_win.json")
    r6 = _load("rung6_makdok_requant_cpuembd_longctx_win.json")
    ab_t2 = RESULTS / "ablation_rdna3_tunables_v2_win.json"
    ab_t = json.loads(ab_t2.read_text(encoding="utf-8")) if ab_t2.exists() else _load("ablation_rdna3_tunables_win.json")

    arms = demo["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.19, right=0.96, top=0.82, bottom=0.20, wspace=0.45)

    # Left panel: Client timings, except archived NVMe server-restore + client-stream estimates.
    arm_specs = [
        ("Vanilla Vulkan\n(Q4_K_M, no cartridge)", arms["vanilla_vulkan"]),
        ("Vanilla ROCm\n(Q4_K_M, no cartridge)", arms["vanilla_rocm"]),
        ("Kitted-Out Cold\n(NVFP4 + DSpark)", arms["kitted_cold"]),
        ("Kitted-Out NVMe .bin*\n(Restore + DSpark; estimated)", arms["kitted_nvme_cartridge"]),
        ("Kitted-Out RAM Cache\n(Warm slot + DSpark)", arms["kitted_ram_cartridge"]),
    ]
    labels = [s[0] for s in arm_specs]
    waits = [float(s[1].get("client_ttft_ms") or s[1]["wait_to_first_token_ms"]) / 1000.0 for s in arm_specs]
    totals = [float(s[1].get("client_total_ms") or s[1]["total_wall_ms"]) / 1000.0 for s in arm_specs]
    gens = [max(0.0, t - w) for t, w in zip(totals, waits)]
    rocm_wait = waits[1]

    y = np.arange(len(labels))
    ax1.barh(y, waits, height=0.55, color="#EA580C", edgecolor="#334155", linewidth=0.5, label="Time to First Token (NVMe Estimated*)")
    ax1.barh(y, gens, left=waits, height=0.55, color="#0284C7", edgecolor="#334155", linewidth=0.5, label="Remaining Reply Time")

    for i, (w, g, tot) in enumerate(zip(waits, gens, totals)):
        if i == 3:
            note = f"Est. {tot:.2f}s total (first token {w:.2f}s)*"
        else:
            note = f"{tot:.2f}s total (client TTFT {w:.2f}s)"
        col = "#047857" if i >= 3 else "#0F172A"
        ax1.text(tot + 0.25, y[i], note, va="center", ha="left", fontsize=8.5, fontweight="bold", color=col)

    ax1.invert_yaxis()
    ax1.set_xlim(0, 29.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Seconds (Lower is Faster; NVMe Estimated*)")
    ax1.set_title("15,962-Tok Character Prompt / 192-Tok Reply Budget", fontsize=11.5)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.96)
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Headline payoff multipliers (Vanilla ROCm -> Kitted-Out)
    pp_rocm = _bench_ts(r0r, 2048, 0, 0) or 1471.03
    pp_kitted = float(ab_t["inkling2_last_rows"]["last_rows_16"]["pp2048"])
    srv_base = float(r05a["tier2_throughput"]["t2_server_decode"]["predicted_per_second"])
    srv_kitted = float(r2c["tier2_throughput"]["t2_server_decode"]["predicted_per_second"])
    b8_base = _batch_ts(r0r, 8) or 200.97
    b8_kitted = _batch_ts(r5a, 8) or 376.44
    ctx_base_k = 20.0
    ctx_kitted_k = 256.0

    mult_rows = [
        ("Character .md Client TTFT\n(16k Warm RAM Cartridge)", rocm_wait / waits[4], f"{waits[1]:.2f}s -> {waits[4]:.2f}s"),
        ("Context Capacity\n(CPU-Mapped Embeddings, -ub 512)", ctx_kitted_k / ctx_base_k, "20k -> 256k tok"),
        ("Historical DSpark Decode\n(61-Token Prompt, Rung 2c)", srv_kitted / srv_base, f"{srv_base:.1f} -> {srv_kitted:.1f} tok/s"),
        ("Prefill Speed (pp2048)\n(LAST_ROWS=16, v2 Ablation)", pp_kitted / pp_rocm, f"{pp_rocm:.0f} -> {pp_kitted:.0f} tok/s"),
        ("8-Slot Swarm Aggregate\n(B=8 Batched, 4k pool)", b8_kitted / b8_base, f"{b8_base:.0f} -> {b8_kitted:.0f} tok/s"),
    ]
    m_labels = [m[0] for m in mult_rows]
    m_vals = [m[1] for m in mult_rows]
    m_notes = [m[2] for m in mult_rows]
    m_cols = ["#059669", "#0D9488", "#0284C7", "#2563EB", "#7C3AED"]

    y2 = np.arange(len(m_labels))
    bars2 = ax2.barh(y2, m_vals, height=0.55, color=m_cols, edgecolor="#334155", linewidth=0.5)
    for bar, mult, desc in zip(bars2, m_vals, m_notes):
        ax2.text(mult + 0.4, bar.get_y() + bar.get_height() / 2, f"{mult:.1f}x  ({desc})", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax2.axvline(1.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 31.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(m_labels)
    ax2.set_xlabel("Speed / Capacity Multiplier vs. Vanilla ROCm (Higher is Better)")
    ax2.set_title("Overall Kitted-Out Payoff Across Key Dimensions", fontsize=11.5)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Vanilla Inkling vs. Kitted-Out Inkling on RX 7900 XTX (Windows 11 Desktop)", fontsize=14, fontweight="bold", y=0.95)
    fig.text(
        0.5,
        0.025,
        "Left: Cold and RAM bars use streamed client timing on the same prompt; both character facts recalled in all five arms.\n"
        "* NVMe estimates add server restore time to client stream timing, excluding restore-request overhead. OS file cache may assist.\n"
        "Right: Multipliers compare separate recorded configurations with vanilla ROCm.",
        ha="center",
        va="bottom",
        fontsize=8.4,
        linespacing=1.4,
        color="#475569",
    )

    out = CHARTS / "vanilla_vs_kitted_payoff.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    CHARTS.mkdir(parents=True, exist_ok=True)
    _style()
    outs = [
        plot_decode_ladder(),
        plot_context_depth_curve(),
        plot_cartridge_ttft_speedup(),
        plot_kv_fidelity_vs_vram(),
        plot_vanilla_vs_kitted_payoff(),
    ]
    for p in outs:
        print("Generated:", p.relative_to(ROOT), f"({p.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
