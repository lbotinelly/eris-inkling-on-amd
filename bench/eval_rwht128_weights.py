"""Evaluate offline Rademacher WHT-128 (RWHT128) weight rotation on Inkling-2-Mini Core weights.

Inspired by Eris's RWHT128 KV rotation and Zack Frank's (President Goku) Dec 6 2026
`LoopQ6K-DownQ51-Core-RWHT128` finding, this script dequantizes sample weight rows from
Inkling-2-Mini's looped Core layers (`blk.6..17`), compares standard block-32 `Q4_0` and
symmetric 5-bit `Q5_0`-style quantization error (MSE, max error, kurtosis, cosine
similarity) BEFORE vs AFTER 128-point Rademacher Walsh-Hadamard transform (D * H_128 * D).

Saves measured metrics to `results/ablation_rwht128_weight_quant_win.json`.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent.parent


def _wht128_rows(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply normalized D * H_128 * D along axis=-1 (last dim multiple of 128)."""
    orig_shape = x.shape
    y = x.reshape(-1, 128) * signs[None, :]
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = y.reshape(-1, 128) * (1.0 / math.sqrt(128.0)) * signs[None, :]
    return y.reshape(orig_shape)


def _quant_dequant_sym_b32(x: np.ndarray, bits: int) -> np.ndarray:
    """Block-32 symmetric uniform quantization (q4_0-like at bits=4, q5_0-like at bits=5)."""
    qmax = (1 << (bits - 1)) - 1
    b = x.reshape(-1, 32)
    amax = np.max(np.abs(b), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / float(qmax), 1.0)
    q = np.clip(np.round(b / scale), -qmax, qmax)
    return (q * scale).reshape(x.shape)


def _dequant_q8_0_rows(raw: bytes, ne0: int, n_rows: int) -> np.ndarray:
    """Dequantize GGML Q8_0 (2-byte f16 scale + 32 int8 per block of 32)."""
    n_blocks_per_row = ne0 // 32
    stride = n_blocks_per_row * 34
    out = np.empty((n_rows, ne0), dtype=np.float32)
    for r in range(n_rows):
        base = r * stride
        for bi in range(n_blocks_per_row):
            off = base + bi * 34
            d = float(np.frombuffer(raw[off : off + 2], dtype=np.float16)[0])
            qs = np.frombuffer(raw[off + 2 : off + 34], dtype=np.int8).astype(np.float32)
            out[r, bi * 32 : (bi + 1) * 32] = qs * d
    return out


def _read_gguf_tensors(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Parse GGUF v3 header + tensor descriptors; returns (tensor_map, data_offset)."""
    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(vt: int) -> None:
            if vt in sizes:
                f.seek(sizes[vt], 1)
            elif vt == 8:
                read_str()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in sizes:
                    f.seek(cnt * sizes[et], 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unsupported GGUF value type {vt}")

        for _ in range(n_kv):
            read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(vt)

        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = {"dims": dims, "type": ttype, "offset": offset}

        pos = f.tell()
        align = 32
        data_start = ((pos + align - 1) // align) * align
        return tensors, data_start


def _kurtosis(x: np.ndarray) -> float:
    xc = x - np.mean(x)
    var = float(np.mean(xc * xc))
    if var <= 1e-18:
        return 0.0
    return float(np.mean(xc**4) / (var * var))


def _eval_matrix(w: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    w_rot = _wht128_rows(w, signs)
    res: dict[str, Any] = {
        "rows": int(w.shape[0]),
        "cols": int(w.shape[1]),
        "kurtosis_raw": round(_kurtosis(w), 3),
        "kurtosis_rwht128": round(_kurtosis(w_rot), 3),
        "max_abs_raw": round(float(np.max(np.abs(w))), 5),
        "max_abs_rwht128": round(float(np.max(np.abs(w_rot))), 5),
    }
    w_norm = float(np.linalg.norm(w)) + 1e-12
    for bits, label in [(4, "sym4_b32"), (5, "sym5_b32")]:
        q_raw = _quant_dequant_sym_b32(w, bits)
        q_rot = _wht128_rows(_quant_dequant_sym_b32(w_rot, bits), signs)
        mse_raw = float(np.mean((w - q_raw) ** 2))
        mse_rot = float(np.mean((w - q_rot) ** 2))
        cos_raw = float(np.sum(w * q_raw) / (w_norm * (float(np.linalg.norm(q_raw)) + 1e-12)))
        cos_rot = float(np.sum(w * q_rot) / (w_norm * (float(np.linalg.norm(q_rot)) + 1e-12)))
        res[label] = {
            "mse_raw": mse_raw,
            "mse_rwht128": mse_rot,
            "mse_reduction_pct": round((1.0 - mse_rot / (mse_raw + 1e-18)) * 100.0, 2),
            "cos_raw": round(cos_raw, 6),
            "cos_rwht128": round(cos_rot, 6),
        }
    return res


def main() -> int:
    # Prefer IQ4_NL (where attn_q/v/o and attn_k in core are Q8_0!)
    candidates = [
        ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
        ROOT / "models" / "Inkling-2-Mini-Q4_K_M.gguf",
    ]
    model_path = next((p for p in candidates if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError("No local Inkling-2-Mini Q8_0-attention GGUF found.")

    tensors, data_start = _read_gguf_tensors(model_path)
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=128).astype(np.float32)

    # Select representative Looped Core (blk.6..17) tensors stored in Q8_0 (type 8)
    targets = [
        "blk.6.attn_q.weight",
        "blk.6.attn_output.weight",
        "blk.11.attn_q.weight",
        "blk.11.attn_output.weight",
        "blk.17.attn_q.weight",
        "blk.17.attn_output.weight",
        "blk.17.attn_k.weight",
        "blk.17.attn_v.weight",
    ]

    results: list[dict[str, Any]] = []
    with model_path.open("rb") as f:
        for name in targets:
            meta = tensors.get(name)
            if not meta or meta["type"] != 8:
                continue
            ne0, ne1 = int(meta["dims"][0]), int(meta["dims"][1])
            if ne0 % 128 != 0:
                continue
            n_rows = min(256, ne1)
            n_bytes = n_rows * (ne0 // 32) * 34
            f.seek(data_start + int(meta["offset"]))
            raw = f.read(n_bytes)
            w = _dequant_q8_0_rows(raw, ne0, n_rows)
            m = _eval_matrix(w, signs)
            m["tensor"] = name
            results.append(m)
            print(
                f"{name:26s} kurt {m['kurtosis_raw']:6.2f}->{m['kurtosis_rwht128']:5.2f} | "
                f"sym4 MSE {m['sym4_b32']['mse_reduction_pct']:+6.2f}% | "
                f"sym5 MSE {m['sym5_b32']['mse_reduction_pct']:+6.2f}%"
            )

    mean_sym4_red = round(float(np.mean([r["sym4_b32"]["mse_reduction_pct"] for r in results])), 2)
    mean_sym5_red = round(float(np.mean([r["sym5_b32"]["mse_reduction_pct"] for r in results])), 2)
    payload = {
        "meta": {
            "kind": "rwht128_weight_quant_ablation",
            "source_gguf": model_path.name,
            "seed": 42,
        },
        "summary": {
            "tensors_evaluated": len(results),
            "mean_sym4_b32_mse_reduction_pct": mean_sym4_red,
            "mean_sym5_b32_mse_reduction_pct": mean_sym5_red,
        },
        "tensors": results,
    }
    out_p = ROOT / "results" / "ablation_rwht128_weight_quant_win.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p} (mean sym4={mean_sym4_red:+.2f}%, mean sym5={mean_sym5_red:+.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
