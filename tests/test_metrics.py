"""Unit tests for the inkling-SoG-ROCm benchmark and parity harness."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

from bench.metrics import (
    check_needle_answer,
    compute_dup8,
    compute_topk_kl,
    evaluate_gates,
    validate_result_schema,
)
from bench.prompts import PARITY_PROMPTS, build_needle_prompt, format_inkling_prompt
from bench.run_baseline import _parse_needle_suite
from bench.run_erisinky import parse_bench_output, parse_check_tokens, parse_run_output, parse_selftest
from bench.vram_monitor import ResourceMonitor, run_monitored_subprocess


class TestPromptsAndMetrics(unittest.TestCase):
    def test_parity_prompts_shape(self) -> None:
        self.assertEqual(len(PARITY_PROMPTS), 10)
        self.assertEqual(PARITY_PROMPTS[0]["id"], "haiku_sea")
        formatted = format_inkling_prompt(PARITY_PROMPTS[0]["prompt"])
        self.assertIn("<|message_system|>", formatted)
        self.assertIn("<|message_assistant|>", formatted)

    def test_needle_builder_and_checker(self) -> None:
        code = "NEEDLE-16K-3742"
        prompt = build_needle_prompt(1000, 0.5, code, seed=42)
        self.assertIn(code, prompt)
        self.assertTrue(check_needle_answer(f"The key is {code}.", code))
        self.assertFalse(check_needle_answer("No passkey found.", code))

    def test_compute_dup8_clean_vs_loop(self) -> None:
        clean = " ".join(f"word{i}" for i in range(40))
        res_clean = compute_dup8(clean)
        self.assertEqual(res_clean["exact_dup8"], 0)
        self.assertEqual(res_clean["near_dup8"], 0)

        phrase = "the silver lighthouse lantern flickered across the dark bay "
        looped = phrase * 6
        res_loop = compute_dup8(looped)
        self.assertGreater(res_loop["exact_dup8"], 10)
        self.assertGreater(res_loop["near_dup8"], 10)

    def test_compute_topk_kl_identical_and_shifted(self) -> None:
        ref = [
            {
                "id": "p1",
                "steps": [
                    {
                        "token": "a",
                        "top_logprobs": [
                            {"token": "a", "logprob": -0.2},
                            {"token": "b", "logprob": -1.7},
                        ],
                    }
                ],
            }
        ]
        identical = compute_topk_kl(ref, ref)
        self.assertEqual(identical["greedy_matches"], 1)
        self.assertEqual(identical["total_tokens"], 1)
        self.assertAlmostEqual(identical["mean_kl"], 0.0, places=9)
        self.assertAlmostEqual(identical["step0_mean_kl"], 0.0, places=9)
        self.assertAlmostEqual(identical["step0_max_kl"], 0.0, places=9)

        shifted_cand = [
            {
                "id": "p1",
                "steps": [
                    {
                        "token": "b",
                        "top_logprobs": [
                            {"token": "b", "logprob": -0.2},
                            {"token": "a", "logprob": -1.7},
                        ],
                    }
                ],
            }
        ]
        shifted = compute_topk_kl(ref, shifted_cand)
        self.assertEqual(shifted["greedy_matches"], 0)
        self.assertGreater(shifted["mean_kl"], 0.1)
        self.assertGreater(shifted["step0_mean_kl"], 0.1)
        self.assertAlmostEqual(shifted["step0_mean_kl"], shifted["step0_max_kl"], places=9)

    def test_ben01_empty_string_token_id_collision_and_archived_refs(self) -> None:
        def make_sample(chosen: int, p: float) -> list[dict]:
            return [
                {
                    "id": "probe",
                    "steps": [
                        {
                            "token": "",
                            "id": chosen,
                            "top_logprobs": [
                                {"token": "", "id": 200010, "logprob": math.log(p)},
                                {"token": "", "id": 200008, "logprob": math.log(1.0 - p)},
                            ],
                        }
                    ],
                }
            ]

        res = compute_topk_kl(make_sample(200010, 0.9), make_sample(200008, 0.1))
        self.assertEqual(res["token_key_mode"], "id")
        self.assertEqual(res["greedy_matches"], 0)
        self.assertGreater(res["step0_mean_kl"], 1.7)

        root = Path(__file__).resolve().parent.parent
        ref_v = json.loads((root / "results" / "ref_vanilla_rocm_fp16kv.json").read_text(encoding="utf-8"))["prompts"]
        ref_m = json.loads((root / "results" / "ref_makdok_fp16kv.json").read_text(encoding="utf-8"))["prompts"]
        arch = compute_topk_kl(ref_v, ref_m)
        self.assertEqual(arch["greedy_matches"], 55)
        self.assertAlmostEqual(arch["step0_mean_kl"], 1.061109, places=4)

    def test_ben02_evaluate_gates_explicit_status(self) -> None:
        clean = {
            "tier1_parity": {
                "t1a_prompts": {"prompt_count": 10, "vs_reference": {"reference_file": "ref.json", "step0_mean_kl": 0.25}},
                "t1b_needle": {"8k": {"passed": 3, "total": 3}},
                "t1c_long_prose": {"exact_dup8": 0, "near_dup8": 0},
            },
            "tier3_resources": {"telemetry_available": True, "samples": 12, "delta_shared_gpu_mem_mib": 120.0},
        }
        self.assertEqual(evaluate_gates(clean)["overall"], "PASS")

        no_tel = json.loads(json.dumps(clean))
        no_tel["tier3_resources"] = {"telemetry_available": False, "samples": 0, "delta_shared_gpu_mem_mib": None}
        self.assertEqual(evaluate_gates(no_tel)["overall"], "INCOMPLETE")

        self_ref = json.loads(json.dumps(clean))
        self_ref["tier1_parity"]["t1a_prompts"]["vs_reference"]["reference_file"] = "self"
        self.assertEqual(evaluate_gates(self_ref)["overall"], "INCOMPLETE")

        looped = json.loads(json.dumps(clean))
        looped["tier1_parity"]["t1c_long_prose"]["near_dup8"] = 5
        self.assertEqual(evaluate_gates(looped)["overall"], "FAIL")

    def test_imp07_timeout_reaps_child_and_missing_monitor_is_incomplete(self) -> None:
        mon = ResourceMonitor()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_monitored_subprocess(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                env=None,
                monitor=mon,
                timeout=0.3,
            )
        summary = mon.summary()
        self.assertFalse(summary["telemetry_available"])
        self.assertIsNone(summary["delta_shared_gpu_mem_mib"])

    def test_validate_result_schema(self) -> None:
        valid = {
            "meta": {
                "run_id": "r0",
                "backend": "rocm",
                "model_name": "Inkling-2-Mini-Q4_K_M.gguf",
                "timestamp_utc": "2026-12-06T00:00:00Z",
            },
            "hardware": {},
            "tier1_parity": {"t1a_prompts": {}, "t1b_needle": {}, "t1c_long_prose": {}},
            "tier2_throughput": {
                "t2a_llama_bench": [],
                "t2b_batched_bench": [],
                "t2c_cold_prefill_ttft": {},
                "t2_server_decode": {"predicted_per_second": 80.0},
            },
            "tier3_resources": {
                "total_vram_mib": 24560,
                "peak_dedicated_vram_mib": 18000,
                "peak_shared_gpu_mem_mib": 100,
            },
        }
        self.assertEqual(validate_result_schema(valid), [])
        self.assertGreater(len(validate_result_schema({})), 0)

    def test_parse_needle_suite(self) -> None:
        parsed = _parse_needle_suite("8k:7800:5,4k:3800:3")
        self.assertEqual(parsed[0][0], "8k")
        self.assertEqual(parsed[0][1], 7800)
        self.assertEqual(parsed[0][2], [0.10, 0.30, 0.50, 0.70, 0.90])
        self.assertEqual(parsed[1][2], [0.10, 0.50, 0.90])

    def test_erisinky_parsers(self) -> None:
        st = parse_selftest("  PASS a\n  FAIL tensor matmul\n  PASS b\n")
        self.assertEqual(st["passed"], 2)
        self.assertEqual(st["failed"], 1)

        ct = parse_check_tokens("argmax agreement with the reference 39/39 (61 tokens)\nlogit bits hash 9add4c46054af165\n")
        self.assertEqual(ct["matched"], 39)
        self.assertEqual(ct["total"], 39)
        self.assertEqual(ct["logit_hash"], "9add4c46054af165")

        bn = parse_bench_output("prompt    23 tok:   1332.9 ms     17.3 tok/s | decode  256 tok:   9940.4 ms   25.75 tok/s\n")
        self.assertAlmostEqual(bn["prefill_tok_s"], 17.3)
        self.assertAlmostEqual(bn["decode_tok_s"], 25.75)

        rn = parse_run_output("<|content_thinking|>hi<|end_content|>NEEDLE-8K-3742\n[inkling] prompt 7300 tok @ 150.0 tok/s | generated 16 tok @ 38.2 tok/s (greedy)\n")
        self.assertEqual(rn["prompt_tokens"], 7300)
        self.assertAlmostEqual(rn["decode_tok_s"], 38.2)
        self.assertIn("NEEDLE-8K-3742", rn["clean_text"])


if __name__ == "__main__":
    unittest.main()
