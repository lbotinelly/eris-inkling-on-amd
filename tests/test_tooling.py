"""Unit tests for scripts/serve_inkling.py and scripts/cartridge.py."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from bench.provenance import collect_provenance, filter_relevant_env, sanitize_command
from scripts import cartridge, serve_inkling


class TestServeInklingAndCartridge(unittest.TestCase):
    def test_all_presets_build_expected_flags_and_env(self) -> None:
        cmd, env, info = serve_inkling.build_launch_spec("companion", base_env={"PATH": "orig"})
        self.assertIn("--spec-type", cmd)
        self.assertIn("draft-dspark", cmd)
        self.assertIn("-ctkd", cmd)
        self.assertIn("-ctvd", cmd)
        self.assertIn("--backend-sampling", cmd)
        self.assertEqual(env["INKLING2_CACHE_TAIL"], "2048")
        self.assertEqual(env["GGML_CUDA_DISABLE_GRAPHS"], "1")
        self.assertEqual(info["n_parallel"], 1)

        # IMP-01: graphs enabled must REMOVE GGML_CUDA_DISABLE_GRAPHS even if inherited from parent shell.
        cmd_sw, env_sw, _ = serve_inkling.build_launch_spec(
            "swarm",
            slots=4,
            base_env={"PATH": "orig", "GGML_CUDA_DISABLE_GRAPHS": "1"},
        )
        self.assertEqual(cmd_sw[cmd_sw.index("-np") + 1], "4")
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env_sw)
        self.assertIn("token_embd.weight=CPU", cmd_sw)

        cmd_lc, env_lc, _ = serve_inkling.build_launch_spec("longctx", base_env={"PATH": "orig"})
        self.assertEqual(cmd_lc[cmd_lc.index("-ub") + 1], "512")
        self.assertEqual(cmd_lc[cmd_lc.index("-c") + 1], "263168")
        self.assertIn("token_embd.weight=CPU", cmd_lc)
        self.assertEqual(env_lc["INKLING2_FAR_Q8_HEADS"], "2")

        cmd_f16, env_f16, _ = serve_inkling.build_launch_spec("fast-f16", no_webui=True, base_env={"PATH": "orig"})
        self.assertEqual(env_f16["INKLING2_LAST_ROWS"], "16")
        self.assertEqual(cmd_f16[cmd_f16.index("-ctk") + 1], "f16")
        self.assertIn("--no-webui", cmd_f16)

        # IMP-02: clean-shell fidelity-hive must set WHT + Rademacher + GQA-3 variables explicitly.
        cmd_hv, env_hv, info_hv = serve_inkling.build_launch_spec("fidelity-hive", base_env={"PATH": "orig"})
        self.assertIn("llama-hive", str(info_hv["server_exe"]))
        self.assertEqual(cmd_hv[cmd_hv.index("-ctk") + 1], "q4_0")
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env_hv)
        self.assertEqual(env_hv["INKLING_LIVE_WHT_KV"], "global")
        self.assertEqual(env_hv["INKLING_LIVE_WHT_RADEMACHER"], "1")
        self.assertEqual(env_hv["INKLING_FATTN_VEC_GQA3"], "1")

    def test_imp06_fallback_warning_and_cartridge_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            models = troot / "models"
            models.mkdir(parents=True)
            (models / "Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf").write_bytes(b"stub")
            _, _, info = serve_inkling.build_launch_spec("companion", repo_root=troot, base_env={"PATH": "x"})
            self.assertTrue(info["is_fallback_model"])

            # cartridge.cmd_ask must fail before touching /slots/0?action=restore when prefix is missing.
            calls: list[str] = []
            orig_http = cartridge.http_json
            cartridge.http_json = lambda url, payload=None, timeout=600.0: calls.append(url) or {}
            try:
                args = cartridge.build_parser().parse_args(
                    ["ask", "--name", "nonexistent", "--question", "hi", "--dir", str(troot)]
                )
                with self.assertRaises(RuntimeError):
                    cartridge.cmd_ask(args)
                self.assertEqual(calls, [])
            finally:
                cartridge.http_json = orig_http

    def test_rocm_bin_prepended_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rocm_bin = Path(tmp) / "rocm-sdk" / "bin"
            rocm_bin.mkdir(parents=True)
            _, env, _ = serve_inkling.build_launch_spec(
                "companion-turbo",
                rocm_bin=rocm_bin,
                base_env={"PATH": "base_path"},
            )
            self.assertTrue(env["PATH"].startswith(str(rocm_bin) + os.pathsep))

    def test_cli_list_and_dry_run(self) -> None:
        self.assertEqual(serve_inkling.main(["--list"]), 0)
        self.assertEqual(serve_inkling.main(["swarm", "--slots", "4", "--dry-run"]), 0)

    def test_cartridge_helpers_and_meta_roundtrip(self) -> None:
        self.assertEqual(cartridge.sanitize_cartridge_name("../world v1.bin"), "world_v1")
        prefix = cartridge.build_inkling_prefix("Lore line 1\nLore line 2")
        prompt = cartridge.build_prompt_from_prefix(prefix, "Who lives here?")
        self.assertTrue(prompt.startswith("<|message_system|><|content_text|>Thinking effort level: 0"))
        self.assertTrue(prompt.endswith("Who lives here?<|end_message|><|message_assistant|>"))

        with tempfile.TemporaryDirectory() as tmp:
            cart_dir = Path(tmp)
            cartridge.write_cartridge_meta(cart_dir, "demo", {"name": "demo", "prefix": prefix, "n_saved": 42})
            loaded = cartridge.read_cartridge_meta(cart_dir, "demo")
            assert loaded is not None
            self.assertEqual(loaded["prefix"], prefix)
            self.assertEqual(loaded["n_saved"], 42)

    def test_imp04_provenance_redacts_secrets_and_auth_flags(self) -> None:
        filtered = filter_relevant_env(
            {
                "LLAMA_API_KEY": "review-sentinel-not-a-secret",
                "LLAMA_ARG_API_KEY": "also-secret",
                "LLAMA_ARG_CTX_SIZE": "131072",
                "INKLING2_FAR_Q8_HEADS": "2",
                "GGML_CUDA_DISABLE_GRAPHS": "1",
            }
        )
        self.assertNotIn("LLAMA_API_KEY", filtered)
        self.assertNotIn("LLAMA_ARG_API_KEY", filtered)
        self.assertEqual(filtered["LLAMA_ARG_CTX_SIZE"], "131072")
        self.assertEqual(filtered["INKLING2_FAR_Q8_HEADS"], "2")

        sanitized, auth_flag = sanitize_command(
            ["llama-server.exe", "--port", "8080", "--api-key", "secret-val", "--hf-token=hf_abc"]
        )
        self.assertTrue(auth_flag)
        assert sanitized is not None
        self.assertNotIn("secret-val", sanitized)
        self.assertNotIn("hf_abc", " ".join(sanitized))
        self.assertIn("<REDACTED>", sanitized)

        with tempfile.TemporaryDirectory() as tmp:
            fake_exe = Path(tmp) / "fake.exe"
            fake_exe.write_bytes(b"exe")
            prov = collect_provenance(
                exe_path=fake_exe,
                command=["llama-server.exe", "--api-key", "tok-123"],
                env={"LLAMA_API_KEY": "review-sentinel-not-a-secret", "INKLING_LIVE_WHT_KV": "global"},
            )
            self.assertTrue(prov["authentication_configured"])
            self.assertNotIn("LLAMA_API_KEY", prov["relevant_env"])
            self.assertEqual(prov["relevant_env"], {"INKLING_LIVE_WHT_KV": "global"})
            self.assertNotIn("tok-123", prov["command"])

    def test_imp06_same_name_different_path_ctx_and_cmd_save_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            prefix = cartridge.build_inkling_prefix("Harbor lore.")
            cartridge.write_cartridge_meta(
                cdir,
                "kaelen",
                {
                    "name": "kaelen",
                    "filename": "kaelen.bin",
                    "prefix": prefix,
                    "n_saved": 1024,
                    "server_props": {
                        "model_path": "/old/model.gguf",
                        "n_ctx": 135168,
                    },
                },
            )

            calls: list[str] = []
            orig_http = cartridge.http_json

            def _mock_live_new(url: str, payload=None, timeout=600.0):
                calls.append(url)
                if url.endswith("/props"):
                    return {
                        "model_path": "/new/model.gguf",
                        "default_generation_settings": {"n_ctx": 8192},
                    }
                return {}

            cartridge.http_json = _mock_live_new
            try:
                # 1. Both cmd_load and cmd_ask must block before touching /slots/0?action=restore
                load_args = cartridge.build_parser().parse_args(
                    ["load", "--name", "kaelen", "--dir", str(cdir), "--url", "http://127.0.0.1:8080"]
                )
                with self.assertRaises(RuntimeError) as ctx_load:
                    cartridge.cmd_load(load_args)
                self.assertIn("model path differs", str(ctx_load.exception))
                self.assertIn("context size differs", str(ctx_load.exception))
                self.assertFalse(any("action=restore" in u for u in calls))

                calls.clear()
                ask_args = cartridge.build_parser().parse_args(
                    ["ask", "--name", "kaelen", "--question", "Where?", "--dir", str(cdir), "--url", "http://127.0.0.1:8080"]
                )
                with self.assertRaises(RuntimeError):
                    cartridge.cmd_ask(ask_args)
                self.assertFalse(any("action=restore" in u for u in calls))

                # 2. Missing live /props must also block restore unless --force is given
                def _mock_no_props(url: str, payload=None, timeout=600.0):
                    calls.append(url)
                    if url.endswith("/props"):
                        raise RuntimeError("props unavailable")
                    return {}

                calls.clear()
                cartridge.http_json = _mock_no_props
                with self.assertRaises(RuntimeError):
                    cartridge.cmd_load(load_args)
                self.assertFalse(any("action=restore" in u for u in calls))

                # 3. Overwriting via cmd_save refreshes sidecar manifest and drops stale prefix
                cartridge.http_json = _mock_live_new
                (cdir / "kaelen.bin").write_bytes(b"bin")
                save_args = cartridge.build_parser().parse_args(
                    ["save", "--name", "kaelen", "--dir", str(cdir), "--url", "http://127.0.0.1:8080"]
                )
                cartridge.cmd_save(save_args)
                refreshed = cartridge.read_cartridge_meta(cdir, "kaelen")
                assert refreshed is not None
                self.assertNotIn("prefix", refreshed)
                self.assertEqual(refreshed["server_props"]["model_path"], "/new/model.gguf")
                self.assertEqual(refreshed["server_props"]["n_ctx"], 8192)
            finally:
                cartridge.http_json = orig_http


if __name__ == "__main__":
    unittest.main()
