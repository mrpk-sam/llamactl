import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from llamactl import config, export, manage
from llamactl.installer import InstallPlan


class ConfigTests(unittest.TestCase):
    def test_model_type_detection_and_defaults(self):
        self.assertEqual(config.guess_model_type("gemma-3-Q4_K_M.gguf"), config.ModelType.GEMMA)
        self.assertEqual(config.guess_model_type("Mixtral-8x7B.gguf"), config.ModelType.MOE)
        self.assertEqual(config.guess_model_type("Llama-3.gguf"), config.ModelType.DENSE)

        spec = config.ModelSpec("mixtral", "/models/mixtral.gguf", config.ModelType.MOE)
        config.apply_type_defaults(spec, vram_mb=12 * 1024)
        self.assertTrue(spec.no_mmap)
        self.assertTrue(spec.jinja)
        self.assertEqual(spec.health_timeout, 300)

    def test_rendered_config_is_valid_yaml_and_keeps_secret_external(self):
        spec = config.ModelSpec("llama", "/models/llama.gguf")
        rendered = config.render_config_yaml([spec], "/bin/llama-server")
        parsed = yaml.safe_load(rendered)
        self.assertEqual(parsed["apiKeys"], ["${env.LLAMA_SWAP_API_KEY}"])
        self.assertIn("llama", parsed["models"])
        self.assertIn("-m /models/llama.gguf", parsed["models"]["llama"]["cmd"])

    def test_api_keys_are_random_and_well_formed(self):
        first = config.gen_api_key()
        second = config.gen_api_key()
        self.assertRegex(first, r"^sk-[0-9a-f]{64}$")
        self.assertNotEqual(first, second)


class ManageTests(unittest.TestCase):
    def test_derive_model_name(self):
        self.assertEqual(manage.derive_model_name("Qwen_3.5-Q4_K_M.gguf"), "qwen-3-5")
        self.assertEqual(manage.derive_model_name("Qwen3-4B.IQ4_XS.gguf"), "qwen3-4b")
        self.assertEqual(manage.derive_model_name("Gemma-4B-BF16.GGUF"), "gemma-4b")

    def test_verify_gguf_header(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = Path(directory) / "valid.gguf"
            invalid = Path(directory) / "invalid.gguf"
            valid.write_bytes(b"GGUFdata")
            invalid.write_bytes(b"nope")
            self.assertTrue(manage.verify_gguf_header(str(valid)))
            self.assertFalse(manage.verify_gguf_header(str(invalid)))

    def test_search_hf_gguf_returns_pinned_download_options(self):
        search_response = [{
            "id": "example/Qwen-GGUF",
            "sha": "abc123",
            "downloads": 42,
            "private": False,
            "gated": False,
            "siblings": [
                {"rfilename": "Qwen-Q4_K_M.gguf"},
                {"rfilename": "Qwen-mmproj.gguf"},
                {"rfilename": "Qwen-00001-of-00002.gguf"},
                {"rfilename": "README.md"},
            ],
        }]
        detail_response = {"siblings": [
            {"rfilename": "Qwen-Q4_K_M.gguf", "size": 4_294_967_296},
        ]}
        with patch.object(manage, "_hf_get_json", side_effect=[search_response, detail_response]) as get:
            results = manage.search_hf_gguf("Qwen", limit=10)

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.quantization, "Q4_K_M")
        self.assertEqual(result.size_bytes, 4_294_967_296)
        self.assertEqual(
            result.url,
            "https://huggingface.co/example/Qwen-GGUF/resolve/abc123/Qwen-Q4_K_M.gguf?download=true",
        )
        self.assertIn("4.0 GiB", result.display_label)
        self.assertIn("filter=gguf", get.call_args_list[0].args[0])

    def test_gguf_url_helpers_handle_download_query(self):
        url = "https://huggingface.co/example/model/resolve/main/My%20Model-Q8_0.gguf?download=true"
        self.assertTrue(manage.is_gguf_url(url))
        self.assertEqual(manage.gguf_filename_from_url(url), "My Model-Q8_0.gguf")


class ExportTests(unittest.TestCase):
    def test_bundle_contains_expected_files_without_a_baked_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            files = export.export_bundle(InstallPlan(), directory)
            names = {Path(path).name for path in files}
            self.assertEqual(
                names,
                {
                    "setup.sh",
                    "config.yaml.tmpl",
                    "llama-swap.service",
                    "cleanup.sh",
                    "cleanup.service",
                    "cleanup.timer",
                    "README.txt",
                },
            )
            setup = (Path(directory) / "setup.sh").read_text()
            self.assertIn("openssl rand -hex 32", setup)
            self.assertNotRegex(setup, r"sk-[0-9a-f]{64}")


if __name__ == "__main__":
    unittest.main()
