import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import yaml

from llamactl import config, detect, export, installer, manage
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

    def test_concurrency_unit_pins_one_model_to_one_gpu(self):
        model = config.ModelSpec("mixtral", "/models/mixtral.gguf", config.ModelType.MOE)
        config.apply_type_defaults(model, vram_mb=11 * 1024)
        instance = config.ConcurrencyInstance("mixtral", model, gpu_index=1, port=8082)
        unit = config.render_concurrency_unit(
            instance, "/bin/llama-server", "/run/llamactl.env",
        )
        self.assertIn("CUDA_VISIBLE_DEVICES=1", unit)
        self.assertIn("--port 8082", unit)
        self.assertIn("--alias mixtral", unit)
        self.assertIn("Authorization", config.render_cleanup_script())
        self.assertNotIn("--n-cpu-moe", unit)
        self.assertNotIn("--split-mode", unit)

    def test_concurrency_offload_is_per_instance_when_model_is_oversized(self):
        model = config.ModelSpec("mixtral", "/models/mixtral.gguf", config.ModelType.MOE)
        config.apply_concurrency_model_defaults(model)
        instance = config.ConcurrencyInstance(
            "mixtral", model, gpu_index=0, port=8081,
            estimated_model_mb=13_000, gpu_vram_mb=11_264,
        )
        command = config.render_concurrency_command(instance, "/bin/llama-server")
        self.assertIn("--n-cpu-moe 16", command)
        self.assertIn("--no-mmap", command)


class DetectTests(unittest.TestCase):
    def test_detects_all_gpus_and_warns_on_mixed_architectures(self):
        query = (
            "0, GeForce GTX 1080 Ti, 11264, 535.1, 6.1\n"
            "1, GeForce RTX 4090, 24564, 535.1, 8.9"
        )

        def run(command, timeout=10):
            if "--query-gpu=index,name,memory.total,driver_version,compute_cap" in command:
                return query
            return "NVIDIA-SMI 535.1 CUDA Version: 12.4"

        with patch.object(detect.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             patch.object(detect, "_run", side_effect=run):
            inventory = detect.detect_gpu()

        self.assertEqual(inventory.count, 2)
        self.assertEqual([gpu.index for gpu in inventory.devices], [0, 1])
        self.assertEqual([gpu.cuda_arch for gpu in inventory.devices], ["61", "89"])
        self.assertEqual(inventory.primary.name, "GeForce GTX 1080 Ti")
        self.assertEqual(inventory.cuda_arch, "61")
        self.assertTrue(inventory.mixed_architectures)
        self.assertIn("mixed GPU architectures", inventory.warnings[0])


class InstallerTests(unittest.TestCase):
    @staticmethod
    def dual_pascal(cuda_version="12.4"):
        devices = [
            detect.GPUDevice(0, "GTX 1080 Ti", 11264, "6.1", "61", "535"),
            detect.GPUDevice(1, "GTX 1080 Ti", 11264, "6.1", "61", "535"),
        ]
        gpu = detect.GPUInfo(
            present=True, name=devices[0].name, vram_mb=devices[0].vram_mb,
            compute_cap="6.1", cuda_arch="61", count=2, devices=devices,
        )
        cuda = detect.CUDAToolkit(True, cuda_version, "/usr/local/cuda/bin/nvcc")
        return detect.Detected(gpu=gpu, cuda=cuda)

    def test_pascal_with_cuda_13_is_hard_failure(self):
        result = installer.step_check_prereqs(
            InstallPlan(), self.dual_pascal("13.0"), installer.Runner(dry_run=True),
        )
        self.assertFalse(result.ok)
        self.assertIn("CUDA 13+ dropped Pascal support", result.message)
        self.assertIn("CUDA 12.x", result.message)

    def test_concurrency_dry_run_writes_and_verifies_each_instance(self):
        instances = [
            config.ConcurrencyInstance(
                f"model-{gpu}", config.ModelSpec(f"model-{gpu}", f"/models/{gpu}.gguf"),
                gpu, 8081 + gpu,
            )
            for gpu in (0, 1)
        ]
        plan = InstallPlan(mode=config.DeploymentMode.CONCURRENCY, instances=instances)
        log: list[str] = []
        results = installer.run_install(
            plan, self.dual_pascal(), dry_run=True, log=log.append, stop_on_error=False,
        )
        names = [result.name for result in results]
        self.assertIn("concurrency-units", names)
        self.assertIn("concurrency-verify", names)
        self.assertNotIn("llama-swap", names)
        output = "\n".join(log)
        self.assertIn("llamactl-server-gpu0.service", output)
        self.assertIn("http://127.0.0.1:8082/health", output)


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

    def test_gpu_stats_returns_each_cards_vram_and_utilization(self):
        completed = CompletedProcess(
            [], 0, "0, 100, 11264, 5\n1, 200, 11264, 17\n", "",
        )
        with patch.object(manage.subprocess, "run", return_value=completed):
            stats = manage.gpu_stats()
        self.assertEqual([(stat.index, stat.used_mb, stat.total_mb, stat.utilization)
                          for stat in stats], [(0, 100, 11264, 5), (1, 200, 11264, 17)])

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

    def test_pool_modelcheck_iterates_authenticated_instances(self):
        specs = [
            config.ConcurrencyInstance(
                f"model-{gpu}", config.ModelSpec(f"model-{gpu}", f"/{gpu}.gguf"),
                gpu, 8081 + gpu,
            )
            for gpu in (0, 1)
        ]
        pool = manage.ServerPool.from_specs(specs, "secret")
        seen = []

        def ping(client, model, timeout=300):
            seen.append((client.base_url, client._headers(), model))
            return 200

        with patch.object(manage.SwapClient, "ping_model", ping):
            results = manage.modelcheck(pool)

        self.assertEqual(results, [("model-0", 200), ("model-1", 200)])
        self.assertEqual(seen[0][1], {"Authorization": "Bearer secret"})
        self.assertEqual(seen[1][0], "http://127.0.0.1:8082")

    def test_pool_freegpu_stops_every_unit(self):
        pool = manage.ServerPool([
            manage.InstanceEndpoint("a", 0, 8081, "a.service"),
            manage.InstanceEndpoint("b", 1, 8082, "b.service"),
        ])
        completed = CompletedProcess([], 0, "", "")
        with patch.object(manage.subprocess, "run", return_value=completed) as run, \
             patch.object(manage.time, "sleep"), \
             patch.object(manage, "gpu_mem_used_mb", return_value=0), \
             patch.object(manage, "gpu_mem_total_mb", return_value=11264):
            status = manage.freegpu(pool)
        stopped = [call.args[0] for call in run.call_args_list]
        self.assertIn(["systemctl", "stop", "a.service"], stopped)
        self.assertIn(["systemctl", "stop", "b.service"], stopped)
        self.assertIn("gpu1=0/11264 MiB", status)

    def test_tuner_dry_run_pins_the_selected_gpu(self):
        log: list[str] = []
        result = manage.tune_moe(
            "/models/moe.gguf", "/bin/llama-server", vram_budget_mb=11264,
            gpu_index=1, dry_run=True, log=log.append,
        )
        self.assertTrue(result.fit)
        self.assertIn("CUDA_VISIBLE_DEVICES=1", "\n".join(log))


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

    def test_concurrency_bundle_contains_one_unit_per_gpu(self):
        instances = [
            config.ConcurrencyInstance(
                f"model-{gpu}", config.ModelSpec(f"model-{gpu}", f"/models/{gpu}.gguf"),
                gpu, 8081 + gpu, gpu_vram_mb=11264,
            )
            for gpu in (0, 1)
        ]
        plan = InstallPlan(
            mode=config.DeploymentMode.CONCURRENCY, instances=instances,
            cuda_arches=["61"],
        )
        with tempfile.TemporaryDirectory() as directory:
            files = export.export_bundle(plan, directory)
            names = {Path(path).name for path in files}
            self.assertEqual(names, {
                "setup.sh", "README.txt", "llamactl-server-gpu0.service",
                "llamactl-server-gpu1.service",
            })
            setup = (Path(directory) / "setup.sh").read_text()
            self.assertIn("openssl rand -hex 32", setup)
            self.assertNotRegex(setup, r"sk-[0-9a-f]{64}")
            self.assertNotIn("llama-swap.service", setup)


if __name__ == "__main__":
    unittest.main()
