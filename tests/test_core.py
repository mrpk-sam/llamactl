import hashlib
import http.server
import json
import os
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from ruamel.yaml import YAML

from llamactl import chat, cli, config, detect, export, gguf, installer, manage, ops, progress, state, swapconfig

LIVE_CONFIG = """\
# my notes
apiKeys:
  - "${env.LLAMA_SWAP_API_KEY}"
macros:
  srv: /opt/llama-server
models:
  "chat":   # the main one
    cmd: |
      taskset -c 0,2 /opt/llama-server -t 8
      -m /models/chat.gguf --port ${PORT}
      --n-cpu-moe 6 -c 65536 --chat-template-kwargs '{"a": false}'
    env:
      - "LLAMA_X=1"
    ttl: 600
groups:
  heavy:
    swap: true
    members:
      - "chat"
"""


def parse(text):
    return YAML(typ="safe").load(text)


def write_gguf(path, arch="llama", **numbers):
    """A GGUF header with the given metadata, and no tensors."""
    def text(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    items = [text("general.architecture") + struct.pack("<I", 8) + text(arch)]
    items += [text(f"{arch}.{key}") + struct.pack("<II", 4, value) for key, value in numbers.items()]
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(items))


def machine(arch="61", count=2, vram=11264, cuda="12.4", driver="580.1", supports=True, **kwargs):
    devices = [detect.GPUDevice(i, "GTX 1080 Ti", vram, "6.1", arch, driver) for i in range(count)]
    gpu = detect.GPUInfo(bool(devices), "GTX 1080 Ti", vram, "6.1", arch, driver, None, count, devices)
    toolkit = detect.CUDAToolkit(True, cuda, "/usr/bin/nvcc", supports) if cuda else detect.CUDAToolkit()
    system = detect.SystemInfo("cpu", 8, 32000, 28000, "ubuntu", "Ubuntu 24.04", "x86_64", True)
    return detect.Detected(gpu=gpu, cuda=toolkit, system=system, **kwargs)


class Sandbox(unittest.TestCase):
    """Keeps every path llamactl writes to inside a temporary folder."""
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        for target, name, value in ((state, "ETC", self.dir / "etc"), (state, "STATE", self.dir / "state"),
                                    (state, "LOGS", self.dir / "log"), (installer, "SYSTEMD_DIR", str(self.dir / "units"))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.log = []


class ConfigTests(Sandbox):
    def test_removed_flag_is_only_used_where_it_still_exists(self):
        spec = config.ModelSpec("m", "/m.gguf", n_cpu_moe=4, in_ram=True)
        self.assertIn("--load-mode none", spec.build_cmd("srv"))
        self.assertNotIn("--no-mmap", spec.build_cmd("srv"))
        old = config.ServerFeatures.from_help("--ctx-size N\n--no-mmap\n--n-cpu-moe N")
        self.assertIn("--no-mmap", spec.build_cmd("srv", old))
        self.assertNotIn("--load-mode", spec.build_cmd("srv", old))

    def test_settings_come_from_the_file_not_its_name(self):
        path = self.dir / "looks-dense.gguf"
        write_gguf(path, "qwen4", block_count=40, expert_count=128, context_length=8192, embedding_length=2048,
                   **{"attention.head_count": 16, "attention.head_count_kv": 4})
        os.truncate(path, 20 * 1024 ** 3)
        spec = config.apply_type_defaults(config.ModelSpec("m", str(path)), 12282)
        self.assertEqual((spec.mtype, spec.ctx, spec.in_ram), (config.ModelType.MOE, 8192, True))
        self.assertTrue(10 < spec.n_cpu_moe < 40)
        two_cards = config.apply_type_defaults(config.ModelSpec("m", str(path)), 2 * 12282, 2)
        self.assertIsNone(two_cards.n_cpu_moe)

    def test_dense_model_larger_than_the_card_is_left_to_llama_cpp(self):
        path = self.dir / "dense.gguf"
        write_gguf(path, block_count=60, context_length=32768)
        os.truncate(path, 20 * 1024 ** 3)
        spec = config.apply_type_defaults(config.ModelSpec("m", str(path)), 12282)
        self.assertNotIn("-ngl", spec.build_cmd("srv"))

    def test_new_config_keeps_the_key_out_and_quotes_paths(self):
        text = config.render_config_yaml([config.ModelSpec("m", "/a b/m.gguf", gpu=1)], "/bin/llama-server")
        parsed = parse(text)
        self.assertEqual(parsed["apiKeys"], ["${env.LLAMA_SWAP_API_KEY}"])
        self.assertIn("-m '/a b/m.gguf'", parsed["models"]["m"]["cmd"])
        self.assertIn("CUDA_VISIBLE_DEVICES=1", parsed["models"]["m"]["env"])
        self.assertEqual(parse(config.render_config_yaml([], "srv"))["models"], {})

    def test_instance_unit_pins_the_gpu_and_hides_the_key(self):
        instance = config.make_instance(1, 8082, "chat", "/models/chat.gguf")
        unit = config.render_concurrency_unit(instance, "/bin/llama-server", "/etc/key.env")
        self.assertIn("CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID", unit)
        self.assertIn("--port 8082", unit)
        self.assertNotIn("--api-key", unit)
        instance.model.extra_flags = ["-rea", "off"]
        self.assertEqual(config.instance_from_dict(config.instance_to_dict(instance)), instance)

    def test_a_model_too_big_for_its_gpu_still_starts(self):
        path = self.dir / "big.gguf"
        write_gguf(path, block_count=32, embedding_length=4096, **{"attention.head_count": 32,
                                                                         "attention.head_count_kv": 4})
        for size, everything in ((4, True), (7.9, False)):
            os.truncate(path, int(size * 1024 ** 3))
            instance = config.make_instance(0, 8081, "big", str(path))
            command = config.render_concurrency_command(instance, "srv", 8192)
            self.assertEqual("-ngl 99" in command, everything, command)


class SwapConfigTests(Sandbox):
    def setUp(self):
        super().setUp()
        self.path = self.dir / "config.yaml"
        self.path.write_text(LIVE_CONFIG)
        self.path.chmod(0o640)

    def test_adding_a_model_changes_nothing_else(self):
        self.assertTrue(swapconfig.add_model(str(self.path), config.ModelSpec("new", "/new.gguf"), "/srv",
                                             log=self.log.append))
        text = self.path.read_text()
        added = parse(text)["models"].pop("new")
        self.assertIn("-m /new.gguf", added["cmd"])
        for line in LIVE_CONFIG.splitlines():
            self.assertIn(line, text)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)
        self.assertFalse(swapconfig.add_model(str(self.path), config.ModelSpec("chat", "/x"), "/srv", log=self.log.append))

    def test_adding_to_an_empty_config(self):
        self.path.write_text(config.render_config_yaml([], "srv"))
        self.assertTrue(swapconfig.add_model(str(self.path), config.ModelSpec("a", "/a.gguf"), "/srv", log=self.log.append))
        self.assertIn("\n    cmd: |\n", self.path.read_text())

    def test_remove_also_leaves_the_groups(self):
        swapconfig.remove_model(str(self.path), "chat", log=self.log.append)
        parsed = parse(self.path.read_text())
        self.assertEqual((parsed["models"], parsed["groups"]["heavy"]["members"]), ({}, []))

    def test_tuning_edits_one_number(self):
        swapconfig.set_n_cpu_moe(str(self.path), "chat", 9, log=self.log.append)
        self.assertEqual(self.path.read_text(), LIVE_CONFIG.replace("--n-cpu-moe 6", "--n-cpu-moe 9"))

    def test_keep_loaded_goes_on_and_off(self):
        plan = installer.InstallPlan(config_path=str(self.path))

        def keep(on):
            self.assertTrue(swapconfig.edit_model(str(self.path), "chat", keep=on, log=self.log.append))
            return parse(self.path.read_text()), ops.model_rows(plan)[0].keep
        self.assertFalse(ops.model_rows(plan)[0].keep)
        config_now, shown = keep(True)
        self.assertEqual((config_now["models"]["chat"]["ttl"], config_now["hooks"], shown),
                         (0, {"on_startup": {"preload": ["chat"]}}, True))
        self.assertIn("# the main one", self.path.read_text())
        self.assertEqual((keep(False)[1], self.path.read_text()), (False, LIVE_CONFIG))
        self.path.write_text(LIVE_CONFIG + "hooks:\n  on_startup:\n    preload: [other]\n")
        self.assertEqual(keep(True)[0]["hooks"]["on_startup"]["preload"], ["other", "chat"])
        self.assertIn("other also loads", "\n".join(self.log))
        swapconfig.remove_model(str(self.path), "chat", log=self.log.append)
        self.assertEqual(parse(self.path.read_text())["hooks"]["on_startup"]["preload"], ["other"])

    def test_rejected_config_is_not_saved_and_the_key_is_not_shown(self):
        env = self.dir / "key.env"
        env.write_text("LLAMA_SWAP_API_KEY=topsecretvalue\n")
        fake = self.dir / "llama-swap"
        fake.write_text('#!/bin/sh\ncase "$*" in --help) echo -validate;; *) echo "bad $LLAMA_SWAP_API_KEY"; exit 1;; esac\n')
        fake.chmod(0o755)
        self.assertFalse(swapconfig.add_model(str(self.path), config.ModelSpec("n", "/n"), "/srv", swap_bin=str(fake),
                                              env_file=str(env), log=self.log.append))
        self.assertEqual(self.path.read_text(), LIVE_CONFIG)
        self.assertNotIn("topsecretvalue", "\n".join(self.log))
        self.assertIn("bad [key]", "\n".join(self.log))


class StateTests(Sandbox):
    def test_rollback_restores_and_removes(self):
        old, new, link = self.dir / "old", self.dir / "new", self.dir / "current"
        old.write_text("before")
        old.chmod(0o600)
        link.symlink_to("v1")
        run = state.Run("test")
        run.write(old, "after")
        run.write(new, "created")
        run.link(link, "v2")
        self.assertEqual(old.stat().st_mode & 0o777, 0o600)
        self.assertTrue(state.rollback(log=self.log.append))
        self.assertEqual((old.read_text(), new.exists(), os.readlink(link)), ("before", False, "v1"))
        self.assertFalse(state.rollback(log=self.log.append))

    def test_rollback_does_not_discard_later_edits(self):
        path = self.dir / "file"
        path.write_text("before")
        state.Run("test").write(path, "after")
        path.write_text("edited by hand")
        self.assertFalse(state.rollback(log=self.log.append))
        self.assertEqual(path.read_text(), "edited by hand")
        self.assertTrue(state.rollback(log=self.log.append, force=True))
        self.assertEqual(path.read_text(), "before")

    def test_interrupted_write_keeps_the_old_file(self):
        path = self.dir / "file"
        path.write_text("before")
        with patch.object(state.os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            state.atomic_write(path, "after")
        self.assertEqual(path.read_text(), "before")
        self.assertEqual([p.name for p in self.dir.iterdir() if p.is_file()], ["file"])


class DetectTests(Sandbox):
    def test_gpus_are_listed_separately(self):
        query = "0, GeForce GTX 1080 Ti, 11264, 580.1, 6.1\n1, GeForce RTX 4090, 24564, 580.1, 8.9"
        with patch.object(detect.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             patch.object(detect, "_run", side_effect=lambda cmd, timeout=10: query if len(cmd) > 1 else "CUDA UMD Version: 13.0"):
            found = detect.detect_gpu()
        self.assertEqual([g.cuda_arch for g in found.devices], ["61", "89"])
        self.assertEqual(found.cuda_umd_version, "13.0")
        self.assertIn("mixed GPU architectures", found.warnings[0])

    def test_picks_the_cuda_that_can_build_for_pascal(self):
        def run(cmd, timeout=10):
            new = "cuda13" in cmd[0]
            if cmd[1] == "--version":
                return f"release {'13.3' if new else '12.4'}, V1"
            return "compute_75\ncompute_89" if new else "compute_61\ncompute_89"
        with patch.object(detect, "nvcc_candidates", return_value=["/cuda13/nvcc", "/usr/bin/nvcc"]), \
             patch.object(detect, "_run", side_effect=run):
            self.assertEqual(detect.detect_cuda_toolkit(["61"]).nvcc_path, "/usr/bin/nvcc")
            self.assertEqual(detect.detect_cuda_toolkit(["89"]).nvcc_path, "/cuda13/nvcc")

    def test_reads_an_existing_service(self):
        cfg_path = self.dir / "config.yaml"
        cfg_path.write_text(LIVE_CONFIG)
        shown = (f"LoadState=loaded\nActiveState=active\nMainPID=42\nEnvironmentFiles=/x/key.env (ignore_errors=no)\n"
                 f"ExecStart={{ path=/x/llama-swap ; argv[]=/x/llama-swap --config {cfg_path} --listen=:9000 -watch-config ; "
                 "ignore_errors=no ; pid=42 }")

        def run(cmd, timeout=10):
            return "llama-swap.service enabled enabled" if "list-unit-files" in cmd else shown
        with patch.object(detect.shutil, "which", return_value="/bin/x"), patch.object(detect, "_run", side_effect=run):
            stack = detect.detect_stack()
        self.assertEqual((stack.unit, stack.active, stack.env_file, stack.listen, stack.watch_config, stack.server_bin, stack.models),
                         ("llama-swap.service", True, "/x/key.env", ":9000", True, "/opt/llama-server", 1))


class InstallerTests(Sandbox):
    def plan(self, det, **overrides):
        plan = installer.build_plan(det, **overrides)
        for name in ("swap_dir", "models_dir"):
            setattr(plan, name, str(self.dir / name))
        if not plan.adopted:
            plan.swap_bin, plan.config_path, plan.env_file = (
                str(self.dir / n) for n in ("llama-swap", "config.yaml", "key.env"))
        plan.server_env_file = str(self.dir / "server.env")
        return plan

    def existing(self):
        (self.dir / "live.yaml").write_text(LIVE_CONFIG)
        (self.dir / "live.env").write_text("LLAMA_SWAP_API_KEY=original\n")
        for name in ("llama-swap", "llama-server"):
            (self.dir / name).write_text("#!/bin/sh\n")
            (self.dir / name).chmod(0o755)
        return detect.ExistingStack("my-llama-swap.service", True, False, 1, str(self.dir / "llama-swap"),
                                    str(self.dir / "live.yaml"), str(self.dir / "live.env"), "127.0.0.1:9000", True,
                                    str(self.dir / "llama-server"), 1)

    def test_a_live_stack_is_adopted_untouched(self):
        det = machine(stack=self.existing())
        plan = self.plan(det)
        self.assertEqual((plan.swap_url, plan.use_api_key), ("http://127.0.0.1:9000", True))
        with patch.object(installer.os, "geteuid", return_value=0), \
             patch.object(installer.Runner, "sh", side_effect=AssertionError("ran a command")), \
             patch.object(installer.detect, "port_in_use", return_value=True), \
             patch.object(installer, "http_status", side_effect=lambda url, key="", timeout=5: 200 if key == "original" else 401):
            results = installer.run_install(plan, det, dry_run=False, log=self.log.append)
        self.assertTrue(all(r.ok for r in results), self.log)
        self.assertEqual((self.dir / "live.yaml").read_text(), LIVE_CONFIG)
        self.assertEqual((self.dir / "live.env").read_text(), "LLAMA_SWAP_API_KEY=original\n")
        self.assertEqual([c["path"] for c in state.runs()[0]["changes"]], [str(self.dir / "etc/settings.json")])

    def test_dry_run_writes_nothing(self):
        det = machine()
        before = sorted(self.dir.rglob("*"))
        with patch.object(installer.detect, "port_in_use", return_value=False), \
             patch.object(installer, "_free_gb", return_value=100), \
             patch.object(installer, "resolve_engine_ref", return_value="v1"), \
             patch.object(installer, "missing_packages", return_value=["cmake"]), \
             patch.object(installer.subprocess, "Popen", wraps=subprocess.Popen) as started:
            results = installer.run_install(self.plan(det), det, dry_run=True, log=self.log.append)
        self.assertTrue(all(r.ok for r in results), self.log)
        self.assertEqual(sorted(self.dir.rglob("*")), before)
        changing = [c.args[0] for c in started.call_args_list if c.args[0][0] in ("bash", "git", "cmake", "systemctl", "apt-get")]
        self.assertEqual(changing, [])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61", "\n".join(self.log))

    def problems(self, det, port_used=False, free=100, **overrides):
        with patch.object(installer.detect, "port_in_use", return_value=port_used), \
             patch.object(installer, "_free_gb", return_value=free):
            return "\n".join(installer.check(self.plan(det, **overrides), det).problems)

    def test_blocking_problems_are_found_before_anything_changes(self):
        self.assertEqual(self.problems(machine()), "")
        self.assertIn("no working NVIDIA GPU", self.problems(machine(count=0)))
        self.assertIn("port 8080 is already used", self.problems(machine(), port_used=True))
        self.assertIn("5 GB free", self.problems(machine(), free=5))
        container = detect.ExistingStack(active=True, container=True, pid=5, swap_bin="/app/llama-swap")
        self.assertIn("container", self.problems(machine(stack=container)))
        model = config.make_instance(5, 8081, "a", "/missing.gguf")
        found = self.problems(machine(stack=self.existing()), instances=[model], mode=config.DeploymentMode.CONCURRENCY)
        for text in ("no GPU 5", "/missing.gguf"):
            self.assertIn(text, found)
        by_hand = detect.ExistingStack(active=True, pid=5, swap_bin="/opt/llama-swap")
        self.assertIn("compete for the same GPUs", self.problems(
            machine(stack=by_hand), instances=[model], mode=config.DeploymentMode.CONCURRENCY))

    def test_one_model_per_gpu_takes_over_from_llama_swap_and_back(self):
        det = machine(stack=self.existing())
        write_gguf(self.dir / "a.gguf")
        units = Path(installer.SYSTEMD_DIR)
        units.mkdir()
        old = units / "llamactl-server-gpu1.service"        # GPU 1 kept a model before
        old.write_text("old")
        on, ran = {"my-llama-swap.service", old.name}, []

        def sh(runner, cmd, **_):
            ran.append(cmd)
            verb, unit = cmd.split()[1], cmd.split()[-1]
            (on.add if verb == "enable" else on.discard if verb == "disable" else str)(unit)
            return True, ""

        def systemctl(args, **_):
            if args[1] in ("enable", "start"):
                on.add(args[2])
            elif args[1] in ("disable", "stop"):
                on.discard(args[2])
            return CompletedProcess(args, 0 if not args[1].startswith("is-") or args[-1] in on else 3, "", "")
        with patch.object(installer.os, "geteuid", return_value=0), patch.object(installer.Runner, "sh", sh), \
             patch.object(installer.subprocess, "run", systemctl), patch.object(state.shutil, "which", return_value="x"), \
             patch.object(installer.detect, "port_in_use", return_value=False), \
             patch.object(installer, "http_status", return_value=200):
            plan = self.plan(det, mode=config.DeploymentMode.CONCURRENCY,
                             instances=[config.make_instance(0, 8081, "a", str(self.dir / "a.gguf"))])
            results = installer.run_install(plan, det, dry_run=False, log=self.log.append)
            self.assertTrue(all(r.ok for r in results), self.log)
            self.assertIn("this stops llama-swap", "\n".join(self.log))
            self.assertEqual(on, {"llamactl-server-gpu0.service"})
            self.assertTrue(state.rollback(log=self.log.append))
            self.assertEqual(on, {"my-llama-swap.service", old.name})
            on.clear()
            on.add(old.name)
            results = installer.run_install(self.plan(det), det, dry_run=False, log=self.log.append)
            self.assertTrue(all(r.ok for r in results), self.log)
            self.assertEqual(on, {"my-llama-swap.service"})

    def test_a_missing_cuda_compiler_is_part_of_the_plan(self):
        for det in (machine(cuda=None), machine(cuda="13.0", supports=False)):
            self.assertEqual(self.problems(det), "")
            with patch.object(installer.detect, "port_in_use", return_value=False), \
                 patch.object(installer, "_free_gb", return_value=100):
                self.assertIn("will download", "\n".join(installer.check(self.plan(det), det).notes))
        self.assertIn("can't build for architecture 35", self.problems(machine(arch="35", cuda=None)))
        for command in ("install", "doctor"):
            cli.build_parser().parse_args([command, "--install-cuda"])     # was needed in 0.2.0

    def test_apt_must_not_touch_the_driver_or_remove_packages(self):
        safe = "Inst nvidia-cuda-toolkit (12.0)\nInst nvidia-cuda-dev (12.0)\nInst libnvidia-ml-dev (12)\nInst cmake (3)\nInst linux-libc-dev (6)"
        self.assertEqual(installer.unsafe_apt_plan(safe), [])
        for line in ("Remv docker.io [24]", "Inst libnvidia-compute-580 (580)", "Inst nvidia-driver-590 (590)",
                     "Inst linux-image-generic (6)"):
            self.assertEqual(len(installer.unsafe_apt_plan(safe + "\n" + line)), 1, line)

    def test_picks_an_older_compiler_when_gcc_is_too_new(self):
        with patch.object(installer.shutil, "which", side_effect=lambda n: "/usr/bin/g++-13" if n == "g++-13" else None):
            self.assertEqual(installer.host_compiler("12.9.1", "15.2.0"), ("/usr/bin/g++-13", None))
        with patch.object(installer.shutil, "which", return_value=None):
            self.assertEqual(installer.host_compiler("12.9.1", "15.2.0"), ("/usr/bin/g++-14", "g++-14"))
        self.assertEqual(installer.host_compiler("12.9.1", "13.3.0"), (None, None))
        self.assertEqual(installer.host_compiler("13.3", "15.2.0"), (None, None))

    def test_cuda_headers_are_adapted_only_to_newer_c_libraries(self):
        header = self.dir / "include/crt/math_functions.h"
        header.parent.mkdir(parents=True)
        line = "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 {}(double x);\n"
        original = line.format("rsqrt") + line.format("sinpi") + line.format("sqrt")
        for libc, changed in (("glibc 2.39", 0), ("glibc 2.41", 1), ("glibc 2.43", 2)):
            header.write_text(original)
            self.assertEqual(installer.adapt_cuda_headers(self.dir, libc), changed)
            self.assertEqual(header.read_text().count("noexcept"), changed)

    def test_keys_never_reach_the_log(self):
        runner = installer.Runner(dry_run=False, log=self.log.append)
        runner.sh("echo sk-0123456789abcdef; echo LLAMA_API_KEY=hello")
        text = "\n".join(self.log) + runner.logfile.read_text()
        self.assertNotIn("0123456789abcdef", text)
        self.assertNotIn("KEY=hello", runner.logfile.read_text().split("\n", 1)[1])

    def test_addresses(self):
        for listen, url in ((":8080", "http://127.0.0.1:8080"), ("0.0.0.0:81", "http://127.0.0.1:81"),
                            ("10.0.0.5:9", "http://10.0.0.5:9")):
            self.assertEqual(installer.url_for(listen), url)


class ManageTests(Sandbox):
    def test_model_list_is_returned(self):
        with patch.object(manage.SwapClient, "_get", return_value=(200, '{"data": [{"id": "a"}]}')):
            self.assertEqual(manage.SwapClient().list_models(), ["a"])
        with patch.object(manage.SwapClient, "_get", return_value=(401, "")):
            self.assertEqual(manage.SwapClient().models_status(), (401, []))

    def test_names(self):
        for filename, name in (("Qwen_3.5-Q4_K_M.gguf", "qwen-3-5"), ("Qwen3-4B.IQ4_XS.gguf", "qwen3-4b"),
                               ("Big-UD-Q4_K_XL-00001-of-00002.gguf", "big"), ("Gemma-4B-BF16.GGUF", "gemma-4b")):
            self.assertEqual(manage.derive_model_name(filename), name)

    def test_search_offers_complete_models_only(self):
        files = {"A-Q4_K_M.gguf": 1, "mmproj-A.gguf": 1, "B-Q8_0-00001-of-00002.gguf": 2, "B-Q8_0-00002-of-00002.gguf": 3,
                 "C-Q8_0-00001-of-00002.gguf": 9}
        found = [{"id": "x/y", "sha": "abc", "siblings": [{"rfilename": f} for f in files]}]
        sizes = {"siblings": [{"rfilename": f, "size": s} for f, s in files.items()]}
        with patch.object(manage, "_hf_get_json", side_effect=[found, sizes]):
            results = manage.search_hf_gguf("a")
        self.assertEqual([(r.filename, r.parts, r.size_bytes) for r in results],
                         [("A-Q4_K_M.gguf", 1, 1), ("B-Q8_0-00001-of-00002.gguf", 2, 5)])
        self.assertIn("/resolve/abc/", results[0].url)

    def test_search_for_the_limit_always_ends_at_the_smallest(self):
        for high in (0, 1, 24, 61):
            for limit in range(high + 2):
                for guess in (0, high // 2, high, 99):
                    tried = []

                    def fits(n):
                        tried.append(n)
                        return n >= limit
                    self.assertEqual(manage.smallest_that_fits(fits, 0, high, guess), limit if limit <= high else None)
                    self.assertEqual(len(tried), len(set(tried)))
                    self.assertLess(len(tried), 10)

    def test_tuning_uses_the_models_own_command(self):
        words, path = manage.server_command(parse(LIVE_CONFIG)["models"]["chat"]["cmd"])
        self.assertEqual(path, "/models/chat.gguf")
        self.assertEqual(words[:4], ["taskset", "-c", "0,2", "/opt/llama-server"])
        self.assertNotIn("--n-cpu-moe", words)
        self.assertIn('{"a": false}', words)
        resized, _ = manage.server_command(parse(LIVE_CONFIG)["models"]["chat"]["cmd"], 4096)
        self.assertEqual(resized[resized.index("--port") + 2:][0:2], ["-c", "4096"])
        self.assertIsNone(manage.server_command("python x.py")[0])

    def test_pool_stops_every_unit(self):
        pool = manage.ServerPool([manage.InstanceEndpoint("a", 0, 8081, "a.service"),
                                  manage.InstanceEndpoint("b", 1, 8082, "b.service")])
        with patch.object(manage.subprocess, "run", return_value=CompletedProcess([], 0, "", "")) as run:
            self.assertTrue(pool.stop_all())
        self.assertEqual([c.args[0][2] for c in run.call_args_list], ["a.service", "b.service"])


class ExportTests(Sandbox):
    def export(self, **overrides):
        plan = installer.build_plan(machine(), engine_ref="v1.2.0", **overrides)
        files = {Path(f).name: Path(f).read_text() for f in export.export_bundle(plan, str(self.dir / "out"))}
        subprocess.run(["bash", "-n", str(self.dir / "out/setup.sh")], check=True)
        self.assertNotRegex(files["setup.sh"], r"sk-[0-9a-f]{20}|@[A-Z_]+@")
        return files

    def test_swap_bundle(self):
        files = self.export()
        self.assertEqual(set(files), {"setup.sh", "config.yaml", "llama-swap.service", "README.txt"})
        self.assertIn("CUDA_ARCHES=61", files["setup.sh"])

    def test_concurrency_bundle(self):
        files = self.export(mode=config.DeploymentMode.CONCURRENCY,
                            instances=[config.make_instance(g, 8081 + g, f"m{g}", "/m.gguf") for g in (0, 1)])
        self.assertEqual(set(files), {"setup.sh", "README.txt", "llamactl-server-gpu0.service", "llamactl-server-gpu1.service"})


class CliTests(Sandbox):
    def test_changes_need_a_confirmation(self):
        with patch.object(cli.detect_mod, "detect_all", return_value=machine()), \
             patch.object(cli.os, "geteuid", return_value=0), patch.object(cli.sys.stdin, "isatty", return_value=False), \
             patch.object(installer, "run_install", return_value=[installer.StepResult("x", True)]) as run, \
             patch("builtins.print"):
            self.assertEqual(cli.main(["install"]), 1)
            self.assertEqual([c.kwargs["dry_run"] for c in run.call_args_list], [True])

    def test_detect_prints_json(self):
        with patch.object(cli.detect_mod, "detect_all", return_value=machine()), patch("builtins.print") as out:
            self.assertEqual(cli.main(["detect"]), 0)
        self.assertEqual(json.loads(out.call_args.args[0])["gpu"]["count"], 2)


class AppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from llamactl import app
        self.app = app
        rows = [ops.ModelRow("chat", 5 << 30, "8192"), ops.ModelRow("code", server=False)]
        reply = '{"data": [{"id": "chat"}, {"id": "code"}], "running": [{"model": "chat", "state": "ready"}]}'
        for target, name, value in ((app.detect_mod, "detect_all", lambda: machine(stack=detect.ExistingStack(
                                        "llama-swap.service", True, watch_config=True, models=2))),
                                    (manage.SwapClient, "_get", lambda *a, **k: (200, reply)),
                                    (app.ops, "model_rows", lambda plan: rows), (app.os, "geteuid", lambda: 0)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        app.STATE.load()

    async def test_tabs_and_live_state_in_a_small_window(self):
        async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            table = pilot.app.query_one("#models")
            self.assertEqual([str(table.get_row_at(i)[0]) for i in range(2)], ["●", " "])
            for key, tab in (("2", "models-tab"), ("3", "setup"), ("1", "overview")):
                await pilot.press(key)
                self.assertEqual(pilot.app.query_one("TabbedContent").active, tab)

    async def test_removing_asks_twice_when_a_model_is_loaded(self):
        with patch.object(swapconfig, "remove_model", return_value=True) as remove:
            async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
                await pilot.press("2")
                await pilot.pause(0.3)
                await pilot.press("d", "enter")        # Enter lands on Cancel
                await pilot.pause(0.2)
                remove.assert_not_called()
                await pilot.press("d", "y")
                await pilot.pause(0.5)                  # now: this unloads chat, continue?
                remove.assert_not_called()
                await pilot.press("y")
                await pilot.pause(0.3)
                self.assertEqual(remove.call_args.args[1], "chat")

    async def test_tune_points_to_edit_for_an_ordinary_model(self):
        with patch.object(self.app.ops, "can_tune", return_value=False), patch.object(manage, "freegpu") as freed:
            async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
                await pilot.press("2")
                await pilot.pause(0.3)
                await pilot.press("t")
                await pilot.pause(0.3)
                self.assertIn("press e", " ".join(n.message for n in pilot.app._notifications))
                self.assertIsNone(pilot.app.job)
                freed.assert_not_called()

    async def test_editing_the_context(self):
        with patch.object(swapconfig, "edit_model", return_value=True) as change:
            async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
                await pilot.press("2")
                await pilot.pause(0.3)
                await pilot.press("e")
                await pilot.pause(0.2)
                pilot.app.screen.query_one("#new-ctx").value = "32768"
                pilot.app.screen.query_one("#keep").value = True
                await pilot.press("enter")
                await pilot.pause(0.5)
                change.assert_not_called()              # chat is loaded, so it asks first
                await pilot.press("y")
                await pilot.pause(0.3)
                self.assertEqual((change.call_args.args[1], change.call_args.kwargs["ctx"]), ("chat", 32768))
                self.assertTrue(change.call_args.kwargs["keep"])
                self.assertNotIn("helper", change.call_args.kwargs)

    async def test_editing_the_loops(self):
        with patch.object(swapconfig, "edit_model", return_value=True) as change, \
                patch.object(self.app.ops, "loop_range", return_value=(2, 4)), \
                patch.object(self.app.ops, "loops_setting", side_effect=lambda row, n: f"dory2.num_loops=int:{n}"):
            async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
                await pilot.press("2")
                await pilot.pause(0.3)
                await pilot.press("e")
                await pilot.pause(0.2)
                save = pilot.app.screen.query_one("#save")
                self.assertTrue(pilot.app.screen.region.contains_region(save.region))       # still fits
                pilot.app.screen.query_one("#loops").value = 4
                await pilot.pause(0.2)
                save.press()
                await pilot.pause(0.5)
                await pilot.press("y")
                await pilot.pause(0.3)
                self.assertEqual(change.call_args.kwargs["loops"], "dory2.num_loops=int:4")

    async def test_choosing_a_model_for_each_gpu(self):
        gemma = ops.ModelRow("gemma", 7 << 30, "32768", path="/m/gemma.gguf", helper=True,
                             flags=["-md", "/m/mtp.gguf", "--spec-type", "draft-mtp"])
        rows = [gemma, ops.ModelRow("small", 2 << 30, path="/m/small-Q4_K_M.gguf", configured=False)]
        with patch.object(self.app.ops, "available_models", return_value=rows), \
             patch.object(manage, "download_gguf", return_value="/m/new-Q4_K_M.gguf"):
            self.app.STATE.plan.models_dir = "/m"
            async with self.app.LlamactlApp().run_test(size=(80, 40)) as pilot:
                app, chosen = pilot.app, lambda: [(i.gpu_index, i.name, i.port) for i in self.app.STATE.instances]
                await pilot.press("3")
                app.query_one("#mode").value = "concurrency"
                await pilot.pause(0.3)
                select = app.query_one("#keep-0")
                self.assertEqual([str(label).split("  ")[0] for label, _ in select._options],
                                 ["Nothing", "gemma", "small-Q4_K_M.gguf", "Add another model…"])
                self.assertFalse(self.app.STATE.concurrency)            # nothing is installed yet
                self.assertEqual(app.query_one("#models").row_count, 2)
                select.value = 0
                await pilot.pause(0.3)
                app.query_one("#keep-1").value = 0
                await pilot.pause(0.3)
                self.assertEqual(chosen(), [(0, "gemma", 8081), (1, "gemma-gpu1", 8082)])
                self.assertEqual(self.app.STATE.instances[0].model.ctx, 32768)
                self.assertIn("draft-mtp", self.app.STATE.instances[0].model.extra_flags)
                app.query_one("#keep-1").value = -1
                await pilot.pause(0.3)
                self.assertEqual(chosen(), [(0, "gemma", 8081)])
                app.action_refresh()                                    # keeps what was chosen
                await pilot.pause(0.5)
                self.assertEqual((chosen(), select.value), ([(0, "gemma", 8081)], 0))
                app.query_one("#keep-1").value = -2
                await pilot.pause(0.3)
                self.assertIsInstance(app.screen, self.app.AddModel)
                self.assertFalse(app.screen.query("#gpu"))              # the GPU is known already
                app.screen.dismiss({"source": "https://x/new.gguf", "name": "new", "ctx": 8192, "gpu": None,
                                    "speculative": False})
                await pilot.pause(0.5)
                self.assertEqual(chosen(), [(0, "gemma", 8081), (1, "new", 8082)])
                self.assertEqual(app.query_one("#keep-1").value, 2)

    async def chat_app(self, pilot, server):
        patcher = patch.object(self.app.ops, "client_for", lambda plan: server.client)
        patcher.start()
        self.addCleanup(patcher.stop)
        await pilot.press("4")
        await pilot.pause(0.3)

    async def test_chat_shows_answers_and_speed_and_remembers(self):
        server = ChatServer(self, body=sse(piece("Hello"), piece(" Khalil", timings=TIMINGS)))
        async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            await self.chat_app(pilot, server)
            self.assertFalse(pilot.app.query_one("#log").display)
            for text in ("hi 1", "q 2"):                                # digits and q are typed, not shortcuts
                await pilot.press(*("space" if c == " " else c for c in text), "enter")
                await pilot.pause(0.5)
            self.assertEqual([m["content"] for m in server.requests[1][1]["messages"]], ["hi 1", "Hello Khalil", "q 2"])
            self.assertEqual(server.requests[1][1]["model"], "chat")
            self.assertIn("Hello Khalil", str(pilot.app.query(".answer").last().render()))
            self.assertIn("24.3 t/s", str(pilot.app.query(".speed").last().render()))
            await pilot.press("ctrl+n")
            await pilot.pause(0.2)
            self.assertEqual(len(pilot.app.query(".answer")), 0)
            await pilot.press("escape", "1")
            self.assertEqual(pilot.app.query_one("TabbedContent").active, "overview")

    async def test_a_failed_question_can_be_sent_again(self):
        server = ChatServer(self, 502, b'{"error": "it broke"}')
        async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            await self.chat_app(pilot, server)
            await pilot.press("h", "i", "enter")
            await pilot.pause(0.5)
            self.assertIn("it broke", str(pilot.app.query(".speed").last().render()))
            self.assertEqual(pilot.app.query_one("#say").value, "hi")
            self.assertEqual(pilot.app.query_one("Chat").messages, [])

    async def test_the_key_is_shown_on_request_and_not_logged(self):
        with patch.object(self.app.inst, "api_key", return_value="sk-abc123"):
            async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
                await pilot.pause(0.3)
                await pilot.press("k")
                await pilot.pause(0.2)
                self.assertIn("sk-abc123", str(pilot.app.screen.query_one("#access").render()))
                await pilot.press("c")
                self.assertEqual(pilot.app.clipboard, "sk-abc123")
                await pilot.press("escape")
                await pilot.pause(0.2)
                self.assertNotIn("sk-abc123", "".join(line.text for line in pilot.app.query_one("#log").lines))

    async def test_shows_download_progress_and_takes_it_away(self):
        shown, go_on = threading.Event(), threading.Event()
        async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
            def job(emit):
                pilot.app.report(progress.Progress("m.gguf", 43, 100, 10))
                shown.set()
                go_on.wait(5)
                pilot.app.report(None)
            pilot.app.start("adding m", job)
            while not shown.is_set():
                await pilot.pause(0.05)
            line = pilot.app.query_one("#progress")
            self.assertTrue(line.display)
            self.assertIn("43%", str(line.render()))
            self.assertIn("43%", str(pilot.app.query_one("#bar").render()))
            go_on.set()
            await pilot.pause(0.5)
            self.assertFalse(line.display)

    async def test_does_not_quit_in_the_middle_of_a_job(self):
        release = threading.Event()
        async with self.app.LlamactlApp().run_test(size=(80, 24)) as pilot:
            pilot.app.start("something", lambda emit: release.wait(5))
            await pilot.press("q")
            self.assertTrue(pilot.app.is_running)
            release.set()


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


def piece(text, kind="content", **extra):
    return {"choices": [{"delta": {kind: text}}], **extra}


class ChatServer:
    """Answers /v1/chat/completions with the given bytes, then waits for `hold`."""
    def __init__(self, test, status=200, body=b"", hold=None):
        self.requests, outer = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append((self.headers.get("Authorization"),
                                       json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                if hold:
                    hold.wait(10)

            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        test.addCleanup(server.server_close)
        test.addCleanup(server.shutdown)
        self.client = manage.SwapClient(f"http://127.0.0.1:{server.server_port}", "secret")


TIMINGS = {"cache_n": 10, "prompt_n": 20, "prompt_per_second": 300.0, "predicted_n": 70, "predicted_per_second": 24.31}


class ChatTests(unittest.TestCase):
    def test_streams_the_answer_and_the_servers_own_numbers(self):
        server = ChatServer(self, body=sse(piece("hm", "reasoning_content"), piece("Hel"), piece("lo", timings=TIMINGS)))
        stream = chat.ChatStream(server.client, "m", [{"role": "user", "content": "hi"}])
        self.assertEqual(list(stream), [("thinking", "hm"), ("answer", "Hel"), ("answer", "lo")])
        self.assertEqual(server.requests[0][0], "Bearer secret")
        self.assertEqual((stream.stats.tokens, stream.stats.rate, stream.stats.context), (70, 24.31, 100))
        line = stream.stats.line("1000")
        for text in ("24.3 t/s", "70 tokens", "prompt 300 t/s", "context 10%"):
            self.assertIn(text, line)

    def test_says_what_went_wrong(self):
        for status, body, text in ((502, b'{"error": {"message": "model failed to load"}}', "model failed to load"),
                                   (401, b"no", "API key"), (200, b'data: {"error": {"message": "too long"}}\n\n', "too long"),
                                   (200, b"data: " + json.dumps(piece("Hal")).encode() + b"\n\n", "middle of the answer")):
            with self.assertRaisesRegex(chat.ChatError, text):
                list(chat.ChatStream(ChatServer(self, status, body).client, "m", []))
        with self.assertRaisesRegex(chat.ChatError, "lost the connection"):
            list(chat.ChatStream(manage.SwapClient("http://127.0.0.1:9"), "m", []))

    def test_can_be_stopped_while_the_server_is_silent(self):
        hold = threading.Event()
        self.addCleanup(hold.set)
        stream = chat.ChatStream(ChatServer(self, body=sse(piece("a"))[:-14], hold=hold).client, "m", [])
        threading.Timer(0.5, stream.cancel).start()
        self.assertEqual(list(stream), [("answer", "a")])


class ContextTests(Sandbox):
    def test_changes_only_the_context(self):
        path = self.dir / "c.yaml"
        path.write_text("# mine\nmodels:\n  a:\n    cmd: taskset -c 0-7 /x/llama-server -m /m.gguf --port ${PORT} -c 8192 -ngl 99\n"
                        "  b:\n    cmd: |\n      /x/llama-server\n      -m /b.gguf\n      --ctx-size=4096\n"
                        "  c:\n    cmd: python serve.py -c 1\n")
        before = path.read_text()
        for name in ("a", "b"):
            self.assertTrue(swapconfig.edit_model(str(path), name, 32768, log=self.log.append), self.log)
        self.assertEqual(path.read_text(), before.replace("-c 8192", "-c 32768").replace("=4096", "=32768"))
        self.assertFalse(swapconfig.edit_model(str(path), "c", 32768, log=self.log.append))
        self.assertFalse(swapconfig.edit_model(str(path), "missing", 32768, log=self.log.append))

    def test_lists_every_model_on_the_machine_once(self):
        folder = self.dir / "models"
        (folder / "MTP").mkdir(parents=True)
        for name in ("used.gguf", "MTP/used-draft.gguf", "free-Q4_K_M.gguf", "mmproj-free.gguf",
                     "big-00001-of-00002.gguf", "big-00002-of-00002.gguf", "half-00001-of-00002.gguf",
                     "free-LoRA.gguf"):
            write_gguf(folder / name)
        path = self.dir / "config.yaml"
        path.write_text(f"models:\n  mine:\n    cmd: llama-server -m {folder}/used.gguf -c 4096 --reasoning=off "
                        f"--mmproj '{folder}/mmproj-free.gguf' --port ${{PORT}}\n  other:\n    cmd: vllm serve x\n")
        rows = ops.available_models(installer.InstallPlan(config_path=str(path), models_dir=str(folder)))
        self.assertEqual([(r.name, r.configured) for r in rows], [("mine", True), ("big", False), ("free", False)])
        self.assertEqual(rows[0].flags, ["--reasoning", "off", "--mmproj", f"{folder}/mmproj-free.gguf"])

    def test_says_what_a_context_costs(self):
        write_gguf(self.dir / "m.gguf", "gemma4", block_count=40, context_length=131072, embedding_length=4096)
        with (self.dir / "m.gguf").open("ab") as handle:
            handle.truncate(6 << 30)                            # sparse, takes no space
        row = ops.ModelRow("m", path=str(self.dir / "m.gguf"))
        self.assertEqual(ops.context_note(row, 8192, machine(vram=8192))[0], True)
        self.assertNotIn("may not start", ops.context_note(row, 8192, machine(vram=8192))[1])
        self.assertIn("may not start", ops.context_note(row, 131072, machine(vram=8192))[1])
        self.assertEqual(ops.context_note(row, 200000, machine(vram=8192)), (False, "This model goes up to 131072."))
        self.assertFalse(ops.context_note(row, 0, machine())[0])


class CacheSizeTests(unittest.TestCase):
    def test_matches_what_llama_server_really_uses(self):
        """Sizes measured with llama.cpp b13418 and a q8_0 cache."""
        def info(arch, layers, embedding, heads, kv, key, **facts):
            return gguf.ModelInfo(arch, layers=layers, embedding=embedding, heads=heads, key_length=key,
                                  kv_heads=kv if isinstance(kv, int) else None,
                                  metadata={f"{arch}.attention.{k}": v for k, v in {"head_count_kv": kv, **facts}.items()})
        short = [(i + 1) % 6 != 0 for i in range(48)]
        for model, at_16k, at_64k in (
                (info("gemma4", 48, 3840, 16, [8 if s else 1 for s in short], 512, sliding_window=1024,
                      sliding_window_pattern=short, key_length_swa=256, shared_kv_layers=0), 901, 1309),
                (info("gemma3", 34, 2560, 8, 4, 256, sliding_window=1024), 448, 958),
                (info("gpt-oss", 24, 2880, 64, 8, 64, sliding_window=128), 217, 829)):
            self.assertAlmostEqual(config.estimate_kv_mb(model, 16384), at_16k, delta=2)
            self.assertAlmostEqual(config.estimate_kv_mb(model, 65536), at_64k, delta=2)
        qwen = info("qwen35", 32, 4096, 16, 4, 256)
        qwen.metadata["qwen35.full_attention_interval"] = 4
        self.assertAlmostEqual(config.estimate_kv_mb(qwen, 65536), 1088 + 300, delta=2)


def write_dory(path):
    """A header like the real Dory file's, whose layer kinds are written as text."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()
    kinds = "M-M-M*-" * 5 + "M-M-M-M*-" + "M-M-M-M-"
    numbers = {"block_count": 52, "context_length": 262144, "embedding_length": 3072, "num_loops": 4,
               "attention.head_count": 24, "attention.head_count_kv": 8, "attention.key_length": 128,
               "input_layer_count": 14, "recurrent_layer_count": 24, "loop_conditioning.max_loops": 4}
    items = [text(key) + struct.pack("<I", 8) + text(value) for key, value in
             (("general.architecture", "dory2"), ("dory2.layer_pattern", kinds))]
    items += [text(f"dory2.{key}") + struct.pack("<II", 4, value) for key, value in numbers.items()]
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(items))


class DoryTests(Sandbox):
    """A looped model that needs a llama.cpp of its own."""
    def setUp(self):
        super().setUp()
        patcher = patch.object(installer, "ENGINES_DIR", str(self.dir / "engines"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = str(self.dir / "dory.gguf")
        write_dory(self.model)
        self.usual = self.server(self.dir / "usual", b"llama gemma4")
        self.plan = installer.InstallPlan(server_bin=self.usual, cuda_arches=["61"], config_path=str(self.dir / "c.yaml"))
        self.special = str(self.dir / "engines/dory2-c7a200958-cuda61/build/bin/llama-server")

    def server(self, folder, knows):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "libllama.so.1").write_bytes(b"\0" + knows + b"\0")
        (folder / "llama-server").write_text("#!/bin/sh\n")
        (folder / "llama-server").chmod(0o755)
        return str(folder / "llama-server")

    def test_only_dory_uses_the_special_engine_and_only_until_the_usual_one_can(self):
        write_gguf(self.dir / "other.gguf", "gemma4", block_count=7)
        self.assertEqual(installer.server_for(self.plan, str(self.dir / "other.gguf")), self.usual)
        self.assertEqual(installer.server_for(self.plan, self.model), self.special)
        self.assertFalse(installer.needs_build(self.plan))
        self.plan.adding = self.model
        self.assertTrue(installer.needs_build(self.plan))
        self.server(self.dir / "usual", b"llama dory2")
        self.assertEqual(installer.server_for(self.plan, self.model), self.usual)
        self.assertFalse(installer.needs_build(self.plan))

    def test_building_it_leaves_the_usual_engine_alone(self):
        ran = []

        def sh(runner, command, *args, **kwargs):
            ran.append(command)
            if "--build" in command:
                self.server(Path(self.special).parent, b"dory2")
            return True, "CUDA0"
        self.plan.adding = self.model
        with patch.object(installer.Runner, "sh", sh), \
                patch.object(installer, "step_packages", return_value=installer.StepResult("", True)), \
                patch.object(installer, "step_cuda", return_value=installer.StepResult("", True)):
            result = installer.build_missing(self.plan, installer.Runner(False, self.log.append))
        self.assertTrue(result.ok, self.log)
        self.assertIn("github.com/shan18/llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521", " ".join(ran))
        self.assertFalse(os.path.lexists(self.dir / "engines/current"))
        self.assertEqual(installer.missing_engines(self.plan), [])
        self.assertEqual(state.runs(), [])                    # nothing to undo: no file of the machine changed

    def test_settings_and_loops(self):
        spec = ops.make_spec(machine(vram=8192, count=1), self.model, ctx=65536)
        command = spec.build_cmd(self.special)
        for part in ("--override-kv dory2.num_loops=int:2", "--top-k 0", "--jinja", "-ngl 99"):
            self.assertIn(part, command)
        config.apply_type_defaults(spec, 8192)
        self.assertEqual(spec.build_cmd(self.special), command)          # no second --override-kv
        change = swapconfig.change_command
        self.assertEqual(change(command, loops="dory2.num_loops=int:4"), command.replace("int:2", "int:4"))
        self.assertIn("--override-kv a.b=int:1,dory2.num_loops=int:3",
                      change("/x/llama-server -m m --override-kv a.b=int:1", loops="dory2.num_loops=int:3"))
        row = ops.ModelRow("dory", path=self.model, loops=2)
        self.assertEqual(ops.loop_range(row), (2, 4))
        for loops in (0, 5):
            with self.assertRaises(ValueError):
                ops.loops_setting(row, loops)
        with self.assertRaises(ValueError):
            ops.loops_setting(ops.ModelRow("other", path="/none.gguf"), 2)

    def test_memory_matches_what_it_really_uses(self):
        """Total MiB on an RTX 4070 with the Q8_0 file (4183 MiB) and a q8_0 cache."""
        info = gguf.model_info(self.model)
        for loops, ctx, measured in ((1, 16384, 4429), (2, 16384, 4587), (4, 16384, 4901), (2, 65536, 5711), (4, 65536, 6637)):
            estimate = 4183 + config.COMPUTE_MB + config.estimate_kv_mb(info, ctx, loops=loops)
            self.assertTrue(measured <= estimate <= measured + 800, (loops, ctx, estimate))

    def test_one_model_per_gpu_gets_its_own_engine(self):
        dory = config.make_instance(0, 8081, "dory", self.model, flags=["--override-kv", "dory2.num_loops=int:4"])
        write_gguf(self.dir / "other.gguf", "gemma4", block_count=7)
        other = config.make_instance(1, 8082, "other", str(self.dir / "other.gguf"))
        for item in (dory, other):
            item.gpu_vram_mb = 8192
        self.plan.mode, self.plan.instances = config.DeploymentMode.CONCURRENCY, [dory, other]
        self.plan.server_env_file = str(self.dir / "server.env")
        self.assertEqual([e.architecture for e in installer.missing_engines(self.plan)], ["dory2"])
        with patch.object(installer.Runner, "sh", return_value=(True, "")), patch.object(installer, "_is_on", return_value=False), \
                patch.object(state.Run, "unit"):
            installer.step_instances(self.plan, installer.Runner(False, self.log.append))
        units = [(self.dir / f"units/llamactl-server-gpu{n}.service").read_text() for n in (0, 1)]
        self.assertIn(f"ExecStart={self.special} ", units[0])
        self.assertEqual(units[0].count("num_loops=int:4"), 1)
        self.assertIn(f"ExecStart={self.usual} ", units[1])
        with self.assertRaises(ValueError):
            export.export_bundle(self.plan, str(self.dir / "out"))

    def test_adding_asks_before_building(self):
        (self.dir / "c.yaml").write_text(LIVE_CONFIG)
        with patch.object(cli.detect_mod, "detect_all", return_value=machine()), patch.object(cli.os, "geteuid", return_value=0), \
                patch.object(installer, "build_plan", return_value=self.plan), patch.object(cli.sys.stdin, "isatty", return_value=False), \
                patch.object(installer, "_free_gb", return_value=100), patch("builtins.print") as out, \
                patch.object(installer, "build_missing") as build:
            self.assertEqual(cli.main(["models", "add", self.model]), 1)
            build.assert_not_called()
            self.assertIn("need their own llama.cpp", " ".join(str(c.args[0]) for c in out.call_args_list if c.args))
            self.assertEqual((self.dir / "c.yaml").read_text(), LIVE_CONFIG)
            build.return_value = installer.StepResult("engine", True)
            self.assertEqual(cli.main(["models", "add", self.model, "--yes", "--loops", "4", "--name", "dory"]), 0)
        entry = parse((self.dir / "c.yaml").read_text())["models"]["dory"]["cmd"]
        self.assertTrue(entry.startswith(self.special))
        self.assertIn("num_loops=int:4", entry)


class HelperTests(Sandbox):
    CMD = "/x/llama-server\n-m /m.gguf\n--port ${PORT}\n-ngl 99 -c 8192\n"

    def test_switches_go_on_and_off_without_a_trace(self):
        change = swapconfig.change_command
        for cmd in (self.CMD, "/x/llama-server -m /m.gguf --port ${PORT}\n"):
            quiet = change(cmd, thinking=False)
            self.assertIn("--reasoning off", quiet.replace("-rea off", "--reasoning off"))
            self.assertEqual(change(quiet, thinking=True), cmd)
            self.assertEqual(change(quiet, thinking=False), quiet)
            fast = change(cmd, helper="/a b/mtp-x.gguf")
            self.assertIn("-md '/a b/mtp-x.gguf'", fast)
            self.assertTrue(swapconfig.uses_helper(fast.split("llama-server", 1)[1]))
            self.assertEqual(change(fast, helper=""), cmd)
            self.assertNotIn("-md", change(cmd, helper="built-in"))
        both = change(self.CMD + "--spec-type ngram-mod\n", helper="/h.gguf")
        self.assertIn("--spec-type ngram-mod,draft-mtp", both)
        self.assertEqual(change(both, helper=""), self.CMD + "--spec-type ngram-mod\n")

    def test_thinking_set_through_the_template(self):
        cmd = """/x/llama-server -m /m.gguf --chat-template-kwargs '{"enable_thinking":false}' -c 1"""
        self.assertTrue(swapconfig.thinking_off(cmd.split("llama-server")[1]))
        self.assertEqual(swapconfig.change_command(cmd, thinking=True), cmd.replace("false", "true"))
        self.assertEqual(swapconfig.change_command(cmd, thinking=False), cmd)

    def test_finds_only_the_helper_of_the_same_model(self):
        def repo(name, *files):
            return {"id": name, "sha": "abc", "siblings": [{"rfilename": f, "size": s} for f, s in files]}
        repos = [repo("other/gemma-4-12b-it-GGUF", ("mtp-gemma-4-12b-it.gguf", 1)),
                 repo("unsloth/gemma-4-12b-it-qat-GGUF", ("MTP/mtp-gemma-4-12B-it-Q4_0.gguf", 2)),
                 repo("unsloth/gemma-4-12b-it-GGUF", ("MTP/README.md", 1), ("MTP/mtp-gemma-4-12b-it-F16.gguf", 9),
                      ("MTP/mtp-gemma-4-12b-it-Q8_0.gguf", 5), ("gemma-4-12b-it-Q4_K_M.gguf", 100))]

        def api(url, timeout=20):
            return repos if "/models?" in url else next(r for r in repos if f"/models/{r['id']}?" in url)
        with patch.object(manage, "_hf_get_json", api):
            for name in ("gemma-4-12b-it-Q4_K_M", "gemma-4-12b-it-UD-Q4_K_XL", "gemma-4-12b-it-BF16"):
                self.assertEqual(manage.find_helper(f"/m/{name}.gguf").url,
                                 "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/abc/MTP/mtp-gemma-4-12b-it-Q8_0.gguf")
            self.assertIn("qat", manage.find_helper("/m/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf").repo_id)
            self.assertIsNone(manage.find_helper("/m/gemma-4-12b-heretic-Q4_K_M.gguf"))
        self.assertFalse(manage._is_model_gguf("MTP/mtp-gemma-4-12b-it-Q8_0.gguf", {"MTP/mtp-gemma-4-12b-it-Q8_0.gguf"}))
        self.assertTrue(manage._is_model_gguf("Qwythos-9B-MTP-Q5_K_M.gguf", {"Qwythos-9B-MTP-Q5_K_M.gguf"}))

    def edit(self, speeds, changes, loaded=(), ask=lambda question: True):
        config_path = self.dir / "c.yaml"
        config_path.write_text("models:\n  a:\n    cmd: /x/llama-server -m /m.gguf --port ${PORT} -c 8192 --n-cpu-moe 4\n")
        plan = installer.InstallPlan(config_path=str(config_path))
        self.saved, self.ran = [], []

        def measure(command, env):
            self.ran.append(command)
            speed = speeds.pop(0)
            if isinstance(speed, Exception):
                raise speed
            return speed
        with patch.object(ops, "find_helper", return_value=ops.Helper(manage.HFGGUFFile("r", "h.gguf", "u", "s", 1))), \
             patch.object(manage, "download_gguf", return_value="/h.gguf"), patch.object(manage, "freegpu") as self.freed, \
             patch.object(manage, "measure_speed", measure), patch.object(ops, "loaded_models", return_value=list(loaded)):
            return ops.edit_model(plan, ops.ModelRow("a", path="/m.gguf"), changes, lambda **v: self.saved.append(v) or True,
                                  self.log.append, ask=ask)

    def test_the_helper_is_kept_only_if_it_is_faster_here(self):
        self.assertTrue(self.edit([20.0, 40.0], {"helper": True, "ctx": 4096, "keep": True}))
        self.assertEqual(self.saved, [{"ctx": 4096, "keep": True, "helper": "/h.gguf"}])
        for command in self.ran:                                    # tested with the settings it will have
            self.assertEqual(command[command.index("-c") + 1], "4096")
            self.assertIn("--n-cpu-moe", command)
        self.assertIn("/h.gguf", self.ran[1])
        for speeds in ([20.0, 20.5], [20.0, RuntimeError("crash")], [20.0, manage.OutOfMemory("full")]):
            self.assertFalse(self.edit(list(speeds), {"helper": True}))
            self.assertEqual(self.saved, [])
        self.assertTrue(self.edit([20.0, 10.0], {"helper": True, "thinking": False}))
        self.assertEqual(self.saved, [{"thinking": False}])          # the rest is still saved

    def test_tune_says_no_before_unloading_anything(self):
        write_gguf(self.dir / "m.gguf", "gemma4", block_count=7)
        with patch.object(cli.detect_mod, "detect_all", return_value=machine()), patch("builtins.print") as out, \
             patch.object(manage.SwapClient, "unload_all") as unload:
            self.assertEqual(cli.main(["tune", str(self.dir / "m.gguf")]), 1)
        self.assertIn("--helper on", out.call_args.args[0])
        unload.assert_not_called()

    def test_wrong_switch_values_are_explained(self):
        with patch("sys.stderr") as err, self.assertRaises(SystemExit):
            cli.main(["models", "edit", "a", "--helper", "maybe"])
        self.assertIn("use on or off", "".join(str(c.args[0]) for c in err.write.call_args_list))

    def test_asks_before_unloading(self):
        self.assertFalse(self.edit([], {"helper": True}, loaded=["b"], ask=lambda question: False))
        self.freed.assert_not_called()
        self.assertTrue(self.edit([1.0, 2.0], {"helper": True}, loaded=["b"]))
        self.freed.assert_called_once()


class ProgressTests(Sandbox):
    def test_the_line_always_fits(self):
        for width in (20, 40, 60, 79, 118, 300):
            for total in (None, 7 << 30):
                for rate in (None, 0.0, 41e6):
                    p = progress.Progress("gemma-4-12b-it-Q4_K_M.gguf", 3 << 30, total, rate)
                    parts = progress.layout(p, width)
                    if width >= 40:
                        self.assertLessEqual(len("  ".join((parts[0], parts[1] + parts[2], parts[3]))), width, parts)
        label, filled, empty, numbers = progress.layout(progress.Progress("m.gguf", 50, 100, 10), 79)
        self.assertAlmostEqual(len(filled), len(empty), delta=1)
        self.assertIn(" 50%", numbers)
        self.assertIn("0:05 left", numbers)

    def test_a_dropped_download_continues_and_reports(self):
        data = b"GGUF" + os.urandom(3 << 20)
        asked = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Linked-Etag", f'"{hashlib.sha256(data).hexdigest()}"')
                self.end_headers()

            def do_GET(self):
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                asked.append(start)
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                self.wfile.write(data[start:] if start else data[:1 << 20])    # the first try is cut off

            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        seen, log = [], []
        with patch.object(progress.Meter, "EVERY", 0), patch.object(manage.time, "sleep"):
            path = manage.download_gguf(f"http://127.0.0.1:{server.server_port}/m.gguf", str(self.dir), log.append,
                                        report=lambda p: seen.append(p and (p.label, p.done, p.total)))
        self.assertEqual(Path(path).read_bytes(), data, log)
        self.assertEqual(asked, [0, 1 << 20])
        self.assertIn(("m.gguf", len(data), len(data)), seen)
        self.assertIn(("checking the file", len(data), len(data)), seen)
        self.assertIsNone(seen[-1])                             # the bar is taken away


class GGUFTests(Sandbox):
    def test_reads_metadata(self):
        write_gguf(self.dir / "m.gguf", "gemma4", block_count=7)
        info = gguf.model_info(self.dir / "m.gguf")
        self.assertEqual((info.architecture, info.layers, info.is_moe), ("gemma4", 7, False))


if __name__ == "__main__":
    unittest.main()
