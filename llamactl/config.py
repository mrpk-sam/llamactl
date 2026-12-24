"""
Config generation for llamactl: model flags, systemd units and build commands.

Nothing here changes the system; it only produces strings and small objects, so
it can be tested anywhere. installer.py and manage.py do the writing.

Model settings come from the GGUF file's own metadata when the file is readable
(is it a mixture of experts, how many layers, what context it was trained for),
and from the file name only when it is not.
"""
from __future__ import annotations

import math
import re
import secrets
import shlex
import subprocess
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from . import gguf


# ----------------------------------------------------------------------------
# Model typing
# ----------------------------------------------------------------------------
class ModelType(str, Enum):
    DENSE = "dense"          # fits fully in VRAM, plain offload
    MOE = "moe"              # mixture-of-experts, needs --n-cpu-moe on small VRAM
    GEMMA = "gemma"          # needs --jinja + google sampling params
    DENSE_LARGE = "dense_large"  # dense but bigger than VRAM -> partial -ngl


class DeploymentMode(str, Enum):
    SWAP = "swap"
    CONCURRENCY = "concurrency"


# Sensible defaults; all overridable per-model in the TUI.
DEFAULT_CTX = 16384
DEFAULT_TTL = 600
GOOGLE_GEMMA_SAMPLING = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64"]
SAMPLING = {"dory2": ["--temp", "1.0", "--top-p", "0.95", "--top-k", "0"]}      # by architecture
DEFAULT_LOOPS = 2                 # what NVIDIA recommends for Dory


@dataclass(frozen=True)
class SpecialEngine:
    """A llama.cpp version for a kind of model that the official one can't load yet."""
    architecture: str
    model: str                    # what people call these models
    repo: str
    commit: str                   # always this exact, tested version
    about: str


SPECIAL_ENGINES = {engine.architecture: engine for engine in (
    SpecialEngine("dory2", "Nemotron Dory 2.0", "https://github.com/shan18/llama.cpp",
                  "c7a2009584dce855eb7dece379010e89f1ceb521",
                  "the version NVIDIA's model page points to, until llama.cpp accepts it "
                  "(github.com/ggml-org/llama.cpp/pull/32766)"),
)}


def special_engine(path: str) -> SpecialEngine | None:
    """The special llama.cpp this model file was made for, if it is of such a kind."""
    try:
        return SPECIAL_ENGINES.get(gguf.cached_info(path).architecture)
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class ServerFeatures:
    """
    Which spellings this llama-server accepts. Flags do get removed: --no-mmap
    became --load-mode none, and passing the old one stops the server from starting.
    """
    load_mode: bool = True
    no_mmap: bool = False
    fit: bool = True
    ngram_mod: bool = True
    n_cpu_moe: bool = True
    reasoning: bool = True          # --reasoning on|off
    draft_mtp: bool = True          # helper models

    @classmethod
    def from_help(cls, text: str) -> "ServerFeatures":
        return cls(
            load_mode="--load-mode" in text,
            no_mmap="--no-mmap" in text,
            fit=bool(re.search(r"--fit\b", text)),
            ngram_mod="ngram-mod" in text,
            n_cpu_moe="--n-cpu-moe" in text,
            reasoning=bool(re.search(r"--reasoning\s", text)),
            draft_mtp="draft-mtp" in text,
        )


def server_features(server_bin: str) -> ServerFeatures:
    """Ask the binary; assume a current llama.cpp if it can't be run yet."""
    try:
        out = subprocess.run([server_bin, "--help"], capture_output=True, text=True,
                             timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ServerFeatures()
    text = out.stdout + out.stderr
    return ServerFeatures.from_help(text) if "--ctx-size" in text else ServerFeatures()


@dataclass
class ModelSpec:
    """One model entry the user wants served."""
    name: str                         # llama-swap model id, e.g. "qwen3.6-35b"
    path: str                         # local GGUF path (we always pin local, never bare -hf)
    mtype: ModelType = ModelType.DENSE
    ctx: int = DEFAULT_CTX
    ngl: int | None = 99              # gpu layers; 99 = all, None = let llama.cpp fit it
    n_cpu_moe: int | None = None      # MoE layers whose experts stay in RAM
    in_ram: bool = False              # load fully into RAM instead of mapping the file
    jinja: bool = False               # chat template (gemma, tool-callers)
    flash_attn: bool = True           # -fa on
    kv_quant: bool = True             # q8_0 K/V cache for headroom
    speculative: bool = False         # draft from repeated text (ngram-mod); no extra VRAM
    mmproj: str | None = None         # vision projector GGUF
    gpu: int | None = None            # pin to one GPU; None = every GPU
    loops: int | None = None          # looped models: passes through the middle layers
    sampling: list[str] = field(default_factory=list)
    extra_flags: list[str] = field(default_factory=list)
    ttl: int = DEFAULT_TTL            # idle unload seconds; 0 = never
    health_timeout: int = 120         # healthCheckTimeout; big models need more

    def flag_lines(self, features: ServerFeatures | None = None) -> list[str]:
        """The model's flags, one line per group, already shell-quoted."""
        features = features or ServerFeatures()
        layers = f"-ngl {self.ngl} " if self.ngl is not None else ""
        lines = [f"{layers}-c {self.ctx}"]
        if self.mmproj:
            lines.insert(0, f"--mmproj {shlex.quote(self.mmproj)}")
        if self.n_cpu_moe:
            lines.append(f"--n-cpu-moe {self.n_cpu_moe}")
        if self.in_ram:
            if features.load_mode:
                lines.append("--load-mode none")
            elif features.no_mmap:
                lines.append("--no-mmap")
        misc = []
        if self.jinja:
            misc.append("--jinja")
        if self.flash_attn:
            misc.append("-fa on")
        if misc:
            lines.append(" ".join(misc))
        if self.kv_quant:
            lines.append("--cache-type-k q8_0 --cache-type-v q8_0")
        if self.speculative and features.ngram_mod:
            lines.append("--spec-type ngram-mod")
        if self.mtype == ModelType.GEMMA:
            lines.append(" ".join(GOOGLE_GEMMA_SAMPLING))
        elif self.sampling:
            lines.append(" ".join(self.sampling))
        if self.extra_flags:
            lines.append(" ".join(self.extra_flags))
        return lines

    def build_cmd(self, server_bin: str, features: ServerFeatures | None = None) -> str:
        """The `cmd:` body for llama-swap, one group of flags per line."""
        return "\n".join([
            shlex.quote(server_bin),
            f"-m {shlex.quote(self.path)}",
            "--host 127.0.0.1 --port ${PORT}",
            *self.flag_lines(features),
        ])

    def stanza(self, server_bin: str, features: ServerFeatures | None = None) -> dict:
        """This model as a llama-swap config entry."""
        entry: dict = {"cmd": self.build_cmd(server_bin, features) + "\n"}
        if self.gpu is not None:
            entry["env"] = [f"CUDA_VISIBLE_DEVICES={self.gpu}", "CUDA_DEVICE_ORDER=PCI_BUS_ID"]
        entry["ttl"] = self.ttl
        if self.health_timeout and self.health_timeout != 120:
            entry["healthCheckTimeout"] = self.health_timeout
        return entry


@dataclass
class ConcurrencyInstance:
    """One whole model pinned to one GPU and one llama-server port."""
    name: str
    model: ModelSpec
    gpu_index: int
    port: int
    n_cpu_moe: int | None = None
    estimated_model_mb: int | None = None
    gpu_vram_mb: int | None = None
    host: str = "127.0.0.1"

    @property
    def unit_name(self) -> str:
        return f"llamactl-server-gpu{self.gpu_index}.service"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def resolved_n_cpu_moe(self, gpu_vram_mb: int | None = None,
                           headroom_mb: int = 1024) -> int | None:
        if self.n_cpu_moe is not None:
            return self.n_cpu_moe
        if self.model.n_cpu_moe is not None:
            return self.model.n_cpu_moe
        gpu_vram_mb = gpu_vram_mb or self.gpu_vram_mb
        if (self.model.mtype == ModelType.MOE and self.estimated_model_mb
                and gpu_vram_mb and self.estimated_model_mb > gpu_vram_mb - headroom_mb):
            return estimate_n_cpu_moe(self.estimated_model_mb, None, gpu_vram_mb - headroom_mb)
        return None


def instance_to_dict(instance: ConcurrencyInstance) -> dict:
    return {"gpu": instance.gpu_index, "port": instance.port, "name": instance.name,
            "path": instance.model.path, "ctx": instance.model.ctx, "n_cpu_moe": instance.n_cpu_moe,
            "flags": instance.model.extra_flags}


def instance_from_dict(data: dict) -> ConcurrencyInstance:
    return make_instance(int(data["gpu"]), int(data["port"]), str(data["name"]), str(data["path"]),
                         int(data.get("ctx") or DEFAULT_CTX), data.get("n_cpu_moe"), data.get("flags"))


def make_instance(gpu: int, port: int, name: str, path: str, ctx: int = DEFAULT_CTX,
                  n_cpu_moe: int | None = None, flags: list[str] | None = None) -> ConcurrencyInstance:
    """`flags` are extra llama-server options, already shell-quoted."""
    model = ModelSpec(name=name, path=path, mtype=guess_model_type(path), ctx=ctx, extra_flags=list(flags or []))
    size = None
    try:
        info = gguf.cached_info(path)
        size = math.ceil(info.file_bytes / 1024 / 1024)
        if model.mtype != ModelType.GEMMA:
            model.mtype = ModelType.MOE if info.is_moe else ModelType.DENSE
        model.ctx = min(ctx, info.context_length or ctx)
    except (OSError, ValueError):
        pass
    apply_concurrency_model_defaults(model)
    return ConcurrencyInstance(name, model, gpu, port, n_cpu_moe, size)


def placed_model(instance: ConcurrencyInstance, gpu_vram_mb: int | None = None) -> ModelSpec:
    """The instance's model with what its one GPU can't hold kept in RAM."""
    model = replace(instance.model, n_cpu_moe=instance.resolved_n_cpu_moe(gpu_vram_mb))
    vram = gpu_vram_mb or instance.gpu_vram_mb
    if vram:
        flags = shlex.split(" ".join(model.extra_flags))
        if "-md" in flags[:-1]:                  # the helper model takes memory on the same card
            try:
                vram -= Path(flags[flags.index("-md") + 1]).stat().st_size // 1024 ** 2
            except OSError:
                pass
        apply_type_defaults(model, vram)
    model.in_ram = bool(model.n_cpu_moe)
    return model


def validate_concurrency_instances(instances: list[ConcurrencyInstance]) -> list[str]:
    errors: list[str] = []
    gpu_indexes = [instance.gpu_index for instance in instances]
    ports = [instance.port for instance in instances]
    if len(gpu_indexes) != len(set(gpu_indexes)):
        errors.append("each concurrency instance must use a different GPU")
    if len(ports) != len(set(ports)):
        errors.append("each concurrency instance must use a different port")
    if any(index < 0 for index in gpu_indexes):
        errors.append("GPU indexes must be non-negative")
    if any(not 1 <= port <= 65535 for port in ports):
        errors.append("ports must be between 1 and 65535")
    return errors


# ----------------------------------------------------------------------------
# Model-type heuristics: guess sensible flags from the filename + VRAM budget
# ----------------------------------------------------------------------------
def guess_model_type(name_or_path: str) -> ModelType:
    s = name_or_path.lower()
    if "gemma" in s:
        return ModelType.GEMMA
    # common MoE signatures
    if any(tok in s for tok in ["a3b", "a4b", "moe", "gpt-oss", "-a3", "mixtral"]):
        return ModelType.MOE
    return ModelType.DENSE


HEADROOM_MB = 1024        # left free on each GPU
COMPUTE_MB = 600          # compute buffers, roughly
UNKNOWN_MOE_LAYERS = 48


# Which layers look at the whole context, where the file doesn't say: every n-th one.
_WHOLE_CONTEXT_EVERY = {"gemma2": 2, "gemma3": 6, "gpt-oss": 2}
SERVER_SLOTS, UBATCH = 4, 512       # llama-server's defaults


def estimate_kv_mb(info: gguf.ModelInfo, ctx: int, kv_quant: bool = True, loops: int | None = None) -> int:
    """
    Size of the attention cache for this context. In many models most layers only see
    the last few hundred tokens, or keep no cache at all, which makes a long context cheap.
    """
    if not info.layers or not info.embedding or not info.heads:
        return max(512, ctx // 16)

    def fact(key: str):
        return info.metadata.get(f"{info.architecture}.{key}")
    kinds = fact("layer_pattern")
    if info.max_loops and isinstance(kinds, str):       # "*" is a layer with a cache; looped ones have one per loop
        first = int(fact("input_layer_count") or 0)
        looped = range(first, first + int(fact("recurrent_layer_count") or 0))
        caches = sum((loops or DEFAULT_LOOPS) if layer in looped else 1
                     for layer, kind in enumerate(kinds) if kind == "*")
        size = (info.key_length or info.embedding // info.heads) * (info.kv_heads or info.heads)
        return math.ceil(2 * caches * size * ctx * (1.0625 if kv_quant else 2) / 1024 / 1024) + 150
    kv_heads = fact("attention.head_count_kv")
    heads = kv_heads if isinstance(kv_heads, list) and len(kv_heads) == info.layers else \
        [info.kv_heads or info.heads] * info.layers
    whole = [True] * info.layers
    window, pattern = fact("attention.sliding_window"), fact("attention.sliding_window_pattern")
    every = pattern if isinstance(pattern, int) and pattern > 1 else _WHOLE_CONTEXT_EVERY.get(info.architecture)
    if window and isinstance(pattern, list) and len(pattern) == info.layers:
        whole = [not short for short in pattern]
    elif window and every:
        whole = [(layer + 1) % every == 0 for layer in range(info.layers)]
    window_cells = min(ctx, int(window or 0) * SERVER_SLOTS + UBATCH)
    size = info.key_length or info.embedding // info.heads
    window_size = fact("attention.key_length_swa") or size
    cached = info.layers - int(fact("attention.shared_kv_layers") or 0)
    interval = int(fact("full_attention_interval") or 1)         # the other layers are recurrent
    values = sum(2 * heads[layer] * (size * ctx if whole[layer] else window_size * window_cells)
                 for layer in range(cached) if (layer + 1) % interval == 0)
    return math.ceil(values * (1.0625 if kv_quant else 2) / 1024 / 1024) + (300 if interval > 1 else 0)


def estimate_n_cpu_moe(need_mb: int, layers: int | None, budget_mb: int) -> int | None:
    """
    How many layers must keep their experts in RAM for the rest to fit. A starting
    point: `llamactl tune` finds the exact number by loading the model.
    """
    if need_mb <= budget_mb:
        return None
    layers = layers or UNKNOWN_MOE_LAYERS
    experts_per_layer = max(1.0, need_mb * 0.85 / layers)
    return min(layers, math.ceil((need_mb - budget_mb) / experts_per_layer))


def apply_type_defaults(spec: ModelSpec, vram_mb: int | None = None, gpus: int = 1,
                        info: gguf.ModelInfo | None = None) -> ModelSpec:
    """
    Fill in settings for this model on this much VRAM (the total of `gpus` cards).
    Values the user already chose are kept.
    """
    if spec.mtype == ModelType.GEMMA:
        spec.jinja = True
    if info is None:
        try:
            info = gguf.model_info(spec.path)
        except (OSError, ValueError):
            info = None
    if info:
        if info.is_moe and spec.mtype != ModelType.GEMMA:
            spec.mtype = ModelType.MOE
        elif not info.is_moe and spec.mtype == ModelType.MOE:
            spec.mtype = ModelType.DENSE
        if info.context_length:
            spec.ctx = min(spec.ctx, info.context_length)
        spec.sampling = SAMPLING.get(info.architecture, [])
        if info.max_loops:
            spec.jinja = True
            given = re.search(r"num_loops=int:(\d+)", " ".join(spec.extra_flags))
            spec.loops = int(given.group(1)) if given else min(spec.loops or DEFAULT_LOOPS, info.max_loops)
            if not given:
                spec.extra_flags = [*spec.extra_flags, "--override-kv",
                                    f"{info.architecture}.num_loops=int:{spec.loops}"]
    moe = info.is_moe if info else spec.mtype == ModelType.MOE
    if moe:
        spec.jinja = True
    if vram_mb and info:
        need = (info.file_bytes // (1024 * 1024) + COMPUTE_MB * gpus
                + estimate_kv_mb(info, spec.ctx, spec.kv_quant, spec.loops))
        budget = vram_mb - HEADROOM_MB * gpus
        if need > budget:
            spec.health_timeout = max(spec.health_timeout, 300)
            if moe:
                if spec.n_cpu_moe is None:
                    spec.n_cpu_moe = estimate_n_cpu_moe(need, info.layers, budget)
            else:
                spec.mtype = ModelType.DENSE_LARGE if spec.mtype == ModelType.DENSE else spec.mtype
                spec.ngl = None      # llama.cpp fits as many layers as it can
    elif moe and spec.n_cpu_moe is None:
        spec.n_cpu_moe = 16          # nothing to measure; tune it
    if spec.n_cpu_moe:
        spec.in_ram = True           # experts are read from RAM, not paged from disk
        spec.health_timeout = max(spec.health_timeout, 300)
    return spec


def apply_concurrency_model_defaults(spec: ModelSpec) -> ModelSpec:
    """Semantic defaults only; placement decides whether this instance offloads."""
    if spec.mtype in (ModelType.MOE, ModelType.GEMMA):
        spec.jinja = True
    return spec


# ----------------------------------------------------------------------------
# llama-swap config.yaml
# ----------------------------------------------------------------------------
def gen_api_key() -> str:
    """sk- + 32 random bytes hex, matching what we generated by hand."""
    return "sk-" + secrets.token_hex(32)


def render_config_yaml(
    models: list[ModelSpec],
    server_bin: str,
    use_api_key: bool = True,
    api_key_env_var: str = "LLAMA_SWAP_API_KEY",
    features: ServerFeatures | None = None,
) -> str:
    """A new config.yaml. The key stays out of the file, via ${env.VAR}."""
    lines = ["# Created by llamactl. Edit freely; llamactl keeps your changes and comments.",
             "healthCheckTimeout: 300", ""]
    if use_api_key:
        lines += ["apiKeys:", f'  - "${{env.{api_key_env_var}}}"', ""]
    lines.append("models:" if models else "models: {}")
    for m in models:
        entry = m.stanza(server_bin, features)
        lines.append(f'  "{m.name}":')
        lines.append("    cmd: |")
        lines += [f"      {line}" for line in entry["cmd"].splitlines()]
        if "env" in entry:
            lines.append("    env:")
            lines += [f'      - "{item}"' for item in entry["env"]]
        lines.append(f"    ttl: {m.ttl}")
        if "healthCheckTimeout" in entry:
            lines.append(f"    healthCheckTimeout: {m.health_timeout}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------------
# Env file (the 600-perm secret home)
# ----------------------------------------------------------------------------
def render_env_file(api_key: str, var: str = "LLAMA_SWAP_API_KEY") -> str:
    # No quotes around the value — systemd EnvironmentFile takes it literally,
    # and quotes would become part of the key (the bug we hit).
    return f"{var}={api_key}\n"


# ----------------------------------------------------------------------------
# systemd units
# ----------------------------------------------------------------------------
def render_llamaswap_unit(
    swap_bin: str,
    config_path: str,
    env_file: str | None,
    listen: str = "0.0.0.0:8080",
    user: str = "root",
) -> str:
    environment = f"EnvironmentFile={env_file}\n" if env_file else ""
    return f"""[Unit]
Description=llama-swap model proxy
After=network-online.target
Wants=network-online.target

[Service]
{environment}ExecStart={swap_bin} --config {config_path} --listen {listen} -watch-config
Restart=on-failure
RestartSec=5
User={user}

[Install]
WantedBy=multi-user.target
"""


def render_cleanup_script(swap_url: str = "http://127.0.0.1:8080",
                          use_api_key: bool = True) -> str:
    """Unload models when every GPU is idle, so a request in progress is never cut off."""
    auth = """printf 'header = "Authorization: Bearer %s"\\n' "$LLAMA_SWAP_API_KEY" | """ if use_api_key else ""
    config = "-K - " if use_api_key else ""
    return f"""#!/bin/bash
# llamactl idle VRAM cleanup. Unloads only when EVERY GPU stays under 5% for 10
# seconds, so it never interrupts a request that is being answered.
for _ in 1 2 3 4 5; do
    UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null) || exit 0
    [ -n "$UTIL" ] || exit 0
    for U in $UTIL; do
        case "$U" in *[!0-9]*) exit 0 ;; esac
        [ "$U" -lt 5 ] || exit 0
    done
    sleep 2
done
{auth}curl -s {config}-X POST {swap_url}/api/models/unload >/dev/null 2>&1
"""


def render_cleanup_service(script_path: str, env_file: str | None = None) -> str:
    environment = f"EnvironmentFile={env_file}\n" if env_file else ""
    return f"""[Unit]
Description=llamactl idle VRAM cleanup

[Service]
Type=oneshot
{environment}ExecStart={script_path}
"""


def render_concurrency_command(
    instance: ConcurrencyInstance,
    server_bin: str,
    gpu_vram_mb: int | None = None,
    features: ServerFeatures | None = None,
) -> str:
    """One independent llama-server on one GPU; a model is never split across cards."""
    model = placed_model(instance, gpu_vram_mb)
    return " ".join([
        shlex.quote(server_bin),
        f"-m {shlex.quote(model.path)}",
        f"--alias {shlex.quote(instance.name)}",
        f"--host {instance.host} --port {instance.port}",
        *model.flag_lines(features),
    ])


def render_concurrency_unit(
    instance: ConcurrencyInstance,
    server_bin: str,
    env_file: str,
    user: str = "root",
    gpu_vram_mb: int | None = None,
    use_api_key: bool = True,
    features: ServerFeatures | None = None,
) -> str:
    # The key is read from LLAMA_API_KEY in the env file. On the command line any
    # user on the machine could see it with ps.
    command = render_concurrency_command(instance, server_bin, gpu_vram_mb, features)
    command = command.replace("%", "%%").replace("$", "$$")   # systemd expands both
    environment = f"EnvironmentFile={env_file}\n" if use_api_key else ""
    return f"""[Unit]
Description=llamactl GPU {instance.gpu_index}: {instance.name}
After=network-online.target
Wants=network-online.target

[Service]
{environment}Environment=CUDA_VISIBLE_DEVICES={instance.gpu_index} CUDA_DEVICE_ORDER=PCI_BUS_ID
ExecStart={command}
Restart=on-failure
RestartSec=10
User={user}

[Install]
WantedBy=multi-user.target
"""


def pascal_quant_advisory(cuda_arch: str | None) -> str | None:
    if cuda_arch and cuda_arch.startswith("6"):
        return "Pascal GPU: prefer K-quants; IQ-quants are typically slower on this architecture"
    return None


def render_cleanup_timer(minutes: int = 15) -> str:
    return f"""[Unit]
Description=Run llamactl idle VRAM cleanup every {minutes} min

[Timer]
OnBootSec={minutes}min
OnUnitActiveSec={minutes}min

[Install]
WantedBy=timers.target
"""


# ----------------------------------------------------------------------------
# llama.cpp build command
# ----------------------------------------------------------------------------
def render_build_commands(
    cuda_arch: str | list[str],
    nvcc_path: str,
    src_dir: str,
    gcc_compat: str | None = None,
    jobs: int | None = None,
) -> list[str]:
    """Configure and build llama-server and llama-bench with CUDA, in src_dir/build."""
    arches = [cuda_arch] if isinstance(cuda_arch, str) else list(dict.fromkeys(cuda_arch))
    src = shlex.quote(src_dir)
    cmake = [
        f"cmake -S {src} -B {src}/build -DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={shlex.quote(';'.join(arches))}",
        f"-DCMAKE_CUDA_COMPILER={shlex.quote(nvcc_path)}",
        "-DLLAMA_OPENSSL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF",
    ]
    if not nvcc_path.startswith("/usr/bin/"):
        # Without these, CMake can pair this compiler with another toolkit's libraries, and
        # the result only finds its CUDA libraries if the system happens to know the folder.
        root = nvcc_path.removesuffix("/bin/nvcc")
        cmake.append(f"-DCUDAToolkit_ROOT={shlex.quote(root)} -DCMAKE_BUILD_RPATH={shlex.quote(root + '/lib64')}")
    if gcc_compat:
        cmake.append(f"-DCMAKE_CUDA_HOST_COMPILER={shlex.quote(gcc_compat)}")
    return [
        " ".join(cmake),
        f"cmake --build {src}/build --config Release -j {jobs or 4} --target llama-server llama-bench",
    ]
