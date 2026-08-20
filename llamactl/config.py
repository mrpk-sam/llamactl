"""
Config generation for llamactl.

This module is the distilled knowledge from a long, painful bring-up:
  - build flags for llama.cpp (CUDA arch, OpenSSL for -hf over https, gcc compat)
  - llama-swap config.yaml with apiKeys via env-macro (secret out of the file)
  - per-model stanzas with the right flags per model *type*:
      * dense small (fits VRAM)          -> plain -ngl 99
      * MoE (gpt-oss, qwen3-a3b)         -> --n-cpu-moe N + --no-mmap
      * gemma family                      -> --jinja + google sampling
      * reasoning/instruct                -> --jinja when needed
      * KV cache quant (q8_0) for headroom on everything with -fa
  - systemd units (llama-swap + idle-VRAM-cleanup timer) with EnvironmentFile
  - the /health check path lesson lives in the docs/export, not here

Nothing here touches the system. It only produces strings/dicts. The installer
module (separate) is what actually writes files and runs commands, so this is
fully unit-testable and safe to run anywhere.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path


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
GOOGLE_GEMMA_SAMPLING = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64"]


@dataclass
class ModelSpec:
    """One model entry the user wants served."""
    name: str                         # llama-swap model id, e.g. "qwen3.6-35b"
    path: str                         # local GGUF path (we always pin local, never bare -hf)
    mtype: ModelType = ModelType.DENSE
    ctx: int = DEFAULT_CTX
    ngl: int = 99                     # gpu layers; 99 = all
    n_cpu_moe: int | None = None      # MoE expert offload count
    no_mmap: bool = False             # load fully into RAM (MoE/large dense)
    jinja: bool = False               # chat template (gemma, tool-callers)
    flash_attn: bool = True           # -fa on
    kv_quant: bool = True             # q8_0 K/V cache for headroom
    extra_flags: list[str] = field(default_factory=list)
    ttl: int = 600                    # idle unload seconds; 0 = never
    health_timeout: int = 120         # healthCheckTimeout; big models need more

    def build_cmd(self, server_bin: str) -> str:
        """Produce the multi-line `cmd:` block body for this model."""
        parts: list[str] = [
            server_bin,
            f"-m {self.path}",
            "--host 127.0.0.1 --port ${PORT}",
            f"-ngl {self.ngl} -c {self.ctx}",
        ]
        if self.n_cpu_moe is not None:
            parts.append(f"--n-cpu-moe {self.n_cpu_moe}")
        if self.no_mmap:
            parts.append("--no-mmap")
        if self.jinja:
            parts.append("--jinja")
        if self.flash_attn:
            parts.append("-fa on")
        if self.kv_quant:
            parts.append("--cache-type-k q8_0 --cache-type-v q8_0")
        if self.mtype == ModelType.GEMMA:
            parts.append(" ".join(GOOGLE_GEMMA_SAMPLING))
        if self.extra_flags:
            parts.append(" ".join(self.extra_flags))
        return " ".join(parts)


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
        gpu_vram_mb = gpu_vram_mb or self.gpu_vram_mb
        if (self.model.mtype == ModelType.MOE and self.estimated_model_mb
                and gpu_vram_mb and self.estimated_model_mb > gpu_vram_mb - headroom_mb):
            return suggest_n_cpu_moe(None, gpu_vram_mb)
        return None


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
    if any(tok in s for tok in ["a3b", "a4b", "moe", "gpt-oss", "-a3", "mixtral", "qwen3.6-35b"]):
        return ModelType.MOE
    return ModelType.DENSE


def suggest_n_cpu_moe(total_params_b: float | None, vram_mb: int | None) -> int:
    """
    Rough starting point for --n-cpu-moe based on how much bigger the model is
    than the card. These are *starting* values; the TUI's tuner refines against
    live nvidia-smi (the same binary-search we did by hand: gpt-oss=8, 35B=24).
    """
    if not total_params_b or not vram_mb:
        return 16
    vram_gb = vram_mb / 1024
    if vram_gb >= 24:
        return 0
    if total_params_b <= 21:      # ~gpt-oss-20b class
        return 8 if vram_gb <= 12 else 4
    if total_params_b <= 36:      # ~35B-A3B class
        return 24 if vram_gb <= 12 else 12
    return 32


def apply_type_defaults(spec: ModelSpec, vram_mb: int | None = None) -> ModelSpec:
    """Fill in flags appropriate to the model type. Non-destructive of explicit values."""
    if spec.mtype in (ModelType.MOE,):
        if spec.n_cpu_moe is None:
            spec.n_cpu_moe = suggest_n_cpu_moe(None, vram_mb)
        spec.no_mmap = True          # experts served from RAM, not mmap'd from disk
        spec.jinja = True            # MoE chat models we use are all tool/jinja
        spec.health_timeout = 300    # slow first load with --no-mmap
    elif spec.mtype == ModelType.GEMMA:
        spec.jinja = True
    elif spec.mtype == ModelType.DENSE_LARGE:
        spec.no_mmap = True
        spec.health_timeout = 300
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
) -> str:
    """
    Render the full config.yaml. Secret stays out of the file via ${env.VAR}.
    """
    lines: list[str] = []
    if use_api_key:
        lines.append("apiKeys:")
        lines.append(f'  - "${{env.{api_key_env_var}}}"')
        lines.append("")
    lines.append("models:")
    for m in models:
        lines.append(f'  "{m.name}":')
        lines.append("    cmd: |")
        # indent the command body under the pipe
        cmd = m.build_cmd(server_bin)
        # keep it as a single logical line; llama-swap accepts the folded form
        for chunk in _wrap_cmd(cmd):
            lines.append(f"      {chunk}")
        lines.append(f"    ttl: {m.ttl}")
        if m.health_timeout and m.health_timeout != 120:
            lines.append(f"    healthCheckTimeout: {m.health_timeout}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _wrap_cmd(cmd: str) -> list[str]:
    """
    Split the long cmd string into readable lines at flag boundaries, so the
    generated YAML looks like the hand-written stanzas rather than one huge line.
    Purely cosmetic; llama-swap joins them.
    """
    tokens = cmd.split()
    lines: list[str] = []
    cur: list[str] = []
    # start a new line before each of these flags for readability
    breakers = {"-m", "--host", "-ngl", "--n-cpu-moe", "--no-mmap", "--jinja",
                "-fa", "--cache-type-k", "--temp"}
    for tok in tokens:
        if tok in breakers and cur and tok != "-fa":
            # -fa handled inline with -ngl block; break on the others
            if tok in {"-m", "--host", "-ngl", "--n-cpu-moe", "--cache-type-k", "--temp"}:
                lines.append(" ".join(cur))
                cur = []
        cur.append(tok)
    if cur:
        lines.append(" ".join(cur))
    return lines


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
After=network.target

[Service]
{environment}ExecStart={swap_bin} --config {config_path} --listen {listen}
Restart=on-failure
User={user}

[Install]
WantedBy=multi-user.target
"""


def render_cleanup_script(swap_url: str = "http://localhost:8080",
                          use_api_key: bool = True) -> str:
    """Idle-aware VRAM cleanup: only unload when GPU is idle (util < 5%)."""
    auth = ('-H "Authorization: Bearer $LLAMA_SWAP_API_KEY" '
            if use_api_key else "")
    return f"""#!/bin/bash
# llamactl idle VRAM cleanup — only unloads when the GPU is genuinely idle,
# so it never interrupts an in-flight request.
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -z "$UTIL" ]; then exit 0; fi
if [ "$UTIL" -lt 5 ]; then
    curl -s -X POST {auth}{swap_url}/api/models/unload >/dev/null 2>&1
fi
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
    api_key_env_var: str = "LLAMA_SWAP_API_KEY",
    use_api_key: bool = True,
) -> str:
    """Render one independent single-GPU server; multi-card splitting is never used."""
    model = replace(instance.model)
    model.n_cpu_moe = instance.resolved_n_cpu_moe(gpu_vram_mb)
    if model.mtype == ModelType.MOE:
        model.no_mmap = model.n_cpu_moe is not None

    parts = [
        f"/usr/bin/env CUDA_VISIBLE_DEVICES={instance.gpu_index}",
        server_bin,
        f"-m {model.path}",
        f"--alias {instance.name}",
        f"--host {instance.host} --port {instance.port}",
        f"-ngl {model.ngl} -c {model.ctx}",
    ]
    if model.n_cpu_moe is not None:
        parts.append(f"--n-cpu-moe {model.n_cpu_moe}")
    if model.no_mmap:
        parts.append("--no-mmap")
    if model.jinja:
        parts.append("--jinja")
    if model.flash_attn:
        parts.append("-fa on")
    if model.kv_quant:
        parts.append("--cache-type-k q8_0 --cache-type-v q8_0")
    if model.mtype == ModelType.GEMMA:
        parts.append(" ".join(GOOGLE_GEMMA_SAMPLING))
    if model.extra_flags:
        parts.append(" ".join(model.extra_flags))
    if use_api_key:
        parts.append(f"--api-key ${{{api_key_env_var}}}")
    return " ".join(parts)


def render_concurrency_unit(
    instance: ConcurrencyInstance,
    server_bin: str,
    env_file: str,
    user: str = "root",
    gpu_vram_mb: int | None = None,
    use_api_key: bool = True,
) -> str:
    command = render_concurrency_command(
        instance, server_bin, gpu_vram_mb, use_api_key=use_api_key,
    )
    environment = f"EnvironmentFile={env_file}\n" if use_api_key else ""
    return f"""[Unit]
Description=llamactl GPU {instance.gpu_index}: {instance.name}
After=network.target

# Optional router integration: route traffic to {instance.base_url}.
[Service]
{environment}ExecStart={command}
Restart=on-failure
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
# llama.cpp build command (the flags that took us hours to get right)
# ----------------------------------------------------------------------------
def render_build_commands(
    cuda_arch: str | list[str],
    nvcc_path: str = "/usr/local/cuda/bin/nvcc",
    src_dir: str = "/root/llama.cpp",
    gcc_compat: str | None = None,
) -> list[str]:
    """
    Returns the ordered shell commands to build llama.cpp with CUDA + OpenSSL.
    OpenSSL is REQUIRED for -hf downloads over https (the 'HTTPS is not supported'
    failure). gcc_compat sets a host compiler if the system gcc is too new.
    """
    if isinstance(cuda_arch, list):
        cuda_arch = ";".join(dict.fromkeys(cuda_arch))
    cmake_arch = f"'{cuda_arch}'" if ";" in cuda_arch else cuda_arch
    cmake = [
        f"cmake -B build -DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={cmake_arch}",
        f"-DCMAKE_CUDA_COMPILER={nvcc_path}",
        "-DLLAMA_OPENSSL=ON",
    ]
    if gcc_compat:
        cmake.append(f"-DCMAKE_CUDA_HOST_COMPILER={gcc_compat}")
    return [
        "sudo apt-get update",
        "sudo apt-get install -y build-essential cmake git libssl-dev libcurl4-openssl-dev",
        f"cd {src_dir}",
        " ".join(cmake),
        "cmake --build build --config Release -j$(nproc)",
    ]
