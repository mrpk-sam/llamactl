"""
Write a bundle that sets up a machine with only bash: no Python or llamactl there.

setup.sh follows the installer's rules: it checks first, keeps any config, key or
service that already exists, leaves the GPU driver alone, and builds llama.cpp in
its own folder. The API key is generated on the target, so the bundle holds no secret.
"""
from __future__ import annotations

import shlex
from pathlib import Path

from . import config as cfg
from . import installer as inst

_SETUP = r'''#!/usr/bin/env bash
# Sets up llama.cpp @WHAT@ on Ubuntu/Debian with NVIDIA GPUs.
# Written by llamactl. Holds no secrets: the API key is generated here, on the target.
#
#   bash setup.sh --dry-run     show what it would do
#   sudo bash setup.sh          do it
#
# Existing configs, keys and services are kept. The GPU driver is never touched.
set -euo pipefail

# ---- settings ----
CUDA_ARCHES=@ARCHES@          # 61 = GTX 10xx, 75 = RTX 20xx, 86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx
LLAMA_CPP_REF=@REF@
ENGINES=@ENGINES@
SWAP_BIN=@SWAP_BIN@
CONFIG=@CONFIG@
ENV_FILE=@ENV_FILE@
MODELS_DIR=@MODELS_DIR@
CHECK_URLS=(@URLS@)
UNITS=(@UNITS@)
USE_KEY=@USE_KEY@
KEY_NAME=@KEY_NAME@
SWAP_MODE=@SWAP_MODE@
# ------------------

DRY=0; [[ "${1:-}" != --dry-run && "${DRYRUN:-0}" != 1 ]] || DRY=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l NEEDRESTART_SUSPEND=1
say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run() { if [[ $DRY == 1 ]]; then echo "[DRY] $*"; else echo "+ $*"; "$@"; fi; }

say "Checks"
[[ $DRY == 1 || $EUID == 0 ]] || die "run it with sudo"
command -v systemctl >/dev/null || die "this needs systemd"
command -v apt-get >/dev/null || die "this needs apt (Ubuntu or Debian)"
nvidia-smi -L || die "no working NVIDIA GPU; install the driver first"
if [[ $SWAP_MODE == 1 ]] && pgrep -x llama-swap >/dev/null && ! systemctl is-active -q "${UNITS[0]}"; then
  die "another llama-swap is already running here"
fi
if [[ $SWAP_MODE == 0 ]] && pgrep -x llama-swap >/dev/null; then
  die "llama-swap is running and would compete for the same GPUs; stop it first"
fi

NVCC=""
find_nvcc() {
  local nvcc arch ok
  for nvcc in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc /usr/bin/nvcc "$ENGINES"/cuda-*/bin/nvcc; do
    [[ -x $nvcc ]] || continue
    ok=1
    for arch in ${CUDA_ARCHES//;/ }; do
      grep -qx "compute_$arch" <<<"$("$nvcc" --list-gpu-arch 2>/dev/null)" || ok=0
    done
    [[ $ok == 0 ]] || { NVCC=$nvcc; return 0; }
  done
  return 1
}
CURRENT="$ENGINES/current/build/bin/llama-server"
PACKAGES=(build-essential cmake git curl ca-certificates libssl-dev openssl)
if [[ ! -x $CURRENT ]] && ! find_nvcc; then
  echo "no CUDA compiler for architecture $CUDA_ARCHES; adding Ubuntu's CUDA 12 toolkit"
  PACKAGES+=(nvidia-cuda-toolkit)
fi

say "Packages"
if [[ $DRY == 1 ]]; then
  echo "[DRY] install ${PACKAGES[*]}, if apt would leave other packages and the driver alone"
else
  apt-get update
  PLAN="$(LC_ALL=C apt-get install -s --no-install-recommends "${PACKAGES[@]}")"
  BAD="$(grep -E '^Remv |^Inst ((lib)?nvidia-|linux-(image|modules|headers|generic|signed|nvidia|oem|hwe))' <<<"$PLAN" | grep -vE '^Inst (lib)?nvidia-(cuda-|profiler|opencl|visual|ml-dev)' || true)"
  [[ -z $BAD ]] || die "stopping, because apt would remove packages or change the driver:
$BAD
Install CUDA 12 by hand, or use llamactl itself here: llamactl install"
  apt-get install -y --no-install-recommends "${PACKAGES[@]}"
  [[ -x $CURRENT ]] || find_nvcc || die "no installed CUDA can build for architecture $CUDA_ARCHES"
fi

say "llama.cpp"
if [[ -x $CURRENT ]]; then
  echo "keeping $CURRENT"
else
  DIR="$ENGINES/$LLAMA_CPP_REF-cuda${CUDA_ARCHES//;/-}"
  JOBS=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 2097152 ))
  [[ $JOBS -ge 1 ]] || JOBS=1
  [[ $JOBS -le $(nproc) ]] || JOBS=$(nproc)
  run rm -rf "$DIR"
  run git init -q "$DIR"
  run git -C "$DIR" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_REF"
  run git -C "$DIR" checkout -q FETCH_HEAD
  ROOT=()
  [[ $NVCC == /usr/bin/* || -z $NVCC ]] || ROOT=("-DCUDAToolkit_ROOT=${NVCC%/bin/nvcc}" "-DCMAKE_BUILD_RPATH=${NVCC%/bin/nvcc}/lib64")
  run nice -n 10 cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHES" "-DCMAKE_CUDA_COMPILER=$NVCC" "${ROOT[@]}" -DLLAMA_OPENSSL=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  run nice -n 10 cmake --build "$DIR/build" -j "$JOBS" --target llama-server llama-bench
  if [[ $DRY == 0 ]]; then
    grep -q CUDA <<<"$("$DIR/build/bin/llama-server" --list-devices 2>&1)" || die "the new llama-server finds no GPU"
  fi
  run ln -sfn "$(basename "$DIR")" "$ENGINES/current"
fi

if [[ $SWAP_MODE == 1 ]]; then
  say "llama-swap"
  if [[ -x $SWAP_BIN ]]; then
    echo "keeping $SWAP_BIN"
  elif [[ $DRY == 1 ]]; then
    echo "[DRY] download llama-swap, check its checksum, install it as $SWAP_BIN"
  else
    case "$(uname -m)" in x86_64) A=amd64 ;; aarch64) A=arm64 ;; *) die "unsupported processor" ;; esac
    LINKS="$(curl -fsSL https://api.github.com/repos/mostlygeek/llama-swap/releases/latest | grep -o 'https://[^"]*/download/[^"]*')"
    TGZ="$(grep "_linux_$A.tar.gz\$" <<<"$LINKS")"
    TMP="$(mktemp -d)"
    curl -fsSL "$TGZ" -o "$TMP/$(basename "$TGZ")"
    curl -fsSL "$(grep 'checksums.txt$' <<<"$LINKS")" -o "$TMP/sums.txt"
    (cd "$TMP" && grep " $(basename "$TGZ")\$" sums.txt | sha256sum -c -) || die "llama-swap checksum mismatch"
    tar -xzf "$TMP/$(basename "$TGZ")" -C "$TMP" llama-swap
    install -D -m 0755 "$TMP/llama-swap" "$SWAP_BIN"
    rm -rf "$TMP"
  fi
  say "Config"
  if [[ -e $CONFIG ]]; then echo "keeping $CONFIG"; else run install -D -m 0644 "$HERE/config.yaml" "$CONFIG"; fi
  run mkdir -p "$MODELS_DIR"
fi

if [[ $USE_KEY == 1 ]]; then
  say "API key"
  if [[ -e $ENV_FILE ]]; then
    echo "keeping the key in $ENV_FILE"
  elif [[ $DRY == 1 ]]; then
    echo "[DRY] generate a key in $ENV_FILE"
  else
    mkdir -p "$(dirname "$ENV_FILE")"
    (umask 077; printf '%s=sk-%s\n' "$KEY_NAME" "$(openssl rand -hex 32)" >"$ENV_FILE")
    echo "saved a new key in $ENV_FILE"
  fi
fi

say "Services"
for UNIT in "${UNITS[@]}"; do
  if [[ -e /etc/systemd/system/$UNIT ]]; then
    echo "keeping $UNIT"
  else
    run install -m 0644 "$HERE/$UNIT" "/etc/systemd/system/$UNIT"
  fi
done
run systemctl daemon-reload
for UNIT in "${UNITS[@]}"; do run systemctl enable --now "$UNIT"; done

say "Verify"
[[ $DRY == 0 ]] || { echo "[DRY] wait for: ${CHECK_URLS[*]}"; exit 0; }
KEY=""
[[ $USE_KEY == 0 ]] || KEY="$(sed -n "s/^$KEY_NAME=//p" "$ENV_FILE" | head -1)"
for URL in "${CHECK_URLS[@]}"; do
  CODE=000
  for _ in $(seq 300); do
    # the key goes through stdin, so it never shows up in ps
    CODE="$(printf 'header = "Authorization: Bearer %s"\n' "$KEY" | curl -s -K - -o /dev/null -w '%{http_code}' "$URL" || true)"
    [[ $CODE != 200 ]] || break
    sleep 2
  done
  [[ $CODE == 200 ]] || die "$URL answers $CODE (see: journalctl -u ${UNITS[0]} -n 50)"
  echo "$URL ok"
done
echo "Done."
'''


def render_setup(plan: inst.InstallPlan, ref: str) -> str:
    swap = plan.mode == cfg.DeploymentMode.SWAP
    q = shlex.quote
    values = {
        "WHAT": "and llama-swap" if swap else "with one llama-server per GPU",
        "ARCHES": q(";".join(plan.cuda_arches or [plan.cuda_arch])),
        "REF": q(ref),
        "ENGINES": q(inst.ENGINES_DIR),
        "SWAP_BIN": q(plan.swap_bin),
        "CONFIG": q(plan.config_path),
        "ENV_FILE": q(plan.env_file if swap else plan.server_env_file),
        "MODELS_DIR": q(plan.models_dir),
        "URLS": q(f"{plan.swap_url}/v1/models") if swap
                else " ".join(q(f"{i.base_url}/health") for i in plan.instances),
        "UNITS": q(plan.swap_unit) if swap else " ".join(q(i.unit_name) for i in plan.instances),
        "USE_KEY": "1" if plan.use_api_key else "0",
        "KEY_NAME": "LLAMA_SWAP_API_KEY" if swap else "LLAMA_API_KEY",
        "SWAP_MODE": "1" if swap else "0",
    }
    text = _SETUP
    for name, value in values.items():
        text = text.replace(f"@{name}@", value)
    return text


def export_bundle(plan: inst.InstallPlan, out_dir: str) -> list[str]:
    """Write the bundle to out_dir and return the files written."""
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        errors = cfg.validate_concurrency_instances(plan.instances)
        if not plan.instances:
            errors.append("at least one concurrency instance is required")
        errors += [f"{i.name} needs its own llama.cpp, which an exported setup can't build; use llamactl itself there"
                   for i in plan.instances if cfg.special_engine(i.model.path)]
        if errors:
            raise ValueError("; ".join(errors))
    # A bundle describes a fresh machine, so it uses the standard paths rather than
    # wherever this machine's own, possibly hand-built, llama-server lives.
    server = f"{inst.ENGINES_DIR}/current/build/bin/llama-server"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def put(name: str, content: str, mode: int = 0o644) -> None:
        path = out / name
        path.write_text(content)
        path.chmod(mode)
        written.append(str(path))

    put("setup.sh", render_setup(plan, inst.resolve_engine_ref(plan.engine_ref)), 0o755)
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        for instance in plan.instances:
            put(instance.unit_name, cfg.render_concurrency_unit(
                instance, server, plan.server_env_file, plan.user, instance.gpu_vram_mb, plan.use_api_key))
    else:
        put("config.yaml", cfg.render_config_yaml(plan.models, server, plan.use_api_key))
        put(plan.swap_unit, cfg.render_llamaswap_unit(
            plan.swap_bin, plan.config_path, plan.env_file if plan.use_api_key else None, plan.listen, plan.user))
    put("README.txt",
        "Sets up llama.cpp on a machine with NVIDIA GPUs and a working driver.\n\n"
        "Preview:  bash setup.sh --dry-run\n"
        "Install:  sudo bash setup.sh\n\n"
        "Settings are at the top of setup.sh. Models are not included: copy the .gguf files\n"
        "yourself. The API key is generated on the target; nothing here is secret.\n")
    return written
