# llamactl

A terminal UI (and CLI) to **install, manage, and export** a local
[`llama-swap`](https://github.com/mostlygeek/llama-swap) +
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) inference stack — the
distilled, repeatable form of a hand-built setup.

It handles the parts that are fiddly to get right by hand:

- Detects every GPU, its VRAM and CUDA arch (`sm_89` for Ada, `86` Ampere,
  `61` Pascal, …), while retaining first-card defaults for single-GPU setups.
- Builds `llama.cpp` with the flags that actually matter: `-DGGML_CUDA=ON`,
  the right `-DCMAKE_CUDA_ARCHITECTURES`, pinned `nvcc`, and
  **`-DLLAMA_OPENSSL=ON`** (without it, `-hf` downloads over HTTPS fail).
- Installs `llama-swap`, writes a `config.yaml` with **API-key auth via an
  `${env.…}` macro** (secret stays in a `chmod 600` env file, never in the
  YAML), and wires up `systemd` units.
- Generates per-model stanzas with the correct flags **by model type**:
  dense-fits-VRAM, MoE (`--n-cpu-moe` + `--no-mmap`), Gemma (`--jinja` +
  Google sampling), plus `q8_0` KV-cache quant for context headroom.
- Adds an **idle-VRAM-cleanup** `systemd` timer that only unloads when the GPU
  is genuinely idle (util < 5%), so it never interrupts a running request.
- Gives you the daily-driver ops as first-class actions: `addmodel`,
  `freegpu`, `clearvram`, `modelcheck`, and an **auto-tuner** that finds the
  right `--n-cpu-moe` by probing real VRAM.

No ComfyUI, no OpenWebUI, no reverse-proxy config — just the model-serving
core.

## Install

```bash
pip install -r requirements.txt      # or: pip install .
python3 -m llamactl                  # launch the TUI
# after `pip install .` you also get the `llamactl` command:
llamactl
```

Requires Python ≥ 3.10. For the GPU features (build, VRAM readouts, tuner) you
need an NVIDIA GPU with drivers + CUDA toolkit; the tool detects and adapts if
they're missing.

## Docker

Build the test stage, then the production image:

```bash
docker build --target test -t llamactl:test .
docker build --target runtime -t llamactl .
```

The image defaults to the read-only hardware detection command:

```bash
docker run --rm llamactl
docker run --rm -it llamactl tui
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace" llamactl export bundle
```

For NVIDIA detection, install the NVIDIA Container Toolkit on the host and add
`--gpus all`. The container is intentionally not a systemd host: `detect`, the
TUI dashboard, and bundle export work in-container, but a live stack install
should be run on the target host (dry-run first). `docker compose run --rm
llamactl` launches the TUI with an interactive terminal.

## Usage

### Deployment modes

`swap` is the default and preserves the original architecture: one
`llama-swap` service loads one model at a time on the primary GPU.

`concurrency` runs one independent `llama-server` process per GPU. Each process
gets a whole model, a distinct port, and a single visible card through
`CUDA_VISIBLE_DEVICES`. It does not split a model across cards. An optional
nginx/HAProxy/Switchyard-style router can sit in front of the instance ports;
llamactl intentionally does not install one.

Example for two 11 GB GTX 1080 Ti cards:

```bash
llamactl dry-run --mode concurrency \
  --instance '0:8081:helpdesk-a:/mnt/data/models/model-a-Q4_K_M.gguf' \
  --instance '1:8082:helpdesk-b:/mnt/data/models/model-b-Q4_K_M.gguf'

llamactl export --mode concurrency \
  --cuda-arches 61 \
  --instance '0:8081:helpdesk-a:/mnt/data/models/model-a-Q4_K_M.gguf' \
  --instance '1:8082:helpdesk-b:/mnt/data/models/model-b-Q4_K_M.gguf' \
  ./dual-gpu-bundle
```

`--cuda-arches` is mainly for generating a bundle on a GPU-less development
machine; on the target box the detected architecture set is used automatically.

Use the same model path/name in both assignments for replicated throughput, or
different models per card. Ports and GPU indexes must be unique. Each generated
unit is named `llamactl-server-gpu<N>.service`; `freegpu` stops the pool,
`startpool` starts it again, and health/model checks iterate every authenticated
instance.

Pascal requires a CUDA 12.x toolkit. llamactl hard-fails when it detects a
Pascal card with CUDA toolkit 13+, which no longer supports that architecture.
Prefer K-quants on Pascal; IQ-quants generally run slower there.

TUI (default) — four tabs:

- **Dashboard** — every detected GPU with per-card VRAM/utilization and pool status.
- **Setup** — choose swap/concurrency, assign model paths to GPU/port pairs,
  review the **Dry-run**, then **Install**.
- **Models** — live model list; `freegpu` / `clearvram` / health-check
  buttons; search Hugging Face by model name, choose a public standalone GGUF
  by quantization and size, then download locally and pin `-m`. Direct GGUF
  URLs also work. Config updates remain type-aware, dup-safe, and backed up.
- **Tuner** — auto-tune `--n-cpu-moe` against one selected GPU's VRAM.

CLI:

```bash
llamactl detect            # print detected hardware as JSON
llamactl dry-run           # print the full install plan, touch nothing
llamactl export ./bundle   # write a standalone setup.sh + configs (see below)
llamactl tui               # explicit TUI launch
llamactl tui --mode concurrency
```

## First run — do this safely

The installer builds software and writes `systemd` units on the host. On a real
box, **dry-run first**:

```bash
llamactl dry-run           # or the Dry-run button in the Setup tab
```

Read the plan. Every file the installer replaces is **backed up** to
`*.bak-<timestamp>` first, and every step is idempotent (safe to re-run). Only
after the dry-run looks right should you Install.

## Export a reproducible bundle

```bash
llamactl export ./bundle
```

Writes a self-contained `setup.sh` (+ config template and unit files) that
reproduces the stack on a fresh box **with only bash** — no Python needed there.
The exported script generates its **own** API key at runtime with
`openssl rand -hex 32` into the env file, so **nothing secret is committed** and
the bundle is safe to store in a private repo.

In concurrency mode the bundle contains one pinned llama-server unit per GPU
instead of `llama-swap.service`. API-key generation and dry-run behavior remain
the same.

```bash
DRYRUN=1 sudo bash bundle/setup.sh   # preview on the target
sudo bash bundle/setup.sh            # real run
```

## Quick install (Tailscale-style)

One command drops `llamactl` onto the box in a self-contained venv under
`/opt/llamactl` with a launcher on your `PATH`. Idempotent — re-run to upgrade.

```bash
# from a clone (works for private repos):
sudo ./install.sh

# or piped, if the repo/script is reachable:
curl -fsSL https://raw.githubusercontent.com/khalilhenry/llamactl/main/install.sh | sudo bash
```

For a **private** GitHub repo the `curl | sh` form can't authenticate, so clone
first and run `sudo ./install.sh` — it detects the local checkout and installs
from it. Override the fetch source with `LLAMACTL_REPO` / `LLAMACTL_REF`, or the
paths with `PREFIX` / `BINDIR`, if you need to.

Uninstall (leaves your llama-swap stack, models, and configs untouched):

```bash
sudo ./uninstall.sh
```

Then:

```bash
llamactl                 # TUI
llamactl dry-run         # preview the install plan first
```

## Project layout

```
llamactl/
  detect.py     multi-GPU / CUDA / RAM / build-env detection
  config.py     model profiles + swap/concurrency unit generation
  installer.py  idempotent, dry-run-capable install steps
  manage.py     model search + swap/pool management + per-GPU MoE tuner
  export.py     standalone setup.sh bundle generator
  app.py        Textual TUI
  cli.py        argparse front door
install.sh      one-command bootstrap installer (venv under /opt)
uninstall.sh    remove llamactl
```

## Status & caveats

The pure logic (detection, config generation, config surgery, export) is
unit-tested. The parts that require real hardware — building CUDA, `systemctl`,
live `nvidia-smi`, the model download and the tuner's GPU probing — can only be
exercised on a real box. They're built defensively (dry-run first, backups,
idempotent, graceful failure when a GPU/server is absent), so first contact is
low-risk, but **run `dry-run` before your first live install** and eyeball the
plan.

Model-type auto-detection is heuristic (filename-based). Check the generated
stanza for a new model and adjust flags/context in the config if needed —
especially `--n-cpu-moe` for MoE models, which the Tuner can set empirically.
When an estimated MoE model size exceeds its assigned card, concurrency mode
applies offload to that instance only. Unknown sizes are left unchanged for
review rather than treating total multi-GPU VRAM as one budget.
