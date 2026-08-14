# llamactl

A terminal UI (and CLI) to **install, manage, and export** a local
[`llama-swap`](https://github.com/mostlygeek/llama-swap) +
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) inference stack — the
distilled, repeatable form of a hand-built setup.

It handles the parts that are fiddly to get right by hand:

- Detects your GPU and picks the correct CUDA arch (`sm_89` for Ada, `86`
  Ampere, `61` Pascal, …).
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

TUI (default) — four tabs:

- **Dashboard** — detected hardware + live VRAM / model status.
- **Setup** — review the install plan, **Dry-run** (touches nothing), then
  **Install**.
- **Models** — live model list; `freegpu` / `clearvram` / health-check
  buttons; search Hugging Face by model name, choose a public standalone GGUF
  by quantization and size, then download locally and pin `-m`. Direct GGUF
  URLs also work. Config updates remain type-aware, dup-safe, and backed up.
- **Tuner** — auto-tune `--n-cpu-moe` for a MoE model against live VRAM.

CLI:

```bash
llamactl detect            # print detected hardware as JSON
llamactl dry-run           # print the full install plan, touch nothing
llamactl export ./bundle   # write a standalone setup.sh + configs (see below)
llamactl tui               # explicit TUI launch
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
  detect.py     hardware / CUDA / build-env detection
  config.py     model profiles + config.yaml / units / build-flag generation
  installer.py  idempotent, dry-run-capable install steps
  manage.py     addmodel / freegpu / clearvram / modelcheck / MoE tuner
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
