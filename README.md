# llamactl

Set up and run local AI models on a Linux machine with NVIDIA GPUs, over plain SSH.
llamactl builds [llama.cpp](https://github.com/ggml-org/llama.cpp), installs
[llama-swap](https://github.com/mostlygeek/llama-swap) in front of it, and gives you
one OpenAI-compatible address for all your models.

It is made to be run on machines that are already in use:

- **It keeps what is there.** If llama-swap is already installed, llamactl uses its
  config, API key and service as they are. Nothing is overwritten or restarted.
- **It asks first.** `install` checks the machine, shows its plan and waits for a yes.
- **It can undo.** `llamactl rollback` reverses the last change to configs and services.
- **It leaves the GPU driver alone**, never reboots, and stops if apt would remove a
  package or touch the driver or kernel.

## Get it

You need Ubuntu 24.04 or 26.04 (other systemd distributions work if git, cmake and a
C++ compiler are installed), Python 3.10+, and a working NVIDIA driver (`nvidia-smi`
lists your GPUs).

```bash
git clone https://github.com/mrpk-sam/llamactl
cd llamactl
sudo ./install.sh
```

This only installs llamactl itself. To upgrade, `git pull` and run `install.sh` again.

## First run

```bash
sudo llamactl doctor      # checks the machine, changes nothing
sudo llamactl install     # shows the plan, asks, then does it
sudo llamactl models add "Qwen3 4B"      # search Hugging Face, pick one, download, configure
sudo llamactl status
```

If the machine has no CUDA compiler that can build for your GPUs, `install` adds one to its
plan: NVIDIA's CUDA 12.9 compiler (about 1 GB, checksums verified), in its own folder next
to any other CUDA version. GTX 10xx (Pascal) cards need this even when the machine has CUDA
13, which can no longer build for them. Pascal also needs NVIDIA driver 580 or older.

The first install compiles llama.cpp, which takes 5 to 30 minutes. If your SSH connection
drops, it carries on; the output is in `/var/log/llamactl/`.

Clients connect to `http://<machine>:8080/v1` with the API key from
`/root/llama-swap/llama-swap.env`. Add `--listen 127.0.0.1:8080` to `install` to keep it
off the network.

## Commands

| Command | What it does |
|---|---|
| `doctor` | Check the machine. Changes nothing. |
| `install`, `dry-run` | Set up, or adopt what is installed. `dry-run` only shows the plan. |
| `status` | GPU use and loaded models. |
| `models list` | Configured models. |
| `models search <words>` | Search Hugging Face for GGUF models. |
| `models add <file, link or words>` | Add a model, downloading it if needed. |
| `models edit <name>` | Change its context length (`--ctx 32768`), `--thinking on\|off`, `--helper on\|off`, `--keep-loaded on\|off` or, for Dory, `--loops 1-4`. |
| `models remove <name>` | Remove it from the config. The file is kept. |
| `models check [names]` | Load each model and ask it something. |
| `tune <name>` | Find the fastest setting for a mixture-of-experts model that is larger than the GPU. |
| `engine [version]` | Build another llama.cpp release and switch to it once it has passed a test. |
| `free` | Unload everything from the GPUs. |
| `rollback` | Undo the last change. `--list` shows the history. |
| `export <folder>` | Write a `setup.sh` that sets up another machine without llamactl. |
| `tui` (or no command) | The same things in a full-screen terminal interface. |

Commands that change something have `--dry-run`, and ask for confirmation unless you add
`--yes`. Every command has `--help`.

## The terminal interface

`sudo llamactl` opens it. It fits an 80×24 SSH window and works without a mouse; the keys
for the current tab are listed at the bottom.

- **1 Overview**: GPU and RAM use, what is loaded, and any problem worth knowing about.
  `k` shows the address and the API key for other programs.
- **2 Models**: `Enter` loads a model, `a` adds one, `e` changes its settings, `t` tunes, `d` removes, `c` checks
  them all, `u` unloads the GPUs.
- **3 Setup**: `p` shows the plan, `i` installs, `z` undoes the last change.
- **4 Chat**: talk to a model. Under each answer: tokens per second, how fast it read the
  prompt, the wait for the first word, and how full the context is. `Esc` stops an answer,
  or leaves the message box so that the number keys work again; `Ctrl+N` starts over.

Downloads show a progress bar with the speed and the time left. Everything else is reported
in the activity log; `l` enlarges it. For the first install over an
unreliable connection, use `sudo llamactl install`, which survives a disconnect.

## Adding models

llamactl reads the model file itself to choose the settings: whether it is a mixture of
experts, how many layers it has and what context it was trained for.

- It fits on the GPUs: everything goes on the GPU.
- A mixture of experts that does not fit: the experts of some layers stay in RAM. The
  number is an estimate; `llamactl tune <name>` measures the best one.
- Any other model that does not fit: llama.cpp places as many layers as it can.

Useful options: `--ctx 32768`, `--gpu 1` (use one card only), `--speculative` (faster
for code and edits), `--mmproj file.gguf` (image input), `--name`.

Some models, such as Gemma 4, have a small **helper model** that guesses the next words
while the big one checks them: the same quality, often much faster. `llamactl models edit
<name> --helper on` (or `e` in the interface) downloads the right one, compares the speed
with and without it on your GPUs, and keeps it only if it is faster.

A model is unloaded after 10 idle minutes. `llamactl models edit <name> --keep-loaded on` (or
`e`) loads it when the machine starts and keeps it, on all the GPUs it uses. Asking for another
model still takes its place; it comes back the next time you use it.

**Nemotron Dory 2.0** needs its own llama.cpp, because the official one can't load it yet.
Adding a Dory file offers to build that version, the exact one NVIDIA's model page names,
next to the usual one. Only Dory uses it. Once the official llama.cpp can load Dory,
`llamactl engine` says so. Dory runs its middle layers one to four times for every word:
more loops give better answers, more slowly. llamactl starts with two, as NVIDIA recommends;
change it with `llamactl models edit <name> --loops 4` or `e`. It needs a Q8_0 or BF16 file:
smaller ones can lose quality when looping.

Downloads continue after an interruption and are checked against Hugging Face's checksum.
For gated models, set `HF_TOKEN` (`sudo HF_TOKEN=hf_... llamactl models add ...`).

An existing `config.yaml` is edited in place: your comments, groups, macros and custom
flags stay, and the result is checked by llama-swap before it is saved. When llama-swap
watches its config (`-watch-config`), every change makes it reload, which unloads the
running model. llamactl tells you what is loaded and asks before it does that.

## Two or more GPUs

By default llama-swap loads models on demand, and a large model is spread over all cards.

To keep one model always loaded on each card instead, choose "Keep one model loaded on each
GPU" in Setup (`3`). Each card gets a list of the models on this machine, and "Add another
model…" to download one. Nothing changes until you press Install. On the command line:

```bash
sudo llamactl install \
  --instance 0:8081:chat:/srv/models/chat-Q4_K_M.gguf \
  --instance 1:8082:code:/srv/models/code-Q4_K_M.gguf
```

Each is a separate server on its own port (`GPU:PORT:NAME:FILE`), listening on this
machine only, with its key in `/etc/llamactl/llama-server.env`. This mode does not run
together with llama-swap, because both would want the same GPU memory: installing it stops
llama-swap, and `llamactl rollback`, or installing the on-demand mode again, starts it again.
A model is never split over cards here; one that is too big for its card runs partly from RAM.

## Where things are

| Path | |
|---|---|
| `/opt/llamactl` | llamactl itself |
| `/usr/local/lib/llama.cpp/<version>` | llama.cpp builds; `current` points to the one in use, `dory2-…` is Dory's own |
| `/root/llama-swap/` | llama-swap, `config.yaml` and the API key |
| `/srv/models` | models (`--models-dir` changes it) |
| `/etc/llamactl/settings.json` | llamactl's settings, no secrets |
| `/var/lib/llamactl/runs/` | what each run changed, for `rollback` |
| `/var/log/llamactl/` | install and build output |

An adopted llama-swap keeps its own paths.

## If something goes wrong

- `sudo llamactl rollback` restores the files and services the last run changed. If you
  edited one of them since, it stops and tells you instead of discarding your edit.
  Models, builds and apt packages stay.
- `journalctl -u llama-swap -n 50` shows why the service does not start.
- `sudo llamactl models check <name>` tells you whether one model loads.
- `sudo llamactl-uninstall` removes llamactl. Your models and services keep running.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m unittest discover -s tests
```

`docker build --target test .` runs the same tests in a clean container.
