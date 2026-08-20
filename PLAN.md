# llamactl — build plan & status

A Python/Textual TUI that installs, manages, and exports a reproducible setup
for a llama-swap + llama.cpp local inference stack. No ComfyUI/OpenWebUI/Pangolin.

## Status
- [x] Phase 1a: hardware/env detection (detect.py) — GPU, CUDA arch, RAM, build deps
- [x] Phase 1b: config generation (config.py) — model profiles, config.yaml,
      env file, systemd units, build commands. Verified against real aixps lineup.
- [x] Phase 2: installer (installer.py) — idempotent actions that actually touch
      the system: build llama.cpp, fetch llama-swap, write config/units/env,
      enable services, run 401/200 auth verification.
- [x] Phase 3: manager operations (manage.py) — addmodel, freegpu, clearvram,
      modelcheck, model tuner (live nvidia-smi --n-cpu-moe binary search).
- [x] Phase 4: TUI (app.py) — Textual shell over phases 1-3: setup wizard,
      model list w/ load/unload, status dashboard, tuner screen.
- [x] Phase 5: script export — emit standalone setup.sh + config files for
      reproducing on a fresh box.
- [x] Phase 6: dual-mode deployment — preserve single-GPU llama-swap mode and
      add independent per-GPU llama-server concurrency units, pool management,
      per-card detection/tuning, and standalone export.

## Design rules learned the hard way (encoded in config.py)
- Always pin models to local -m paths, never bare `-hf repo` (repo drift).
- Build needs -DLLAMA_OPENSSL=ON or -hf over https fails.
- CUDA arch must match GPU (Pascal=61, Ada=89); dual-toolkit trap -> pin nvcc path.
- MoE on small VRAM: --n-cpu-moe N + --no-mmap; tune N vs live nvidia-smi.
- --no-mmap => ~weights in RAM, slower first load, faster inference; longer healthCheckTimeout.
- KV quant q8_0 (needs -fa) for context headroom.
- Gemma needs --jinja + temp/top-p/top-k.
- apiKeys via ${env.VAR}; env file 600, NO quotes around value (systemd literal).
- Health check must hit a keyless-200 path (/health), not / (302). [export/docs]
- Idle VRAM cleanup timer: only unload when GPU util < 5%.
- Concurrency means one process/model per visible GPU; never aggregate card VRAM
  or split one model across cards.
- Pascal requires CUDA 12.x and generally performs better with K-quants than
  IQ-quants.
