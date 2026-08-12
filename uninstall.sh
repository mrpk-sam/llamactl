#!/usr/bin/env bash
# Remove llamactl (installed by install.sh). Leaves your llama-swap stack alone.
set -euo pipefail
PREFIX="${PREFIX:-/opt/llamactl}"
BINDIR="${BINDIR:-/usr/local/bin}"
[ "$(id -u)" -eq 0 ] || { echo "run as root"; exit 1; }
rm -f "$BINDIR/llamactl" "$BINDIR/llamactl-uninstall"
rm -rf "$PREFIX"
echo "llamactl removed. (Your llama-swap install, models, and configs were left untouched.)"
