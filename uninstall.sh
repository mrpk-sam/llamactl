#!/usr/bin/env bash
# Remove llamactl itself. Models, llama-swap, llama.cpp and their services stay.
set -euo pipefail
PREFIX="${PREFIX:-/opt/llamactl}"
BINDIR="${BINDIR:-/usr/local/bin}"
[[ $EUID -eq 0 ]] || { echo "run it with sudo" >&2; exit 1; }
rm -rf "$PREFIX/versions" "$PREFIX/current" "$PREFIX/venv"
rmdir "$PREFIX" 2>/dev/null || true
rm -f "$BINDIR/llamactl" "$BINDIR/llamactl-uninstall"
echo "llamactl removed. Your models and services keep running."
echo "Its records are still in /etc/llamactl, /var/lib/llamactl and /var/log/llamactl."
