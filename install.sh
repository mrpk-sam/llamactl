#!/usr/bin/env bash
# ============================================================================
# llamactl installer  —  curl -fsSL .../install.sh | sudo bash
#                        (or from a checkout:  sudo ./install.sh)
#
# Tailscale-style: installs llamactl into a self-contained venv under /opt and
# drops a `llamactl` launcher on PATH. Idempotent — re-run to upgrade.
#
# Env overrides:
#   LLAMACTL_REPO   git URL to fetch from when not run inside a checkout
#                   (default: the public repo; set to your private one)
#   LLAMACTL_REF    branch/tag to fetch (default: main)
#   PREFIX          install root (default: /opt/llamactl)
#   BINDIR          where the launcher goes (default: /usr/local/bin)
# ============================================================================
set -euo pipefail

LLAMACTL_REPO="${LLAMACTL_REPO:-https://github.com/khalilhenry/llamactl.git}"
LLAMACTL_REF="${LLAMACTL_REF:-main}"
PREFIX="${PREFIX:-/opt/llamactl}"
BINDIR="${BINDIR:-/usr/local/bin}"
VENV="$PREFIX/venv"

say()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31mxx\033[0m %s\n' "$*" >&2; exit 1; }

# --- must be root (writes /opt and /usr/local/bin) --------------------------
if [ "$(id -u)" -ne 0 ]; then
  die "run as root:  curl -fsSL .../install.sh | sudo bash   (or: sudo ./install.sh)"
fi

# --- python 3.10+ -----------------------------------------------------------
PY="$(command -v python3 || true)"
[ -n "$PY" ] || die "python3 not found. Install it first (apt install python3 python3-venv)."
PYVER="$("$PY" -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
PYMAJ="${PYVER%%.*}"; PYMIN="${PYVER##*.}"
if [ "$PYMAJ" -lt 3 ] || { [ "$PYMAJ" -eq 3 ] && [ "$PYMIN" -lt 10 ]; }; then
  die "python >= 3.10 required, found $PYVER"
fi
say "python $PYVER OK"

# --- ensure venv module is available ----------------------------------------
if ! "$PY" -m venv --help >/dev/null 2>&1; then
  warn "python venv module missing; attempting apt install python3-venv"
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y python3-venv >/dev/null
  else
    die "cannot create venvs and no apt to fix it. Install python3-venv."
  fi
fi

# --- locate the source: local checkout, or fetch ---------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
SRC=""
CLEANUP_SRC=""
if [ -f "$SCRIPT_DIR/pyproject.toml" ] && [ -d "$SCRIPT_DIR/llamactl" ]; then
  say "installing from local checkout: $SCRIPT_DIR"
  SRC="$SCRIPT_DIR"
else
  command -v git >/dev/null 2>&1 || die "git needed to fetch $LLAMACTL_REPO (or run from a checkout)"
  TMP="$(mktemp -d)"; CLEANUP_SRC="$TMP"
  say "fetching $LLAMACTL_REPO ($LLAMACTL_REF)"
  git clone --depth 1 --branch "$LLAMACTL_REF" "$LLAMACTL_REPO" "$TMP/src" 2>/dev/null \
    || git clone --depth 1 "$LLAMACTL_REPO" "$TMP/src" \
    || die "clone failed. For a PRIVATE repo, run install.sh from a local clone instead."
  SRC="$TMP/src"
fi

# --- create/refresh the venv and install ------------------------------------
say "creating venv at $VENV"
mkdir -p "$PREFIX"
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
say "installing llamactl + deps"
"$VENV/bin/pip" install --quiet "$SRC"

# --- launcher on PATH -------------------------------------------------------
say "installing launcher -> $BINDIR/llamactl"
mkdir -p "$BINDIR"
cat > "$BINDIR/llamactl" <<EOF
#!/usr/bin/env bash
exec "$VENV/bin/llamactl" "\$@"
EOF
chmod 755 "$BINDIR/llamactl"

# --- cleanup ----------------------------------------------------------------
[ -n "$CLEANUP_SRC" ] && rm -rf "$CLEANUP_SRC" || true

say "installed. Version check:"
"$BINDIR/llamactl" detect >/dev/null 2>&1 && echo "  llamactl runs OK" || warn "  llamactl installed but 'detect' errored — check python deps"

cat <<'NEXT'

Next steps:
  llamactl                 # launch the TUI
  llamactl dry-run         # preview the install plan (touches nothing) — DO THIS FIRST
  llamactl export ./bundle # emit a standalone setup.sh bundle

To uninstall:  sudo llamactl-uninstall   (or delete /opt/llamactl and /usr/local/bin/llamactl)
NEXT
