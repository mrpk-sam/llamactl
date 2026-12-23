#!/usr/bin/env bash
# Install or upgrade llamactl itself. It does not touch llama.cpp, llama-swap, models
# or any service; `llamactl install` does that later, after showing its plan.
#
#   git clone https://github.com/mrpk-sam/llamactl && cd llamactl && sudo ./install.sh
#
# Options, as environment variables:
#   PREFIX          where it is installed (default /opt/llamactl)
#   BINDIR          where the commands go (default /usr/local/bin)
#   LLAMACTL_REPO, LLAMACTL_REF   what to fetch when not run from a checkout
set -euo pipefail

LLAMACTL_REPO="${LLAMACTL_REPO:-https://github.com/mrpk-sam/llamactl.git}"
LLAMACTL_REF="${LLAMACTL_REF:-main}"
PREFIX="${PREFIX:-/opt/llamactl}"
BINDIR="${BINDIR:-/usr/local/bin}"
# On a machine in use, apt must not restart services as a side effect.
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l NEEDRESTART_SUSPEND=1

say() { printf '==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run it with sudo"
PY="$(command -v python3 || true)"
[[ -n $PY ]] || die "python3 is missing (apt install python3 python3-venv)"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10 or newer is needed; this is $("$PY" -V)"

# On Ubuntu `python3 -m venv --help` works without the package that venvs need.
if ! "$PY" -c 'import ensurepip, venv' 2>/dev/null; then
  command -v apt-get >/dev/null || die "Python's venv module is missing"
  say "installing python3-venv"
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends python3-venv >/dev/null
fi

TMP=""
NEW="$PREFIX/versions/$(date +%Y%m%d-%H%M%S)"
DONE=0
cleanup() {
  [[ -z $TMP ]] || rm -rf "$TMP"
  [[ $DONE == 1 ]] || rm -rf "$NEW"      # a failed upgrade leaves the old version working
}
trap cleanup EXIT

SRC="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")" && pwd)"
if [[ ! -f $SRC/pyproject.toml || ! -d $SRC/llamactl ]]; then
  command -v git >/dev/null || die "git is missing; run this from a checkout instead"
  TMP="$(mktemp -d)"
  say "fetching $LLAMACTL_REPO ($LLAMACTL_REF)"
  git clone -q --depth 1 --branch "$LLAMACTL_REF" "$LLAMACTL_REPO" "$TMP/src"
  SRC="$TMP/src"
fi

say "installing llamactl from $SRC"
mkdir -p "$PREFIX/versions" "$BINDIR"
"$PY" -m venv "$NEW"
"$NEW/bin/pip" install --quiet --disable-pip-version-check "$SRC"
"$NEW/bin/llamactl" --version >/dev/null || die "the new version does not start"

OLD="$(readlink "$PREFIX/current" 2>/dev/null || true)"
ln -sfn "$NEW" "$PREFIX/current"
cat >"$BINDIR/llamactl" <<LAUNCHER
#!/bin/sh
exec "$PREFIX/current/bin/llamactl" "\$@"
LAUNCHER
chmod 755 "$BINDIR/llamactl"
install -m 0755 "$SRC/uninstall.sh" "$BINDIR/llamactl-uninstall"
DONE=1
# Keep the previous version, drop older ones.
for DIR in "$PREFIX"/versions/*; do
  [[ $DIR == "$NEW" || $DIR == "$OLD" ]] || rm -rf "$DIR"
done
rm -rf "$PREFIX/venv"      # where llamactl 0.1 lived

say "$("$BINDIR/llamactl" --version) installed"
cat <<'NEXT'

Next:
  sudo llamactl doctor     check this machine (changes nothing)
  sudo llamactl install    show the plan, ask, then set up
NEXT
