#!/usr/bin/env bash
# Starts Gear Comp on Linux or macOS (the counterpart of run.bat): rebuilds when the code changed,
# then opens Gear Comp, with an optional scene or image: ./run.sh [file]
# First time on a machine: tools/setup_dev.sh --system --build
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV="${GEAR_COMP_DEPS:-$HOME/.local/share/adam-deps}/env.sh"
[ -f "$ENV" ] || { echo "Run tools/setup_dev.sh first (no $ENV)"; exit 1; }
# shellcheck disable=SC1090
. "$ENV"
if pgrep -x gear-comp >/dev/null 2>&1; then
    echo "Gear Comp is already open: close it first (Ctrl+S saves the graph)."
    exit 1
fi
echo "Updating Gear Comp..."
log="$(mktemp)"
if ! (cd "$HERE" && cargo build -q --release -p gear-comp 2>"$log"); then
    cat "$log"; rm -f "$log"
    echo "The build failed."
    exit 1
fi
rm -f "$log"
nohup "$CARGO_TARGET_DIR/release/gear-comp" "$@" >/dev/null 2>&1 &
