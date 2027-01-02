#!/usr/bin/env bash
# Opens gear-comp on a virtual X display (Xvfb), lets it draw, captures the window with
# GEAR_COMP_SCREENSHOT and checks the capture: the window starts, the GPU presents, the interface
# draws. Needs xvfb and an exe staged by setup_dev.sh (data/ocio next to it).
#
#   tools/linux/gui_smoke.sh [exe] [out.png]
set -euo pipefail
EXE="${1:-${CARGO_TARGET_DIR:?}/release/gear-comp}"
PNG="${2:-$(mktemp -d)/adam_gui.png}"
# software Vulkan compiles the shaders slowly: the first frame can take 40 s
AT="${GEAR_COMP_SMOKE_AT:-60}"
command -v Xvfb >/dev/null || { echo "Xvfb missing (apt install xvfb)"; exit 2; }
DISP=":$((90 + RANDOM % 9))"
Xvfb "$DISP" -screen 0 1600x900x24 >/dev/null 2>&1 &
XPID=$!
trap 'kill $XPID 2>/dev/null || true' EXIT
sleep 2
HOME_TMP="$(mktemp -d)"
rm -f "$PNG"
DISPLAY="$DISP" HOME="$HOME_TMP" GEAR_COMP_SCREENSHOT="$PNG" GEAR_COMP_SCREENSHOT_AT="$AT" GEAR_COMP_TRACE="$HOME_TMP/trace.txt" \
    timeout $((AT + 90)) "$EXE" >"$HOME_TMP/stdout.txt" 2>&1 &
APID=$!
for _ in $(seq 1 $((AT + 90))); do
    [ -s "$PNG" ] && break
    kill -0 $APID 2>/dev/null || break
    sleep 1
done
sleep 1
kill $APID 2>/dev/null || true
wait $APID 2>/dev/null || true
cat "$HOME_TMP/stdout.txt"
if [ ! -s "$PNG" ]; then
    echo "FAILED: no capture"; tail -20 "$HOME_TMP/trace.txt" 2>/dev/null || true; exit 1
fi
# a drawn interface compresses far worse than a blank or splash-only window
SIZE=$(stat -c %s "$PNG")
echo "capture: $PNG ($SIZE bytes)"
[ "$SIZE" -gt 20000 ] || { echo "FAILED: the capture looks empty"; exit 1; }
[ -f "$HOME_TMP/.config/gear-comp/layout.ron" ] || echo "note: no layout saved in ~/.config/gear-comp"
echo "OK"
