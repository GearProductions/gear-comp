#!/usr/bin/env bash
# The masks and tracking add-on ships on Windows only.
# Linux package of Gear Comp: a folder laid out like the Windows install (exe, libraries, data) and its
# tar.gz, with a desktop entry, the .gcomp file type and a per-user install script.
#
#   tools/package_linux.sh [--python DIR] [--data DIR] [--out DIR]
#
#   --python DIR  the Python made by tools/package_python.py, copied as runtime/python. Without it,
#                 USD, the Caustics bake and scripts need GEAR_COMP_PYTHON on the target machine.
#   --data DIR    an Adam-install data folder to take the studio's extra data from (psf_lib), which
#                 is not in the repository.
#   --out DIR     where the folder and the archive go (default: the target dir).
#
# Builds first when the release exes are missing. Needs setup_dev.sh's environment
# (source $GEAR_COMP_DEPS/env.sh).
set -euo pipefail

PY=""
DATA=""
OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY="$2"; shift ;;
        --data) DATA="$2"; shift ;;
        --out) OUT="$2"; shift ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${CARGO_TARGET_DIR:?source the env.sh written by setup_dev.sh first}"
REL="$TARGET/release"
DEPS="${GEAR_COMP_DEPS:?source the env.sh written by setup_dev.sh first}"
OUT="${OUT:-$TARGET}"
VERSION="$(grep -m1 '^version' "$ROOT/Cargo.toml" | cut -d'"' -f2)"
ARCH="$(uname -m)"
NAME="GearComp-$VERSION-linux-$ARCH"
PKG="$OUT/$NAME"

step() { printf '\033[36m== %s\033[0m\n' "$*"; }
die() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

if [ ! -x "$REL/gear-comp" ] || [ ! -x "$REL/gear-comp-ofx-host" ] || [ ! -f "$REL/libgear_raw.so" ]; then
    step "cargo build --release"
    (cd "$ROOT" && cargo build --release -p gear-comp -p adam-ofx && cargo build --release -p gear-raw)
fi

step "Folder $PKG"
rm -rf "$PKG.part" && mkdir -p "$PKG.part"/{lib,data/ocio,share,licenses/gear-comp,licenses/gear-raw}
# gear-comp-ofx-host: the process OpenFX plug-ins run in, found beside gear-comp
cp "$REL/gear-comp" "$REL/gear-comp-ofx-host" "$PKG.part/"
[ -x "$REL/gear-comp-server" ] && cp "$REL/gear-comp-server" "$PKG.part/"
# FFmpeg libraries, found through the exe's rpath ($ORIGIN/lib). Only an LGPL build is shipped
# (the licence notes assume it): libavutil holds the licence FFmpeg was configured with.
avutil=$(ls "$DEPS"/ffmpeg/lib/libavutil.so.* 2>/dev/null | head -1 || true)
[ -n "$avutil" ] || die "no libavutil in $DEPS/ffmpeg/lib"
licence=$(grep -ao '[A-Za-z]*GPL version [0-9.]* or later\|nonfree and unredistributable' "$avutil" | head -1 || true)
case "$licence" in
    LGPL*) ;;
    *) die "$avutil is licensed '${licence:-unknown}': Gear Comp ships only an LGPL FFmpeg (setup_dev.sh installs it)" ;;
esac
# (without its filters and capture devices, which nothing here asks for)
for l in avcodec avformat avutil swresample swscale; do cp -a "$DEPS"/ffmpeg/lib/lib$l.so* "$PKG.part/lib/"; done
# the camera RAW library (LGPL), loaded at run time from lib/: a rebuilt one can take its place
cp "$REL/libgear_raw.so" "$PKG.part/lib/"
cp "$DEPS/ocio/config.ocio" "$PKG.part/data/ocio/config.ocio"
cp "$DEPS/cameras.xml" "$PKG.part/data/cameras.xml"
cp -R "$ROOT/data/caustics" "$PKG.part/data/"
# scene converters, when this tree has any (a studio can also point GEAR_COMP_IMPORTERS at its own)
if [ -d "$ROOT/data/importers" ]; then cp -R "$ROOT/data/importers" "$PKG.part/data/"; fi
# the script host's Python package: the modules only (no tests, no __pycache__)
mkdir -p "$PKG.part/python/gear_comp"
cp "$ROOT"/python/gear_comp/*.py "$ROOT"/python/gear_comp/*.pyi "$PKG.part/python/gear_comp/"
if [ -n "$DATA" ]; then
    cp -R "$DATA/psf_lib" "$PKG.part/data/"
fi
if [ -n "$PY" ]; then
    [ -x "$PY/bin/python3" ] || die "$PY/bin/python3 not found"
    mkdir -p "$PKG.part/runtime" && cp -a "$PY" "$PKG.part/runtime/python"
fi
find "$PKG.part/data" -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT/THIRD-PARTY-NOTICES.html" "$PKG.part/"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$PKG.part/licenses/gear-comp/"
cp "$ROOT/crates/gear-raw/LICENSE" "$ROOT/crates/gear-raw/NOTICE" "$PKG.part/licenses/gear-raw/"

# the exes must find every library of the folder without LD_LIBRARY_PATH
for exe in "$PKG.part"/gear-comp "$PKG.part"/gear-comp-ofx-host "$PKG.part"/lib/libgear_raw.so; do
    lost=$(env -u LD_LIBRARY_PATH ldd "$exe" | grep 'not found' || true)
    [ -z "$lost" ] || die "$exe: libraries not found from the package: $lost"
done

cat > "$PKG.part/share/gear-comp.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Gear Comp
GenericName=Compositor
Comment=Gear Comp: GPU node compositor
Exec=@APP@/gear-comp %f
Terminal=false
Categories=Graphics;Video;AudioVideo;
MimeType=application/x-gear-comp-scene;
StartupWMClass=gear-comp
EOF
cat > "$PKG.part/share/gear-comp-mime.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="application/x-gear-comp-scene">
    <comment>Gear Comp scene</comment>
    <glob pattern="*.gcomp"/>
    <glob pattern="*.gearcomp"/>
    <glob pattern="*.adam"/>
  </mime-type>
</mime-info>
EOF
cat > "$PKG.part/install.sh" <<'EOF'
#!/usr/bin/env bash
# Per-user install of this folder: ~/.local/opt/gear-comp, gear-comp in ~/.local/bin,
# menu entry and .gcomp file type. Run it again to update; ./install.sh --remove to uninstall.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="${GEAR_COMP_PREFIX:-$HOME/.local/opt/gear-comp}"
BIN="$HOME/.local/bin"
SHARE="${XDG_DATA_HOME:-$HOME/.local/share}"
if [ "${1:-}" = "--remove" ]; then
    rm -f "$BIN/gear-comp" "$SHARE/applications/gear-comp.desktop" "$SHARE/mime/packages/gear-comp-mime.xml"
    rm -rf "$APP"
    command -v update-mime-database >/dev/null && update-mime-database "$SHARE/mime" || true
    echo "Gear Comp removed"; exit 0
fi
if [ "$HERE" != "$APP" ]; then
    mkdir -p "$(dirname "$APP")"
    rm -rf "$APP.new" && cp -a "$HERE" "$APP.new"
    rm -rf "$APP.old"; [ -d "$APP" ] && mv "$APP" "$APP.old"
    mv "$APP.new" "$APP" && rm -rf "$APP.old"
fi
mkdir -p "$BIN" "$SHARE/applications" "$SHARE/mime/packages"
ln -sf "$APP/gear-comp" "$BIN/gear-comp"
sed "s|@APP@|$APP|" "$APP/share/gear-comp.desktop" > "$SHARE/applications/gear-comp.desktop"
cp "$APP/share/gear-comp-mime.xml" "$SHARE/mime/packages/gear-comp-mime.xml"
command -v update-mime-database >/dev/null && update-mime-database "$SHARE/mime" || true
command -v update-desktop-database >/dev/null && update-desktop-database "$SHARE/applications" || true
command -v xdg-mime >/dev/null && xdg-mime default gear-comp.desktop application/x-gear-comp-scene || true
echo "Gear Comp installed in $APP (run: gear-comp)"
EOF
chmod +x "$PKG.part/install.sh"

# write-then-swap, then the archive
rm -rf "$PKG.old"; [ -d "$PKG" ] && mv "$PKG" "$PKG.old"
mv "$PKG.part" "$PKG" && rm -rf "$PKG.old"
step "Archive $OUT/$NAME.tar.gz"
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz.part" "$NAME"
mv -f "$OUT/$NAME.tar.gz.part" "$OUT/$NAME.tar.gz"
du -sh "$PKG" "$OUT/$NAME.tar.gz"
