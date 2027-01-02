#!/usr/bin/env bash
# macOS package of Gear Comp: "Gear Comp.app" and its zip, for the processor it runs on.
#
#   tools/package_macos.sh [--python DIR] [--out DIR]
#
#   --python DIR  the Python made by tools/package_python.py, copied as runtime/python. Without it,
#                 USD, the Caustics bake and scripts need GEAR_COMP_PYTHON on the target machine.
#   --out DIR     where the application and the zip go (default: the target dir).
#
# The application is signed for this machine's use only (an ad hoc signature, which Apple silicon
# asks for): without a developer certificate and Apple's notarisation, macOS stops its first opening,
# and System Settings > Privacy & Security > Open Anyway lets it through once.
#
# Builds first when the release programs are missing. Needs setup_dev.sh's environment
# (source $GEAR_COMP_DEPS/env.sh).
set -euo pipefail

PY=""
OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY="$2"; shift ;;
        --out) OUT="$2"; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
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
ARCH="$(uname -m | sed s/arm64/aarch64/)"
NAME="GearComp-$VERSION-macos-$ARCH"
APP="$OUT/Gear Comp.app"

step() { printf '\033[36m== %s\033[0m\n' "$*"; }
die() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

if [ ! -x "$REL/gear-comp" ] || [ ! -x "$REL/gear-comp-ofx-host" ] || [ ! -f "$REL/libgear_raw.dylib" ]; then
    step "cargo build --release"
    (cd "$ROOT" && cargo build --release -p gear-comp -p adam-ofx && cargo build --release -p gear-raw)
fi
[ -z "$PY" ] || [ -x "$PY/bin/python3" ] || die "$PY/bin/python3 not found"
[ ! -e "$APP" ] || die "$APP exists already: remove it first"

step "Application $APP"
mkdir -p "$OUT"
WORK="$OUT/$NAME.part"
PART="$WORK/Gear Comp.app"
rm -rf "$WORK" && mkdir -p "$PART/Contents"/{MacOS,Frameworks,Resources/data/ocio,Resources/python/gear_comp,Resources/licenses/gear-comp,Resources/licenses/gear-raw}
BIN="$PART/Contents/MacOS"
LIB="$PART/Contents/Frameworks"
RES="$PART/Contents/Resources"
# gear-comp-ofx-host: the process OpenFX plug-ins run in. libgear_raw: the camera RAW library
# (LGPL), loaded at run time: a rebuilt one can take its place. Both are looked for beside gear-comp
cp "$REL/gear-comp" "$REL/gear-comp-ofx-host" "$REL/libgear_raw.dylib" "$BIN/"
install_name_tool -id @rpath/libgear_raw.dylib "$BIN/libgear_raw.dylib"
# FFmpeg, found through the programs' rpath. Only an LGPL build is shipped (the licence notes
# assume it): libavutil holds the licence FFmpeg was configured with
licence=$(LC_ALL=C grep -aoE '[A-Za-z]*GPL version [0-9.]+ or later|nonfree and unredistributable' "$DEPS"/ffmpeg/lib/libavutil.dylib | head -1 || true)
case "$licence" in
    LGPL*) ;;
    *) die "the FFmpeg in $DEPS/ffmpeg is licensed '${licence:-unknown}': Gear Comp ships only an LGPL one (setup_dev.sh builds it)" ;;
esac
# (each library once, under the name the others ask for)
for f in "$DEPS"/ffmpeg/lib/lib*.dylib; do
    if [ "$(otool -D "$f" | tail -1)" = "@rpath/$(basename "$f")" ]; then cp -L "$f" "$LIB/"; fi
done
cp "$DEPS/ocio/config.ocio" "$RES/data/ocio/"
cp "$DEPS/cameras.xml" "$RES/data/"
cp -R "$ROOT/data/caustics" "$RES/data/"
find "$RES/data" -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT"/python/gear_comp/*.py "$ROOT"/python/gear_comp/*.pyi "$RES/python/gear_comp/"
if [ -n "$PY" ]; then mkdir -p "$RES/runtime" && cp -a "$PY" "$RES/runtime/python"; fi
cp "$ROOT/THIRD-PARTY-NOTICES.html" "$RES/"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$RES/licenses/gear-comp/"
cp "$ROOT/crates/gear-raw/LICENSE" "$ROOT/crates/gear-raw/NOTICE" "$RES/licenses/gear-raw/"

ICONS="$WORK/gear-comp.iconset"
mkdir -p "$ICONS"
for s in 16 32 128 256; do sips -z $s $s "$ROOT/crates/adam-view/assets/icon.png" --out "$ICONS/icon_${s}x$s.png" >/dev/null; done
for s in 16 128; do cp "$ICONS/icon_$((s * 2))x$((s * 2)).png" "$ICONS/icon_${s}x${s}@2x.png"; done
iconutil -c icns "$ICONS" -o "$RES/gear-comp.icns"
cat > "$PART/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Gear Comp</string>
    <key>CFBundleDisplayName</key><string>Gear Comp</string>
    <key>CFBundleIdentifier</key><string>com.gear-productions.gear-comp</string>
    <key>CFBundleExecutable</key><string>gear-comp</string>
    <key>CFBundleIconFile</key><string>gear-comp</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>${VERSION%%-*}</string>
    <key>CFBundleVersion</key><string>${VERSION%%-*}</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.video</string>
    <key>LSMinimumSystemVersion</key><string>${MACOSX_DEPLOYMENT_TARGET:?source the env.sh written by setup_dev.sh first}</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
plutil -lint "$PART/Contents/Info.plist"

# nothing may come from this machine (Homebrew): the system's libraries and the application's own only
for f in "$BIN"/* "$LIB"/*; do
    others=$(otool -L "$f" | tail -n +2 | awk '{print $1}' | grep -v '^/usr/lib/\|^/System/\|^@rpath/' || true)
    [ -z "$others" ] || die "$(basename "$f") asks for libraries outside the application: $others"
done

# and every program and library, Python's included, has to run on the oldest macOS announced above
find "$PART/Contents" -type f \( -perm -u+x -o -name '*.so' -o -name '*.dylib' \) | while read -r f; do
    min=$(otool -l "$f" 2>/dev/null | awk '/LC_BUILD_VERSION|LC_VERSION_MIN_MACOSX/ { found = 1 } found && ($1 == "minos" || $1 == "version") { print $2; exit }')
    [ "$(printf '%s\n' "${min:-0}" "$MACOSX_DEPLOYMENT_TARGET" | sort -V | tail -1)" = "$MACOSX_DEPLOYMENT_TARGET" ] \
        || die "${f#"$PART"/} needs macOS $min, the application announces $MACOSX_DEPLOYMENT_TARGET"
done

step "Signature (ad hoc)"
codesign --force --sign - "$LIB"/*.dylib "$BIN/libgear_raw.dylib" "$BIN/gear-comp-ofx-host"
codesign --force --sign - "$PART"
codesign --verify --strict "$PART"

mv "$PART" "$APP"
rm -rf "$WORK"
step "Archive $OUT/$NAME.zip"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$OUT/$NAME.zip.part"
mv -f "$OUT/$NAME.zip.part" "$OUT/$NAME.zip"
du -sh "$APP" "$OUT/$NAME.zip"
