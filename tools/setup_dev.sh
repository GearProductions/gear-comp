#!/usr/bin/env bash
# The masks and tracking add-on ships on Windows only.
# Development setup of Gear Comp on Linux (x86_64, aarch64) and macOS: the counterpart of
# setup_dev.ps1. See BUILDING.md at the repository root.
#
#   tools/setup_dev.sh [--system] [--build] [--profile release] [--deps DIR]
#
#   --system   install the system packages the build needs (apt, dnf, pacman or brew; uses sudo
#              when not root). Without it, only what is missing is reported.
#   --build    cargo build of gear-comp and gear-comp-ofx-host once everything is in place.
#
# 1. FFmpeg 9 LGPL shared, the same version as on Windows ($FFMPEG_VERSION), in $DEPS/ffmpeg: on
#    Linux the build of the FFmpeg-Builds project; on macOS, where that project has none, built
#    here from the same commit (a few minutes, once).
# 2. The ACES 2.0 CG OCIO config in $DEPS/ocio/config.ocio, the camera list in $DEPS/cameras.xml.
# 3. $DEPS/env.sh: the variables the build reads (FFMPEG_DIR, LIBCLANG_PATH, CARGO_TARGET_DIR),
#    and the library path for the test binaries.
#    .cargo/config.toml holds Windows paths; variables of the same name win over them, so
#    `source $DEPS/env.sh` before cargo in every new shell.
# 4. Run-time files next to the built exe (data/ocio, data/caustics, data/cameras.xml; FFmpeg is
#    found through the exe's rpath, lib/ beside it, then the library path).
# Each step is skipped when its result is already there.
set -euo pipefail

SYSTEM=0
BUILD=0
PROFILE=release
DEPS="${GEAR_COMP_DEPS:-$HOME/.local/share/adam-deps}"
while [ $# -gt 0 ]; do
    case "$1" in
        --system) SYSTEM=1 ;;
        --build) BUILD=1 ;;
        --profile) PROFILE="$2"; shift ;;
        --deps) DEPS="$2"; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${CARGO_TARGET_DIR:-$HOME/.cache/adam-target}"
# the pinned build, the one the packages ship: change it on purpose only, with setup_dev.ps1 and the
# notices. The last 9.0 build of October 2026: a month's last build is kept about two years, the
# others two weeks. The project builds 9.1 now: there is no "latest 9.0" to fall back on.
FFMPEG_VERSION="n9.0.2-39-g7adfbe40dc"
FFMPEG_COMMIT="7adfbe40dcde598f93a6963d2f7b22cd75202ccc"
FFMPEG_BUILDS="https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-10-31-12-59"
FFMPEG_SHA256_linux64="5a58e2dffad4835ee3418939f2676d6898489f8e047299f5f62ee0da3f8dd5dc"
FFMPEG_SHA256_linuxarm64="4ef690828b307aaf9df28cc05744ca41f8107841a06566db1544380f3d3a5499"
# the oldest macOS the packages run on (tools/package_macos.sh checks every file they hold)
MACOS_MIN="12.0"
# the camera list of RawSpeed (CC-BY-SA 3.0), shipped as it is: the crop of each camera's RAW files
CAMERAS_URL="https://raw.githubusercontent.com/darktable-org/rawspeed/ced1660218465317a51b8acf6eaf9d61ca248271/data/cameras.xml"
CAMERAS_SHA256="2cc21aeea1aee111b26f78c3384c6eec80a7e444fac1146726ae62d18b39dbf7"
OCIO_URL="https://github.com/AcademySoftwareFoundation/OpenColorIO-Config-ACES/releases/download/v3.0.0/cg-config-v3.0.0_aces-v2.0_ocio-v2.4.ocio"
OCIO_SHA256="5b9f77f01a1126c229272bb12ec859107b1fb41f060e246ac8862ff0999e1172"

step() { printf '\033[36m== %s\033[0m\n' "$*"; }
die() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# Download to <dest>.part, then rename: never a half file under the final name.
fetch() {
    curl -fsSL --retry 3 -o "$2.part" "$1" || { rm -f "$2.part"; return 1; }
    [ -s "$2.part" ] || { rm -f "$2.part"; die "empty download: $1"; }
    mv -f "$2.part" "$2"
}

# <file> <SHA-256>: removes the file and stops when it is another one.
check_sha256() {
    local got
    if have sha256sum; then got="$(sha256sum "$1" | cut -d' ' -f1)"; else got="$(shasum -a 256 "$1" | cut -d' ' -f1)"; fi
    [ "$got" = "$2" ] || { rm -f "$1"; die "$1: SHA-256 $got instead of $2"; }
}

OS="$(uname -s)"
ARCH="$(uname -m)"
SUDO=""
if [ "$(id -u)" -ne 0 ] && have sudo; then SUDO=sudo; fi

# ------------------------------------------------------------------- system packages --
if [ "$SYSTEM" = 1 ]; then
    step "System packages"
    if [ "$OS" = Darwin ]; then
        have brew || die "Homebrew is needed: https://brew.sh"
        # (nasm: FFmpeg's assembly on Intel)
        brew install pkg-config nasm
        # Xcode and its command line tools have libclang
        [ -d "$(xcode-select -p 2>/dev/null)" ] || brew install llvm
    elif have apt-get; then
        $SUDO apt-get update -q
        $SUDO apt-get install -y -q --no-install-recommends \
            build-essential clang libclang-dev pkg-config curl ca-certificates xz-utils git \
            libx11-dev libxcursor-dev libxrandr-dev libxi-dev libxkbcommon-dev libwayland-dev \
            libvulkan1 mesa-vulkan-drivers libgl1 libegl1 libdbus-1-dev libxkbcommon-x11-0
    elif have dnf; then
        # (--allowerasing: curl takes the place of the containers' curl-minimal)
        $SUDO dnf install -y --allowerasing gcc gcc-c++ make clang clang-devel pkgconf-pkg-config curl xz git \
            libX11-devel libXcursor-devel libXrandr-devel libXi-devel libxkbcommon-devel wayland-devel \
            vulkan-loader mesa-libEGL dbus-devel libxkbcommon-x11
        # (Enterprise Linux 9 has no Vulkan driver of Mesa's on ARM: enough to build, not to render)
        $SUDO dnf install -y mesa-vulkan-drivers || echo "no Mesa Vulkan driver on this system: Gear Comp needs the graphics card's own"
    elif have pacman; then
        $SUDO pacman -S --needed --noconfirm base-devel clang pkgconf curl xz git \
            libx11 libxcursor libxrandr libxi libxkbcommon libxkbcommon-x11 wayland vulkan-icd-loader vulkan-swrast
    else
        die "unknown package manager: install a C++ compiler, clang/libclang, pkg-config and the X11/Wayland/Vulkan development files"
    fi
fi

# --------------------------------------------------------------------------- pre-flight --
step "Tools"
missing=()
[ -x "$HOME/.cargo/bin/cargo" ] && export PATH="$HOME/.cargo/bin:$PATH"
for t in cargo c++ curl; do have "$t" || missing+=("$t"); done
[ "$OS" = Darwin ] || have xz || missing+=("xz")
# libclang for ffmpeg-sys-next's bindgen: when LIBCLANG_PATH is set, clang-sys looks only there.
# The folder it already names comes first (a libclang of your own, without --system)
LIBCLANG=""
for f in "${LIBCLANG_PATH:-}"/libclang.dylib "${LIBCLANG_PATH:-}"/libclang.so* "${LIBCLANG_PATH:-}"/libclang-[0-9]*.so*; do
    [ -n "${LIBCLANG_PATH:-}" ] && [ -f "$f" ] && { LIBCLANG="$LIBCLANG_PATH"; break; }
done
if [ -n "$LIBCLANG" ]; then
    :
elif [ "$OS" = Darwin ]; then
    XCODE="$(xcode-select -p 2>/dev/null || true)"
    for d in "$XCODE/Toolchains/XcodeDefault.xctoolchain/usr/lib" "$XCODE/usr/lib" /Library/Developer/CommandLineTools/usr/lib \
             "$(brew --prefix llvm 2>/dev/null || true)/lib"; do
        [ -f "$d/libclang.dylib" ] && { LIBCLANG="$d"; break; }
    done
else
    # newest LLVM first, then the distribution's default folders
    for f in $(ls -d /usr/lib/llvm-*/lib/libclang.so* 2>/dev/null | sort -rV) \
             $(ls -d /usr/lib64/libclang.so* /usr/lib/libclang.so* /usr/lib/"$ARCH"-linux-gnu/libclang-[0-9]*.so* 2>/dev/null); do
        LIBCLANG="$(dirname "$f")"; break
    done
fi
[ -n "$LIBCLANG" ] || missing+=("libclang (libclang-dev / clang-devel / llvm)")
if [ "${#missing[@]}" -gt 0 ]; then
    die "Missing: ${missing[*]}. Run again with --system, or install them (Rust: https://rustup.rs)."
fi
echo "libclang: $LIBCLANG"

# --------------------------------------------------------------------------- dependencies --
mkdir -p "$DEPS"
FFMPEG="$DEPS/ffmpeg"
step "FFmpeg $FFMPEG_VERSION shared ($FFMPEG)"
case "$OS-$ARCH" in
    Darwin-*) BT="macos-$ARCH" ;;
    *-x86_64) BT=linux64 ;;
    *-aarch64|*-arm64) BT=linuxarm64 ;;
    *) die "no pinned FFmpeg build for $ARCH: build FFmpeg 9 shared and set FFMPEG_DIR" ;;
esac
if [ -f "$FFMPEG/include/libavcodec/avcodec.h" ] && [ "$(cat "$FFMPEG/VERSION" 2>/dev/null)" = "$FFMPEG_VERSION-$BT" ]; then
    echo "present"
else
    tmp="$DEPS/ffmpeg-extract"
    rm -rf "$tmp" && mkdir -p "$tmp"
    if [ "$OS" = Darwin ]; then
        # An LGPL build with the system's libraries only (VideoToolbox encodes H.264): nothing of
        # Homebrew, whose own ffmpeg is GPL and is not for shipping. (--disable-iconv: this configure
        # finds the system's iconv without linking it, and only subtitles and disc names need it)
        git init -q "$tmp/src"
        git -C "$tmp/src" fetch -q --depth 1 https://github.com/FFmpeg/FFmpeg "$FFMPEG_COMMIT"
        git -C "$tmp/src" checkout -q FETCH_HEAD
        (cd "$tmp/src" && export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN" \
            && ./configure --prefix="$tmp/out" --install-name-dir=@rpath --enable-shared --disable-static --enable-version3 \
                --disable-autodetect --enable-videotoolbox --enable-audiotoolbox --enable-zlib --enable-bzlib --disable-iconv \
                --disable-doc --disable-debug --disable-avdevice --disable-avfilter --disable-programs >"$tmp/configure.log" \
            && make -j"$(sysctl -n hw.ncpu)" >"$tmp/make.log" && make install >>"$tmp/make.log") \
            || { tail -30 "$tmp"/*.log >&2; die "FFmpeg did not build"; }
        new="$tmp/out"
    else
        name="ffmpeg-$FFMPEG_VERSION-$BT-lgpl-shared-9.0"
        tarball="$DEPS/$name.tar.xz"
        [ -f "$tarball" ] || fetch "$FFMPEG_BUILDS/$name.tar.xz" "$tarball" || die "FFmpeg could not be downloaded: put a copy of $name.tar.xz in $DEPS"
        sha="FFMPEG_SHA256_$BT"
        check_sha256 "$tarball" "${!sha}"
        tar -xJf "$tarball" -C "$tmp"
        rm -f "$tarball"
        new="$tmp/$name"
    fi
    echo "$FFMPEG_VERSION-$BT" > "$new/VERSION"
    # write-then-swap: the old copy goes only once the new one is complete
    [ -d "$FFMPEG" ] && mv "$FFMPEG" "$FFMPEG.old"
    mv "$new" "$FFMPEG"
    rm -rf "$FFMPEG.old" "$tmp"
fi

step "ACES 2.0 CG OCIO config ($DEPS/ocio/config.ocio)"
OCIO="$DEPS/ocio/config.ocio"
if [ -f "$OCIO" ]; then echo "present"; else
    mkdir -p "$(dirname "$OCIO")" && fetch "$OCIO_URL" "$OCIO.new" && check_sha256 "$OCIO.new" "$OCIO_SHA256" && mv "$OCIO.new" "$OCIO"
fi

step "Camera list ($DEPS/cameras.xml)"
CAMERAS="$DEPS/cameras.xml"
if [ -f "$CAMERAS" ]; then echo "present"; else
    fetch "$CAMERAS_URL" "$CAMERAS.new" && check_sha256 "$CAMERAS.new" "$CAMERAS_SHA256" && mv "$CAMERAS.new" "$CAMERAS"
fi

step "Build environment ($DEPS/env.sh)"
cat > "$DEPS/env.sh.part" <<EOF
# Written by tools/setup_dev.sh: source it before cargo (variables win over .cargo/config.toml)
export FFMPEG_DIR="$FFMPEG"
export LIBCLANG_PATH="$LIBCLANG"
export CARGO_TARGET_DIR="$TARGET"
export GEAR_COMP_DEPS="$DEPS"
EOF
# test binaries and examples (target/<profile>/deps, /examples) are not next to lib/: they find
# FFmpeg through the library path
if [ "$OS" = Darwin ]; then
    echo "export DYLD_FALLBACK_LIBRARY_PATH=\"$FFMPEG/lib:/usr/local/lib:/usr/lib\"" >> "$DEPS/env.sh.part"
    echo "export MACOSX_DEPLOYMENT_TARGET=\"$MACOS_MIN\"" >> "$DEPS/env.sh.part"
else
    echo "export LD_LIBRARY_PATH=\"$FFMPEG/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\"" >> "$DEPS/env.sh.part"
fi
mv -f "$DEPS/env.sh.part" "$DEPS/env.sh"
cat "$DEPS/env.sh"
# shellcheck disable=SC1091
. "$DEPS/env.sh"

# -------------------------------------------------------------------------------- build --
if [ "$BUILD" = 1 ]; then
    step "cargo build --profile $PROFILE -p gear-comp -p adam-ofx"
    (cd "$ROOT" && cargo build --profile "$PROFILE" -p gear-comp -p adam-ofx)
fi

# ----------------------------------------------------------------------- run-time files --
# (not when the script runs alone, outside a checkout, as in the container image)
[ -f "$ROOT/Cargo.toml" ] || exit 0
OUT="$TARGET/$PROFILE"
step "Run-time files next to the exe ($OUT)"
mkdir -p "$OUT/data/ocio"
cp -f "$OCIO" "$OUT/data/ocio/config.ocio"
cp -f "$CAMERAS" "$OUT/data/cameras.xml"
cp -Rf "$ROOT/data/caustics" "$OUT/data/"
# the script host's Python package (python/gear_comp), laid out as shipped
mkdir -p "$OUT/python/gear_comp"
cp -f "$ROOT"/python/gear_comp/*.py "$ROOT"/python/gear_comp/*.pyi "$OUT/python/gear_comp/"
# the exe's rpath has the lib/ beside it: a copy of the FFmpeg libraries there makes the folder movable
mkdir -p "$OUT/lib"
if [ "$OS" = Darwin ]; then cp -af "$FFMPEG"/lib/*.dylib "$OUT/lib/"; else cp -af "$FFMPEG"/lib/*.so* "$OUT/lib/"; fi
if [ -x "$OUT/gear-comp" ]; then
    printf '\033[32mready: %s/gear-comp\033[0m\n' "$OUT"
else
    printf '\033[33mfiles in place; gear-comp not built yet (run again with --build)\033[0m\n'
fi
