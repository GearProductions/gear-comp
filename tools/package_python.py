"""Puts together the Python that Gear Comp ships (runtime/python), for the system it runs on.

    python tools/package_python.py <folder>

A relocatable build of Python (the python-build-standalone project) with OpenUSD and NumPy: USD
cameras and geometry, the Caustics bake, scripts and render hooks run on it. The archive and the
packages, which come from PyPI, are checked by their SHA-256. What Gear Comp never uses is left out (tkinter, the terminal modules, pip, the tests). The result is tried from its
final layout before it takes its name: <folder> is never a half-made Python.

The versions are those of tools/notices/build_notices.py: change both, then try a USD camera, a USD
geometry and a Caustics bake.
"""
import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

VERSION, BUILD = "3.13.18", "20261215"
URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{build}/cpython-{version}%2B{build}-{target}-install_only_stripped.tar.gz"
# (system, processor): the archive's target and its SHA-256
BUILDS = {
    ("Windows", "x86_64"): ("x86_64-pc-windows-msvc", "8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932"),
    ("Linux", "x86_64"): ("x86_64-unknown-linux-gnu", "ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", "6ba18019c976442543df14609e3c8d32943a85dff417900cea3fc9290a61748d"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", "f42a1c210e73a27dcbecb5bafc0ef6733b5d9f2606c73fc714ecef3e3428cfc0"),
    ("Darwin", "aarch64"): ("aarch64-apple-darwin", "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8"),
}
USD, USD_LINUX_ARM, NUMPY = "usd-core==26.8", "usd-core==26.11", "numpy==2.5.4"
# the one file of each package for each system. On macOS it is the one for macOS 11, on purpose: left
# to choose, pip takes the one for macOS 14 on a machine that has it, and Gear Comp runs on macOS 12
PACKAGES = {
    ("Windows", "x86_64"): {
        USD: "8de2d62f148d11a33936634b9e43ded9c691ce565430218b606e8235bdb9cbf2",
        NUMPY: "8b4d2fd2d34e5f8c9235ee787de5631a37a28402b15cb80814df973d2be54129",
    },
    ("Linux", "x86_64"): {
        USD: "cd08c65edccd3fd3b5be5354593a8b54175adb8b45e3d84eb5e1644af5e904fb",
        NUMPY: "6ffa07666f8da0eef81d149934a626d0d95fbd6838432a33e66245423a9062c0",
    },
# usd-core has packages for Linux on ARM since 26.11 only
    ("Linux", "aarch64"): {
        USD_LINUX_ARM: "e1e420ae1d0d92072fa9793e0f0d499aa3c51991d50db8160f2a15c9934a4afd",
        NUMPY: "1c2e71b04c6cad90026e544501bbe0ab9290fa8a4d845e7e8c0d124fb429c988",
    },
    ("Darwin", "x86_64"): {
        USD: "150bc967f4760000b8087ab4bd669f1477043f07433dcbcd8a80a97c73c47545",
        NUMPY: "2377da2dd3ba2c1200956acbab2a358c83b8e1f8531191672d1cd6ad83250d53",
    },
    ("Darwin", "aarch64"): {
        USD: "150bc967f4760000b8087ab4bd669f1477043f07433dcbcd8a80a97c73c47545",
        NUMPY: "7415db95818b39ec475a5eea54d9e3b6bc83e3912158e46da3438cdce399804d",
    },
}
# never used by Gear Comp: the windows and terminal modules with their libraries, what only builds
# or installs, the tests
UNUSED = {
    "Windows": ["tcl", "include", "libs", "Scripts", "DLLs/_tkinter*", "DLLs/tcl*", "DLLs/tk*", "DLLs/_test*"],
    "": ["include", "share", "bin/idle*", "bin/pip*", "bin/pydoc*", "bin/*-config", "lib/pkgconfig", "lib/tcl*", "lib/tk*", "lib/itcl*", "lib/thread*", "lib/libtcl*", "lib/libtk*", "lib/libncurses*"],
}
# in the folder of its modules
UNUSED_LIB = [
    "config-*", "ensurepip", "idlelib", "tkinter", "turtledemo", "turtle.py", "test", "curses", "lib-dynload/_tkinter*", "lib-dynload/_curses*", "lib-dynload/readline*",
    "lib-dynload/_dbm*", "lib-dynload/_xxtestfuzz*", "site-packages/pip", "site-packages/pip-*", "site-packages/numpy/**/tests",
]
TRY = "import ctypes, hashlib, multiprocessing, sqlite3, ssl, zlib, numpy; from pxr import Usd, UsdGeom, UsdShade, UsdLux, UsdUtils, Gf; s = Usd.Stage.CreateInMemory(); assert UsdGeom.Camera.Define(s, '/c').GetPrim().IsValid(); print('Python', __import__('sys').version.split()[0], 'USD', '.'.join(map(str, Usd.GetVersion())), 'NumPy', numpy.__version__)"


def remove(root: Path, patterns: list[str]):
    for pattern in patterns:
        for p in list(root.glob(pattern)):
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink(missing_ok=True)


def rename(old: Path, new: Path):
    """Windows refuses for a moment to rename a folder whose files were just written (an antivirus reads them)."""
    for wait in (1, 2, 4, 8, 0):
        try:
            return old.rename(new)
        except PermissionError:
            if not wait:
                raise
            time.sleep(wait)


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        print(f"{out} exists already: remove it first", file=sys.stderr)
        return 1
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    system = platform.system()
    target, sha256 = BUILDS[system, machine]

    work = out.with_name(out.name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    archive = work / "python.tar.gz"
    url = URL.format(version=VERSION, build=BUILD, target=target)
    print(url, flush=True)
    with urllib.request.urlopen(url) as r, open(archive, "wb") as f:
        shutil.copyfileobj(r, f)
    got = hashlib.sha256(archive.read_bytes()).hexdigest()
    if got != sha256:
        print(f"SHA-256 {got} instead of {sha256}", file=sys.stderr)
        return 1
    with tarfile.open(archive) as t:
        t.extractall(work, filter="tar")
    root = work / "python"
    exe = root / ("python.exe" if system == "Windows" else "bin/python3")
    lib = root / "Lib" if system == "Windows" else root / f"lib/python{VERSION.rsplit('.', 1)[0]}"

    wanted = work / "packages.txt"
    wanted.write_text("".join(f"{name} --hash=sha256:{sha}\n" for name, sha in PACKAGES[system, machine].items()), encoding="utf-8")
    subprocess.run([exe, "-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--no-deps", "--only-binary", ":all:", "--require-hashes", "-r", wanted], check=True)
    remove(root, UNUSED.get(system, UNUSED[""]))
    remove(lib, UNUSED_LIB)

    # moved before it is tried: it has to work from any folder
    moved = work / "moved here"
    rename(root, moved)
    exe = moved / exe.relative_to(root)
    lib = moved / lib.relative_to(root)
    subprocess.run([exe, "-I", "-B", "-c", TRY], check=True)
    # compiled now, once: the folder may be read-only later (a share, a signed application)
    for p in lib.rglob("__pycache__"):
        shutil.rmtree(p)
    subprocess.run([exe, "-I", "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash", lib], check=False)
    rename(moved, out)
    shutil.rmtree(work)
    print(f"{out} ({sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink()) >> 20} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
