"""Builds the AI models' helper program and packs it as the add-on gear.ai-models.

    python addons/ai-models/pack.py [--no-build] [--stand-in] [--out folder | --into folder]

Run from the repository root (or anywhere: the script finds the workspace). Three steps:

1. `cargo build --release -p adam-ai-helper`, ALONE. Cargo gives the crates of one build
   command the union of the features asked for: built together with the window, the helper
   would get the engine and the window would get ONNX Runtime.
2. Stage the program and what it needs beside it (DirectML.dll and the C++ runtime, which a new
   Windows lacks; ONNX Runtime itself is linked into the program), start the staged program with --version to see that it starts with those
   files alone (no model is touched), and check the manifest's version against the workspace's.
3. Copy the licences (THIRD-PARTY-NOTICES.html beside this file, made by
   tools/notices/build_notices.py --ai-models). With --into, put the unpacked add-on beside
   Gear Comp. Otherwise pack it and check the package, with the example pack_addon of adam-ai-helper.

--stand-in packs a program built without ONNX Runtime, which answers with small arithmetic
when GEAR_COMP_AI_STAND_IN=1: for trying the add-on's plumbing in the window with no model and no
graphics card. Never ship that one.

The package is written in <target dir>/addons. Nothing here is committed: no program, no
library, no package.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROGRAM = "gear-comp-masks.exe"
# beside the program at run time; the build puts them next to the executables of the target folder
BESIDE = ["DirectML.dll"]
# the C++ runtime, from the build tools' redistributable folder
CRT = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"]


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, **kw)


def target_dir() -> Path:
    meta = subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT, capture_output=True, text=True, check=True)
    return Path(json.loads(meta.stdout)["target_directory"])


def crt_dir() -> Path:
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = subprocess.run([vswhere, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], capture_output=True, text=True, check=True)
    # one folder per version of the build tools, the "Debug" ones elsewhere
    return max(Path(found.stdout.strip()).glob("VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"), key=lambda p: [int(n) for n in p.parts[-3].split(".")])


def workspace_version() -> str:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    block = text.split("[workspace.package]", 1)[1]
    return re.search(r'^version\s*=\s*"([^"]+)"', block, re.M).group(1)


def publish(stage: Path, dest: Path):
    # Windows cannot replace a non-empty directory. Keep the old one until the rename succeeds.
    old = stage.parent / "previous"
    if dest.exists():
        dest.rename(old)
    try:
        stage.rename(dest)
    except OSError:
        if old.exists():
            old.rename(dest)
        raise


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-build", action="store_true", help="pack the program already in the target folder")
    p.add_argument("--stand-in", action="store_true", help="a program without ONNX Runtime, for trying the plumbing (never shipped)")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="where the package is written (default: <target dir>/addons)")
    output.add_argument("--into", type=Path, help="install unpacked into <folder>/gear.ai-models")
    a = p.parse_args()

    if sys.platform != "win32":
        print("the models run through DirectML and addon.toml names a Windows program only: the add-on is packed on Windows for now", file=sys.stderr)
        return 1
    manifest = (HERE / "addon.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.M).group(1)
    if declared != workspace_version():
        print(f"addon.toml says version {declared}, Cargo.toml says {workspace_version()}: make them agree", file=sys.stderr)
        return 1

    if not a.no_build:
        build = ["cargo", "build", "--release", "-p", "adam-ai-helper"]
        if a.stand_in:
            build.append("--no-default-features")
        if run(build).returncode != 0:
            return 1
    release = target_dir() / "release"
    program = release / PROGRAM
    if not program.is_file():
        print(f"no program at {program}", file=sys.stderr)
        return 1

    out = (a.into or a.out or release.parent / "addons").resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Inherit the destination's Windows permissions, including for the installed files.
    tmp = out / f".ai-models-{uuid.uuid4().hex}"
    tmp.mkdir()
    stage = tmp / "gear.ai-models"
    try:
        (stage / "bin").mkdir(parents=True)
        shutil.copyfile(HERE / "addon.toml", stage / "addon.toml")
        shutil.copyfile(program, stage / "bin" / PROGRAM)
        if not a.stand_in:
            for name in BESIDE:
                src = release / name
                if not src.is_file():
                    print(f"{name} is not beside the program in {release}: the build of a program with ONNX Runtime puts it there", file=sys.stderr)
                    return 1
                # the build leaves a link: the file itself goes in the package
                shutil.copyfile(src.resolve(), stage / "bin" / name)
            crt = crt_dir()
            for name in CRT:
                shutil.copyfile(crt / name, stage / "bin" / name)

        # does it start with what is staged, and is it the build asked for? (prints and leaves: no model)
        env = dict(os.environ)
        root = os.environ.get("SystemRoot", r"C:\Windows")
        env["PATH"] = os.pathsep.join([os.path.join(root, "System32"), root])
        said = subprocess.run([str(stage / "bin" / PROGRAM), "--version"], capture_output=True, text=True, env=env, cwd=stage / "bin")
        print(said.stdout.strip() or said.stderr.strip())
        if said.returncode != 0:
            print("the staged program does not start with the files beside it", file=sys.stderr)
            return 1
        has_runtime = "with ONNX Runtime" in said.stdout
        if has_runtime == a.stand_in:
            print("the program in the target folder is not the build asked for (with or without ONNX Runtime): build it again", file=sys.stderr)
            return 1

        for source in (ROOT / "LICENSE", ROOT / "NOTICE", HERE / "THIRD-PARTY-NOTICES.html"):
            shutil.copyfile(source, stage / source.name)

        if a.into:
            publish(stage, out / stage.name)
            print(out / stage.name)
            return 0

        package = out / f"gear.ai-models-{declared}{'-stand-in' if a.stand_in else ''}-windows-x86_64.gearaddon"
        pack = ["cargo", "run", "--release", "-q", "-p", "adam-ai-helper", "--no-default-features", "--example", "pack_addon"]
        return run([*pack, "--", stage, package]).returncode
    finally:
        # Keep the backup if Windows also refused the rollback.
        if not (tmp / "previous").exists() or not stage.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
