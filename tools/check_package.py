"""Tries a package of Gear Comp as someone who just unpacked it would: nothing of the build machine helps it.

    python tools/check_package.py <gear-comp program> [--gpu cpu] [--window picture.png]

- the program starts and says which version and commit it is;
- it renders a new scene: a Kernel node to an EXR, to a PNG through the ACES view, to a ProRes clip;
- a render hook runs in the shipped Python, with OpenUSD and NumPy;
- the camera RAW library loads; on Windows, the AI models' program starts;
- with --window, the window opens and draws (Linux: under xvfb-run on a machine without a screen).

--gpu cpu renders on the processor (Windows and Linux).
"""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KERNEL = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(G.x / G.width, 0.18, 4.0, 1.0) + 0.0 * A(p); }\n"
STEPS = [
    {"tool": "create_node", "args": {"type": "Constant", "name": "C"}, "label": "c"},
    {"tool": "create_node", "args": {"type": "Kernel", "name": "K"}, "label": "k"},
    {"tool": "create_node", "args": {"type": "Write", "name": "Out"}, "label": "o"},
    {"tool": "connect", "args": {"from": "$c.id", "to": "$k.id", "input": 0}},
    {"tool": "connect", "args": {"from": "$k.id", "to": "$o.id", "input": 0}},
    {"tool": "set_params", "args": {"id": "$k.id", "changes": [{"path": "/kind/Kernel/source", "value": KERNEL}]}},
]
HOOK = """
import sys, pathlib, gear_comp, numpy
from pxr import Usd, UsdGeom
s = Usd.Stage.CreateInMemory()
UsdGeom.Camera.Define(s, "/cam")
pathlib.Path("hook.txt").write_text(sys.executable, encoding="utf-8")
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("program", type=Path)
    p.add_argument("--gpu")
    p.add_argument("--window", type=Path)
    a = p.parse_args()
    exe = a.program.resolve()
    # a person's own environment: no library path, no variable of the build
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GEAR", "DYLD_", "LD_", "FFMPEG", "PYTHON", "OCIO", "CARGO"))}
    if sys.platform == "win32":
        root = os.environ["SystemRoot"]
        env["PATH"] = os.pathsep.join([os.path.join(root, "System32"), root])
    # the build machines' virtual graphics cards can take over a minute to compile the first image's shaders,
    # longer than the program waits for a card by default (60 s)
    if not a.gpu:
        env["GEAR_COMP_GPU_TIMEOUT"] = "240"
    work = Path(tempfile.mkdtemp(prefix="gear comp é "))
    for name in ("HOME", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        if name in env or name == "HOME":
            env[name] = str(work / "home")
    (work / "home").mkdir()
    bad = []

    def check(what: str, ok: bool, detail: str):
        print(("ok    " if ok else "FAILED ") + what + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            bad.append(what)

    def run(*args, program=exe):
        r = subprocess.run([str(program), *map(str, args)], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        return r.returncode, (r.stdout + r.stderr).strip()

    code, said = run("--build-info")
    check("starts", code == 0 and json.loads(said)["commit"] != "unknown", said)

    (work / "steps.json").write_text(json.dumps(STEPS), encoding="utf-8")
    (work / "hook.py").write_text(HOOK, encoding="utf-8")
    render = ["--apply", "steps.json", "--set", "C.width=256", "--set", "C.height=144", "--set", "Out.range=1", "--frames", "1-2", *(["--gpu", a.gpu] if a.gpu else [])]
    for file, fmt, more in (("out.####.exr", "exr16", ["--set", "Out.display=", "--script", "hook.py"]), ("out.####.png", "png8", []), ("out.mov", "mov_prores422hq", [])):
        code, said = run(*render, "--set", f"Out.path={file}", "--set", f"Out.format={fmt}", *more)
        made = sorted(f.name for f in work.glob("out*" + Path(file).suffix) if f.stat().st_size > 500)
        check(f"renders {file}", code == 0 and len(made) == (1 if file == "out.mov" else 2), f"exit code {code}, {made}" + ("" if code == 0 and made else f"\n{said}"))
        if more:
            hook = work / "hook.txt"
            ran = Path(hook.read_text(encoding="utf-8")).resolve() if hook.is_file() else None
            check("a hook runs in the shipped Python, with USD", ran is not None and "runtime" in ran.parts, str(ran) if ran else said)

    raw = {"win32": "gear_raw.dll", "darwin": "libgear_raw.dylib"}.get(sys.platform, "lib/libgear_raw.so")
    check("the camera RAW library loads", ctypes.CDLL(str(exe.parent / raw)).gear_raw_abi_version() == 1, raw)
    code, said = run("--list-addons")
    if sys.platform == "win32":
        check("the AI models' add-on is found", code == 0 and "gear.ai-models" in said, said)
        code, said = run("--version", program=exe.parent / "addons/gear.ai-models/bin/gear-comp-masks.exe")
        check("its program starts", code == 0, said)

    if a.window:
        picture = a.window.resolve()
        picture.unlink(missing_ok=True)
        log = open(work / "window.txt", "w+", encoding="utf-8", errors="replace")
        # a software driver compiles the shaders slowly: the first image can take 40 s
        opened = subprocess.Popen([str(exe)], cwd=work, env=env | {"GEAR_COMP_SCREENSHOT": str(picture), "GEAR_COMP_SCREENSHOT_AT": "60", "GEAR_COMP_TRACE": str(work / "trace.txt")}, stdout=log, stderr=log)
        end = time.time() + 180
        while time.time() < end and opened.poll() is None and not (picture.is_file() and picture.stat().st_size):
            time.sleep(1)
        time.sleep(2)
        opened.kill()
        opened.wait()
        size = picture.stat().st_size if picture.is_file() else 0
        # a drawn interface compresses far worse than an empty window
        log.seek(0)
        trace = work / "trace.txt"
        check("the window opens and draws", size > 20000, f"{size} bytes" + ("" if size > 20000 else "\n" + log.read() + "\n" + (trace.read_text(encoding="utf-8", errors="replace")[-3000:] if trace.is_file() else "no trace")))
        log.close()

    if bad:
        print(f"{len(bad)} of the checks failed; the files are in {work}")
        return 1
    shutil.rmtree(work, ignore_errors=True)
    print("The package works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
