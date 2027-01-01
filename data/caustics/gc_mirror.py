"""Local mirror of a USD scene living on a saturated network share.

The file server refuses opens when it is busy ("Too many open files"), and
USD composition opens dozens of layers at once, so a stage opened straight
from X: is almost always incomplete. Here every layer is copied once, one
file at a time (opened, read, closed), with a retry per file; absolute
asset paths are rewritten to the mirror, relative ones keep working since
the mirror preserves the directory tree. The stage is then composed from
the local disk.

  mirror("X:/SHOWS/.../scene.usda") -> "C:/.../GearCaustics/mirror/X/SHOWS/.../scene.usda"
"""
import os
import json
import time
import shutil

from pxr import Sdf, UsdUtils

MIRROR_ROOT = os.path.join(os.environ.get("GEARCAUSTICS_LOCAL")
                           or os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "GearCaustics"),
                           "mirror")
LAYER_EXT = (".usd", ".usda", ".usdc")


def _norm(p):
    return os.path.normpath(p).replace("\\", "/")


def _key(p):
    """Manifest / visited key: paths are case-insensitive on Windows only."""
    return p.lower() if os.name == "nt" else p


def _is_abs(p):
    """Absolute on either system: X:/... or /mnt/..."""
    return bool(os.path.splitdrive(p)[0]) or p.startswith("/")


def local_path(remote):
    remote = _norm(remote)
    drive, rest = os.path.splitdrive(remote)
    return _norm(os.path.join(MIRROR_ROOT, drive.rstrip(":") or "_", rest.lstrip("/")))


def _retry(fn, what, tries=60, wait=2.0, log=print):
    for i in range(tries):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            if i == 0 or (i + 1) % 10 == 0:
                log("    share busy on %s (%s), retry %d/%d" % (what, e.strerror or e, i + 1, tries))
            time.sleep(wait)
    raise RuntimeError("file server keeps refusing %s" % what)


def _copy(remote, local, manifest, log=print):
    st = _retry(lambda: os.stat(remote), remote, log=log)
    stamp = [st.st_size, int(st.st_mtime)]
    if os.path.exists(local) and manifest.get(_key(remote)) == stamp:
        return False

    def _read():
        with open(remote, "rb") as f:
            return f.read()
    data = _retry(_read, remote, log=log)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = local + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.utime(tmp, (st.st_atime, st.st_mtime))
    os.replace(tmp, local)
    manifest[_key(remote)] = stamp
    return True


def _is_remote_abs(p):
    return _is_abs(p) and not _key(_norm(p)).startswith(_key(_norm(MIRROR_ROOT)))


def mirror(root, log=print):
    """Mirror root and every layer it depends on. Returns the local root."""
    t0 = time.time()
    todo, seen = [_norm(root)], set()
    man_path = os.path.join(MIRROR_ROOT, "manifest.json")
    try:
        with open(man_path) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        manifest = {}
    copied = missing = 0
    while todo:
        remote = todo.pop()
        if _key(remote) in seen:
            continue
        seen.add(_key(remote))
        local = local_path(remote)
        try:
            copied += _copy(remote, local, manifest, log=log)
        except FileNotFoundError:
            missing += 1
            log("    missing on the share: %s" % remote)
            continue
        layer = Sdf.Layer.FindOrOpen(local)
        if layer is None:
            log("    not a readable layer: %s" % remote)
            continue
        base = os.path.dirname(remote)
        for dep in layer.GetCompositionAssetDependencies():
            if not dep or not dep.lower().endswith(LAYER_EXT):
                continue
            src = dep if _is_abs(dep) else os.path.join(base, dep)
            todo.append(_norm(src))

        # absolute remote paths -> mirror (textures included, harmless)
        def _remap(p):
            return local_path(p) if p and _is_remote_abs(p) else p
        UsdUtils.ModifyAssetPaths(layer, _remap)
        if layer.dirty:
            layer.Save()
    os.makedirs(MIRROR_ROOT, exist_ok=True)
    with open(man_path, "w") as f:
        json.dump(manifest, f)
    log("  mirror: %d layers (%d copied, %d missing) in %.1fs"
        % (len(seen), copied, missing, time.time() - t0))
    return local_path(root)


def clear():
    shutil.rmtree(MIRROR_ROOT, ignore_errors=True)
