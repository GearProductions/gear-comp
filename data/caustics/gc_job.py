"""GearCaustics - job runner, launched by the node as a subprocess.

    python gc_job.py <job.json>

job.json:
  mode     "scan" | "bake"
  usd      the scene USD
  status   path of the status JSON (progress / message / result / error)
  rescan   true = re-extract the scene even if cached
  bake only: out (EXR path) + the keyword arguments of gc_bake.bake
"""
import os
import sys
import json
import time
import hashlib
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gc_env  # noqa: E402

BAKE_ARGS = ("camera", "quality", "photons", "texel", "voxel", "margin", "max_rough", "light_gain",
             "max_light_angle", "virtual", "focus", "rough_scale", "density_k", "workers", "seed")


class Status:
    def __init__(self, path):
        self.path = path
        self.log_lines = []
        self.data = dict(state="running", progress=0.0, message="starting", started=time.time())
        self.write()

    def write(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(self.data, log=self.log_lines[-200:]), f, indent=1)
        # the node polls this file: on Windows a reader holding it open
        # makes the replace fail for a moment
        for _ in range(100):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.02)
        os.replace(tmp, self.path)

    def log(self, msg):
        print(msg, flush=True)
        self.log_lines.append(msg)
        self.write()

    def progress(self, frac, msg):
        self.data.update(progress=round(float(frac), 4), message=msg)
        self.write()


def renderlayer_candidates(usd):
    """Renderlayer USDs next to a shot-level layer (cam_X_v03.usda ->
    renderlayers/cam_X_v03_*.usda), newest first."""
    d = os.path.join(os.path.dirname(usd), "renderlayers")
    stem = os.path.splitext(os.path.basename(usd))[0]
    try:
        names = [n for n in os.listdir(d) if n.startswith(stem) and n.endswith((".usda", ".usd", ".usdc"))]
    except OSError:
        return []
    paths = [os.path.join(d, n).replace("\\", "/") for n in names]
    return sorted(paths, key=os.path.getmtime, reverse=True)


def cache_path(usd):
    usd = os.path.normpath(os.path.abspath(usd))
    key = hashlib.sha1(usd.lower().encode()).hexdigest()[:12]
    base = os.path.splitext(os.path.basename(usd))[0]
    return os.path.join(gc_env.LOCAL_ROOT, "cache", "%s_%s.npz" % (base, key))


def ensure_cache(usd, rescan, st):
    cache = cache_path(usd)
    stamp = cache + ".stamp"
    try:
        mtime = str(os.path.getmtime(usd))
    except OSError:
        mtime = "?"
    fresh = os.path.exists(cache) and os.path.exists(stamp) and open(stamp).read() == mtime
    if fresh and not rescan:
        st.log("  scene cache up to date: %s" % cache)
        return cache
    st.progress(0.01, "reading the USD scene")
    import gc_scene
    try:
        gc_scene.extract(usd, cache, log=st.log)
    except gc_scene.NoGeometryError as e:
        cands = renderlayer_candidates(usd)
        hint = (" Use the renderlayer file, e.g. %s" % cands[0]) if cands else \
            " Use the USD the render was made from (the renderlayer file)."
        raise RuntimeError("%s.%s" % (e, hint))
    with open(stamp, "w") as f:
        f.write(mtime)
    return cache


def main(job_path):
    with open(job_path) as f:
        job = json.load(f)
    st = Status(job.get("status"))
    try:
        gc_env.setup()
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise RuntimeError(gc_env.numpy_missing_message())
        cache = ensure_cache(job["usd"], job.get("rescan", False), st)
        import gc_bake
        if job["mode"] == "scan":
            st.data["result"] = gc_bake.scan_info(cache)
        else:
            kw = {k: job[k] for k in BAKE_ARGS if k in job}
            st.data["result"] = gc_bake.bake(cache, job["out"], log=st.log, progress=st.progress, **kw)
        st.data.update(state="done", progress=1.0, message="done")
    except Exception as e:
        st.data.update(state="error", message=str(e))
        st.log(traceback.format_exc())
    st.data["finished"] = time.time()
    st.write()
    return 0 if st.data["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
