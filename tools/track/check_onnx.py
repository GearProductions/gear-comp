"""Checks the exported TAPNext++ step against the original model, frame by frame, on the CPU.

usage: python check_onnx.py <checkpoint> <resolution> [<model dir with step.onnx>] [--frames N]

Without a model dir it compares the PyTorch step (export_onnx.Step) with the original model;
with one, also ONNX Runtime running step.onnx. The clip is synthetic: a textured plane moving
and turning, a band passing in front of part of it (occlusion), so the truth is known.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from export_onnx import Step, load, zero_state  # noqa: E402


def clip(res, frames):
    rng = np.random.default_rng(1)
    # smooth texture: a few random sines
    k = rng.normal(size=(24, 4))
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    out, truth = [], []
    pts = np.array([[0.3, 0.3], [0.5, 0.6], [0.7, 0.4], [0.45, 0.75]], np.float32) * res
    for f in range(frames):
        th, s, d = 0.01 * f, 1.0 + 0.004 * f, np.array([1.5 * f, 0.8 * f])
        cs, sn = np.cos(th), np.sin(th)
        c = res / 2
        u = (cs * (xx - c - d[0]) + sn * (yy - c - d[1])) / s + c
        v = (-sn * (xx - c - d[0]) + cs * (yy - c - d[1])) / s + c
        img = np.zeros((res, res, 3), np.float32)
        for ch in range(3):
            acc = 0
            for a in k[ch * 8:(ch + 1) * 8]:
                acc = acc + np.sin(u * a[0] * 0.08 + v * a[1] * 0.08 + a[2] * 3)
            img[..., ch] = 0.5 + 0.12 * acc
        band = (xx > (f * 6) % res) & (xx < (f * 6) % res + res // 10)
        img[band] = [0.9, 0.2, 0.2]
        out.append(np.clip(img, 0, 1))
        p = pts - c
        q = np.stack([s * (cs * p[:, 0] - sn * p[:, 1]), s * (sn * p[:, 0] + cs * p[:, 1])], 1) + c + d
        truth.append(q)
    return out, np.array(truth), pts


def main():
    ckpt, res = sys.argv[1], int(sys.argv[2])
    onnx_dir = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else None
    frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 8
    m = load(ckpt)
    st = Step(m, res).eval()
    imgs, truth, pts = clip(res, frames)
    scale = 256.0 / res
    q_yx = torch.tensor(pts[:, ::-1] * scale)  # model space, (y, x)
    sess = None
    if onnx_dir:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.path.join(onnx_dir, "step.onnx"), providers=["CPUExecutionProvider"])
    n = st.g * st.g + len(pts)
    lru, conv = zero_state(m, n)
    olru, oconv = lru.numpy(), conv.numpy()
    state = None
    worst = [0.0, 0.0, 0.0]
    for f, img in enumerate(imgs):
        fr = torch.tensor(img * 2 - 1)[None]
        with torch.no_grad():
            if state is None:
                q = torch.cat([torch.zeros(len(pts), 1), q_yx], 1)[None]
                tr, _, vis, state = m(video=fr[None], query_points=q)
            else:
                tr, _, vis, state = m(video=fr[None], state=state)
            first = torch.tensor([1.0 if f == 0 else 0.0])
            t0 = time.time()
            str_, svis, lru, conv = st(fr, q_yx, first, lru, conv)
            dt = time.time() - t0
        ref = tr[0, 0].numpy()
        d1 = np.abs(str_.numpy() - ref).max()
        line = f"frame {f}: step vs model {d1:.2e} px, vis {np.abs(svis.numpy() - vis[0, 0, :, 0].numpy()).max():.2e} ({dt:.2f} s)"
        worst[0] = max(worst[0], d1)
        if sess:
            t0 = time.time()
            o = sess.run(None, {"frame": fr.numpy(), "queries": q_yx.numpy(), "first": first.numpy(), "lru": olru, "conv": oconv})
            dt = time.time() - t0
            olru, oconv = o[2], o[3]
            d2 = np.abs(o[0] - ref).max()
            worst[1] = max(worst[1], d2)
            line += f"; onnx vs model {d2:.2e} px ({dt:.2f} s)"
        err = np.abs(ref[:, ::-1] / scale - truth[f]).max()
        worst[2] = max(worst[2], err)
        line += f"; model vs truth {err:.2f} px, visible {(vis[0, 0, :, 0] > 0).int().tolist()}"
        print(line, flush=True)
    print("worst: step %.2e px, onnx %.2e px, truth %.2f px (at %d px)" % (worst[0], worst[1], worst[2], res))


if __name__ == "__main__":
    main()
