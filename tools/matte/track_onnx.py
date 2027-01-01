"""Reference of the Matte tracker on the exported ONNX parts (the logic the Rust port follows),
checked against SAM 2's own video predictor.

usage: python track_onnx.py <onnx dir> <config> <checkpoint> <frames dir> <n frames> <x> <y>
"""
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

onnx_dir, cfg, ckpt, frames_dir, n, cx, cy = sys.argv[1:8]
n, cx, cy = int(n), float(cx), float(cy)
names = sorted(os.listdir(frames_dir))[:n]

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
NUM_MASKMEM, MAX_PTRS = 7, 16


def load(i):
    im = Image.open(os.path.join(frames_dir, names[i])).convert("RGB")
    w, h = im.size
    a = np.asarray(im.resize((1024, 1024)), np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32), (w, h)


class Tracker:
    def __init__(self, d):
        opt = ort.SessionOptions()
        s = lambda f: ort.InferenceSession(os.path.join(d, f), opt, providers=["CPUExecutionProvider"])
        self.enc, self.dec, self.attn, self.menc, self.ppos = (s(f) for f in
            ["encoder.onnx", "decoder.onnx", "mem_attn.onnx", "mem_enc.onnx", "ptr_pos.onnx"])
        c = np.fromfile(os.path.join(d, "consts.bin"), "<f4")
        self.tpos = c[:7 * 64].reshape(7, 1, 64, 1, 1)
        self.no_mem = c[7 * 64:].reshape(1, 256, 1, 1)
        self.cond, self.non_cond = {}, {}
        self.feats = {}

    def features(self, i):
        if i not in self.feats:
            img, self.size = load(i)
            self.feats[i] = self.enc.run(None, {"image": img})
        return self.feats[i]

    def memory(self, i, reverse):
        mems, mpos = [], []
        for t, o in self.cond.items():
            mems.append(o["mm"]), mpos.append(o["mm_pos"] + self.tpos[NUM_MASKMEM - 1])
        for t_pos in range(1, NUM_MASKMEM):
            t_rel = NUM_MASKMEM - t_pos
            o = self.non_cond.get(i + t_rel if reverse else i - t_rel)
            if o is not None:
                mems.append(o["mm"]), mpos.append(o["mm_pos"] + self.tpos[NUM_MASKMEM - t_pos - 1])
        max_ptrs = min(n, MAX_PTRS)
        pos, ptrs = [], []
        for t, o in self.cond.items():
            if (t >= i) if reverse else (t <= i):
                pos.append((i - t) * (-1 if reverse else 1)), ptrs.append(o["ptr"])
        for td in range(1, max_ptrs):
            t = i + td if reverse else i - td
            if t < 0 or t >= n:
                break
            o = self.non_cond.get(t)
            if o is not None:
                pos.append(td), ptrs.append(o["ptr"])
        flat = lambda x: x.reshape(64, -1).T[:, None, :]  # [1,64,64,64] -> [4096,1,64]
        mem = np.concatenate([flat(x) for x in mems])
        mem_pos = np.concatenate([flat(x) for x in mpos])
        if ptrs:
            pp = self.ppos.run(None, {"t": np.array(pos, np.float32) / (max_ptrs - 1)})[0]  # [N,64]
            ptr = np.stack(ptrs).reshape(-1, 1, 64)
            ptr_pos = np.repeat(pp, 4, 0)[:, None, :]
        else:
            ptr = np.zeros((0, 1, 64), np.float32)
            ptr_pos = ptr
        return mem, mem_pos, ptr.astype(np.float32), ptr_pos.astype(np.float32)

    def step(self, i, points=None, reverse=False, prev_logits=None):
        s0, s1, feat, pos = self.features(i)
        if not self.cond and not self.non_cond:
            pix = feat + self.no_mem
        else:
            mem, mem_pos, ptr, ptr_pos = self.memory(i, reverse)
            pix = self.attn.run(None, {"feat": feat, "pos": pos, "mem": mem, "mem_pos": mem_pos, "ptr": ptr, "ptr_pos": ptr_pos})[0]
        w, h = self.size
        if points:
            coords = np.array([[[x * 1024 / w, y * 1024 / h] for x, y, _ in points]], np.float32)
            labels = np.array([[l for _, _, l in points]], np.float32)
        else:
            coords, labels = np.zeros((1, 1, 2), np.float32), -np.ones((1, 1), np.float32)
        has = prev_logits is not None
        mask_in = np.clip(prev_logits, -32, 32) if has else np.zeros((1, 1, 256, 256), np.float32)
        masks, iou, ptr, obj = self.dec.run(None, {"pix": pix, "s0": s0, "s1": s1, "coords": coords, "labels": labels,
                                                    "mask_in": mask_in, "has_mask": np.array([1.0 if has else 0.0], np.float32)})
        npts = len(points) if points else 0
        if npts <= 1:
            k = 1 + int(np.argmax(iou[0, 1:]))
            tok = k
        else:
            m0 = masks[0, 0]
            area_i, area_u = (m0 > 0.05).sum(), (m0 > -0.05).sum()
            stab = area_i / area_u if area_u > 0 else 1.0
            k = 0 if stab >= 0.98 else 1 + int(np.argmax(iou[0, 1:]))
            tok = 0
        low = masks[:, k:k + 1]
        mm, mm_pos = self.menc.run(None, {"feat": feat, "mask": low, "from_pts": np.array([1.0 if points else 0.0], np.float32), "obj": obj})
        return {"low": low, "ptr": ptr[tok], "obj": obj, "mm": mm, "mm_pos": mm_pos}

    def propagate(self, start):
        out = {}
        for i in range(start, n):
            if i in self.cond:
                out[i] = self.cond[i]
            else:
                out[i] = self.non_cond[i] = self.step(i)
        return out


def upsample(low, w, h):
    t = torch.from_numpy(low)
    t = torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return (t[0, 0] > 0).numpy()


tr = Tracker(onnx_dir)
pts = [(cx, cy, 1.0)]
tr.cond[0] = tr.step(0, pts)
mine = tr.propagate(0)
w, h = tr.size

from sam2.build_sam import build_sam2_video_predictor

p = build_sam2_video_predictor(cfg, ckpt, device="cpu")
import tempfile, shutil

tmp = tempfile.mkdtemp()
for f in names:
    shutil.copy(os.path.join(frames_dir, f), tmp)
st = p.init_state(video_path=tmp)
p.add_new_points_or_box(st, frame_idx=0, obj_id=1, points=np.array([[cx, cy]], np.float32), labels=np.array([1], np.int32))
ious = []
for fi, ids, logits in p.propagate_in_video(st):
    ref = (logits[0, 0] > 0).numpy()
    me = upsample(mine[fi]["low"], w, h)
    inter, uni = (ref & me).sum(), (ref | me).sum()
    ious.append(inter / max(uni, 1))
    if fi in (0, n - 1):
        Image.fromarray((me * 255).astype(np.uint8)).save(os.path.join(onnx_dir, f"mine_{fi:03d}.png"))
        Image.fromarray((ref * 255).astype(np.uint8)).save(os.path.join(onnx_dir, f"ref_{fi:03d}.png"))
print("IoU onnx vs sam2: min %.4f mean %.4f  (area frame0 %d px)" % (min(ious), np.mean(ious), upsample(mine[0]["low"], w, h).sum()))
print(" ".join("%.3f" % x for x in ious))
