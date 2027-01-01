"""IoU of the Rust tracker's masks (low_XXX.bin) against SAM 2's video predictor.
usage: python compare_rust.py <config> <checkpoint> <frames dir> <n> <x> <y> <rust out dir>"""
import os, sys, shutil, tempfile
import numpy as np, torch
from sam2.build_sam import build_sam2_video_predictor
cfg, ckpt, frames, n, x, y, rdir = sys.argv[1:8]
n = int(n)
names = sorted(os.listdir(frames))[:n]
tmp = tempfile.mkdtemp()
for f in names:
    shutil.copy(os.path.join(frames, f), tmp)
p = build_sam2_video_predictor(cfg, ckpt, device="cpu")
st = p.init_state(video_path=tmp)
p.add_new_points_or_box(st, frame_idx=0, obj_id=1, points=np.array([[float(x), float(y)]], np.float32), labels=np.array([1], np.int32))
ious = []
for fi, ids, logits in p.propagate_in_video(st):
    h, w = logits.shape[-2:]
    ref = (logits[0, 0] > 0).numpy()
    low = np.fromfile(os.path.join(rdir, f"low_{fi:03d}.bin"), "<f4").reshape(1, 1, 256, 256)
    me = (torch.nn.functional.interpolate(torch.from_numpy(low), size=(h, w), mode="bilinear", align_corners=False)[0, 0] > 0).numpy()
    ious.append((ref & me).sum() / max((ref | me).sum(), 1))
print("IoU rust vs sam2: min %.4f mean %.4f" % (min(ious), np.mean(ious)))
print(" ".join("%.3f" % v for v in ious))
