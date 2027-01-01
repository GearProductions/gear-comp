"""Exports SAM 2.1 (video) as five ONNX parts for Gear Comp's Matte node.

encoder.onnx      image [1,3,1024,1024] (ImageNet-normalised) -> s0, s1, feat, pos
decoder.onnx      pix_feat, s0, s1, coords, labels, mask_in, has_mask -> masks(4), iou(4), ptr(4), obj
mem_attn.onnx     feat, pos, mem [Ns,1,64], mem_pos, ptr [Np,1,64], ptr_pos -> pix_feat
mem_enc.onnx      feat, mask (low-res logits), from_pts, obj -> maskmem, maskmem_pos
ptr_pos.onnx      t [N] (signed distance / max) -> [N,64]
consts.bin        maskmem_tpos_enc [7,64] then no_mem_embed [256], f32 little endian

usage: python export_onnx.py <config> <checkpoint> <out dir>

Setup: git clone https://github.com/facebookresearch/sam2, then in it
  SAM2_BUILD_CUDA=0 pip install --no-deps -e .   and   pip install torch onnx onnxruntime hydra-core iopath
Checkpoints: https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_{small,base_plus}.pt
Configs: configs/sam2.1/sam2.1_hiera_s.yaml (small), configs/sam2.1/sam2.1_hiera_b+.yaml (base_plus).
The out dir is the model folder Gear Comp reads: models/matte/<small|base_plus>.
Check: track_onnx.py (these parts against SAM 2's own video predictor, IoU per frame), and
compare_rust.py (adam-matte's matte_follow example against it).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sam2.build_sam import build_sam2_video_predictor
from sam2.modeling.sam import transformer
from sam2.modeling.sam2_utils import get_1d_sine_pe

cfg, ckpt, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
m = build_sam2_video_predictor(cfg, ckpt, device="cpu").eval().requires_grad_(False)


# RoPE in real arithmetic (ONNX has no complex numbers); the keys beyond the spatial memory
# (object pointers) are left as they are, the spatial ones repeat the query's frequencies.
def rope_forward(self, q, k, v, num_k_exclude_rope=0):
    q = self._separate_heads(self.q_proj(q), self.num_heads)
    k = self._separate_heads(self.k_proj(k), self.num_heads)
    v = self._separate_heads(self.v_proj(v), self.num_heads)
    fc = self.freqs_cis  # [4096, d/2] complex
    cos, sin = fc.real.to(q.dtype), fc.imag.to(q.dtype)

    def rot(x):  # x [B,H,N,d] with N a multiple of 4096
        B, H, N, d = x.shape
        x = x.reshape(B, H, -1, 4096, d // 2, 2)
        a, b = x[..., 0], x[..., 1]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(B, H, N, d)

    q = rot(q)
    n_rope = k.shape[2] - num_k_exclude_rope
    k = torch.cat([rot(k[:, :, :n_rope]), k[:, :, n_rope:]], 2)
    o = F.scaled_dot_product_attention(q, k, v)
    return self.out_proj(self._recombine_heads(o))


transformer.RoPEAttention.forward = rope_forward


class Enc(nn.Module):
    def forward(self, img):
        o = m.forward_image(img)
        f, p = o["backbone_fpn"], o["vision_pos_enc"]
        return f[0], f[1], f[2], p[2]


class Dec(nn.Module):
    def forward(self, pix, s0, s1, coords, labels, mask_in, has_mask):
        pe = m.sam_prompt_encoder
        sparse = pe._embed_points(coords, labels, pad=True)
        h = has_mask.reshape(1, 1, 1, 1)
        dense = h * pe.mask_downscaling(mask_in) + (1 - h) * pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        masks, iou, tokens, obj = m.sam_mask_decoder.predict_masks(
            image_embeddings=pix, image_pe=pe.get_dense_pe(), sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, repeat_image=False, high_res_features=[s0, s1])
        appear = (obj > 0).float()  # [1,1]
        masks = appear.reshape(1, 1, 1, 1) * masks + (1 - appear.reshape(1, 1, 1, 1)) * -1024.0
        ptr = m.obj_ptr_proj(tokens[0])  # [4,256]
        ptr = appear * ptr + (1 - appear) * m.no_obj_ptr
        return masks, iou, ptr, obj


# The memory attention runs in half precision (fp32 in and out): about twice as fast on the
# graphics card, same masks (IoU against the original unchanged). The encoder stays in fp32
# (in half, DirectML sends one of its operations to the processor: much slower).
class MemAttn(nn.Module):
    def forward(self, feat, pos, mem, mem_pos, ptr, ptr_pos):
        curr = feat.flatten(2).permute(2, 0, 1).half()
        cpos = pos.flatten(2).permute(2, 0, 1).half()
        o = m.memory_attention(curr=curr, curr_pos=cpos, memory=torch.cat([mem, ptr], 0).half(),
                               memory_pos=torch.cat([mem_pos, ptr_pos], 0).half(), num_obj_ptr_tokens=ptr.shape[0])
        return o.float().permute(1, 2, 0).reshape(1, 256, 64, 64)


class MemEnc(nn.Module):
    def forward(self, feat, mask, from_pts, obj):
        hr = F.interpolate(mask, size=(1024, 1024), mode="bilinear", align_corners=False)
        fp = from_pts.reshape(1, 1, 1, 1)
        mm = fp * (hr > 0).float() + (1 - fp) * torch.sigmoid(hr)
        mm = mm * m.sigmoid_scale_for_mem_enc + m.sigmoid_bias_for_mem_enc
        o = m.memory_encoder(feat, mm, skip_mask_sigmoid=True)
        f = o["vision_features"]
        appear = (obj > 0).float().reshape(1, 1, 1, 1)
        f = f + (1 - appear) * m.no_obj_embed_spatial.reshape(1, -1, 1, 1)
        return f, o["vision_pos_enc"][0]


class PtrPos(nn.Module):
    def forward(self, t):
        return m.obj_ptr_tpos_proj(get_1d_sine_pe(t, dim=m.hidden_dim))


def export(mod, args, name, ins, outs, dyn=None):
    path = os.path.join(out, name)
    torch.onnx.export(mod, args, path, input_names=ins, output_names=outs, dynamic_axes=dyn or {},
                      opset_version=17, dynamo=False)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


with torch.no_grad():
    img = torch.randn(1, 3, 1024, 1024)
    s0, s1, feat, pos = Enc()(img)
    print("enc", s0.shape, s1.shape, feat.shape, pos.shape)
    export(Enc(), (img,), "encoder.onnx", ["image"], ["s0", "s1", "feat", "pos"])
    coords = torch.tensor([[[500.0, 400.0], [300.0, 300.0]]])
    labels = torch.tensor([[1.0, 0.0]])
    export(Dec(), (feat, s0, s1, coords, labels, torch.zeros(1, 1, 256, 256), torch.zeros(1)), "decoder.onnx",
           ["pix", "s0", "s1", "coords", "labels", "mask_in", "has_mask"], ["masks", "iou", "ptr", "obj"],
           {"coords": {1: "p"}, "labels": {1: "p"}})
    m.memory_attention.half()
    mem = torch.randn(2 * 4096, 1, 64)
    ptr = torch.randn(8, 1, 64)
    export(MemAttn(), (feat, pos, mem, torch.randn_like(mem), ptr, torch.randn_like(ptr)), "mem_attn.onnx",
           ["feat", "pos", "mem", "mem_pos", "ptr", "ptr_pos"], ["pix"],
           {"mem": {0: "ns"}, "mem_pos": {0: "ns"}, "ptr": {0: "np"}, "ptr_pos": {0: "np"}})
    export(MemEnc(), (feat, torch.randn(1, 1, 256, 256), torch.ones(1), torch.ones(1, 1)), "mem_enc.onnx",
           ["feat", "mask", "from_pts", "obj"], ["maskmem", "maskmem_pos"])
    export(PtrPos(), (torch.tensor([0.0, 0.5, -0.25]),), "ptr_pos.onnx", ["t"], ["pos"], {"t": {0: "n"}})
    consts = np.concatenate([m.maskmem_tpos_enc.reshape(-1).numpy(), m.no_mem_embed.reshape(-1).numpy()]).astype("<f4")
    consts.tofile(os.path.join(out, "consts.bin"))
    print("consts", consts.shape)
