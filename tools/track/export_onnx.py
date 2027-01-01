"""Exports TAPNext++ (Google DeepMind, Apache 2.0) as one ONNX step for Gear Comp's trackers.

TAPNext++ is an online point tracker: each frame goes through a ViT whose tokens (the image's
patches and one token per tracked point) carry a recurrent state from frame to frame (gated
linear recurrences and a temporal convolution of width 4). The ONNX graph is one frame's step,
with that state in and out, so it needs no scan:

step.onnx   frame [1,S,S,3] (display RGB, -1..1), queries [Q,2] (y, x in the 256 x 256 model
            space), first [1] (1: the frame where the points are given), lru [12,N,768],
            conv [12,N,3,768] (N = (S/8)^2 + Q; zeros on the first frame)
            -> tracks [Q,2] (y, x, model space), visible [Q] (logit > 0: visible),
               lru_out, conv_out
--fp16      the blocks' weights and arithmetic in float16 (half the download, faster on a
            graphics card), as the model runs on CUDA: the recurrence, the norms and the heads
            stay float32, and conv (the last three frames' inputs) is float16
info.json   resolution, patch grid, width, depth (what Gear Comp reads to size the state)

usage: python export_onnx.py <checkpoint> <resolution 256|512> <out dir> [--fp16]

Setup: git clone https://github.com/google-deepmind/tapnet, then
  pip install torch torchvision einops onnx onnxruntime numpy   and put the clone on PYTHONPATH.
Checkpoints (Apache 2.0, from the tapnet README):
  512: https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt
  256: https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt
The out dir is the model folder Gear Comp reads: models/track/tapnextpp_<resolution>.
check_onnx.py compares the exported step with the original model, frame by frame.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tapnet.tapnext import tapnext_torch


def load(ckpt):
    m = tapnext_torch.TAPNext(image_size=(256, 256))
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    m.load_state_dict({k.removeprefix("tapnext."): v for k, v in sd.items()})
    return m.eval().requires_grad_(False)


class Step(nn.Module):
    """One frame of TAPNext, the recurrent state explicit; the same arithmetic as the model's
    own online path (t = 1), with the block-diagonal and gated products as plain matmuls."""

    def __init__(self, m, res, half=False):
        super().__init__()
        self.m = m
        self.half = half
        g = res // m.patch_size[0]
        self.g = g
        with torch.no_grad():
            self.register_buffer("pos", m._video_pos_emb(g, g)[0, 0].float().clone())  # [g*g, C]
        c = m.width
        om = np.arange(c // 4) / (c // 4 - 1)
        self.register_buffer("omega", torch.tensor(1.0 / (10_000.0 ** om), dtype=torch.float32))

    def query_pe(self, q):
        """The 2D sine embedding the model samples bilinearly (grid_sample, zero outside) at
        each query, computed at the four neighbours instead of read from a 256 x 256 table."""
        n = self.m.image_size[0]
        r, c = q[:, 0] - 0.5, q[:, 1] - 0.5
        r0, c0 = torch.floor(r), torch.floor(c)
        fr, fc = (r - r0)[:, None], (c - c0)[:, None]
        out = 0
        for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
            rr, cc = (r0 + dr)[:, None], (c0 + dc)[:, None]
            w = (fr if dr else 1 - fr) * (fc if dc else 1 - fc)
            ok = ((rr >= 0) & (rr <= n - 1) & (cc >= 0) & (cc <= n - 1)).float()
            pe = torch.cat([torch.sin(cc * self.omega), torch.cos(cc * self.omega), torch.sin(rr * self.omega), torch.cos(rr * self.omega)], -1)
            out = out + w * ok * pe
        return out

    @staticmethod
    def block_diag(lin, x):
        h, bw = lin.num_blocks, lin.block_width
        y = torch.matmul(x.reshape(-1, h, bw).transpose(0, 1), lin.w) + lin.b[:, None, :]
        return y.transpose(0, 1).reshape(x.shape)

    def rms(self, norm, x):
        xf = x.float()
        y = xf * torch.rsqrt(torch.mean(xf * xf, -1, keepdim=True) + norm.eps)
        return y.to(x.dtype) * (norm.scale + 1)

    @staticmethod
    def ln(norm, x):
        return F.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), norm.eps).to(x.dtype)

    def ssm(self, rb, x, h0, c0, first):
        raw = x
        xn = self.rms(rb.temporal_pre_norm, x)
        r = rb.recurrent_block
        y = F.gelu(r.linear_y(xn), approximate="tanh")
        xx = r.linear_x(xn)
        win = torch.cat([c0.to(xx.dtype), xx[:, None]], 1)  # [N, 4, C]
        xc = (win * r.conv_1d.w[None]).sum(1) + r.conv_1d.b
        lru = r.rg_lru
        gate_x = torch.sigmoid(self.block_diag(lru.input_gate, xc))
        gate_a = torch.sigmoid(self.block_diag(lru.a_gate, xc))
        # the recurrence in float32, as the model's own (its state is float32 even in float16)
        log_a = -8.0 * gate_a.float() * F.softplus(lru.a_param.float())
        a = torch.exp(log_a)
        mult = first + (1 - first) * torch.sqrt(1 - torch.exp(2 * log_a))
        h = a * h0 + (xc * gate_x).float() * mult
        res = r.linear_out(h.to(y.dtype) * y) + raw
        mlp = rb.mlp_block
        z = self.rms(rb.channel_pre_norm, res)
        up0 = torch.matmul(z, mlp.ffw_up.w[0]) + mlp.ffw_up.b[0, 0]
        up1 = torch.matmul(z, mlp.ffw_up.w[1]) + mlp.ffw_up.b[1, 0]
        z = mlp.ffw_down(F.gelu(up0, approximate="tanh") * up1)
        return z + res, h, win[:, 1:]

    @staticmethod
    def vit(blk, x):
        """torchvision's encoder block written out (its fused attention does not export)."""
        att = blk.self_attention
        n, c = x.shape
        h = att.num_heads
        y = Step.ln(blk.ln_1, x)
        qkv = F.linear(y, att.in_proj_weight, att.in_proj_bias).reshape(n, 3, h, c // h).permute(1, 2, 0, 3)
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + att.out_proj(o.transpose(0, 1).reshape(n, c))
        return x + blk.mlp(Step.ln(blk.ln_2, x))

    def forward(self, frame, queries, first, lru, conv):
        m = self.m
        hw = self.g * self.g
        dt = torch.float16 if self.half else torch.float32
        v = m.lin_proj(frame.to(dt).permute(0, 3, 1, 2))  # [1, C, g, g]
        v = v.flatten(2)[0].transpose(0, 1) + self.pos.to(dt)  # [hw, C]
        qt = m.point_query_token[0, 0].float() + self.query_pe(queries)
        mt = m.mask_token[0, 0].float().expand_as(qt)
        x = torch.cat([v, (first * qt + (1 - first) * mt).to(dt)], 0)  # [N, C]
        lo, co = [], []
        for i, blk in enumerate(m.blocks):
            x, h, c = self.ssm(blk.ssm_block, x, lru[i], conv[i], first)
            lo.append(h)
            co.append(c)
            x = self.vit(blk.vit_block, x)
        x = m.encoder_norm(x[hw:].float())
        tracks, _, vis = m.prediction_heads(x[None, None])
        return tracks[0, 0], vis[0, 0, :, 0], torch.stack(lo), torch.stack(co)


def zero_state(m, n):
    return torch.zeros(len(m.blocks), n, m.width), torch.zeros(len(m.blocks), n, 3, m.width)


def main():
    ckpt, res, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.makedirs(out, exist_ok=True)
    m = load(ckpt)
    half = "--fp16" in sys.argv
    if half:
        m.lin_proj.half()
        m.blocks.half()
    st = Step(m, res, half).eval()
    q = 5
    n = st.g * st.g + q
    frame = torch.rand(1, res, res, 3) * 2 - 1
    queries = torch.rand(q, 2) * 200 + 20
    lru, conv = zero_state(m, n)
    if half:
        conv = conv.half()
    args = (frame, queries, torch.ones(1), lru, conv)
    path = os.path.join(out, "step.onnx")
    torch.onnx.export(
        st,
        args,
        path,
        input_names=["frame", "queries", "first", "lru", "conv"],
        output_names=["tracks", "visible", "lru_out", "conv_out"],
        dynamic_axes={"queries": {0: "q"}, "lru": {1: "n"}, "conv": {1: "n"}, "tracks": {0: "q"}, "visible": {0: "q"}, "lru_out": {1: "n"}, "conv_out": {1: "n"}},
        opset_version=17,
        dynamo=False,
    )
    info = {"model": "TAPNext++", "resolution": res, "grid": st.g, "width": m.width, "depth": len(m.blocks), "query_space": m.image_size[0], "conv_taps": 3, "conv_dtype": "float16" if half else "float32"}
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("wrote", path, os.path.getsize(path) // (1 << 20), "MB")


if __name__ == "__main__":
    main()
