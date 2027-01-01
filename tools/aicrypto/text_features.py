"""Computes the Auto Cryptomatte's text features once, so Gear Comp ships no text encoder.

SAM 3 finds what a prompt names ("tree", "house windows"): the language encoder turns the prompt
into features the decoder reads. The node's prompts are a fixed list (the classes the model was
trained on), so their features are computed here and stored beside the model:

text.bin  "GCTXT1\\0\\0", u32 count, then per prompt: u32 byte length and the prompt (UTF-8),
          the attention mask (32 bytes, 1 = a token) and the features [32, 256] (f32),
          little endian.

usage: python text_features.py <sam3_language_encoder.onnx> <out dir> [prompt ...]

The ONNX files come from github.com/wkentaro/sam3-onnx (export_onnx.py); its environment has the
CLIP tokenizer used here (osam). Without prompts: the node's default list (adam_matte::crypto::Settings)
and the plant parts the model also knows. A prompt the node runs that is missing here is an error
when the node analyses a frame.
"""
import os
import struct
import sys

import numpy as np
import onnxruntime
from osam._models.yoloworld.clip import tokenize

OBJECTS = "sky ground tree bush plant car house building person boat bench fence rock sign pole animal road mountain".split()
FALLBACK = "vegetation water wall".split()
SHAPES = ["foreground object", "thing", "surface"]
PARTS = {"tree": ["leaves", "trunk"], "bush": ["leaves", "stems", "trunk"], "plant": ["leaves", "stems"],
         "house": ["windows", "roof", "walls"], "building": ["windows", "walls"]}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    prompts = sys.argv[3:] or OBJECTS + FALLBACK + SHAPES + [f"{o} {p}" for o, ps in PARTS.items() for p in ps]
    sess = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    out = bytearray(b"GCTXT1\0\0" + struct.pack("<I", len(prompts)))
    for p in prompts:
        mask, feats, _ = sess.run(None, {"tokens": tokenize(texts=[p], context_length=32)})
        name = p.encode()
        out += struct.pack("<I", len(name)) + name
        out += np.asarray(mask, np.uint8).reshape(32).tobytes()
        out += np.asarray(feats, "<f4").reshape(32 * 256).tobytes()
    os.makedirs(sys.argv[2], exist_ok=True)
    with open(os.path.join(sys.argv[2], "text.bin"), "wb") as f:
        f.write(out)
    print(f"{len(prompts)} prompts -> {os.path.join(sys.argv[2], 'text.bin')} ({len(out) >> 10} KB)")


if __name__ == "__main__":
    main()
