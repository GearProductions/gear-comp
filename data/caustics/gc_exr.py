"""Minimal OpenEXR writer (scanline, ZIP 16 lines, half float), numpy only.

No OpenImageIO / OpenEXR module needed; this is enough to hand a multi-layer
float image to Gear Comp's Read.
"""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HALF = 1
ZIP_COMPRESSION = 3
LINES_PER_BLOCK = 16


def _attr(name, typ, data):
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data


def _zip_encode(raw):
    """EXR ZIP predictor: byte de-interleave, then delta, then zlib."""
    b = np.frombuffer(raw, dtype=np.uint8)
    t = np.concatenate([b[0::2], b[1::2]])
    d = t.astype(np.int16)
    d[1:] = (t[1:].astype(np.int16) - t[:-1].astype(np.int16) + 128) & 0xFF
    return zlib.compress(d.astype(np.uint8).tobytes(), 1)


def write_exr(path, layers, display=None, origin=(0, 0)):
    """layers: {layer_name: (H, W, 3) float array}. The first image row is
    the top of the picture (EXR increasing-Y order).
    display: (width, height) of the full frame when the layers only cover a
    data window starting at origin (x, y from the top-left)."""
    names = []
    planes = {}
    H = W = None
    for layer, img in layers.items():
        img = np.asarray(img, dtype=np.float32)
        H, W = img.shape[:2]
        for c, comp in enumerate("RGB"):
            n = "%s.%s" % (layer, comp) if layer else comp
            names.append(n)
            planes[n] = img[:, :, c].astype(np.float16)
    names.sort()  # EXR requires channels sorted by name

    chl = b"".join(n.encode() + b"\0" + struct.pack("<i", HALF) + b"\0\0\0\0"
                   + struct.pack("<ii", 1, 1) for n in names) + b"\0"
    ox, oy = origin
    box = struct.pack("<iiii", ox, oy, ox + W - 1, oy + H - 1)
    dw, dh = display or (W, H)
    disp = struct.pack("<iiii", 0, 0, dw - 1, dh - 1)
    header = (struct.pack("<ii", 20000630, 2)
              + _attr("channels", "chlist", chl)
              + _attr("compression", "compression", bytes([ZIP_COMPRESSION]))
              + _attr("dataWindow", "box2i", box)
              + _attr("displayWindow", "box2i", disp)
              + _attr("lineOrder", "lineOrder", bytes([0]))
              + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
              + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"\0")

    stack = np.stack([planes[n] for n in names], axis=1)  # (H, C, W)

    def block(y):
        raw = stack[y:y + LINES_PER_BLOCK].tobytes()
        comp = _zip_encode(raw)
        data = comp if len(comp) < len(raw) else raw
        return struct.pack("<ii", oy + y, len(data)) + data
    # zlib and numpy release the GIL: compress the blocks on threads
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 4)) as ex:
        chunks = list(ex.map(block, range(0, H, LINES_PER_BLOCK)))

    offset = len(header) + 8 * len(chunks)
    table = []
    for c in chunks:
        table.append(struct.pack("<Q", offset))
        offset += len(c)
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"".join(table))
        for c in chunks:
            f.write(c)
