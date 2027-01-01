"""Rewrites an ONNX model so DirectML loads it, computing the same thing.

DirectML refuses a Reshape with allowzero=1 ("parameter incorrect" when the session starts),
which the PyTorch exporter writes all through SAM 3's image encoder. allowzero only matters when
the target shape holds a 0; where it is a constant without one, it is set back to 0.

usage: python dml_friendly.py <in.onnx> <out.onnx>
"""
import sys

import onnx
from onnx import numpy_helper


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = onnx.load(sys.argv[1])
    g = m.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(a.t)
    fixed, left = 0, 0
    for node in g.node:
        if node.op_type != "Reshape":
            continue
        for a in node.attribute:
            if a.name == "allowzero" and a.i == 1:
                shape = consts.get(node.input[1])
                if shape is not None and (shape != 0).all():
                    a.i = 0
                    fixed += 1
                else:
                    left += 1
    onnx.save(m, sys.argv[2])
    print(f"{fixed} Reshape set to allowzero=0, {left} left (shape not constant or holding a 0) -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
