# tests/parity/gen_ref.py -- operator parity, Python reference side.
#
# The ONLY Python allowed in the repo (R42): this is a CI-style parity
# BASELINE, not part of the user toolchain. It runs the SAME cases as
# run_lua.lua through installed Paddle and writes the same canonical
# "<case>|<dims>|<values>" lines; compare.lua diffs the two dumps.
#
# Python's axis/dim parameters are 0-based; the Lua wrapper layer is
# 1-based (conventions.md sec.5.1), so a Lua axis=N here is axis=N-1.
# argmax output indices are 1-based on the Lua side (emit_capi
# returns_index); compare.lua shifts them before comparing.
#
# Usage: python tests/parity/gen_ref.py <out.txt>

import sys

import numpy as np
import paddle


def emit(f, name, t):
    a = t.numpy().flatten()
    dims = ",".join(str(d) for d in t.shape)
    vals = ",".join(format(float(np.float32(v)), ".17g") for v in a)
    f.write(name + "|" + dims + "|" + vals + "\n")


x = paddle.to_tensor([[1.5, -2.0, 0.25], [4.0, 5.5, -6.0]],
                     dtype="float32")
y = paddle.to_tensor([[0.5, 2.0, -1.5], [-0.25, 3.0, 1.0]],
                     dtype="float32")
F = paddle.nn.functional

cases = [
    ("abs", lambda: paddle.abs(x)),
    ("sqrt", lambda: paddle.sqrt(paddle.abs(x))),
    ("log", lambda: paddle.log(paddle.abs(x))),
    ("exp", lambda: paddle.exp(y)),
    ("sin", lambda: paddle.sin(x)),
    ("add", lambda: paddle.add(x, y)),
    ("subtract", lambda: paddle.subtract(x, y)),
    ("multiply", lambda: paddle.multiply(x, y)),
    ("divide", lambda: paddle.divide(x, y)),
    ("maximum", lambda: paddle.maximum(x, y)),
    # Lua sum{axis=2} == Python axis=1 (dtype/keepdim defaulted)
    ("sum_axis", lambda: paddle.sum(x, axis=1)),
    # full reductions, defaults (axis=None, keepdim=False)
    ("mean_default", lambda: paddle.mean(x)),
    ("max_default", lambda: paddle.max(x)),
    ("min_axis", lambda: paddle.min(x, axis=0)),
    ("reshape", lambda: paddle.reshape(x, [3, 2])),
    ("transpose", lambda: paddle.transpose(x, [1, 0])),
    # concat axis omitted: Python default axis=0 (Lua default 1)
    ("concat_default", lambda: paddle.concat([x, y])),
    ("concat_axis2", lambda: paddle.concat([x, y], axis=1)),
    ("stack", lambda: paddle.stack([x, y], axis=0)),
    ("unsqueeze", lambda: paddle.unsqueeze(x, axis=1)),
    ("squeeze", lambda: paddle.squeeze(paddle.unsqueeze(x, axis=0),
                                       axis=0)),
    ("relu", lambda: F.relu(x)),
    ("sigmoid", lambda: F.sigmoid(x)),
    ("softmax_axis", lambda: F.softmax(x, axis=0)),
    # 0-based indices here; the Lua side is +1 (compare.lua shifts)
    ("argmax_axis", lambda: paddle.argmax(x, axis=0)),
    ("cast_f64", lambda: paddle.cast(x, "float64")),
]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "tests/parity/_out/py.txt"
    with open(out, "w") as f:
        for name, fn in cases:
            emit(f, name, fn())
    print("gen_ref: %d cases -> %s" % (len(cases), out))


if __name__ == "__main__":
    main()
