"""Synb0-DisCo 3D U-Net as an ONNX graph, built directly from the checkpoint weights.

Architecture (from Synb0-DISCO src/model.py, MIT licence): encoder blocks of
Conv3d(no bias) → InstanceNorm3d (no affine) → LeakyReLU(0.01), three 2× max-pools,
a 1×1×1 bottleneck conv (with bias, no activation), decoder blocks of ConvTranspose3d
(no bias) → InstanceNorm3d → LeakyReLU with skip concatenations, and a final 1×1×1
ConvTranspose3d with bias. Input (1, 2, Z, X, Y) = [distorted b0, T1], output (1, 1, Z, X, Y).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# (name, kind, kernel, stride, padding); kind: "enc" | "dec"
_ENCODER = [("ec0", 3, 1, 1), ("ec1", 3, 1, 1), ("pool",),
            ("ec2", 3, 1, 1), ("ec3", 3, 1, 1), ("pool",),
            ("ec4", 3, 1, 1), ("ec5", 3, 1, 1), ("pool",),
            ("ec6", 3, 1, 1), ("ec7", 3, 1, 1)]
INPUT_SHAPE = (1, 2, 80, 80, 96)  # padded 2.5 mm MNI grid, torch order (N, C, z, x, y)
EPS = 1e-5  # InstanceNorm3d default
SLOPE = 0.01  # LeakyReLU default


def build_onnx(weights: dict, path: str | Path, opset: int = 17) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits = [], []
    counter = [0]

    def name(prefix):
        counter[0] += 1
        return f"{prefix}_{counter[0]}"

    def init(arr, nm):
        inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), nm))
        return nm

    def block(x, layer, kernel, stride, pad, transpose):
        w = weights[f"{layer}.0.weight"]
        y = name(layer)
        c = w.shape[1] if transpose else w.shape[0]
        if transpose and stride == 1:
            # A stride-1 transposed convolution equals an ordinary convolution with the
            # kernel flipped, in/out channels swapped and padding k-1-p. ONNX Runtime's
            # ConvTranspose unrolls its input into a buffer that exceeds 10 GB here; its Conv
            # does not.
            w, pad, transpose = np.flip(w, axis=(2, 3, 4)).transpose(1, 0, 2, 3, 4), kernel - 1 - pad, False
        op = "ConvTranspose" if transpose else "Conv"
        nodes.append(helper.make_node(op, [x, init(w, f"{layer}.w")], [y],
                                      kernel_shape=[kernel] * 3, strides=[stride] * 3,
                                      pads=[pad] * 6))
        n = name(layer + "_in")
        nodes.append(helper.make_node("InstanceNormalization",
                                      [y, init(np.ones(c), f"{layer}.s"), init(np.zeros(c), f"{layer}.b")],
                                      [n], epsilon=EPS))
        a = name(layer + "_act")
        nodes.append(helper.make_node("LeakyRelu", [n], [a], alpha=SLOPE))
        return a

    x = "input"
    skips = []
    for item in _ENCODER:
        if item[0] == "pool":
            skips.append(x)
            p = name("pool")
            nodes.append(helper.make_node("MaxPool", [x], [p], kernel_shape=[2, 2, 2], strides=[2, 2, 2]))
            x = p
        else:
            x = block(x, item[0], item[1], item[2], item[3], transpose=False)
    el = name("el")
    nodes.append(helper.make_node("Conv", [x, init(weights["el.weight"], "el.w"), init(weights["el.bias"], "el.b")],
                                  [el], kernel_shape=[1, 1, 1]))
    x = el
    for up, a, b in (("dc9", "dc8", "dc7"), ("dc6", "dc5", "dc4"), ("dc3", "dc2", "dc1")):
        u = block(x, up, 2, 2, 0, transpose=True)
        cat = name("cat")
        nodes.append(helper.make_node("Concat", [u, skips.pop()], [cat], axis=1))
        x = block(block(cat, a, 3, 1, 1, transpose=True), b, 3, 1, 1, transpose=True)
    x = block(x, "dc0", 1, 1, 0, transpose=True)
    # final 1×1×1 transposed conv with bias == 1×1×1 conv with swapped channel axes
    nodes.append(helper.make_node("Conv", [x, init(weights["dl.weight"].transpose(1, 0, 2, 3, 4), "dl.w"),
                                           init(weights["dl.bias"], "dl.b")],
                                  ["output"], kernel_shape=[1, 1, 1]))
    graph = helper.make_graph(nodes, "synb0_unet3d",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, list(INPUT_SHAPE))],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                                             [1, 1] + list(INPUT_SHAPE[2:]))],
                              inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)],
                              producer_name="dmriplat")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = Path(path)
    onnx.save(model, str(path))
    return path


class Synb0Ensemble:
    """The five cross-validation folds, averaged, as Synb0-DisCo does."""

    def __init__(self, onnx_paths, threads: int | None = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False  # release activations between layers
        opts.enable_mem_pattern = False
        if threads:
            opts.intra_op_num_threads = threads
        from ..accel import onnx_session
        self.sessions = [onnx_session(p, opts)
                         for p in onnx_paths]
        if not self.sessions:
            raise ValueError("no Synb0 models found")

    def run(self, x: np.ndarray, progress=None) -> np.ndarray:
        outs = []
        for i, s in enumerate(self.sessions):
            outs.append(s.run(["output"], {"input": x.astype(np.float32)})[0])
            if progress:
                progress(i + 1, len(self.sessions))
        return np.mean(outs, axis=0)
