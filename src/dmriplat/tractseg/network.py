"""TractSeg's 2D U-Net with deep supervision as an ONNX graph, built from the checkpoint.

Architecture as published in TractSeg (tractseg/models/unet_pytorch_deepsup.py, Apache-2.0,
MIC-DKFZ): four encoder levels of two 3×3 conv + LeakyReLU(0.01) and 2×2 max-pool (64…512
filters), a 1024-filter bottleneck, decoder levels of 2×2 stride-2 transposed conv +
LeakyReLU, skip concatenation and two 3×3 conv; deep-supervision heads (1×1 conv) at the
two coarser decoder levels, added after bilinear ×2 upsampling (align_corners=False);
final 1×1 conv. Output: logits for each bundle; sigmoid gives probabilities.
Input (N, 9, 144, 144): three peaks × xyz per pixel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


SLOPE = 0.01
SIZE = 144


def build_onnx(weights: dict, path: str | Path, opset: int = 17) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = weights.get("unet", weights)
    nodes, inits = [], []
    count = [0]

    def nm(p):
        count[0] += 1
        return f"{p}_{count[0]}"

    def init(arr, n):
        inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), n))
        return n

    def conv(x, layer, act=True, k=3, pad=1, seq=True):
        key = f"{layer}.0" if seq else layer
        y = nm(layer)
        nodes.append(helper.make_node("Conv", [x, init(w[f"{key}.weight"], f"{layer}.w"),
                                               init(w[f"{key}.bias"], f"{layer}.b")], [y],
                                      kernel_shape=[k, k], pads=[pad] * 4))
        if not act:
            return y
        a = nm(layer + "_act")
        nodes.append(helper.make_node("LeakyRelu", [y], [a], alpha=SLOPE))
        return a

    def deconv(x, layer):
        y = nm(layer)
        nodes.append(helper.make_node("ConvTranspose", [x, init(w[f"{layer}.0.weight"], f"{layer}.w"),
                                                        init(w[f"{layer}.0.bias"], f"{layer}.b")], [y],
                                      kernel_shape=[2, 2], strides=[2, 2]))
        a = nm(layer + "_act")
        nodes.append(helper.make_node("LeakyRelu", [y], [a], alpha=SLOPE))
        return a

    def pool(x):
        y = nm("pool")
        nodes.append(helper.make_node("MaxPool", [x], [y], kernel_shape=[2, 2], strides=[2, 2]))
        return y

    def cat(a, b):
        y = nm("cat")
        nodes.append(helper.make_node("Concat", [a, b], [y], axis=1))
        return y

    def up2(x):
        y = nm("up")
        scales = init(np.array([1, 1, 2, 2], np.float32), nm("scales"))
        nodes.append(helper.make_node("Resize", [x, "", scales], [y], mode="linear",
                                      coordinate_transformation_mode="pytorch_half_pixel"))
        return y

    def add(a, b):
        y = nm("add")
        nodes.append(helper.make_node("Add", [a, b], [y]))
        return y

    c12 = conv(conv("input", "contr_1_1"), "contr_1_2")
    c22 = conv(conv(pool(c12), "contr_2_1"), "contr_2_2")
    c32 = conv(conv(pool(c22), "contr_3_1"), "contr_3_2")
    c42 = conv(conv(pool(c32), "contr_4_1"), "contr_4_2")
    e2 = conv(conv(pool(c42), "encode_1"), "encode_2")   # dropout: identity at inference
    x = conv(conv(cat(deconv(e2, "deconv_1"), c42), "expand_1_1"), "expand_1_2")
    concat2 = cat(deconv(x, "deconv_2"), c32)
    x = conv(conv(concat2, "expand_2_1"), "expand_2_2")
    out2 = conv(concat2, "output_2", act=False, k=1, pad=0, seq=False)
    concat3 = cat(deconv(x, "deconv_3"), c22)
    x = conv(conv(concat3, "expand_3_1"), "expand_3_2")
    out3 = add(up2(out2), conv(concat3, "output_3", act=False, k=1, pad=0, seq=False))
    concat4 = cat(deconv(x, "deconv_4"), c12)
    x = conv(conv(concat4, "expand_4_1"), "expand_4_2")
    final = conv(x, "conv_5", act=False, k=1, pad=0, seq=False)
    nodes.append(helper.make_node("Add", [up2(out3), final], ["logits"]))
    nodes.append(helper.make_node("Sigmoid", ["logits"], ["output"]))
    n_in = w["contr_1_1.0.weight"].shape[1]
    n_cls = w["conv_5.weight"].shape[0]
    graph = helper.make_graph(nodes, "tractseg_unet2d_deepsup",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", n_in, SIZE, SIZE])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", n_cls, SIZE, SIZE])],
                              inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], producer_name="dmriplat")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = Path(path)
    onnx.save(model, str(path))
    return path


def random_weights(n_in=9, n_cls=72, n_filt=64, seed=0) -> dict:
    """Weights with the checkpoint's names and shapes (for tests)."""
    rng = np.random.default_rng(seed)
    f = n_filt
    convs = {"contr_1_1": (n_in, f), "contr_1_2": (f, f), "contr_2_1": (f, 2 * f), "contr_2_2": (2 * f, 2 * f),
             "contr_3_1": (2 * f, 4 * f), "contr_3_2": (4 * f, 4 * f), "contr_4_1": (4 * f, 8 * f),
             "contr_4_2": (8 * f, 8 * f), "encode_1": (8 * f, 16 * f), "encode_2": (16 * f, 16 * f),
             "expand_1_1": (24 * f, 8 * f), "expand_1_2": (8 * f, 8 * f), "expand_2_1": (12 * f, 4 * f),
             "expand_2_2": (4 * f, 4 * f), "expand_3_1": (6 * f, 2 * f), "expand_3_2": (2 * f, 2 * f),
             "expand_4_1": (3 * f, f), "expand_4_2": (f, f)}
    w = {}
    for k, (ci, co) in convs.items():
        w[f"{k}.0.weight"] = rng.normal(0, np.sqrt(2 / (9 * ci)), (co, ci, 3, 3)).astype(np.float32)
        w[f"{k}.0.bias"] = rng.normal(0, 0.05, co).astype(np.float32)
    for k, c in (("deconv_1", 16 * f), ("deconv_2", 8 * f), ("deconv_3", 4 * f), ("deconv_4", 2 * f)):
        w[f"{k}.0.weight"] = rng.normal(0, np.sqrt(1 / c), (c, c, 2, 2)).astype(np.float32)
        w[f"{k}.0.bias"] = rng.normal(0, 0.05, c).astype(np.float32)
    for k, ci in (("output_2", 12 * f), ("output_3", 6 * f), ("conv_5", f)):
        w[f"{k}.weight"] = rng.normal(0, np.sqrt(1 / ci), (n_cls, ci, 1, 1)).astype(np.float32)
        w[f"{k}.bias"] = rng.normal(0, 0.05, n_cls).astype(np.float32)
    return w


class TractSegNet:
    def __init__(self, onnx_path, threads: int | None = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        # no memory pool: the pool keeps ~2 GB after the first batch, which pushed whole-pipeline
        # runs (two TractSeg passes) past 6 GB; per-batch allocation costs about 13 % in time
        opts.enable_cpu_mem_arena = False
        from ..accel import onnx_session
        self.s = onnx_session(onnx_path, opts)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.s.run(["output"], {"input": np.ascontiguousarray(x, np.float32)})[0]


class TractSegTorch:
    """The same network in PyTorch, on the GPU (Apple Metal / NVIDIA), weights read from the
    installed ONNX file; numerically equal to :class:`TractSegNet` to float32 rounding."""

    def __init__(self, onnx_path, batch: int = 32):
        import onnx
        import torch
        from onnx import numpy_helper
        from ..accel import device
        m = onnx.load(str(onnx_path))
        self.dev = device()
        self.w = {i.name: torch.as_tensor(numpy_helper.to_array(i).copy(), device=self.dev)
                  for i in m.graph.initializer}
        self.torch = torch
        self.batch = batch

    def _forward(self, x):
        torch, w = self.torch, self.w
        F = torch.nn.functional

        def conv(x, layer, act=True, pad=1):
            y = F.conv2d(x, w[f"{layer}.w"], w[f"{layer}.b"], padding=pad)
            return F.leaky_relu(y, SLOPE) if act else y

        def deconv(x, layer):
            return F.leaky_relu(F.conv_transpose2d(x, w[f"{layer}.w"], w[f"{layer}.b"], stride=2), SLOPE)

        def up2(x):
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        pool = lambda t: F.max_pool2d(t, 2)  # noqa: E731
        c12 = conv(conv(x, "contr_1_1"), "contr_1_2")
        c22 = conv(conv(pool(c12), "contr_2_1"), "contr_2_2")
        c32 = conv(conv(pool(c22), "contr_3_1"), "contr_3_2")
        c42 = conv(conv(pool(c32), "contr_4_1"), "contr_4_2")
        e2 = conv(conv(pool(c42), "encode_1"), "encode_2")
        x = conv(conv(torch.cat([deconv(e2, "deconv_1"), c42], 1), "expand_1_1"), "expand_1_2")
        concat2 = torch.cat([deconv(x, "deconv_2"), c32], 1)
        x = conv(conv(concat2, "expand_2_1"), "expand_2_2")
        out2 = conv(concat2, "output_2", act=False, pad=0)
        concat3 = torch.cat([deconv(x, "deconv_3"), c22], 1)
        x = conv(conv(concat3, "expand_3_1"), "expand_3_2")
        out3 = up2(out2) + conv(concat3, "output_3", act=False, pad=0)
        concat4 = torch.cat([deconv(x, "deconv_4"), c12], 1)
        x = conv(conv(concat4, "expand_4_1"), "expand_4_2")
        return torch.sigmoid(up2(out3) + conv(x, "conv_5", act=False, pad=0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.batch):
                xb = torch.as_tensor(np.ascontiguousarray(x[i:i + self.batch], np.float32), device=self.dev)
                out.append(self._forward(xb).cpu().numpy())
        return np.concatenate(out)


def make_net(onnx_path):
    """GPU (PyTorch) network when a GPU is selected, else ONNX Runtime."""
    from ..accel import gpu_enabled
    if gpu_enabled():
        try:
            return TractSegTorch(onnx_path)
        except ImportError:  # onnx package missing: run the ONNX graph instead
            pass
    return TractSegNet(onnx_path)
