"""Brain regions from the b0 image (SynthSeg): conversion, labels on the diffusion grid, tables."""

import hashlib
import json
import struct

import nibabel as nib
import numpy as np
import pytest

from dmriplat import synthseg as ss
from dmriplat.guide import plan


def _weights(f=(2, 3, 4, 5, 6)):
    rng, w = np.random.default_rng(0), {}

    def conv(name, i, o, k=3):
        w[name + ".weight"] = rng.normal(0, 0.3, (o, k, k, k, i)).astype("<f4")
        w[name + ".bias"] = rng.normal(0, 0.1, o).astype("<f4")

    def norm(name, n):
        for k in ("weight", "bias", "running_mean", "running_var"):
            w[f"{name}.{k}"] = (rng.random(n) + 0.5).astype("<f4")
    prev = 1
    for i, n in enumerate(f):
        conv(f"unet_conv_downarm_{i}_0", prev, n)
        conv(f"unet_conv_downarm_{i}_1", n, n)
        norm(f"unet_bn_down_{i}", n)
        prev = n
    for i, n in enumerate(f[-2::-1]):
        conv(f"unet_conv_uparm_{5 + i}_0", prev + n, n)
        conv(f"unet_conv_uparm_{5 + i}_1", n, n)
        norm(f"unet_bn_up_{i}", n)
        prev = n
    conv("unet_likelihood", prev, 33, 1)
    return w


def _save(w, path):
    head, blob = {"__metadata__": {"format": "mlx"}}, b""
    for k, v in w.items():
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [len(blob), len(blob) + v.nbytes]}
        blob += v.tobytes()
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def test_label_table():
    assert len(ss.LABELS) == 33 and (np.diff(ss.LABELS) > 0).all()
    assert ss.REGIONS[10] == "Left-Thalamus" and ss.REGIONS[53] == "Right-Hippocampus"
    assert {ss._SAME.get(v, v) for v in ss.REGIONS} <= set(ss.COLOURS)


def test_weights_are_read_and_converted(tmp_path, monkeypatch):
    w = _weights()
    f = tmp_path / "w.safetensors"
    _save(w, f)
    r = ss.read_safetensors(f)
    assert set(r) == set(w) and all(np.array_equal(r[k], w[k]) for k in w)
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "m"))
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with pytest.raises(ValueError, match="not the expected file"):
        ss.install(f)                                   # wrong SHA-256: nothing is installed
    assert not ss.model_path().exists()
    ss.build_onnx(r, ss.model_path())
    out = ort.InferenceSession(str(ss.model_path())).run(None, {"image": np.random.default_rng(1).random((1, 1, 32, 48, 32), np.float32)})[0]
    assert out.shape == (1, 32, 48, 32) and 0 <= out.min() and out.max() < 33


def _scan(tmp_path):
    A = np.array([[-2.5, 0, 0, 40], [0, 2.5, 0, -40], [0, 0, 2.5, -30], [0, 0, 0, 1]])
    lab = np.zeros((96, 96, 80), np.int16)                 # 1 mm, RAS
    L = np.eye(4)
    L[:3, 3] = [-48, -48, -34]
    x = np.arange(96) - 48
    lab[8:88, 8:88, 8:70] = np.where(x[8:88] < 0, 2, 41)[:, None, None]
    lab[30:40, 40:50, 30:40], lab[56:66, 40:50, 30:40], lab[48, 48, 20] = 10, 49, 18
    mask = np.zeros((32, 32, 24), bool)
    mask[1:-1, 1:-1, 1:-1] = True
    wx = np.arange(32) * -2.5 + 40
    fa = np.broadcast_to(np.where(wx < 0, 0.4, 0.6)[:, None, None], mask.shape).astype(np.float32)
    nib.save(nib.Nifti1Image(fa, A), str(tmp_path / "FA.nii.gz"))
    return lab, L, mask, A


def test_regions_keep_left_and_right(tmp_path, monkeypatch):
    lab, L, mask, A = _scan(tmp_path)
    monkeypatch.setattr(ss, "segment", lambda *a, **k: (lab, L))
    rep = ss.run_regions(mask * 100.0, A, mask, {"FA": tmp_path / "FA.nii.gz"}, tmp_path / "o" / "REGIONS", log=lambda m: None)
    from dmriplat.export import scan_measures
    m = scan_measures(tmp_path / "o")
    assert abs(m["region:Left-Thalamus:FA"][2] - 0.4) < 1e-4 and abs(m["region:Right-Thalamus:FA"][2] - 0.6) < 1e-4
    assert m["region:Left-Thalamus:FA"][0] == "regions"
    assert "region:Left-Amygdala:FA" not in m                 # one voxel: too small for an average
    assert not any("volume" in k for k in m)                  # b0 volumes are biased: not exported
    assert any("Left-Hippocampus" in w for w in rep["warnings"])
    assert (tmp_path / "o" / "REGIONS" / "regions.png").stat().st_size > 1000
    s = nib.load(str(tmp_path / "o" / "REGIONS" / "regions_space-dwi.nii.gz"))
    assert np.allclose(s.affine, A) and s.shape == mask.shape


def test_mirrored_scan_is_noticed(tmp_path):
    lab, L, *_ = _scan(tmp_path)
    assert any("orientation" in w for w in ss.check(lab[::-1], L))
    assert not any("orientation" in w for w in ss.check(lab, L))


def test_guided_mode_offers_regions_without_a_t1():
    adv = {"scheme": "single-shell", "label": "single-shell", "shells": [{"b": 1000}]}
    p = plan(["regions"], advice=adv, subject={}, installed={"synthseg": True})
    assert p["options"]["regions"] and p["options"]["micro_fwdti"]
    q = plan(["regions"], advice=adv, subject={}, installed={})
    assert not q["options"]["regions"] and any("SynthSeg" in w for w in q["warnings"])
    r = plan(["regions"], advice=adv, subject={}, installed={"synthseg": True}, preprocessed=True)
    assert "regions.synthseg" in [s["module"] for s in r["options"]["workflow"]["steps"]]


def test_pinned_download():
    assert ss.REVISION in ss.URL and len(ss.SHA256) == hashlib.sha256().digest_size * 2
