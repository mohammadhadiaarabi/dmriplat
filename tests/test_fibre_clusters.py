"""Fibre clusters (TractCloud): weight file, network, left and right, tables, wiring."""

import gzip
import io
import json
import os
import pickle
import sys
import types
import zipfile

import nibabel as nib
import numpy as np
import pytest

from dmriplat import fibre_clusters as fc
from dmriplat.guide import plan
from dmriplat.tracking import save_streamlines


def _weights(seed=0, classes=1600):
    rng, w = np.random.default_rng(seed), {}

    def bn(name, n):
        for k in ("weight", "bias", "running_mean"):
            w[f"{name}.{k}"] = rng.normal(0, 1, n).astype("f4")          # scales of both signs
        w[f"{name}.running_var"] = (rng.random(n) + 0.5).astype("f4")
    for i, (a, b) in enumerate(((6, 64), (128, 64), (128, 128), (256, 256), (512, 1024)), 1):
        w[f"conv{i}.0.weight"] = rng.normal(0, 0.1, (b, a) + ((1, 1) if i < 5 else (1,))).astype("f4")
        bn(f"bn{i}", b)
    w["linear1.weight"] = rng.normal(0, 0.05, (512, 2048)).astype("f4")
    bn("bn6", 512)
    w["linear2.weight"], w["linear2.bias"] = rng.normal(0, 0.05, (256, 512)).astype("f4"), rng.normal(0, 1, 256).astype("f4")
    bn("bn7", 256)
    w["linear3.weight"], w["linear3.bias"] = rng.normal(0, 0.1, (classes, 256)).astype("f4"), rng.normal(0, 1, classes).astype("f4")
    return w


def _reference(w, x, info):
    """The network as published, pair by pair. x: (n, 15, 3); info: (n, 15, k, 3)."""
    def norm(y, b):
        return (y - w[b + ".running_mean"]) / np.sqrt(w[b + ".running_var"] + 1e-5) * w[b + ".weight"] + w[b + ".bias"]

    def act(y):
        return np.where(y > 0, y, 0.2 * y)

    def conv(y, i):
        k = w[f"conv{i}.0.weight"]
        return act(norm(y @ k.reshape(k.shape[:2]).T, f"bn{i}"))
    c = np.repeat(x[:, :, None], info.shape[2], 2)
    f = [conv(np.concatenate([info - c, c], -1), 1).max(2)]
    for i in (2, 3, 4):
        y = f[-1]
        d = ((y[:, :, None] - y[:, None]) ** 2).sum(-1)
        j = np.argsort(d, axis=-1, kind="stable")[..., :5]
        near = np.stack([y[m][j[m]] for m in range(len(y))])
        c = np.repeat(y[:, :, None], 5, 2)
        f.append(conv(np.concatenate([near - c, c], -1), i).max(2))
    y = conv(np.concatenate(f, -1), 5)
    y = np.concatenate([y.max(1), y.mean(1)], -1)
    y = act(norm(y @ w["linear1.weight"].T, "bn6"))
    y = act(norm(y @ w["linear2.weight"].T + w["linear2.bias"], "bn7"))
    return y @ w["linear3.weight"].T + w["linear3.bias"]


def test_atlas_table():
    a = fc.atlas()
    assert len(a["tracts"]) == 42 and sum(g["group"] == "superficial" for g in a["tracts"].values()) == 8
    c = [k for g in a["tracts"].values() for k in g["clusters"]]
    assert len(c) == len(set(c)) and 0 <= min(c) and max(c) < 800
    assert np.shape(a["centre"]) == (15, 3) and set(fc.colours()) == set(a["tracts"])
    assert {g["group"] for g in a["tracts"].values()} == set(fc.GROUPS)
    assert "Brigham and" in (fc.DATA / "LICENSE.txt").read_text(encoding="utf-8")


def test_network_equals_the_published_definition():
    w = _weights()
    rng = np.random.default_rng(1)
    x = rng.normal(0, 20, (12, 15, 3)).astype("f4")
    local, glob = rng.normal(0, 20, (12, 15, 20, 3)).astype("f4"), rng.normal(0, 20, (15, 50, 3)).astype("f4")
    net = fc.fold(w)
    W = net["conv1"][0][:3]
    a = fc.forward(net, x, (local @ W).max(2), (glob @ W).max(1))
    b = _reference(w, x, np.concatenate([local, np.repeat(glob[None], 12, 0)], 2))
    assert np.abs(a - b).max() < 1e-3 * np.abs(b).max()


def test_classification_does_not_depend_on_batches_or_position():
    net, c = fc.fold(_weights()), fc.atlas()["centre"]
    x = np.cumsum(np.random.default_rng(2).normal(0, 4, (300, 15, 3)), 1)
    a = fc.classify(x, net, c)
    assert np.array_equal(a, fc.classify(x, net, c, batch=77))
    assert np.mean(a == fc.classify(x + [30, -20, 10], net, c)) > 0.97


def _pth(path, arrays):
    """A file as torch.save writes it, made without PyTorch."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")

    class FloatStorage:
        pass

    def _rebuild_tensor_v2(*a):
        pass
    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    torch.FloatStorage, utils._rebuild_tensor_v2, torch._utils = FloatStorage, _rebuild_tensor_v2, utils

    class Ref:
        def __init__(self, key, n):
            self.key, self.n = key, n

    class T:
        def __init__(self, key, a):
            self.key, self.a = key, a

        def __reduce__(self):
            s = [int(np.prod(self.a.shape[i + 1:])) for i in range(self.a.ndim)]
            return _rebuild_tensor_v2, (Ref(self.key, self.a.size), 0, self.a.shape, tuple(s), False, None)

    class P(pickle.Pickler):
        def persistent_id(self, o):
            return ("storage", FloatStorage, o.key, "cpu", o.n) if isinstance(o, Ref) else None
    old = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules.update({"torch": torch, "torch._utils": utils})
    try:
        b = io.BytesIO()
        P(b, 2).dump({k: T(str(i), v) for i, (k, v) in enumerate(arrays.items())})
    finally:
        for k, v in old.items():
            sys.modules.pop(k) if v is None else sys.modules.__setitem__(k, v)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("model/data.pkl", b.getvalue())
        for i, v in enumerate(arrays.values()):
            z.writestr(f"model/data/{i}", v.tobytes())


def test_weight_file_is_read_without_pytorch(tmp_path):
    a = {"w": np.arange(6, dtype="f4").reshape(2, 3), "b": np.ones(4, "f4")}
    _pth(tmp_path / "m.pth", a)
    r = fc.read_pth(tmp_path / "m.pth")
    assert set(r) == {"w", "b"} and all(np.array_equal(r[k], a[k]) for k in a)


def test_weight_file_cannot_run_code(tmp_path):
    class Bad:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "made"),)
    with zipfile.ZipFile(tmp_path / "bad.pth", "w") as z:
        z.writestr("model/data.pkl", pickle.dumps(Bad()))
    with pytest.raises(pickle.UnpicklingError):
        fc.read_pth(tmp_path / "bad.pth")
    assert not (tmp_path / "made").exists()


def test_a_wrong_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path))
    (tmp_path / "x.tar.gz").write_bytes(b"not the weights")
    with pytest.raises(ValueError, match="not the expected file"):
        fc.install(tmp_path / "x.tar.gz", log=lambda m: None)
    assert not fc.installed()


# ----------------------------------------------------------------------------- one scan
def _head(tilt=8.0, shift=6.0):
    """A symmetric FA phantom, tilted and moved in the scanner; the true left-right coordinate of a point."""
    from dmriplat.register import rotation_matrix
    A = np.diag([3.0, 3, 3, 1])
    A[:3, 3] = [-90, -100, -75]
    R = np.eye(4)
    R[:3, :3] = rotation_matrix(0, 4, tilt)[:3, :3]
    R[0, 3] = shift
    inv = np.linalg.inv(R)
    g = np.indices((60, 68, 52)).reshape(3, -1).T @ A[:3, :3].T + A[:3, 3]
    p = g @ inv[:3, :3].T + inv[:3, 3]
    x = np.abs(p[:, 0])
    fa = 0.2 * (((p / [66, 82, 60]) ** 2).sum(1) < 1) + 0.0
    fa += 0.5 * np.exp(-((x - 25) / 7) ** 2 - ((p[:, 1] - 20) / 30) ** 2 - ((p[:, 2] - 10) / 14) ** 2)
    fa += 0.4 * np.exp(-((x - 40) / 6) ** 2 - ((p[:, 1] + 40) / 16) ** 2 - ((p[:, 2] + 15) / 10) ** 2)
    fa *= ((p / [66, 82, 60]) ** 2).sum(1) < 1
    return fa.reshape(60, 68, 52).astype("f4"), A, R, lambda q: (q @ inv[:3, :3].T + inv[:3, 3])[..., 0]


def test_mid_plane_of_a_tilted_head():
    fa, A, _, true = _head()
    q = np.random.default_rng(0).uniform([-50, -60, -40], [50, 60, 40], (500, 3))
    assert np.abs(fc.mid_plane(fa, A)(q) - true(q)).max() < 2.5


@pytest.fixture
def scan(tmp_path, monkeypatch):
    fa, A, R, _ = _head()
    out = tmp_path / "scan"
    (out / "TENSOR").mkdir(parents=True)
    nib.save(nib.Nifti1Image(fa, A), str(out / "TENSOR" / "s_FA.nii.gz"))
    nib.save(nib.Nifti1Image(np.full(fa.shape, 7e-4, "f4"), A), str(out / "TENSOR" / "s_MD.nii.gz"))
    at, rng = fc.atlas()["tracts"], np.random.default_rng(0)
    kinds, streams, cls = [], [], []

    def add(n, cluster, x0, x1, length=60):
        for _ in range(n):
            y = np.linspace(-length / 2, length / 2, 40)
            p = np.c_[np.linspace(x0, x1, 40), y, np.full(40, 5.0)] + rng.normal(0, 2, 3)
            streams.append((p @ R[:3, :3].T + R[:3, 3]).astype("f4"))
            cls.append(cluster)
    add(900, at["AF"]["clusters"][0], -40, -40)                  # left
    add(700, at["AF"]["clusters"][1], 40, 40)                    # right
    add(30, at["AF"]["clusters"][0], -40, 40)                    # an arcuate cannot cross the middle
    add(200, at["CC2"]["clusters"][0], -30, 30)
    add(300, at["Sup-F"]["clusters"][0], 30, 30, 45)
    add(5, at["UF"]["clusters"][0], -30, -30)                    # too few for an average
    add(50, 800 + at["AF"]["clusters"][0], -40, -40)             # implausible
    add(40, 4, 40, 40)                                           # a cluster without a name
    long = len(streams)
    add(60, 0, 40, 40, 25)                                       # too short: never classified
    (out / "TRACTOGRAPHY").mkdir()
    save_streamlines(streams, out / "TRACTOGRAPHY" / "s_csd.tck")
    monkeypatch.setattr(fc, "classify", lambda x, net, c, log=None: np.array(cls[:long]))
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "models"))
    fc.model_dir().mkdir(parents=True)
    np.savez(fc.model_path(), **_weights())
    del kinds
    return out


def test_one_scan(scan):
    st = fc.cluster_scan(scan, scan / "TENSOR" / "s_FA.nii.gz", log=lambda m: None)
    d = scan / "FIBRE_CLUSTERS"
    rows = [ln.split("\t") for ln in (d / "tracts.tsv").read_text(encoding="utf-8").splitlines()]
    t = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}
    n = {k: int(v["streamlines"]) for k, v in t.items()}
    assert (n["AF_left"], n["AF_right"], n["CC2"], n["Sup-F_right"], n["Sup-F_left"], n["UF_left"]) == (900, 700, 200, 300, 0, 5)
    assert abs(float(t["AF_left"]["mean_MD"]) - 7e-4) < 1e-8 and t["UF_left"]["mean_MD"] == "" and t["Sup-F_left"]["mean_FA"] == ""
    assert abs(float(t["AF_left"]["mean_length_mm"]) - 60) < 0.5
    js = json.loads((d / "clusters.json").read_text(encoding="utf-8"))
    assert (js["short"], js["implausible"], js["unnamed"], js["named"], js["superficial"]) == (60, 80, 40, 2105, 300)
    lab = gzip.open(d / "streamlines.tsv.gz", "rt").read().splitlines()
    assert len(lab) == 1 + js["streamlines"] and lab[1].startswith("AF_left\t") and lab[-1] == "short\t"
    from dmriplat.tracking import load_streamlines
    assert len(load_streamlines(d / "tracts" / "AF_left.tck")) == 900 and not (d / "tracts" / "Sup-F_left.tck").exists()
    assert (d / "clusters.png").stat().st_size > 5000 and st["dir"] == str(d)
    from dmriplat.export import FAMILIES, scan_measures
    m = scan_measures(scan)
    assert m["cluster:AF_left:MD"][0] in FAMILIES and "cluster:UF_left:MD" not in m
    from dmriplat.gui.server import results
    r = results(scan)["clusters"]
    assert len(r["tracts"]) == len(t) and r["tracts"][0]["colour"] == fc.colours()["AF"]


def test_a_small_tractogram_is_refused(scan):
    from dmriplat.tracking import load_streamlines
    s = load_streamlines(scan / "TRACTOGRAPHY" / "s_csd.tck")[:500]
    save_streamlines(s, scan / "TRACTOGRAPHY" / "s_csd.tck")
    with pytest.raises(ValueError, match="whole-brain"):
        fc.cluster_scan(scan, scan / "TENSOR" / "s_FA.nii.gz", log=lambda m: None)


def test_the_connectome_tractogram_is_preferred(tmp_path):
    assert fc.find_tractogram(tmp_path) is None
    for d, f in (("TRACTOGRAPHY", "s_gqi.tck"), ("TRACTOGRAPHY", "s_csd.tck"), ("CONNECTOME", "tractogram_iFOD1-ACT_100000.tck")):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / f).write_bytes(b"")
        assert fc.find_tractogram(tmp_path).name == f


# ----------------------------------------------------------------------------- wiring
def test_guided_mode_and_options():
    adv = {"shells": [{"b": 1000, "n": 64}], "n_shells": 1, "directions": 64, "label": "single-shell"}
    p = plan(["clusters"], advice=adv, subject={}, installed={"tractcloud": True})
    assert p["options"]["clusters"] and p["options"]["csd"] and p["options"]["track"] > 0
    q = plan(["clusters"], advice=adv, subject={}, installed={})
    assert not q["options"]["clusters"] and any("TractCloud" in w for w in q["warnings"])
    c = plan(["clusters", "network"], advice=adv, subject={}, installed={"tractcloud": True})
    assert c["options"]["connectome"] and not c["options"]["track"]       # the connectome's streamlines are used
    r = plan(["clusters"], advice=adv, subject={}, installed={"tractcloud": True}, preprocessed=True)
    m = [s["module"] for s in r["options"]["workflow"]["steps"]]
    assert m.index("track.deterministic") < m.index("bundles.clusters")
    from dmriplat.workflow.presets import analysis_from_options
    m = [s["module"] for s in analysis_from_options({"clusters": True, "csd": True})["steps"]]
    assert m.index("track.deterministic") < m.index("bundles.clusters")
    m = [s["module"] for s in analysis_from_options({"clusters": True, "connectome": True})["steps"]]
    assert "track.deterministic" not in m and m.index("connectome.act") < m.index("bundles.clusters")


def test_methods_text_names_the_method():
    from dmriplat.references import CITATIONS
    assert "doi:10.1007/978-3-031-43993-3_40" in CITATIONS["tractcloud"] and "org_atlas" in CITATIONS
