"""Figures on a template brain: names, averages, statistics tables, and a real drawing where yabplot is installed."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from dmriplat import brain_figures as bf

TRACTS = ["AF_left", "AF_right", "CC_1", "CST_left", "CST_right", "SLF_II_left", "UF_left", "ICP_right"]
SCH = ["7Networks_LH_Vis_1", "7Networks_LH_Vis_2", "7Networks_RH_Vis_1"]


@pytest.fixture
def fake_targets(monkeypatch):
    def t(where):
        if where == "tracts":
            return TRACTS
        if where == "schaefer100":
            return SCH
        if where == "aparc":
            return ["L_insula", "R_insula", "L_precentral"]
        raise ValueError(where)
    monkeypatch.setattr(bf, "targets", t)


def test_names():
    for a in ("AF_left", "AF left", "AF_L", "bundle_tractseg_csd_AF_left_FA", "bundle_tractseg_csd_AF_left_NODDI_NDI"):
        assert bf.tract_key(a) == "AF_left"
    assert bf.tract_key("bundle_tractseg_csd_CC_1_FA") == "CC_1" and bf.tract_key("bundle_tractseg_csd_CC_FA") == "CC"
    assert bf.tract_key("bundle_tractseg_csd_SLF_II_left_DKI_MK") == "SLF_II_left"
    for r in ("ctx-lh-insula", "lh_insula", "insula-lh", "L_insula", "Left insula"):
        assert bf.region_key(r) == "L_insula"
    assert bf.region_key(SCH[0]) == SCH[0]
    assert bf.template_atlas("schaefer-400-7") == "schaefer400" and bf.template_atlas("dk-t1") == "aparc"
    assert bf.template_atlas("schaefer-100-17") is None and bf.template_atlas("brainnetome") is None


def test_colour_limits():
    assert bf.limits([-1, 3], True) == [-3, 3]                       # zero is the middle colour
    assert bf.limits([0.2, 0.6], False) == [0.2, 0.6] and bf.limits([0.2, 0.6], False, 0, 1) == [0, 1]
    a, b = bf.limits([0.4], False)
    assert a < 0.4 < b
    with pytest.raises(ValueError):
        bf.limits([1, 2], False, 3, 1)


def test_statistics_table(fake_targets):
    csv = "tract,n,t value,p.value\nAF_left,40,2.5,0.01\nAF_right,40,-0.4,0.7\nCC,40,1,0.2\n"
    s = bf.read_stats(csv)
    assert (s["name"], s["where"], s["value"], s["p"], s["matched"], s["unmatched"]) == ("tract", "tracts", "t value", "p.value", 2, ["CC"])
    spec = bf.table_spec(csv, {"p": "p.value", "alpha": 0.05})
    assert spec["values"] == {"AF_left": 2.5} and any("p.value ≥ 0.05" in n for n in spec["notes"])
    assert bf.table_spec(csv, {})["signed"] and "AF_right" in bf.table_spec(csv, {})["values"]


def test_european_csv_and_regions(fake_targets):
    s = bf.table_spec("region;beta\nctx-lh-insula;0,25\nctx-rh-insula;-0,5\n", {})
    assert s["where"] == "aparc" and s["values"] == {"L_insula": 0.25, "R_insula": -0.5}


def test_unclear_tables_are_refused(fake_targets):
    with pytest.raises(ValueError, match="more than once"):          # one row per model term
        bf.table_spec("tract,term,t\nAF_left,group,2\nAF_left,age,3\n", {})
    with pytest.raises(ValueError, match="no column has names"):
        bf.read_stats("subject,age\n1,20\n2,30\n")
    with pytest.raises(ValueError, match="nothing to draw"):
        bf.table_spec("tract,t,p\nAF_left,1,0.4\n", {"p": "p", "alpha": 0.05})


class _WS:
    def __init__(self, root):
        self.root = root


def _study(tmp_path, monkeypatch):
    rows = []
    for i, (fa, w) in enumerate([(0.4, 10), (0.5, 30)]):
        out = tmp_path / f"s{i}"
        (out / "TRACTOMETRY" / "tractseg_csd").mkdir(parents=True)
        b = {"AF_left": {"mean_FA": fa}, "UF_left": {"mean_FA": 0.3}, "CST_left": {"status": "too few"}, "CA": {"mean_FA": 0.2}}
        if i:
            b.pop("UF_left")
        (out / "TRACTOMETRY" / "tractseg_csd" / "tractometry.json").write_text(json.dumps({"bundles": b}))
        c = out / "CONNECTOME" / "schaefer-100-7"
        c.mkdir(parents=True)
        order = ["HIP-lh", SCH[2], SCH[0], SCH[1]]                      # another order than the template's
        (c / "nodes.tsv").write_text("index\tname\n" + "".join(f"{j + 1}\t{n}\n" for j, n in enumerate(order)))
        A = np.zeros((4, 4))
        A[1, 2] = A[2, 1] = w                                          # RH_Vis_1 – LH_Vis_1
        A[2, 3] = A[3, 2] = 1
        A[0, 1] = A[1, 0] = 999                                        # hippocampus: not drawn
        np.savetxt(c / "connectome_sift2.txt", A)
        (c / "nodal_measures.tsv").write_text("name\tstrength\n" + "".join(f"{n}\t{j + i}\n" for j, n in enumerate(order)))
        rows.append({"scan": f"s{i}", "out": out, "metadata": {}})
    monkeypatch.setattr(bf, "_rows", lambda ws, who: (rows, "analysis sample"))


def test_averages_over_scans(tmp_path, monkeypatch, fake_targets):
    _study(tmp_path, monkeypatch)
    s = bf.study_spec(_WS(tmp_path), {"kind": "tracts", "source": "tractseg_csd", "metric": "FA"})
    assert s["values"] == pytest.approx({"AF_left": 0.45, "UF_left": 0.3}) and s["n"] == {"AF_left": 2, "UF_left": 1}
    assert any("fewer than 2" in n for n in s["notes"]) and any("CA" in n for n in s["notes"])
    s = bf.study_spec(_WS(tmp_path), {"kind": "cortex", "atlas": "schaefer-100-7", "metric": "node:strength"})
    assert s["values"] == {SCH[0]: 2.5, SCH[1]: 3.5, SCH[2]: 1.5}
    s = bf.study_spec(_WS(tmp_path), {"kind": "network", "atlas": "schaefer-100-7", "weight": "sift2", "top": 50})
    assert s["edges"] == [[SCH[0], SCH[2], 20.0]]
    assert np.array(s["matrix"])[0, 2] == pytest.approx(np.log10(21)) and np.count_nonzero(s["matrix"]) == 2


def test_not_installed_is_said(monkeypatch, tmp_path):
    monkeypatch.setattr(bf, "installed", lambda: False)
    with pytest.raises(RuntimeError, match="not installed"):
        bf.render({}, tmp_path / "a.png")


REAL = pytest.mark.skipif(not bf.installed() and not os.environ.get("DMRIPLAT_REQUIRE_BRAIN"), reason="yabplot is not installed")


@REAL
@pytest.mark.parametrize("kind", ["tracts", "cortex", "network"])
def test_draws_a_picture(kind, tmp_path):
    out = Path("brain_figures_test") if os.environ.get("DMRIPLAT_REQUIRE_BRAIN") else tmp_path
    if kind == "network":
        names = bf.targets("schaefer100")
        M = np.zeros((100, 100))
        M[0, 60] = M[60, 0] = 2
        M[10, 30] = M[30, 10] = 1
        spec = {"kind": "network", "where": "schaefer100", "matrix": M.tolist(), "names": names, "notes": [], "scans": 1, "label": "w",
                "signed": False, "title": "Test: two connections", "edges": [[names[0], names[60], 2.0]], "how": "a test"}
    else:
        spec = bf.table_spec("name,t\nAF_left,3\nCST_left,-2\n" if kind == "tracts" else "name,t\nL_precentral,3\nL_insula,-2\n", {})
    r = bf.render(spec, out / f"{kind}.png")
    import matplotlib.pyplot as plt
    im = plt.imread(r["png"])[..., :3]
    h, w = im.shape[:2]
    assert w > 1500 and h > 300
    red = im[..., 0] - im[..., 2] > 0.12
    if kind != "network":
        n = 4 if kind == "tracts" else 5
        view = w * 0.88 / n
        k = 1 if kind == "tracts" else 2                                 # from above: left is on the left
        col = np.nonzero(red[int(h * 0.12):int(h * 0.8), int(k * view):int((k + 1) * view)])[1]
        assert len(col) > 50 and np.median(col) < view / 2
    assert "yabplot" in r["text"] and "Human Connectome Project" in r["text"]
    assert Path(r["csv"]).read_text(encoding="utf-8").count("\n") >= 2


def test_failures_are_explained():
    t = bf.explain("\x1b[0m\x1b[33m vtkOSOpenGLRenderWindow:150 WARN| libOSMesa not found.", 1)
    assert "graphics (OpenGL) driver" in t and "\x1b" not in t
    assert bf.explain("Traceback (most recent call last):\n  bad X server\nValueError: wrong name", 1) == "ValueError: wrong name"
    assert "stopped (-11)" in bf.explain("", -11)


def test_only_the_atlases_needed_are_loaded(monkeypatch):
    asked = []

    def t(where):
        asked.append(where)
        return TRACTS if where == "tracts" else ["L_insula"] if where == "aparc" else SCH
    monkeypatch.setattr(bf, "targets", t)
    bf.read_stats("tract,t\nAF_left,1\n")
    assert asked == ["tracts", "aparc"]
    asked.clear()
    assert bf.read_stats("region,t\n" + "".join(f"{r},1\n" for r in SCH))["where"] == "schaefer100" and asked == ["schaefer100"]
