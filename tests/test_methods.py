import json

from dmriplat import glossary
from dmriplat.methods import build_methods
from dmriplat.references import REFS


def _out(tmp_path, steps):
    out = tmp_path / "sub-01"
    (out / "work").mkdir(parents=True)
    imp = {"image": {"voxel_sizes_mm": [2, 2, 2]},
           "gradients": {"n_volumes": 65, "shells": [{"b": 0, "count": 5}, {"b": 1000, "count": 60}]},
           "acquisition": {"phase_encoding_label": "AP", "total_readout_time_s": 0.05}}
    (out / "work" / "imp.json").write_text(json.dumps(imp))
    (out / "pipeline.json").write_text(json.dumps({"input": "x.nii.gz", "steps": {
        "import": {"report": str(out / "work" / "imp.json")}, **steps}}))
    return out


def test_methods_numbering_and_skips(tmp_path):
    out = _out(tmp_path, {"denoise": {}, "degibbs": {"skipped": "partial Fourier (0.75) reported in the sidecar"},
                          "sdc": {"skipped": "no reverse phase-encoded scan, field map or T1 given"}})
    m = build_methods(out)
    txt = m["text"]
    assert "single-shell sampling" in txt and "60 directions" in txt
    assert "Gibbs ringing removal was not applied: partial Fourier" in txt
    assert "was NOT corrected" in txt
    # references numbered by first use, all known, each cited
    keys = [k for _, k, _, _ in m["references"]]
    assert keys[:2] == ["mppca", "mppca_exp2"] and all(k in REFS for k in keys)
    for n, *_ in m["references"]:
        assert f"[{n}" in txt or f",{n}" in txt or f"–{n}" in txt
    assert "[@" not in txt and "<p>" in m["html"]


def test_glossary_names():
    assert glossary.bundle_name("SLF_II_left") == "superior longitudinal fascicle II (left)"
    assert glossary.bundle_name("CC_7") == "corpus callosum — splenium"
    assert glossary.map_entry("NODDI NDI")["units"] == "0–1"
    tractseg = ("AF ATR CA CC_1 CC_2 CC_3 CC_4 CC_5 CC_6 CC_7 CG CST MLF FPT FX ICP IFO ILF MCP OR POPT SCP SLF_I SLF_II "
                "SLF_III STR UF T_PREF T_PREM T_PREC T_POSTC T_PAR T_OCC ST_FO ST_PREF ST_PREM ST_PREC ST_POSTC ST_PAR "
                "ST_OCC CC").split()
    assert all(b in glossary.BUNDLES for b in tractseg)
