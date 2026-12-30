"""TrackAttacks (a separate program) and tractograms in MNI space."""

import io
import json
import sys
import time
import urllib.request
import zipfile

import nibabel as nib
import numpy as np
import pytest

from dmriplat import trackattacks as ta
from dmriplat.nonlinear import Warp
from dmriplat.tracking import load_streamlines, save_streamlines


def _warp():
    """A smooth warp with its inverse found by iteration (as in warps saved before 0.35)."""
    A = np.diag([3.0, 3, 3, 1])
    A[:3, 3] = [-105, -141, -90]
    g = np.indices((70, 84, 70)).astype(float)
    w = [g[i] * 3 + A[i, 3] for i in range(3)]
    disp = np.stack([4 * np.sin(w[1] / 30), 3 * np.cos(w[2] / 25), 3 * np.sin(w[0] / 28)]).astype("f4")
    T = np.array([[1.05, 0.04, 0, 5], [-0.04, 0.95, 0.05, -8], [0, -0.05, 1.0, 12], [0, 0, 0, 1.0]])
    return Warp(T, disp, A, [])


@pytest.fixture
def scan(tmp_path):
    w, d = _warp(), tmp_path / "CONNECTOME" / "T1"
    d.mkdir(parents=True)
    np.savez(d / "T1w_template_warp.npz", affine_T=w.affine_T, disp=w.disp, grid_affine=w.grid_affine)
    T = np.array([[0.998, -0.06, 0, 2], [0.06, 0.998, 0, -3], [0, 0, 1, 4], [0, 0, 0, 1.0]])
    np.savetxt(d / "T1w_to_dwi_world.txt", T)
    (d / "t1.json").write_text(json.dumps({"registration": {"pass2": {"method": "FastWarp SyN", "nonlinear_correlation": 0.9}}}))
    A = np.diag([2.0, 2, 2, 1])
    A[:3, 3] = [-90, -125, -70]
    nib.save(nib.Nifti1Image(np.random.default_rng(0).random((95, 110, 90)).astype("f4"), A), str(d / "T1w_n4.nii.gz"))
    rng = np.random.default_rng(1)
    mni = [np.cumsum(np.r_[rng.uniform(-40, 40, (1, 3)), rng.normal(0, 1, (n, 3))], 0) for n in (5, 60, 1, 33)]
    save_streamlines([(w.map_points(s) @ T[:3, :3].T + T[:3, 3]).astype("f4") for s in mni], tmp_path / "CONNECTOME" / "tractogram_x.tck")
    return tmp_path, mni


def test_streamlines_reach_their_place_in_mni(scan):
    out, mni = scan
    src = out / "CONNECTOME" / "tractogram_x.tck"
    r = ta.to_mni(out, src, log=lambda m: None)
    got = load_streamlines(r["tractogram"])
    assert [len(s) for s in got] == [len(s) for s in mni]                         # same streamlines, same order
    assert max(np.abs(a - b).max() for a, b in zip(got, mni)) < 0.1
    assert r["round_trip_mm"]["p99"] < 0.1 and not r["warnings"] and r["streamlines"] == 4
    ref = nib.load(r["reference"])
    assert ref.shape == (182, 218, 182) and np.allclose(ref.affine, ta.GRID_AFFINE) and int(ref.header["sform_code"]) == 4
    t = (out / "MNI" / "tractogram_x_space-MNI152.tck").stat().st_mtime_ns
    ta.to_mni(out, src, log=lambda m: None)
    assert (out / "MNI" / "tractogram_x_space-MNI152.tck").stat().st_mtime_ns == t   # up to date: kept
    time.sleep(0.02)
    save_streamlines(load_streamlines(src)[:2], src)
    assert ta.to_mni(out, src, log=lambda m: None)["streamlines"] == 2                # changed: made again


def test_bundles_with_the_same_name_do_not_overwrite_each_other(scan):
    out, _ = scan
    s = load_streamlines(out / "CONNECTOME" / "tractogram_x.tck")
    names = set()
    for d in ("a", "b"):
        (out / d).mkdir()
        save_streamlines(s, out / d / "CST_left.tck")
        names.add(ta.to_mni(out, out / d / "CST_left.tck", log=lambda m: None)["tractogram"])
    assert len(names) == 2


def test_without_a_t1_the_reason_is_given(tmp_path):
    save_streamlines([np.zeros((3, 3), "f4")], tmp_path / "x.tck")
    with pytest.raises(ta.TrackAttacksError, match="T1"):
        ta.to_mni(tmp_path, tmp_path / "x.tck", log=lambda m: None)


FAKE = '''
import sys, http.server
print("starting", flush=True)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(" ".join(sys.argv[1:]).encode())
    def log_message(self, *a): pass
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print("viewer at http://127.0.0.1:%d/?t=secret" % s.server_address[1], flush=True)
s.serve_forever()
'''


@pytest.fixture
def program(tmp_path, monkeypatch):
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "models"))
    d = ta.program_dir() / "trackattacks"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "__main__.py").write_text(FAKE)
    (d / "viewer.html").write_text("x")
    yield d
    ta.stop()


def test_start_one_window_at_a_time(program):
    a = ta.start("a b.tck", "fa.nii.gz", open_browser=False)
    assert urllib.request.urlopen(a["url"], timeout=10).read() == b"a b.tck -a fa.nii.gz --no-browser"
    first = ta._running["process"]
    b = ta.start("c.tck", "fa.nii.gz", open_browser=False)
    assert first.poll() is not None and ta.running()["tractogram"] == "c.tck" and b["url"] != a["url"]
    ta.stop()
    assert ta.running() is None


def test_a_program_that_fails_is_reported(program):
    (program / "__main__.py").write_text("raise SystemExit('no memory left')")
    with pytest.raises(ta.TrackAttacksError, match="no memory left"):
        ta.start("a.tck", "fa.nii.gz", open_browser=False, wait=20)
    assert ta.running() is None


def test_install_refuses_a_changed_file_and_keeps_only_the_program(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "m"))
    w = io.BytesIO()
    with zipfile.ZipFile(w, "w") as z:
        for n in ("trackattacks/__init__.py", "trackattacks/viewer.html", "trackattacks/../../evil.py", "other/x.py"):
            z.writestr(n, "1")
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as z:
        z.writestr(ta.WHEEL, w.getvalue())
        z.writestr("data/big.trk", "0")
    with pytest.raises(ValueError, match="not the expected"):
        ta.install(tmp_path / "t.zip", log=lambda m: None)
    assert not ta.installed()
    monkeypatch.setattr(ta, "SHA256", hashlib.sha256((tmp_path / "t.zip").read_bytes()).hexdigest())
    ta.install(tmp_path / "t.zip", log=lambda m: None)
    assert ta.installed()
    assert sorted(p.name for p in ta.program_dir().rglob("*") if p.is_file()) == ["NOTICE.txt", "__init__.py", "viewer.html"]


def test_the_command_can_only_convert(scan, capsys):
    out, _ = scan
    assert ta.main([str(out), "--convert-only"]) == 0
    assert (out / "MNI" / "tractogram_x_space-MNI152.tck").exists()
    assert ta.main([str(out / "nothing")]) == 2 and "no tractogram" in capsys.readouterr().err
    assert sys.modules["dmriplat.trackattacks"].running() is None
