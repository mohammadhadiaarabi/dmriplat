"""DICOM import: which scans are chosen, what is not copied, and that dcm2niix really runs here."""
import json
import struct
import subprocess
import time
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from dmriplat import dicom


def series(tmp, exam, number, name, *, vols=1, b=None, shape=(48, 48, 44), pe=None, axis=None, te=0.09, kind=("ORIGINAL",),
           guess=("", ""), dim="2D", vox=2.0):
    f = tmp / f"{exam}__{number}.nii.gz"
    full = shape if vols == 1 else (*shape, vols)
    img = nib.Nifti1Image(np.full(full, number % 100, np.int16), np.diag([-vox, vox, vox, 1]))
    img.header["descrip"] = b"TE=90;Time=101112.000"
    nib.save(img, f)
    m = {"SeriesNumber": number, "SeriesDescription": name, "ImageType": list(kind), "EchoTime": te, "MRAcquisitionType": dim,
         "BidsGuess": list(guess), "InstitutionName": "Secret Hospital", "DeviceSerialNumber": "SN12345",
         "AcquisitionTime": "10:11:12", "PatientName": "DOE^JANE", "ConversionSoftware": "dcm2niix"}
    if pe:
        m["PhaseEncodingDirection"] = pe
    if axis:
        m["PhaseEncodingAxis"] = axis
    f.with_name(f"{exam}__{number}.json").write_text(json.dumps(m))
    if b is not None:
        np.savetxt(f.with_name(f"{exam}__{number}.bval"), np.asarray(b, float)[None], fmt="%g")
        np.savetxt(f.with_name(f"{exam}__{number}.bvec"), np.tile([[1.0], [0], [0]], (1, len(b))), fmt="%g")


def run(monkeypatch, tmp_path, make):
    src = tmp_path / "scanner"
    src.mkdir(exist_ok=True)

    def fake(cmd, **k):
        from pathlib import Path
        make(Path(cmd[cmd.index("-o") + 1]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(dicom, "_program", lambda: "dcm2niix")
    monkeypatch.setattr(dicom.subprocess, "run", fake)
    return dicom.import_dicom(src, tmp_path / "ws" / "sub-01", log=lambda m: None)


B = [0] + [1000] * 30


def roles(exam):
    return {s["used_as"]: s["series"] for s in exam["series"] if s["used_as"]}


def test_usual_exam_and_no_personal_data(monkeypatch, tmp_path):
    def make(d):
        series(d, "E1", 1, "localizer", guess=("discard", "_localizer"))
        series(d, "E1", 2, "t2_space", dim="3D")
        series(d, "E1", 3, "t1_mprage_GD", dim="3D", vox=1.0)
        series(d, "E1", 4, "t1_mprage", dim="3D", vox=1.0)
        series(d, "E1", 5, "ep2d_diff_AP", vols=31, b=B, pe="j-")
        series(d, "E1", 6, "ep2d_diff_AP_TRACEW", vols=1, b=[1000], pe="j-", kind=("DERIVED",))
        series(d, "E1", 7, "ep2d_diff_PA", vols=2, b=[0, 0], pe="j")
        series(d, "E1", 8, "bold_PA", vols=100, pe="j", te=0.03)
        series(d, "E1", 9, "ep2d_diff_PA_SBRef", pe="j")
    r = run(monkeypatch, tmp_path, make)
    e = r["exams"][0]
    assert roles(e) == {"dwi": 5, "reverse": 7, "t1": 4} and not e["notes"]
    out = tmp_path / "ws" / "sub-01"
    assert (out / "dwi" / "dwi.bvec").exists() and (out / "other").is_dir()
    assert not list(out.glob(".conv*"))
    for f in out.rglob("*"):
        if f.suffix == ".json":
            t = f.read_text(encoding="utf-8")
            assert not any(x in t for x in ("Secret", "SN12345", "10:11", "DOE"))
        if f.name.endswith(".nii.gz"):
            assert nib.load(f).header["descrip"].tobytes().strip(b"\0") == b""
    # a second import never overwrites the first
    assert run(monkeypatch, tmp_path, make)["out"].endswith("sub-01_2")


def test_direction_from_the_name_when_the_scanner_gives_only_the_axis(monkeypatch, tmp_path):
    def make(d):
        series(d, "E1", 6, "dti_dir30_PA", vols=31, b=B, axis="j")
        series(d, "E1", 9, "dti_dir30_AP", vols=31, b=B, axis="j")
    r = run(monkeypatch, tmp_path, make)
    e = r["exams"][0]
    assert roles(e) == {"dwi": 6, "reverse": 9}
    j = json.loads((tmp_path / "ws/sub-01/dwi/dwi.json").read_text())
    assert j["PhaseEncodingDirection"] == "j" and "name" in j["PhaseEncodingDirectionSource"]
    assert any("AP or PA" in n for n in e["notes"])


def test_field_map_needs_both_echo_times(monkeypatch, tmp_path):
    def make(d, echoes=(0.00492, 0.00738)):
        series(d, "E1", 5, "dwi", vols=31, b=B, pe="j-")
        for k, t in enumerate(echoes):
            series(d, "E1", 2, f"gre_{k}", te=t, guess=("fmap", f"_magnitude{k + 1}")) if k == 0 else \
                series(d, "E1", 3, f"gre_{k}", te=t, guess=("fmap", f"_magnitude{k + 1}"))
        series(d, "E1", 4, "gre_ph", te=echoes[-1], kind=("ORIGINAL", "P"), guess=("fmap", "_phasediff"))
    e = run(monkeypatch, tmp_path, make)["exams"][0]
    assert roles(e) == {"dwi": 5, "fieldmap": 4, "magnitude": 2}
    j = json.loads((tmp_path / "ws/sub-01/fmap/fmap_phasediff.json").read_text())
    assert (j["EchoTime1"], j["EchoTime2"]) == (0.00492, 0.00738)
    e = run(monkeypatch, tmp_path, lambda d: make(d, (0.00492,)))["exams"][0]
    assert "fieldmap" not in roles(e) and any("echo times" in n for n in e["notes"])


def test_exams_are_kept_apart(monkeypatch, tmp_path):
    def make(d):
        series(d, "E1", 5, "bold", vols=20)
        series(d, "E2", 5, "dwi", vols=31, b=B, pe="j-")
        series(d, "E3", 5, "dwi", vols=65, b=[0] + [1000] * 64, pe="j-")
        series(d, "E3", 6, "dwi b2000", vols=31, b=[0] + [2000] * 30, pe="j-")
    r = run(monkeypatch, tmp_path, make)
    assert [bool(e["files"]) for e in r["exams"]] == [True, True, False]
    assert "exam-1" in r["exams"][0]["files"]["dwi"] and any("not used" in n for n in r["exams"][0]["notes"])


def _element(group, el, vr, value):
    v = value if isinstance(value, bytes) else str(value).encode()
    v += (b"\0" if vr in ("UI", "OW") else b" ") * (len(v) % 2)
    head = struct.pack("<HH", group, el) + vr.encode()
    return head + (struct.pack("<HI", 0, len(v)) if vr in ("OW", "OB") else struct.pack("<H", len(v))) + v


def _write_dicom(path, z, n=16):
    us = lambda x: struct.pack("<H", x)  # noqa: E731
    uid = "1.2.826.0.1.3680043.8.498"
    meta = (_element(2, 1, "OB", b"\0\1") + _element(2, 2, "UI", "1.2.840.10008.5.1.4.1.1.4") + _element(2, 3, "UI", f"{uid}.9.{z}")
            + _element(2, 0x10, "UI", "1.2.840.10008.1.2.1"))
    d = b"".join(_element(*e) for e in [
        (8, 8, "CS", "ORIGINAL\\PRIMARY\\M"), (8, 0x16, "UI", "1.2.840.10008.5.1.4.1.1.4"), (8, 0x18, "UI", f"{uid}.9.{z}"),
        (8, 0x20, "DA", "20200101"), (8, 0x60, "CS", "MR"), (8, 0x70, "LO", "SIEMENS"), (8, 0x103E, "LO", "test anatomy"),
        (0x10, 0x10, "PN", "DOE^JANE"), (0x18, 0x50, "DS", "2"), (0x18, 0x80, "DS", "500"), (0x18, 0x81, "DS", "10"),
        (0x20, 0xD, "UI", f"{uid}.1"), (0x20, 0xE, "UI", f"{uid}.2"), (0x20, 0x11, "IS", "3"), (0x20, 0x13, "IS", str(z + 1)),
        (0x20, 0x32, "DS", f"0\\0\\{2 * z}"), (0x20, 0x37, "DS", "1\\0\\0\\0\\1\\0"), (0x28, 2, "US", us(1)),
        (0x28, 4, "CS", "MONOCHROME2"), (0x28, 0x10, "US", us(n)), (0x28, 0x11, "US", us(n)), (0x28, 0x30, "DS", "2\\2"),
        (0x28, 0x100, "US", us(16)), (0x28, 0x101, "US", us(16)), (0x28, 0x102, "US", us(15)), (0x28, 0x103, "US", us(0)),
        (0x7FE0, 0x10, "OW", (np.arange(n * n, dtype="<u2") + z).tobytes())])
    path.write_bytes(b"\0" * 128 + b"DICM" + _element(2, 0, "UL", struct.pack("<I", len(meta))) + meta + d)


@pytest.fixture
def scanner(tmp_path):
    d = tmp_path / "my scans" / "series 3"
    d.mkdir(parents=True)
    for z in range(8):
        _write_dicom(d / f"IM{z:03d}", z)
    return d.parent


def test_real_dcm2niix_runs_on_this_system(scanner, tmp_path):
    exe = dicom._program()
    out = tmp_path / "o"
    out.mkdir()
    r = subprocess.run([exe, "-g", "i", "-z", "i", "-f", "%k__%s", "-o", str(out), str(scanner)], capture_output=True, text=True)
    assert [nib.load(f).shape for f in out.glob("*.nii.gz")] == [(16, 16, 8)], r.stdout + r.stderr
    assert dicom.has_dicom(scanner) and not dicom.has_dicom(out)
    with pytest.raises(dicom.DicomError, match="no diffusion series.*test anatomy"):
        dicom.import_dicom(scanner, tmp_path / "new", log=lambda m: None)
    with pytest.raises(dicom.DicomError, match="No DICOM"):
        dicom.import_dicom(out, tmp_path / "new2", log=lambda m: None)
    with pytest.raises(dicom.DicomError, match="inside"):
        dicom.import_dicom(scanner, scanner / "x", log=lambda m: None)


def test_gui_state(scanner, tmp_path):
    from dmriplat.gui.server import Workspace, convert_dicom, free_subject_id
    ws = Workspace(tmp_path / "ws")
    ws.update(lambda d: d["subjects"].__setitem__("sub-01", {"id": "sub-01"}))
    assert free_subject_id(ws) == "sub-02"
    convert_dicom(ws, str(scanner), "")
    for _ in range(100):
        if not ws.dicom["running"]:
            break
        time.sleep(0.1)
    assert ws.dicom["id"] == "sub-02" and ws.dicom["ok"] is False and "no diffusion" in ws.dicom["error"]
    assert not (ws.root / "dicom" / "sub-02").exists()


def test_methods_text_counts_b1_as_b0():
    from dmriplat.methods import _shells_text
    txt, b = _shells_text([{"b": 1.0, "count": 1}, {"b": 930.0, "count": 16}])
    assert b == [930.0] and "with 1 b = 0 volume" in txt and "b = 1 " not in txt
