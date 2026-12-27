"""DICOM import: from the scanner's folder to the files dmriplat needs.

The conversion is made by dcm2niix (Li et al., J Neurosci Methods 2016; run as a separate program).
This module finds the exams in a folder, chooses the diffusion series, the reverse phase-encoded
scan, the T1 and the field map, and writes a clean copy:

    <out>/dwi/dwi.nii.gz (.bval .bvec .json)     <out>/dwi/dwi_reverse.nii.gz
    <out>/anat/T1w.nii.gz                        <out>/fmap/fmap_phasediff.nii.gz, fmap_magnitude1.nii.gz
    <out>/other/…                                other image series, in case the choice was wrong
    <out>/dicom_import.json                      what was found and why it was chosen

The DICOM files are only read. Names, dates, IDs, hospital and scanner numbers are not kept: the
sidecars keep a fixed list of acquisition settings, and the free text of the NIfTI headers is
cleared. This is not a full anonymisation: a T1 shows the face, and series names are kept.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

KEEP = ("Modality MagneticFieldStrength ImagingFrequency Manufacturer ManufacturersModelName SoftwareVersions "
        "MRAcquisitionType SeriesDescription ProtocolName ScanningSequence SequenceVariant ScanOptions SequenceName "
        "PulseSequenceType ImageType NonlinearGradientCorrection SeriesNumber SliceThickness SpacingBetweenSlices "
        "EchoTime EchoTime1 EchoTime2 EchoNumber RepetitionTime InversionTime FlipAngle PartialFourier BaseResolution "
        "PhaseResolution ReceiveCoilName CoilCombinationMethod MatrixCoilMode PercentPhaseFOV PercentSampling "
        "EchoTrainLength PhaseEncodingSteps AcquisitionMatrixPE ReconMatrixPE BandwidthPerPixelPhaseEncode "
        "ParallelReductionFactorInPlane ParallelReductionFactorOutOfPlane MultibandAccelerationFactor "
        "EffectiveEchoSpacing DerivedVendorReportedEchoSpacing EstimatedEffectiveEchoSpacing TotalReadoutTime "
        "EstimatedTotalReadoutTime AcquisitionDuration PixelBandwidth DwellTime PhaseEncodingDirection "
        "PhaseEncodingAxis SliceEncodingDirection SliceTiming ImageOrientationPatientDICOM ImageOrientationText "
        "InPlanePhaseEncodingDirectionDICOM DiffusionScheme WaterFatShift Units ConversionSoftware "
        "ConversionSoftwareVersion").split()
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


class DicomError(ValueError):
    """A problem to show to the user as it is."""


def is_dicom(path) -> bool:
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def has_dicom(folder, limit: int = 300) -> bool:
    """Whether a folder holds DICOM files (looks into up to ``limit`` files, six levels deep)."""
    top, n = Path(folder), 0
    for d, subs, files in os.walk(top):
        subs[:] = sorted(s for s in subs if not s.startswith("."))
        if len(Path(d).relative_to(top).parts) >= 6:
            subs[:] = []
        for f in sorted(files):
            if f.startswith(".") or f.lower().endswith((".nii", ".gz", ".json", ".txt", ".pdf", ".zip")):
                continue
            if is_dicom(Path(d) / f):
                return True
            n += 1
            if n >= limit:
                return False
    return False


def _program() -> str:
    try:
        import dcm2niix
        exe = getattr(dcm2niix, "bin", None)
        if exe and Path(exe).exists():
            return str(exe)
    except ImportError:
        pass
    exe = shutil.which("dcm2niix")
    if not exe:
        raise DicomError("dcm2niix is not installed. Run the dmriplat installer again, or: pip install dcm2niix")
    return exe


def _stem(p: Path) -> str:
    return p.name[:-7]


# ------------------------------------------------------------------------------------ what a series is
def _describe(nii: Path, exam: str) -> dict:
    meta = json.loads(nii.with_name(_stem(nii) + ".json").read_text(encoding="utf-8", errors="replace"))
    img = nib.load(str(nii))
    bval = nii.with_name(_stem(nii) + ".bval")
    b = np.loadtxt(bval, ndmin=1).ravel() if bval.exists() else np.zeros(0)
    if len(b) and not nii.with_name(_stem(nii) + ".bvec").exists():
        b = np.zeros(0)
    shape, desc = img.shape, str(meta.get("SeriesDescription") or meta.get("ProtocolName") or "")
    zooms = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
    tags = {str(t).upper() for t in meta.get("ImageType") or []}
    guess = meta.get("BidsGuess") or ["", ""]
    return {"file": nii, "exam": exam, "number": int(meta.get("SeriesNumber") or 0), "name": desc, "meta": meta,
            "shape": shape, "voxel": zooms, "volumes": shape[3] if len(shape) > 3 else 1, "b": b,
            "directions": int((b > 50).sum()), "tags": tags, "guess": guess,
            "derived": "DERIVED" in tags or guess[0] in ("derived", "discard") and "_TENSOR" not in guess[1],
            "phase": bool(tags & {"P", "PHASE"}), "pe": meta.get("PhaseEncodingDirection"),
            "axis": (meta.get("PhaseEncodingDirection") or meta.get("PhaseEncodingAxis") or "")[:1]}


def _word(s: dict) -> str | None:
    """AP or PA in the series name ("DWI_dir80_AP", "ep2d PA")."""
    w = {m.upper() for m in re.findall(r"(?<![A-Za-z])(AP|PA)(?![A-Za-z])", s["name"])}
    return w.pop() if len(w) == 1 else None


def _direction(s: dict) -> str | None:
    """Phase-encoding direction; when the scanner gives only the axis (Philips, UIH), from AP/PA in
    the name. dcm2niix stores j from back to front, so AP is j-."""
    if s["pe"]:
        return s["pe"]
    if s["axis"] == "j" and _word(s):
        return {"AP": "j-", "PA": "j"}[_word(s)]
    return None


def _is_t1(s: dict) -> bool:
    if s["derived"] and "UNI" not in s["tags"] or s["phase"] or len(s["b"]) or s["volumes"] > 1 or min(s["shape"][:3]) < 40:
        return False
    if re.search(r"t2|flair|space|scout|locali[sz]er|swi|tof|angio|inv-?[12]\b", s["name"], re.I):
        return False
    return "T1w" in s["guess"][1] or bool(
        re.search(r"t1|mp-?_?2?rage|bravo|spgr|\btfl|_tfl|tfe", s["name"], re.I) and s["meta"].get("MRAcquisitionType") != "2D")


def choose(series: list[dict]) -> tuple[dict, list[str]]:
    """The scans of one exam that dmriplat uses → ({role: series}, notes in plain words)."""
    pick, notes = {}, []
    dwi = sorted((s for s in series if s["directions"] >= 6 and not s["derived"] and not s["phase"]),
                 key=lambda s: (-s["directions"], s["number"]))
    if not dwi:
        return {}, ["No diffusion series with at least 6 directions was found in this exam."]
    main = pick["dwi"] = dwi[0]
    d = _direction(main)
    if d and not main["pe"]:
        notes.append(f"The scanner does not say if the phase encoding is AP or PA. dmriplat read {_word(main)} in the "
                     "series name. Check that this is right.")
    elif not d and main["axis"]:
        notes.append("The scanner does not give the phase-encoding direction (AP or PA), only its axis. If you know "
                     "it, enter it under Optional (AP is usually j-, PA is j).")

    # reverse phase-encoded scan: same axis, opposite sign, an EPI like the diffusion series
    te, cand = main["meta"].get("EchoTime"), []
    for s in series:
        r = _direction(s)
        if s is main or s["derived"] or s["phase"] or not d or not r or r[0] != d[0] or r == d or re.search("sbref", s["name"], re.I):
            continue
        t = s["meta"].get("EchoTime")
        same_te = bool(te and t and abs(t - te) < 0.05 * te)
        named = bool(re.search(r"dwi|dti|diff|topup|blip|sefm|spin.?echo|\bb0", s["name"], re.I)) and (t or 1) > 0.045
        if s["shape"][2] < 5 or not (same_te or named or len(s["b"])):
            continue
        near = float(np.abs(np.subtract(s["voxel"], main["voxel"])).max()) < 0.1
        cand.append(((same_te, near, bool(len(s["b"])), -s["number"]), s))
    if cand:
        rev = pick["reverse"] = max(cand, key=lambda c: c[0])[1]
        if rev["directions"] >= 6:
            notes.append(f"The reverse scan (series {rev['number']}) also has {rev['directions']} diffusion directions. "
                         "dmriplat uses only its b = 0 images, for distortion correction.")
    used = {id(s) for s in pick.values()}
    more = [s for s in dwi if id(s) not in used]
    if more:
        notes.append("More diffusion series were found and are not used: "
                     + ", ".join(f"series {s['number']} ({s['directions']} directions)" for s in more)
                     + ". dmriplat analyses one series per scan and does not join them.")

    t1 = [s for s in series if _is_t1(s)]
    if t1:
        contrast = lambda s: bool(re.search(r"\bgd|_gd|gado|post|contrast|\+c\b|_ce\b|km\b", s["name"], re.I))  # noqa: E731
        pick["t1"] = min(t1, key=lambda s: (contrast(s), round(float(np.prod(s["voxel"])), 1), "NORM" not in s["tags"], s["number"]))
        if contrast(pick["t1"]):
            notes.append("The only T1 seems to be made after contrast injection. Check that the brain regions look right.")

    pd = [s for s in series if s["phase"] and not s["derived"] and "phasediff" in s["guess"][1]]
    if pd and "reverse" not in pick:
        ph = pick["fieldmap"] = pd[0]
        mags = sorted((s for s in series if "_magnitude" in s["guess"][1] and s["shape"][:3] == ph["shape"][:3]
                       and s["number"] <= ph["number"]), key=lambda s: (s["meta"].get("EchoTime") or 9, -s["number"]))
        tes = sorted({s["meta"].get("EchoTime") for s in mags if s["meta"].get("EchoTime")})
        if len(tes) >= 2:
            pick["magnitude"], ph["echoes"] = mags[0], (tes[0], tes[-1])
        else:                                           # without both echo times the map has no scale
            del pick["fieldmap"]
            notes.append("A field map was found, but not its two echo times, so it is not used.")
    if "reverse" not in pick and "fieldmap" not in pick:
        notes.append("No reverse scan and no usable field map were found"
                     + (": distortion can only be corrected from the T1." if "t1" in pick else ", so distortion cannot be corrected."))
    if "t1" not in pick:
        notes.append("No T1 image was found. Networks and the cerebellum need one.")
    return pick, notes


# ------------------------------------------------------------------------------------ writing the copy
def copy_clean(src, dest: Path, meta: dict, extra: dict | None = None) -> None:
    """Copy an image and write its sidecar without personal data. The voxels are copied as stored."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = nib.load(str(src))
    hdr = img.header.copy()
    for k in ("descrip", "aux_file", "db_name", "intent_name"):
        hdr[k] = b""
    hdr.extensions.clear()
    out = nib.Nifti1Image(np.asanyarray(img.dataobj.get_unscaled()), img.affine, hdr)
    out.header.set_slope_inter(img.dataobj.slope, img.dataobj.inter)
    nib.save(out, str(dest))
    meta = {**{k: meta[k] for k in KEEP if k in meta}, **(extra or {})}
    dest.with_name(dest.name[:-7] + ".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def _save(s: dict, dest: Path, extra: dict | None = None) -> None:
    """Copy one converted series, with its gradients, and what dmriplat worked out about it."""
    meta, more = s["meta"], {}
    if not meta.get("PhaseEncodingDirection") and _direction(s):
        more["PhaseEncodingDirection"] = _direction(s)
        more["PhaseEncodingDirectionSource"] = f"{_word(s)} in the series name"
    if "TotalReadoutTime" not in meta and "EstimatedTotalReadoutTime" in meta:
        more["TotalReadoutTime"] = meta["EstimatedTotalReadoutTime"]
        more["TotalReadoutTimeSource"] = "estimated by dcm2niix"
    copy_clean(s["file"], dest, meta, {**more, **(extra or {})})
    if len(s["b"]):
        for e in (".bval", ".bvec"):
            shutil.copyfile(s["file"].with_name(_stem(s["file"]) + e), dest.with_name(dest.name[:-7] + e))


PLACES = {"dwi": "dwi/dwi", "reverse": "dwi/dwi_reverse", "t1": "anat/T1w", "fieldmap": "fmap/fmap_phasediff",
          "magnitude": "fmap/fmap_magnitude1"}


def _write_exam(series, out: Path, number: int) -> dict:
    pick, notes = choose(series)
    role_of = {id(s): r for r, s in pick.items()}
    files, table = {}, []
    for s in sorted(series, key=lambda s: s["number"]):
        role = role_of.get(id(s))
        if role:
            p = out / (PLACES[role] + ".nii.gz")
            e = s.get("echoes") if role == "fieldmap" else None
            _save(s, p, {"EchoTime1": e[0], "EchoTime2": e[1]} if e else None)
            files["fieldmap_magnitude" if role == "magnitude" else role] = str(p)
        elif pick and not s["derived"] and min(s["shape"][:3]) >= 5:
            name = re.sub(r"[^A-Za-z0-9.-]+", "_", s["name"]).strip("_")[:40] or "series"
            p = out / "other" / f"{s['number']:03d}_{name}.nii.gz"
            while p.exists():
                p = p.with_name(p.name[:-7] + "_b.nii.gz")
            _save(s, p)
        table.append({"series": s["number"], "name": s["name"], "used_as": role or "", "volumes": s["volumes"],
                      "directions": s["directions"], "size": "×".join(map(str, s["shape"][:3])),
                      "voxel_mm": "×".join(f"{v:g}" for v in s["voxel"]), "derived": bool(s["derived"])})
    exam = {"exam": number, "files": files, "notes": notes, "series": table}
    if files:
        (out / "dicom_import.json").write_text(json.dumps(
            {**exam, "files": {k: str(Path(v).relative_to(out).as_posix()) for k, v in files.items()},
             "program": f"dcm2niix {series[0]['meta'].get('ConversionSoftwareVersion', '')}"},
            indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return exam


def free_folder(path) -> Path:
    """``path``, or path_2, path_3 … when it exists already: an earlier import is never overwritten."""
    p, n = Path(path), 2
    while p.exists() and any(p.iterdir()):
        p = Path(f"{path}_{n}")
        n += 1
    return p


def import_dicom(folder, out_dir, log=print) -> dict:
    """Convert a DICOM folder → {"out", "exams": [{exam, files, notes, series}]}; exams with a
    diffusion series come first. One exam = one visit of one person to the scanner."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise DicomError("This folder does not exist.")
    out = free_folder(Path(out_dir).expanduser().resolve())
    if out == folder or folder in out.parents:
        raise DicomError("The results cannot be written inside the DICOM folder. Choose another output folder.")
    exe = _program()
    out.mkdir(parents=True, exist_ok=True)
    try:
        return _import(folder, out, exe, log)
    except BaseException:
        if not any(out.iterdir()):                      # nothing was written: leave no empty folder
            out.rmdir()
        raise


def _import(folder: Path, out: Path, exe: str, log) -> dict:
    with tempfile.TemporaryDirectory(prefix=".converting_", dir=out, ignore_cleanup_errors=True) as tmp:
        log("reading the DICOM files (this can take some minutes)…")
        # -g i: ignore personal defaults of dcm2niix; -ba y: anonymous sidecars; %k exam, %s series
        r = subprocess.run([exe, "-g", "i", "-b", "y", "-ba", "y", "-z", "i", "-d", "9", "-f", "%k__%s", "-o", tmp, str(folder)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, **NO_WINDOW)
        groups: dict[str, list] = {}
        bad = 0
        for f in sorted(Path(tmp).glob("*.nii.gz")):
            if not f.with_name(_stem(f) + ".json").exists():
                continue
            try:
                s = _describe(f, _exam_key(f))
            except Exception:  # noqa: BLE001 - one broken series must not stop the import
                bad += 1
                continue
            if len(s["shape"]) in (3, 4):
                groups.setdefault(s["exam"], []).append(s)
        if not groups:
            hint = "" if str(folder).isascii() else " The folder's path has special letters: copy it to a simple path (for example C:\\scan) and try again."
            raise DicomError(("No MR images could be converted from this folder." if has_dicom(folder)
                              else "No DICOM images were found in this folder.") + hint)
        log(f"{sum(map(len, groups.values()))} image series in {len(groups)} exam(s)")
        order = sorted(groups.values(), key=lambda g: -max(0 if s["derived"] else s["directions"] for s in g))
        exams = []
        for n, g in enumerate(order, 1):
            log(f"exam {n}: choosing and copying the scans…")
            exams.append(_write_exam(g, out if len(order) == 1 else out / f"exam-{n}", n))
            if bad:
                exams[-1]["notes"].append(f"{bad} series could not be read.")
            if r.returncode:
                exams[-1]["notes"].append("dcm2niix reported a problem with some files. Check the number of volumes and directions.")
    if not any(e["files"] for e in exams):
        names = sorted({s["name"] for e in exams for s in e["series"] if s["name"]})
        raise DicomError("The folder has images, but no diffusion series with at least 6 directions. Found: "
                         + ", ".join(names[:12]) + (" …" if len(names) > 12 else ""))
    return {"out": str(out), "exams": exams}


def _exam_key(f: Path) -> str:
    return _stem(f).rsplit("__", 1)[0] if "__" in _stem(f) else re.sub(r"_\d+[A-Za-z0-9_]*$", "", _stem(f))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="dmri-dicom", description="Convert a DICOM folder (dcm2niix) and choose the diffusion "
                                 "series, reverse scan, T1 and field map. The DICOM files are not changed.")
    ap.add_argument("folder")
    ap.add_argument("-o", "--out", required=True, help="new folder for the converted files")
    ap.add_argument("--bids", metavar="DATASET", help="also save the scans in this BIDS dataset (a new or an existing one)")
    ap.add_argument("--subject", default="", help="with --bids: subject ID, for example 01")
    ap.add_argument("--session", default="", help="with --bids: session, for example 01 (optional)")
    a = ap.parse_args(argv)
    if a.bids and not a.subject:
        ap.error("--bids needs --subject")
    try:
        r = import_dicom(a.folder, a.out)
    except DicomError as exc:
        raise SystemExit(f"error: {exc}")
    for e in r["exams"]:
        print(f"\nexam {e['exam']}")
        for s in e["series"]:
            print(f"  {s['series']:>6}  {s['used_as'] or '-':10} {s['volumes']:>4} volumes {s['directions']:>4} directions  {s['name']}")
        for n in e["notes"]:
            print("  note:", n)
        for k, v in e["files"].items():
            print(f"  {k}: {v}")
    if a.bids:
        from .bids import BidsError, save_bids
        ex = [e for e in r["exams"] if e["files"]]
        if len(ex) > 1:
            raise SystemExit("error: the folder holds several exams, so nothing was saved in BIDS. Convert one exam at a time.")
        try:
            b = save_bids(ex[0]["files"], a.bids, a.subject, a.session)
        except BidsError as exc:
            raise SystemExit(f"error: {exc}")
        print(f"\nBIDS: {len(b['files'])} files in {b['root']}")
        for n in b["notes"]:
            print("  note:", n)


if __name__ == "__main__":
    main()
