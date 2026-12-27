"""Save the scans of one person as part of a BIDS dataset (https://bids-specification.readthedocs.io),
so that other programs (QSIPrep, micapipe, …) and OpenNeuro can read them.

    <dataset>/dataset_description.json, README, participants.tsv
    <dataset>/sub-01[/ses-01]/anat/…_T1w.nii.gz
                              dwi/…_dir-AP_dwi.nii.gz (.bval .bvec .json)
                              fmap/…_dir-PA_epi.nii.gz  or  …_phasediff.nii.gz + …_magnitude1.nii.gz

A person can be added to an existing dataset. Existing images are never overwritten; the files given
are only read. Sidecars keep acquisition settings only (dicom.KEEP) and header text is cleared.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from .dicom import copy_clean
from .sidecar import parse_pe_direction, world_label

VERSION = "1.10.0"
README = """This dataset was organised in BIDS format by dmriplat (https://github.com/mohammadhadiaarabi/dmriplat).

Please complete this file: what was studied, who was scanned, ethics approval, and contact.
Before sharing: remove the face from the T1 images and check that no personal data is left.
"""


class BidsError(ValueError):
    """A problem to show to the user as it is."""


def label(text: str, prefix: str) -> str:
    """"sub-01" / "01" / "patient_1" → "01" / "01" / "patient1" (BIDS allows letters and digits only)."""
    t = re.sub(rf"^{prefix}-", "", str(text or "").strip())
    return re.sub(r"[^A-Za-z0-9]", "", t)


def _stem(p: Path) -> Path:
    n = p.name
    return p.with_name(n[:-7] if n.endswith(".nii.gz") else n[:-4] if n.endswith(".nii") else p.stem)


def _beside(p: Path, ext: str) -> Path | None:
    f = _stem(p).with_name(_stem(p).name + ext)
    return f if f.exists() else None


def _meta(p: Path, sidecar=None) -> dict:
    f = Path(sidecar) if sidecar else _beside(p, ".json")
    try:
        d = json.loads(f.read_text(encoding="utf-8")) if f else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _direction(meta: dict, affine) -> str | None:
    """AP, PA, LR, RL … from the phase-encoding direction and the image orientation."""
    try:
        axis, sign = parse_pe_direction(meta["PhaseEncodingDirection"])
    except (KeyError, ValueError):
        return None
    v = np.asarray(affine, float)[:3, axis]
    return world_label(sign * v / np.linalg.norm(v))


def _gradients(p: Path, bval=None, bvec=None):
    a, b = Path(bval) if bval else _beside(p, ".bval"), Path(bvec) if bvec else _beside(p, ".bvec")
    if not (a and b):
        return None
    vals, vecs = np.loadtxt(a, ndmin=1).ravel(), np.loadtxt(b, ndmin=2)
    if vecs.shape[0] != 3 and vecs.shape[1] == 3:       # one direction per line: BIDS wants three rows
        vecs = vecs.T
    if vecs.shape != (3, len(vals)):
        raise BidsError(f"{b.name} and {a.name} do not have the same number of directions.")
    return vals, vecs


def split_id(sid: str) -> tuple[str, str]:
    """"sub-CON01_ses-preop" → ("CON01", "preop"); "patient_1" → ("patient1", "")."""
    m = re.match(r"^(.*?)_?ses-([A-Za-z0-9]+)$", sid)
    return (label(m.group(1), "sub"), m.group(2)) if m else (label(sid, "sub"), "")


def save_bids(scan: dict, root, subject: str, session: str = "", name: str = "", log=print) -> dict:
    """``scan``: dwi (required), reverse, t1, fieldmap, fieldmap_magnitude, and optionally bval, bvec,
    json, pe_dir, readout_time, reverse_pe as in the Add window → {"root", "subject", "session",
    "files", "notes"}."""
    root = Path(root).expanduser().resolve()
    sub, ses = label(subject, "sub"), label(session, "ses")
    if not sub:
        raise BidsError("BIDS needs a subject ID with letters or digits, for example sub-01.")
    if session and not ses:
        raise BidsError("The session needs letters or digits, for example 01.")
    if root.exists() and not root.is_dir():
        raise BidsError("The BIDS dataset must be a folder.")
    if root.is_dir() and any(p for p in root.iterdir() if not p.name.startswith(".")) and not (root / "dataset_description.json").exists():
        raise BidsError(f"{root} has other files in it and is not a BIDS dataset. Choose an empty folder, a new folder, "
                        "or an existing BIDS dataset.")
    if re.search(r"derivative", str(_description(root).get("DatasetType", "raw"))):
        raise BidsError("This BIDS dataset holds results (derivatives), not scans. Choose another folder.")
    others = {p.name.startswith("ses-") for p in (root / f"sub-{sub}").glob("*") if p.is_dir()}
    if others and (bool(ses) not in others):
        raise BidsError(f"sub-{sub} is already in this dataset " + ("without a session. Leave the session empty, or use another ID."
                        if ses else "with sessions. Give a session, for example 02."))

    dwi = Path(scan["dwi"])
    pre = f"sub-{sub}" + (f"_ses-{ses}" if ses else "")
    folder = Path(f"sub-{sub}") / (f"ses-{ses}" if ses else "")
    notes, plan = [], []                                 # plan: (source, folder, name end, sidecar, gradients)
    aff = nib.load(str(dwi)).affine
    meta = _meta(dwi, scan.get("json"))
    if scan.get("pe_dir"):
        meta["PhaseEncodingDirection"] = str(scan["pe_dir"])
    if scan.get("readout_time"):
        meta["TotalReadoutTime"] = float(scan["readout_time"])
    grads = _gradients(dwi, scan.get("bval"), scan.get("bvec"))
    if grads is None:
        raise BidsError("The diffusion series has no .bval and .bvec files.")
    d = _direction(meta, aff)
    end = f"_dir-{d}_dwi" if d else "_dwi"
    plan.append((dwi, "dwi", end, meta, grads))
    intended = (Path(f"ses-{ses}" if ses else "") / "dwi" / f"{pre}{end}.nii.gz").as_posix()
    if not d:
        notes.append("The phase-encoding direction is not known, so it is missing in the BIDS files too. Some programs need it.")

    if scan.get("reverse"):
        rev = Path(scan["reverse"])
        m = _meta(rev)
        if scan.get("reverse_pe"):
            m["PhaseEncodingDirection"] = str(scan["reverse_pe"])
        m.setdefault("TotalReadoutTime", meta.get("TotalReadoutTime"))
        m = {k: v for k, v in m.items() if v is not None}
        g, r = _gradients(rev), _direction(m, nib.load(str(rev)).affine)
        if g is not None and (g[0] > 50).any():          # a full diffusion series: beside the main one
            plan.append((rev, "dwi", f"_dir-{r}_dwi" if r and r != d else "_acq-reverse_dwi", m, g))
        elif r and "TotalReadoutTime" in m:
            plan.append((rev, "fmap", f"_dir-{r}_epi", {**m, "IntendedFor": intended}, None))
        else:
            notes.append("The reverse scan is not in the BIDS dataset: BIDS needs its phase-encoding direction and readout time.")
    if scan.get("fieldmap"):
        fm = Path(scan["fieldmap"])
        m = _meta(fm)
        mag = Path(scan["fieldmap_magnitude"]) if scan.get("fieldmap_magnitude") else None
        if mag and "EchoTime1" in m and "EchoTime2" in m:
            plan += [(fm, "fmap", "_phasediff", {**m, "IntendedFor": intended}, None), (mag, "fmap", "_magnitude1", {**_meta(mag), "IntendedFor": intended}, None)]
        elif mag and m.get("Units"):
            plan += [(fm, "fmap", "_fieldmap", {**m, "IntendedFor": intended}, None), (mag, "fmap", "_magnitude", {**_meta(mag), "IntendedFor": intended}, None)]
        else:
            notes.append("The field map is not in the BIDS dataset: BIDS needs its magnitude image and its two echo times (or its units).")
    if scan.get("t1"):
        plan.append((Path(scan["t1"]), "anat", "_T1w",
                     {k: v for k, v in _meta(Path(scan["t1"])).items() if "ReadoutTime" not in k}, None))

    exist = [f"{pre}{e}" for _, k, e, *_ in plan if list((root / folder / k).glob(f"{pre}{e}.nii*"))]
    # another run of the same person under a slightly different name must not be mixed in silently
    if exist or list((root / folder / "dwi").glob("*.nii*")):
        raise BidsError(f"{pre} is already in this BIDS dataset. Nothing was changed. Use another subject ID"
                        + (" or session." if ses else ", or a session for a second visit."))
    new = not root.exists()
    root.mkdir(parents=True, exist_ok=True)
    files = []
    try:                                                 # complete first, then moved into place
        with tempfile.TemporaryDirectory(prefix=".writing_", dir=root, ignore_cleanup_errors=True) as tmp:
            for src, kind, e, m, g in plan:
                log(f"writing {pre}{e}")
                f = Path(tmp) / folder / kind / f"{pre}{e}.nii.gz"
                extra = {k: m[k] for k in ("IntendedFor", "PhaseEncodingDirectionSource", "TotalReadoutTimeSource") if k in m}
                copy_clean(src, f, m, extra)
                if g is not None:
                    np.savetxt(f.with_name(f"{pre}{e}.bval"), g[0][None], fmt="%g")
                    np.savetxt(f.with_name(f"{pre}{e}.bvec"), g[1], fmt="%.6g")
            for f in sorted((Path(tmp) / folder).rglob("*")):
                if f.is_file():
                    to = root / f.relative_to(tmp)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(to))
                    files.append(str(to))
        _dataset_files(root, sub, name)
    except BaseException:
        if new and not files:
            shutil.rmtree(root, ignore_errors=True)
        raise
    return {"root": str(root), "subject": f"sub-{sub}", "session": f"ses-{ses}" if ses else "", "files": files, "notes": notes}


def _description(root: Path) -> dict:
    try:
        d = json.loads((root / "dataset_description.json").read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _dataset_files(root: Path, sub: str, name: str) -> None:
    f = root / "dataset_description.json"
    if not f.exists():
        from . import __version__
        f.write_text(json.dumps({"Name": name or root.name, "BIDSVersion": VERSION, "DatasetType": "raw", "Authors": [],
                                 "GeneratedBy": [{"Name": "dmriplat", "Version": __version__}]}, indent=2) + "\n", encoding="utf-8")
    if not list(root.glob("README*")):
        (root / "README").write_text(README, encoding="utf-8")
    p, sid = root / "participants.tsv", f"sub-{sub}"
    if not p.exists():
        p.write_text(f"participant_id\n{sid}\n", encoding="utf-8")
        return
    text = p.read_text(encoding="utf-8-sig")
    rows = text.splitlines()
    head = rows[0].split("\t") if rows else ["participant_id"]
    if "participant_id" in head:
        k = head.index("participant_id")
        if not any(r.split("\t")[k] == sid for r in rows[1:] if len(r.split("\t")) > k):
            with p.open("a", encoding="utf-8", newline="") as out:
                out.write(("" if text.endswith("\n") else "\n") + "\t".join(sid if i == k else "n/a" for i in range(len(head))) + "\n")
