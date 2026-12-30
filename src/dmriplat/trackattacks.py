"""Open a scan's streamlines in TrackAttacks, and write tractograms in MNI space.

TrackAttacks (Cosenza, Pacella, Corbin, Tourdias and Thiebaut de Schotten, 2026; BCBLab, Bordeaux) is a
separate program that runs in the web browser: tracts are selected by hand with AND, OR and NOT
regions, and figures are saved as scenes. dmriplat contains none of its code. ``dmri-models install
trackattacks`` downloads the authors' release from Zenodo, and dmriplat starts it as a program of its own.

Its atlas, and its sorting into association, commissural and projection fibres, need MNI space.
``to_mni`` moves the streamlines there, point by point: diffusion → T1 (rigid) → template (the inverse
of the nonlinear alignment made when the T1 was processed).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

VERSION = "1.5.7"
URL = f"https://zenodo.org/api/records/24012778/files/TrackAttacks-{VERSION}.zip/content"
SHA256 = "e7209eb9dfb5aae1b6f470147720c5ecbc6eae84fe509b534df0e4c61fc96982"
WHEEL = f"TrackAttacks-{VERSION}/trackattacks-{VERSION}-py3-none-any.whl"

# the 1 mm MNI152 grid of FSL; TrackAttacks knows MNI space by its grid
GRID_SHAPE = (182, 218, 182)
GRID_AFFINE = np.array([[-1.0, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])


class TrackAttacksError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- the program
def program_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "trackattacks" / VERSION


def installed() -> bool:
    return (program_dir() / "trackattacks" / "viewer.html").exists()


def install(source=None, log=print) -> Path:
    """``source``: a downloaded TrackAttacks-1.5.7.zip (otherwise it is downloaded from Zenodo)."""
    if source:
        raw = Path(source).read_bytes()
    else:
        log(f"downloading TrackAttacks {VERSION} from Zenodo (95 MB; most of it is demonstration data, which is not kept)")
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "dmriplat"}), timeout=600) as r:
            raw = r.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("this is not the expected TrackAttacks file (damaged or changed download); nothing was installed")
    d = program_dir()
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z, zipfile.ZipFile(io.BytesIO(z.read(WHEEL))) as w:
        names = [n for n in w.namelist() if n.startswith("trackattacks/") and ".." not in n]
        w.extractall(d, [n for n in names if not n.endswith("viewer.html")])
        w.extract("trackattacks/viewer.html", d)               # last: installed() looks for it
    (d / "NOTICE.txt").write_text(
        f"TrackAttacks {VERSION}, by M. Thiebaut de Schotten and V. Pacella (BCBLab), doi:10.5281/zenodo.24012778.\n"
        "A separate program, unchanged, downloaded from its authors' Zenodo record. The authors' preprint gives the MIT\n"
        "licence, the Zenodo record CC BY 4.0.\n", encoding="utf-8")
    log(f"TrackAttacks {VERSION} installed")
    return d


_running: dict = {}
_lock = threading.Lock()


def running() -> dict | None:
    """What the TrackAttacks window started by dmriplat shows, or None."""
    p = _running.get("process")
    return dict(_running["info"]) if p is not None and p.poll() is None else None


def stop() -> None:
    p = _running.pop("process", None)
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def start(tractogram, reference, open_browser: bool = True, wait: float = 60.0) -> dict:
    """Start TrackAttacks on two files. One window at a time: an earlier one is closed."""
    if not installed():
        raise TrackAttacksError("TrackAttacks is not installed (Models tab, or: dmri-models install trackattacks)")
    with _lock:
        stop()
        env = {**os.environ, "PYTHONPATH": str(program_dir()), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        args = [sys.executable, "-m", "trackattacks", str(tractogram), "-a", str(reference)] + ([] if open_browser else ["--no-browser"])
        kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        p = subprocess.Popen(args, env=env, cwd=str(program_dir()), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **kw)
        found, lines = threading.Event(), []

        def read():                                 # to the end: a full pipe would block the program
            for ln in p.stdout:
                if len(lines) < 200:
                    lines.append(ln.rstrip())
                m = re.search(r"http://127\.0\.0\.1:\d+/\S*", ln)
                if m and "url" not in state:
                    state["url"] = m[0]
                    found.set()
            found.set()
        state: dict = {}
        threading.Thread(target=read, daemon=True).start()
        found.wait(wait)
        if "url" not in state:
            p.kill()
            raise TrackAttacksError("TrackAttacks did not start: " + " ".join(lines[-4:])[-600:])
        info = {"url": state["url"], "tractogram": str(tractogram), "reference": str(reference)}
        _running.update(process=p, info=info)
        return dict(info)


atexit.register(stop)


# ----------------------------------------------------------------------------- MNI space
def _newer(a: Path, *b) -> bool:
    return a.exists() and all(a.stat().st_mtime >= Path(x).stat().st_mtime for x in b)


def points_to_mni(points: np.ndarray, warp, T1_to_dwi: np.ndarray, chunk: int = 1_000_000) -> np.ndarray:
    """Diffusion-space world points (n, 3) → MNI world points."""
    Ti = np.linalg.inv(T1_to_dwi)
    out = np.empty((len(points), 3), np.float32)
    for s in range(0, len(points), chunk):
        p = np.asarray(points[s:s + chunk], float)
        out[s:s + chunk] = warp.inverse_points(p @ Ti[:3, :3].T + Ti[:3, 3])
    return out


def to_mni(out_dir, tractogram, log=print) -> dict:
    """MNI/<tractogram>_space-MNI152.tck (same streamlines, same order) and MNI/T1w_space-MNI152_1mm.nii.gz,
    the person's own T1 on the MNI grid. Files that are up to date are kept."""
    import nibabel as nib
    from .export import SPACE, t1_route
    from .t1seg import load_warp
    out, src = Path(out_dir), Path(tractogram)
    route = t1_route(out)
    if route is None:
        raise TrackAttacksError("MNI space needs the scan's T1: this scan has no T1 alignment to the template. "
                                "Process it with a T1 (the network step), or open the streamlines in the scan's own space")
    d = out / "MNI"
    tag = "" if src.parent.name in ("CONNECTOME", "TRACTOGRAPHY") else src.parent.name + "_"
    dst, ref, js = d / f"{tag}{src.stem}_space-MNI152.tck", d / "T1w_space-MNI152_1mm.nii.gz", d / f"{tag}{src.stem}_space-MNI152.json"
    wf, tf = route / "T1w_template_warp.npz", route / "T1w_to_dwi_world.txt"
    if _newer(dst, src, wf, tf) and _newer(ref, wf) and js.exists():
        return {**json.loads(js.read_text(encoding="utf-8")), "tractogram": str(dst), "reference": str(ref)}   # the workspace may have moved
    t0 = time.time()
    log(f"moving {src.name} to MNI space")
    d.mkdir(exist_ok=True)
    warp, T = load_warp(wf), np.loadtxt(tf)
    from nibabel.streamlines import Tractogram
    s = nib.streamlines.load(str(src)).streamlines
    if not len(s):
        raise TrackAttacksError(f"{src.name} holds no streamlines")
    new = s.copy()                                          # same order and points per streamline
    old = new.get_data()
    new._data = points_to_mni(old, warp, T)
    k = max(1, len(old) // 20000)                           # there and back again, on a sample of the points
    back = warp.map_points(new._data[::k]) @ T[:3, :3].T + T[:3, 3]
    err = np.linalg.norm(back - old[::k], axis=1)
    if not _newer(ref, wf):
        t1 = route / "T1w_n4.nii.gz"
        if t1.exists():
            im = nib.load(str(t1))
            v = warp.sample(np.asarray(im.dataobj, np.float32), im.affine, GRID_SHAPE, GRID_AFFINE)
        else:
            from .export import _template_on_grid
            v = _template_on_grid(GRID_SHAPE, GRID_AFFINE)
            if v is None:
                raise TrackAttacksError("no T1 image on the MNI grid could be made")
        img = nib.Nifti1Image(np.asarray(v, np.float32), GRID_AFFINE)
        img.set_qform(GRID_AFFINE, code=4)
        img.set_sform(GRID_AFFINE, code=4)
        nib.save(img, str(ref))
    tmp = d / ("tmp_" + dst.name)
    nib.streamlines.save(Tractogram(new, affine_to_rasmm=np.eye(4)), str(tmp))
    os.replace(tmp, dst)
    reg = {}
    try:
        g = json.loads((route / "t1.json").read_text(encoding="utf-8")).get("registration") or {}
        reg = g.get("pass2") or g.get("pass1") or {}
    except (OSError, ValueError):
        pass
    warn = []
    if reg and not reg.get("method"):
        warn.append("this scan was aligned to MNI by dmriplat 0.34 or older, with a weaker method: process it again for a better alignment")
    if np.percentile(err, 99) > 1:
        warn.append(f"the alignment could not be inverted well everywhere (99 % of the points within {np.percentile(err, 99):.1f} mm)")
    r = {"tractogram": str(dst), "reference": str(ref), "source": str(src), "space": SPACE, "streamlines": len(s),
         "round_trip_mm": {"median": round(float(np.median(err)), 3), "p99": round(float(np.percentile(err, 99)), 3)},
         "template_correlation": reg.get("nonlinear_correlation"), "warnings": warn, "seconds": round(time.time() - t0, 1),
         "note": "For looking, for atlases and for comparing positions between people. Lengths change with the shape of the head: "
                 "measure lengths, volumes and map averages in the scan's own space."}
    js.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    for w in warn:
        log(f"[WARNING] {w}")
    log(f"  {len(s):,} streamlines, {r['seconds']:.0f} s: {dst}")
    return r


def open_scan(out_dir, tractogram, fa, space: str = "mni", open_browser: bool = True, log=print) -> dict:
    """Open one tractogram of a scan, in MNI space or in its own (on the FA map)."""
    if not installed():
        raise TrackAttacksError("TrackAttacks is not installed (Models tab, or: dmri-models install trackattacks)")
    if space == "mni":
        m = to_mni(out_dir, tractogram, log=log)
        return {**start(m["tractogram"], m["reference"], open_browser), "space": "mni", "warnings": m["warnings"]}
    if not fa:
        raise TrackAttacksError("the scan's FA map is missing")
    return {**start(tractogram, fa, open_browser), "space": "own", "warnings": []}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-trackattacks", description="Open a scan's streamlines in TrackAttacks, a separate viewer for "
                                "selecting tracts by hand (dmri-models install trackattacks), or write them in MNI space.")
    p.add_argument("scan", help="the scan's output folder (with pipeline.json)")
    p.add_argument("--tractogram", help="a .tck file (default: the connectome's tractogram, or the whole-brain one)")
    p.add_argument("--space", choices=("mni", "own"), default="mni", help="mni needs a scan processed with a T1 (default); own: on the FA map")
    p.add_argument("--convert-only", action="store_true", help="write the MNI tractogram and stop")
    a = p.parse_args(argv)
    from .export import scan_maps
    from .fibre_clusters import find_tractogram
    out = Path(a.scan)
    try:
        tck = Path(a.tractogram) if a.tractogram else find_tractogram(out)
        if tck is None or not tck.exists():
            raise TrackAttacksError("no tractogram found: tick whole-brain tracking or the connectome, or give --tractogram")
        if a.convert_only:
            to_mni(out, tck)
            return 0
        r = open_scan(out, tck, scan_maps(out).get("FA"), a.space)
        print(f"TrackAttacks: {r['url']}\nKeep this window open; press Ctrl-C to stop.")
        _running["process"].wait()
    except KeyboardInterrupt:
        stop()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
