"""Download open data: OpenNeuro (BIDS) and the Fiber Data Hub (brain.labsolver.org).

* OpenNeuro: files are read from the dataset's public S3 bucket (no account, no extra
  client). Only the chosen subjects and datatypes are downloaded, together with the
  top-level files that BIDS sidecars inherit from (``dwi.json``, ``dataset_description.json``,
  ``participants.tsv``…). Files already present with the right size are skipped.
* Fiber Data Hub: data are GitHub release assets, ``github.com/<group>/<repo>/releases/
  download/<dataset>/<file>``, and the hub's index (``qc_compact.tsv`` in
  github.com/frankyeh/Brain-Data) lists every file, so no GitHub API call is needed.
  ``.sz`` files (DSI Studio source: DWI and b-table, usually already preprocessed) are
  converted to NIfTI + bval/bvec + json; ``.fz`` files (fibre/ODF results) to one NIfTI per
  scalar map.

The ``.sz``/``.fz`` reader was written from the file contents: gzip-compressed MATLAB 4
records. ``dimension``, ``voxel_size``, ``b_table`` (4 × N: b, gx, gy, gz), an optional
``mask``, and ``image<k>``. Images are either full volumes, or uint8 values for the mask voxels
with ``image<k>.slope``/``.inter``. Volumes are in DSI Studio's LPS voxel order and the b-table
is given in those voxel axes. This was checked on AOMIC-PIOP2 sub-0001 against the raw
OpenNeuro NIfTI (image r = 0.94 after the y flip; the b-vectors equal the raw bvecs with gy
negated).
"""

from __future__ import annotations

import gzip
import json
import re
import struct
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

S3 = "https://s3.amazonaws.com/openneuro.org"
FDH_INDEX = "https://raw.githubusercontent.com/frankyeh/Brain-Data/gh-pages/qc_compact.tsv"
_PREC = {0: "<f8", 1: "<f4", 2: "<i4", 3: "<i2", 4: "<u2", 5: "<u1"}


def _get(url: str, timeout: float = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "dmriplat"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download(url: str, dest: Path, size: int | None = None, log=print) -> Path:
    """Download to ``dest`` (via a .part file); skipped when present with the expected size."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dmriplat"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
        if total and done != total:
            raise IOError(f"{url}: got {done} of {total} bytes")
    tmp.replace(dest)
    log(f"  {dest.name} ({done / 1e6:.1f} MB)")
    return dest


# ----------------------------------------------------------------------------- OpenNeuro
def s3_list(prefix: str, delimiter: str | None = None) -> tuple[list, list]:
    """(objects [(key, size)], common prefixes) under ``prefix`` in the OpenNeuro bucket."""
    objs, prefixes, token = [], [], None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_get(S3 + "?" + urllib.parse.urlencode(q)))
        objs += [(c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)) for c in root.findall("s:Contents", ns)]
        prefixes += [c.find("s:Prefix", ns).text for c in root.findall("s:CommonPrefixes", ns)]
        nxt = root.find("s:NextContinuationToken", ns)
        if nxt is None:
            return objs, prefixes
        token = nxt.text


def openneuro_subjects(dataset: str) -> list:
    _, pre = s3_list(f"{dataset}/", "/")
    return sorted(p.split("/")[1] for p in pre if p.split("/")[1].startswith("sub-"))


def fetch_openneuro(dataset: str, out_dir, subjects=None, datatypes=("anat", "dwi", "fmap"), log=print) -> dict:
    """Download a BIDS subset: top-level files plus ``datatypes`` of ``subjects`` (all if None)."""
    out = Path(out_dir) / dataset
    top, _ = s3_list(f"{dataset}/", "/")
    subs = subjects or openneuro_subjects(dataset)
    subs = [s if s.startswith("sub-") else f"sub-{s}" for s in subs]
    keep_top = lambda k: not k.endswith("/") and not k.rsplit("/", 1)[-1].startswith(("task-", ".git"))
    files = [(k, n) for k, n in top if keep_top(k)]
    for s in subs:
        objs, _ = s3_list(f"{dataset}/{s}/")
        files += [(k, n) for k, n in objs if any(f"/{d}/" in k for d in datatypes) or k.count("/") == 2]
    if not files:
        raise ValueError(f"nothing found for {dataset} {subs}")
    log(f"OpenNeuro {dataset}: {len(subs)} subject(s), {len(files)} files, {sum(n for _, n in files) / 1e9:.2f} GB")
    for k, n in files:
        download(f"{S3}/{urllib.parse.quote(k)}", out / k.split("/", 1)[1], n, log=log)
    return {"dir": str(out), "subjects": subs, "files": len(files)}


# ----------------------------------------------------------------------------- Fiber Data Hub
def fdh_index(cache: Path | None = None, refresh: bool = False) -> list:
    """Rows of the hub's index: dicts with source_path (group/repo/dataset), file and QC columns."""
    cache = Path(cache) if cache else Path.home() / ".dmriplat" / "fdh_index.tsv"
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(_get(FDH_INDEX, 120))
    lines = cache.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def fdh_find(dataset: str, rows: list) -> list:
    """Rows of one dataset: by tag (``ds002790``) or full path (``data-openneuro/brain/ds002790``)."""
    return [r for r in rows if r["source_path"] == dataset or r["source_path"].rsplit("/", 1)[-1] == dataset]


def fdh_url(source_path: str, fname: str) -> str:
    group, repo, tag = source_path.split("/", 2)
    return f"https://github.com/{group}/{repo}/releases/download/{tag}/{urllib.parse.quote(fname)}"


def fetch_fdh(dataset: str, out_dir, subjects=None, kinds=("sz",), convert: bool = True, index=None, log=print) -> dict:
    """Download a dataset's files from the Fiber Data Hub (``kinds``: sz and/or fz) and convert them."""
    rows = fdh_find(dataset, index if index is not None else fdh_index())
    if not rows:
        raise ValueError(f"{dataset!r} is not in the Fiber Data Hub index (try --refresh-index)")
    files = []
    for r in rows:
        f = r["file name"]
        names = [f] if Path(f).suffix else [f + ".sz"]       # some rows omit the extension
        for k in kinds:
            for nm in names:
                if k == "sz" and nm.endswith(".sz"):
                    files.append((r["source_path"], nm))
                elif k == "fz":
                    files.append((r["source_path"], re.sub(r"\.sz$", "", nm) + ".gqi.fz"))
    if subjects:
        want = {s if s.startswith("sub-") else f"sub-{s}" for s in subjects}
        files = [x for x in files if x[1].split("_")[0] in want]
    out = Path(out_dir) / rows[0]["source_path"].rsplit("/", 1)[-1]
    log(f"Fiber Data Hub {rows[0]['source_path']}: {len(files)} file(s)")
    done = []
    for sp, nm in files:
        try:
            p = download(fdh_url(sp, nm), out / nm, log=log)
        except Exception as exc:  # e.g. no .fz for this subject
            log(f"  {nm}: not downloaded ({exc})")
            continue
        if convert and nm.endswith(".sz"):
            done.append(sz_to_nifti(p, out / "nifti" / nm[:-3])["dwi"])
        elif convert and nm.endswith(".fz"):
            done += list(fz_to_nifti(p, out / "nifti" / nm[:-3]).values())
        else:
            done.append(str(p))
    return {"dir": str(out), "files": done}


# ----------------------------------------------------------------------------- .sz / .fz
def read_mat4(path) -> dict:
    """Records of a (gzip-compressed) MATLAB 4 file: name → array shaped (cols, rows)."""
    raw = Path(path).read_bytes()
    b = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    out, o = {}, 0
    while o + 20 <= len(b):
        typ, m, n, imag, nl = struct.unpack_from("<5i", b, o)
        if typ < 0 or typ > 9999 or nl <= 0 or m < 0 or n < 0:
            raise ValueError(f"{path}: not a MATLAB 4 record at byte {o}")
        o += 20
        name = b[o:o + nl].rstrip(b"\0").decode("latin-1")
        o += nl
        dt = np.dtype(_PREC[(typ % 100) // 10])
        count = m * n
        a = np.frombuffer(b, dt, count, o).copy()
        o += count * dt.itemsize * (2 if imag else 1)
        out[name] = bytes(a).decode("latin-1") if typ % 10 == 1 else a.reshape(n, m) if count else a
    return out


def _volume(R: dict, key: str, dim, mask):
    """One volume in DSI Studio voxel order (x fastest), as float32 (x, y, z)."""
    a = R[key].ravel()
    nvox = int(np.prod(dim))
    if a.size == nvox:
        v = a.astype(np.float32)
    elif mask is not None and a.size == mask.sum():
        v = np.zeros(nvox, np.float32)
        v[mask] = a
    else:
        return None
    if f"{key}.slope" in R:
        s = float(R[f"{key}.slope"].ravel()[0])
        i = float(R[f"{key}.inter"].ravel()[0]) if f"{key}.inter" in R else 0.0
        v = np.where(v != 0, v * s + i, 0).astype(np.float32) if mask is not None and a.size != nvox else v * s + i
    return v.reshape(tuple(dim[::-1])).transpose(2, 1, 0)


def _affine(R: dict, dim, vs) -> np.ndarray:
    """Voxel → RAS world for the DSI (LPS-ordered) array. With a ``trans`` record (voxel →
    DSI LPS world), its x and y are negated; otherwise the volume is centred on the origin."""
    if "trans" in R and R["trans"].size == 16:
        T = R["trans"].reshape(4, 4) if R["trans"].shape != (4, 4) else R["trans"]
        T = np.asarray(T, float)
        if abs(T[3, 3] - 1) > 1e-6:      # stored column-major
            T = T.T
        return np.diag([-1.0, -1.0, 1.0, 1.0]) @ T
    A = np.diag([-vs[0], -vs[1], vs[2], 1.0])
    A[:3, 3] = -A[:3, :3] @ ((np.asarray(dim) - 1) / 2.0)
    return A


def sz_to_nifti(path, out_prefix) -> dict:
    """``.sz`` (or ``.src.gz``) → ``<prefix>.nii.gz``, ``.bval``, ``.bvec`` (FSL convention) and
    ``.json`` (DSI Studio's methods text). The array is stored in DSI Studio's order (LPS) with
    a matching affine; the b-vectors are mapped voxel axes → world → FSL for that affine."""
    import nibabel as nib
    from .gradients import world_to_fsl
    R = read_mat4(path)
    dim = R["dimension"].ravel().astype(int)
    vs = R["voxel_size"].ravel().astype(float)
    mask = (R["mask"].ravel() > 0) if "mask" in R else None
    keys = sorted((k for k in R if re.fullmatch(r"image\d+", k)), key=lambda k: int(k[5:]))
    data = np.stack([_volume(R, k, dim, mask) for k in keys], -1)
    bt = np.asarray(R["b_table"], float).reshape(-1, 4)
    if len(bt) != data.shape[-1]:
        raise ValueError(f"{path}: {len(bt)} b-table rows for {data.shape[-1]} volumes")
    A = _affine(R, dim, vs)
    g_vox = bt[:, 1:]
    rot = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
    g_world = g_vox @ rot.T
    bvec = world_to_fsl(g_world, A)
    out = Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data.astype(np.float32), A)
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, str(out) + ".nii.gz")
    np.savetxt(str(out) + ".bval", bt[:, :1].T, fmt="%g")
    np.savetxt(str(out) + ".bvec", bvec.T, fmt="%.6f")
    def text(k):
        v = R.get(k, "")
        return v if isinstance(v, str) else bytes(np.asarray(v).ravel().astype(np.uint8)).decode("latin-1").strip("\0 ")
    report = text("report")
    meta = {"Source": Path(path).name, "GeneratedBy": "dmriplat dmri-fetch (from a DSI Studio .sz file)",
            "DSIStudioVersion": int(R["version"].ravel()[0]) if "version" in R else None,
            "DSIStudioReport": report, "DatasetIntro": text("intro"),
            "AlreadyPreprocessed": any(w in report.lower() for w in ("eddy", "corrected", "topup"))}
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"dwi": str(out) + ".nii.gz", "bval": str(out) + ".bval", "bvec": str(out) + ".bvec",
            "json": str(out) + ".json", "volumes": int(data.shape[-1]), "preprocessed": meta["AlreadyPreprocessed"]}


def fz_to_nifti(path, out_prefix) -> dict:
    """``.fz``/``.fib.gz`` → one NIfTI per scalar map (fa, qa, iso, md, …: every record that is one
    value per voxel). Fibre directions and ODFs are not converted."""
    import nibabel as nib
    R = read_mat4(path)
    dim = R["dimension"].ravel().astype(int)
    vs = R["voxel_size"].ravel().astype(float)
    nvox = int(np.prod(dim))
    mask = (R["mask"].ravel() > 0) if "mask" in R and R["mask"].size == nvox else None
    A = _affine(R, dim, vs)
    out = {}
    for k, a in R.items():
        if isinstance(a, str) or k in ("dimension", "voxel_size", "mask", "trans") or "." in k:
            continue
        if re.fullmatch(r"(index|dir|odf)\d*", k) or a.size not in (nvox,) + ((mask.sum(),) if mask is not None else ()):
            continue
        v = _volume(R, k, dim, mask)
        if v is None:
            continue
        p = Path(f"{out_prefix}_{k}.nii.gz")
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(v.astype(np.float32), A), str(p))
        out[k] = str(p)
    return out


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="dmri-fetch", description="Download open diffusion data (OpenNeuro, Fiber Data Hub).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("openneuro", help="BIDS data from openneuro.org")
    o.add_argument("dataset", help="e.g. ds002790")
    o.add_argument("-o", "--out", default=".")
    o.add_argument("--subjects", default="", help="comma list (default: all)")
    o.add_argument("--datatypes", default="anat,dwi,fmap")
    o.add_argument("--list", action="store_true", help="list the subjects and stop")
    f = sub.add_parser("fdh", help="Fiber Data Hub (brain.labsolver.org)")
    f.add_argument("dataset", help="tag (ds002790, hcp-ya…) or group/repo/tag")
    f.add_argument("-o", "--out", default=".")
    f.add_argument("--subjects", default="")
    f.add_argument("--kinds", default="sz", help="sz (DWI + b-table), fz (fibre maps) or sz,fz")
    f.add_argument("--no-convert", action="store_true", help="keep .sz/.fz as downloaded")
    f.add_argument("--list", action="store_true", help="list the dataset's files and stop")
    f.add_argument("--refresh-index", action="store_true")
    c = sub.add_parser("convert", help="convert a .sz / .src.gz / .fz / .fib.gz file to NIfTI")
    c.add_argument("file")
    c.add_argument("-o", "--out", help="output prefix (default: beside the file)")
    a = ap.parse_args(argv)
    subs = [s for s in getattr(a, "subjects", "").split(",") if s] or None
    if a.cmd == "openneuro":
        if a.list:
            print("\n".join(openneuro_subjects(a.dataset)))
            return 0
        r = fetch_openneuro(a.dataset, a.out, subs, tuple(x for x in a.datatypes.split(",") if x))
        print(f"done: {r['dir']}  (add it to the GUI with + Add → Scan folder, or dmri-batch {r['dir']})")
        return 0
    if a.cmd == "fdh":
        idx = fdh_index(refresh=a.refresh_index)
        if a.list:
            rows = fdh_find(a.dataset, idx)
            if not rows:
                print("not found; datasets containing that text:")
                print("\n".join(sorted({r["source_path"] for r in idx if a.dataset.lower() in r["source_path"].lower()})[:50]))
                return 1
            for r in rows:
                print(f"{r['source_path']}\t{r['file name']}\t{r.get('dwi count(b0/dwi)', '')}\tb={r.get('max b-value', '')}")
            return 0
        r = fetch_fdh(a.dataset, a.out, subs, tuple(a.kinds.split(",")), convert=not a.no_convert, index=idx)
        print(f"done: {r['dir']}")
        if any(str(x).endswith(".nii.gz") for x in r["files"]):
            print("The .sz data are usually preprocessed already: dmri-workflow run already-preprocessed <nifti> -o <out>")
        return 0
    p = Path(a.file)
    stem = re.sub(r"(\.src\.gz|\.sz|\.fz|\.fib\.gz)$", "", p.name)
    prefix = a.out or str(p.with_name(stem))
    if p.name.endswith((".fz", ".fib.gz")):
        print("\n".join(fz_to_nifti(p, prefix).values()))
    else:
        print(json.dumps(sz_to_nifti(p, prefix), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
