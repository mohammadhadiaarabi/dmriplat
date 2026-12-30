"""dmri-gui: a local web application that brings every dmriplat stage together.

    dmri-gui [--workspace DIR] [--port 8765] [--host 127.0.0.1]

Standard-library HTTP server + single-page front-end (static/index.html) with NiiVue
(BSD-2-Clause) for viewing images, label maps, tractograms and connectomes. Subjects and
jobs live in the workspace folder (workspace.json, jobs/). Jobs run the command-line
pipeline (`python -m dmriplat.pipeline …`) as subprocesses, one at a time, with logs streamed
to the browser. The server listens on 127.0.0.1 by default and serves files only from the
workspace and the subjects' output folders.
"""

from __future__ import annotations

from .._subproc import NO_WINDOW
import argparse
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

STATIC = Path(__file__).parent / "static"
NIIVUE_VERSION = "0.69.0"
NIIVUE_TGZ = f"https://registry.npmjs.org/@niivue/niivue/-/niivue-{NIIVUE_VERSION}.tgz"
NIIVUE_CDN = f"https://unpkg.com/@niivue/niivue@{NIIVUE_VERSION}/dist/niivue.umd.js"
NII = (".nii", ".nii.gz")


def models_root() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models"))


def ensure_niivue(log=print) -> Path | None:
    """Local copy of NiiVue's UMD build (downloaded once from npm); None → the page uses the CDN."""
    d = models_root() / "gui"
    js = d / "niivue.umd.js"
    if js.exists():
        return js
    try:
        import io
        import tarfile
        d.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(NIIVUE_TGZ, timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            js.write_bytes(tf.extractfile("package/dist/niivue.umd.js").read())
        (d / "NIIVUE_LICENSE.txt").write_text("NiiVue (https://github.com/niivue/niivue), BSD-2-Clause licence.\n", encoding="utf-8")
        log(f"NiiVue {NIIVUE_VERSION} saved to {js}")
        return js
    except Exception as exc:  # offline: the page falls back to the CDN
        log(f"(NiiVue not downloaded: {exc}; the browser will load it from {NIIVUE_CDN})")
        return None


# ----------------------------------------------------------------------------- workspace
class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(exist_ok=True)
        self.file = self.root / "workspace.json"
        self.lock = threading.RLock()
        if not self.file.exists():
            self._write({"subjects": {}, "jobs": {}})

    def _read(self) -> dict:
        return json.loads(self.file.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.file)

    def get(self) -> dict:
        with self.lock:
            return self._read()

    def update(self, fn):
        with self.lock:
            d = self._read()
            fn(d)
            self._write(d)
            return d

    def subject(self, sid: str) -> dict:
        s = self.get()["subjects"].get(sid)
        if s is None:
            raise KeyError(sid)
        return s

    def out_dir(self, sid: str) -> Path:
        s = self.subject(sid)
        return Path(s.get("out") or self.root / "subjects" / sid)


def _sidecar(p: Path) -> dict:
    j = p.with_name(p.name[:-7] + ".json") if p.name.endswith(".nii.gz") else p.with_suffix(".json")
    try:
        return json.loads(j.read_text(encoding="utf-8"))
    except Exception:
        return {}


def autodetect(folder: Path) -> dict:
    """Find DWI (+ bval/bvec/json), reverse-PE b0 and T1 in a folder (BIDS or not).

    The reverse scan is chosen by its sidecar when possible: phase-encoded along the DWI's axis
    with the opposite sign, preferring one whose IntendedFor names the DWI and names mentioning
    "dwi" (BIDS fmap/…_dir-PA_epi); otherwise by name (PA, rev, blip, topup)."""
    files = [p for p in folder.rglob("*") if p.is_file() and p.name.endswith(NII)]
    found: dict = {}

    def stem(p):
        return p.name[:-7] if p.name.endswith(".nii.gz") else p.name[:-4]
    dwis = [p for p in files if (p.parent / (stem(p) + ".bval")).exists()]
    multi = []
    for p in dwis:
        try:
            b = np.loadtxt(p.parent / (stem(p) + ".bval")).ravel()
            multi.append((int((b > 50).sum()), p))
        except Exception:
            pass
    multi.sort(reverse=True)
    if multi:
        found["dwi"] = str(multi[0][1])
    dwi_pe = _sidecar(multi[0][1]).get("PhaseEncodingDirection") if multi else None
    cands = []
    for p in files:
        if str(p) == found.get("dwi") or re.search(r"T1w|t1|mprage|mp2rage", p.name, re.I):
            continue
        is_b0_series = any(q is p for n, q in multi[1:] if n == 0)
        sc = _sidecar(p)
        pe = sc.get("PhaseEncodingDirection")
        score = 0
        if dwi_pe and pe and pe[0] == dwi_pe[0] and (pe.endswith("-") != dwi_pe.endswith("-")):
            score += 4                                          # opposite phase encoding, same axis
        elif dwi_pe and pe and pe == dwi_pe:
            continue                                            # same phase encoding: not a reverse scan
        # another axis: a wrong sidecar is possible (ds001226), so keep it on name evidence alone
        intended = sc.get("IntendedFor") or []
        intended = [intended] if isinstance(intended, str) else intended
        if found.get("dwi") and any(Path(found["dwi"]).name in str(x) for x in intended):
            score += 3
        if re.search(r"dwi", p.name, re.I):
            score += 1
        if is_b0_series:
            score += 2
        if re.search(r"(acq-PA|dir-PA|_PA_|rev|blip|topup)", p.name, re.I):
            score += 1
        if score > 0:
            cands.append((score, p))
    if cands:
        found["reverse"] = str(max(cands, key=lambda t: t[0])[1])
    t1 = [p for p in files if re.search(r"T1w|t1|mprage|mp2rage", p.name, re.I) and str(p) not in found.values()]
    if t1:
        t1.sort(key=lambda p: (not re.search(r"T1w", p.name), len(p.name)))
        found["t1"] = str(t1[0])
    return found


# ----------------------------------------------------------------------------- jobs
STEP_RE = re.compile(r"^── (.+?)(?:\s+\[\d\d:\d\d:\d\d\])?$")   # stage line, optional time stamp


def fetch_and_add(ws, req: dict, status_path: Path) -> None:
    """Download open data (OpenNeuro or Fiber Data Hub) into the workspace and add the subjects
    found; progress in ``status_path`` (polled by the GUI)."""
    import threading
    from ..batch import discover
    from .. import fetch as F
    lines = []

    def log(m):
        lines.append(str(m))
        status_path.write_text(json.dumps({"running": True, "log": lines[-200:]}), encoding="utf-8")

    def work():
        try:
            dest = ws.root / "data"
            subs = [s.strip() for s in str(req.get("subjects", "")).split(",") if s.strip()] or None
            ds = str(req["dataset"]).strip()
            if req.get("source") == "fdh":
                r = F.fetch_fdh(ds, dest, subs, tuple(req.get("kinds", "sz").split(",")), log=log)
                top, note = Path(r["dir"]) / "nifti", "Fiber Data Hub (usually preprocessed already: use the already-preprocessed workflow)"
            else:
                if not subs:
                    raise ValueError("give the subjects to download (OpenNeuro datasets can be large)")
                r = F.fetch_openneuro(ds, dest, subs, tuple(req.get("datatypes", "anat,dwi,fmap").split(",")), log=log)
                top, note = Path(r["dir"]), f"OpenNeuro {ds}"
            added = []
            for s in discover(top):
                rec = {"id": s.id, "dwi": str(s.dwi), "notes": ". ".join([note, *s.notes])}
                for k, attr in (("t1", "t1"), ("reverse", "reverse"), ("bval", "bval"), ("bvec", "bvec"),
                                ("fieldmap", "fieldmap"), ("fieldmap_magnitude", "magnitude")):
                    if getattr(s, attr):
                        rec[k] = str(getattr(s, attr))
                ws.update(lambda d, rec=rec: d["subjects"].__setitem__(rec["id"], rec))
                added.append(s.id)
            log(f"added {len(added)} subject(s): {', '.join(added)}")
            status_path.write_text(json.dumps({"running": False, "ok": True, "added": added, "log": lines[-200:]}), encoding="utf-8")
        except Exception as exc:  # reported to the GUI
            lines.append(f"error: {exc}")
            status_path.write_text(json.dumps({"running": False, "ok": False, "log": lines[-200:]}), encoding="utf-8")
    status_path.write_text(json.dumps({"running": True, "log": ["starting…"]}), encoding="utf-8")
    threading.Thread(target=work, daemon=True).start()


def free_subject_id(ws) -> str:
    """sub-01, sub-02 …: the first one not in the workspace (a patient's name is never proposed)."""
    have, n = set(ws.get()["subjects"]), 1
    while f"sub-{n:02d}" in have:
        n += 1
    return f"sub-{n:02d}"


def convert_dicom(ws, folder: str, sid: str) -> None:
    """Convert a DICOM folder into <workspace>/dicom/<subject> in a thread; the state is polled by
    the GUI (GET /api/dicom). Nothing is added to the workspace until the user presses Save."""
    from ..dicom import DicomError, import_dicom
    sid = re.sub(r"[^A-Za-z0-9_.-]", "_", sid or "").strip(".") or free_subject_id(ws)
    state = ws.dicom = {"running": True, "id": sid, "log": []}

    def work():
        try:
            r = import_dicom(folder, ws.root / "dicom" / sid, log=lambda m: state["log"].append(str(m)))
            state.update(ok=True, **r)
        except DicomError as exc:
            state.update(ok=False, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - shown in the GUI
            state.update(ok=False, error=f"The conversion failed ({type(exc).__name__}: {exc}).")
        state["running"] = False
    threading.Thread(target=work, daemon=True).start()


def run_export(ws, req: dict, status_path: Path) -> None:
    """Export the study for analysis elsewhere (dmriplat.export) in a thread; progress in
    ``status_path`` (polled by the GUI)."""
    from ..export import export_study
    lines = []

    def log(m):
        lines.append(str(m))
        status_path.write_text(json.dumps({"running": True, "log": lines[-300:]}), encoding="utf-8")

    def work():
        try:
            res = float(req.get("res") or 2)
            s = export_study(ws, None, req.get("sample") or "analysis", res if res in (1.0, 2.0) else 2.0,
                             req.get("maps") or None, bool(req.get("do_maps", True)), bool(req.get("do_tables", True)), log=log)
            status_path.write_text(json.dumps({"running": False, "ok": True, "summary": s, "log": lines[-300:]}), encoding="utf-8")
        except Exception as exc:  # reported to the GUI
            lines.append(f"error: {exc}")
            status_path.write_text(json.dumps({"running": False, "ok": False, "log": lines[-300:]}), encoding="utf-8")
    status_path.write_text(json.dumps({"running": True, "log": ["starting…"]}), encoding="utf-8")
    threading.Thread(target=work, daemon=True).start()


def preprocessed_series(out_dir):
    """(dwi, bval, bvec) of a scan's preprocessed series, or None."""
    for f in sorted(Path(out_dir).glob("PREPROCESSED/*_preproc.nii.gz")):
        stem = str(f)[: -len(".nii.gz")]
        if Path(stem + ".bval").exists() and Path(stem + ".bvec").exists():
            return str(f), stem + ".bval", stem + ".bvec"
    return None


def workflow_args(s: dict, opt: dict, out: Path) -> list:
    """A job whose options carry a workflow (modules): written to the output folder and run with
    dmri-workflow (which resumes unchanged steps)."""
    from ..workflow import dump_workflow
    wf = opt["workflow"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "workflow_request.toml"
    path.write_text(dump_workflow({"name": wf.get("name", "workflow"), "description": wf.get("description", ""),
                                   "steps": [{"module": st["module"], "params": st.get("params", {})}
                                             for st in wf.get("steps", []) if st.get("enabled", True)]}), encoding="utf-8")
    keys = (("reverse", "--reverse"), ("t1", "--t1"), ("bval", "--bval"), ("bvec", "--bvec"), ("json", "--json"),
            ("pe_dir", "--pe-dir"), ("readout_time", "--readout-time"), ("reverse_pe", "--reverse-pe"),
            ("fieldmap", "--fieldmap"), ("fieldmap_magnitude", "--fieldmap-magnitude"), ("freesurfer", "--freesurfer-dir"))
    dwi = s["dwi"]
    if opt.get("input") == "preprocessed" or opt.get("skip_preproc"):   # analysis only: the scan's own preprocessed series
        pre = preprocessed_series(out)
        if pre is None:
            raise ValueError("no preprocessed series in " + str(out))
        dwi, bval, bvec = pre
        s = {**{k: s[k] for k in ("t1", "freesurfer") if s.get(k)}, "bval": bval, "bvec": bvec}
    a = [sys.executable, "-u", "-m", "dmriplat.workflow.cli", "run", str(path), dwi, "-o", str(out)]
    for k, flag in keys:
        if s.get(k):
            a += [flag, str(s[k])]
    if opt.get("device") in ("cpu", "mps", "cuda", "torch-cpu"):
        a += ["--device", opt["device"]]
    if str(opt.get("threads", "")).isdigit() and int(opt["threads"]) > 0:
        a += ["--threads", str(int(opt["threads"]))]
    return a


def pipeline_args(s: dict, opt: dict, out: Path) -> list:
    if opt.get("skip_preproc") and not opt.get("workflow"):     # analysis only, on the existing preprocessing
        from ..workflow.presets import analysis_from_options
        opt = {**opt, "workflow": analysis_from_options(opt), "input": "preprocessed"}
    if opt.get("workflow"):
        return workflow_args(s, opt, out)
    a = [sys.executable, "-u", "-m", "dmriplat.pipeline", s["dwi"], "-o", str(out)]
    for k in ("reverse", "t1", "bval", "bvec"):
        if s.get(k):
            a += [f"--{k}", s[k]]
    if s.get("json"):
        a += ["--json", s["json"]]
    if s.get("pe_dir"):
        a += ["--pe-dir", s["pe_dir"]]
    if s.get("readout_time"):
        a += ["--readout-time", str(s["readout_time"])]
    if s.get("reverse_pe"):
        a += ["--reverse-pe", s["reverse_pe"]]
    if s.get("fieldmap") and not s.get("reverse"):
        a += ["--fieldmap", s["fieldmap"]] + (["--fieldmap-magnitude", s["fieldmap_magnitude"]]
                                              if s.get("fieldmap_magnitude") else [])
    if not opt.get("denoise", True):
        a.append("--no-denoise")
    a += ["--degibbs", opt.get("degibbs", "auto")]
    if opt.get("bias"):
        a.append("--bias")
    a += ["--ec-model", opt.get("ec_model", "linear"), "--eddy-iterations", str(opt.get("eddy_iterations", 5))]
    recon = [r for r in ("csd", "gqi") if opt.get(r)]
    if recon:
        a += ["--recon", ",".join(recon)]
    if opt.get("track"):
        a += ["--track", str(int(opt["track"]))]
    if opt.get("tractseg"):
        a.append("--tractseg")
    if opt.get("tractometry"):
        a.append("--tractometry")
    if opt.get("markov") or opt.get("markov_connectome"):
        a.append("--markov")
        if opt.get("markov_connectome") and opt.get("connectome"):
            a += ["--markov-connectome", opt.get("connectome_atlases", "schaefer-100-7").split(",")[0]]
    if opt.get("cerebellum") and s.get("t1"):
        a.append("--cerebellum")
    if opt.get("regions"):
        a.append("--regions")
    if opt.get("clusters"):
        a.append("--clusters")
    if opt.get("autotrack"):
        a.append("--autotrack")
        if opt.get("autotrack_tracts"):
            a += ["--autotrack-tracts", opt["autotrack_tracts"]]
    if opt.get("connectome"):
        a += ["--connectome", "--connectome-atlases", opt.get("connectome_atlases", "schaefer-100-7,schaefer-400-7"),
              "--connectome-streamlines", str(int(opt.get("connectome_streamlines", 100000)))]
        if opt.get("surface_cortex"):
            a += ["--cortex-source", "auto"]
        elif opt.get("t1_guided"):
            a += ["--cortex-source", "t1"]
        if s.get("freesurfer"):
            a += ["--freesurfer-dir", s["freesurfer"]]
    micro = [m for m in ("dti", "dki", "fwdti", "noddi") if opt.get("micro_" + m)]
    if micro:
        a += ["--micro", ",".join(micro)]
        if "dki" in micro and opt.get("dki_repair") is False:
            a.append("--no-dki-repair")
    if opt.get("fix_gradients"):
        a.append("--fix-gradients")
    if opt.get("device") in ("cpu", "mps", "cuda", "torch-cpu"):
        a += ["--device", opt["device"]]
    if str(opt.get("threads", "")).isdigit() and int(opt["threads"]) > 0:
        a += ["--threads", str(int(opt["threads"]))]
    return a


class JobRunner(threading.Thread):
    """Runs queued jobs, several at a time: as many as the computer's cores and memory allow
    (the plan of dmri-batch), each with its share of the cores. DMRIPLAT_GUI_JOBS overrides."""

    def __init__(self, ws: Workspace, max_jobs: int | None = None):
        super().__init__(daemon=True)
        from ..batch import plan_jobs
        self.ws = ws
        env = os.environ.get("DMRIPLAT_GUI_JOBS", "").strip()
        # planned as if AutoTrack were on (the most memory a run can need)
        jobs, threads, _ = plan_jobs(max_jobs or (int(env) if env.isdigit() else "auto"), None, extra=["--autotrack"])
        self.max_jobs, self.threads = jobs, threads
        from ..batch import run_memory_gb
        self.need_gb = run_memory_gb(["--autotrack"], threads)
        self.procs = {}             # job id → Popen
        self.active = set()         # job ids being started or running
        self.lock = threading.Lock()
        self.cancel_requested = set()

    @property
    def current(self):              # one running job id (kept for older callers)
        return next(iter(self.active), None)

    def run(self):
        while True:
            jobs = self.ws.get()["jobs"]
            queued = sorted((j for j in jobs.values() if j["status"] == "queued" and j["id"] not in self.active),
                            key=lambda j: j["created"])
            with self.lock:
                free = self.max_jobs - len(self.active)
                start = queued[:max(0, free)]
                if start and self.active:          # memory guard: start only what fits now
                    from ..accel import available_memory_gb
                    fit = int(available_memory_gb() // self.need_gb)
                    start = start[:max(0, fit)]
                self.active.update(j["id"] for j in start)
            for j in start:
                threading.Thread(target=self._run_job, args=(j,), daemon=True).start()
            time.sleep(1.0)

    def _set(self, jid, **kw):
        self.ws.update(lambda d: d["jobs"][jid].update(kw))

    def _run_job(self, job):
        jid = job["id"]
        log = self.ws.root / "jobs" / f"{jid}.log"
        self._set(jid, status="running", started=time.time())
        try:
            s = self.ws.subject(job["subject"])
            out = self.ws.out_dir(job["subject"])
            out.mkdir(parents=True, exist_ok=True)
            opts = dict(job["options"])
            opts.setdefault("threads", self.threads)
            args = pipeline_args(s, opts, out)
            env = dict(os.environ)
            for k in ("DMRIPLAT_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[k] = str(opts["threads"])
            with open(log, "w", encoding="utf-8") as f:
                f.write("$ " + " ".join(args) + "\n\n")
                f.flush()
                proc = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env, **NO_WINDOW)
                self.procs[jid] = proc
                rc = proc.wait()
            status = "cancelled" if jid in self.cancel_requested else ("done" if rc == 0 else "failed")
            self._set(jid, status=status, finished=time.time(), returncode=rc)
            if status == "done":
                self.ws.update(lambda d: d["subjects"][job["subject"]].update(out=str(out), last_run=time.time()))
        except Exception as exc:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\nGUI error: {exc}\n")
            self._set(jid, status="failed", finished=time.time())
        finally:
            self.procs.pop(jid, None)
            with self.lock:
                self.active.discard(jid)

    def cancel(self, jid):
        jobs = self.ws.get()["jobs"]
        if jid not in jobs:
            return False
        if jobs[jid]["status"] == "queued" and jid not in self.active:
            self._set(jid, status="cancelled")
            return True
        proc = self.procs.get(jid)
        if proc is not None:
            self.cancel_requested.add(jid)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                proc.terminate()
            return True
        return False


def job_progress(log: Path) -> dict:
    steps, last = [], ""
    if log.exists():
        for line in log.read_text(errors="replace", encoding="utf-8").splitlines():
            m = STEP_RE.match(line.strip())
            if m:
                steps.append(m.group(1))
            t = line.strip()
            # a run ends with a summary printed as JSON: say how long it took, not its last bracket
            m = re.fullmatch(r'"total_minutes": ([\d.]+),?', t)
            if m:
                last = f"finished in {m.group(1)} min"
            elif t and not re.fullmatch(r"[\[\]{}],?", t):
                last = t
    return {"steps": steps, "last_line": last[-300:]}


def clear_jobs(ws, jid: str | None = None) -> int:
    """Takes finished jobs (or one) and their logs off the Jobs list. Queued and running jobs stay, and
    so do all results: they are in the scans' folders."""
    gone = []

    def drop(d):
        for k in [jid] if jid else list(d["jobs"]):
            if k in d["jobs"] and d["jobs"][k]["status"] not in ("queued", "running"):
                gone.append(d["jobs"].pop(k)["id"])
    ws.update(drop)
    for k in gone:
        try:
            (Path(ws.root) / "jobs" / f"{k}.log").unlink(missing_ok=True)
        except OSError:                    # open in another program (Windows)
            pass
    return len(gone)


# ----------------------------------------------------------------------------- results
def _find(d: Path, pattern: str) -> list:
    return sorted(str(p) for p in d.glob(pattern)) if d.exists() else []


def _bundle_colours(names) -> dict:
    """A stable, distinct colour per bundle; the left and right bundles of a pair share a hue
    (left lighter), so pairs read at a glance."""
    import colorsys
    base = sorted({re.sub(r"_(left|right)$", "", n) for n in names})
    out = {}
    for n in names:
        b = re.sub(r"_(left|right)$", "", n)
        h = (base.index(b) * 0.61803398875) % 1.0
        light = 0.62 if n.endswith("_left") else 0.48 if n.endswith("_right") else 0.55
        r, g, bl = colorsys.hls_to_rgb(h, light, 0.85)
        out[n] = (int(r * 255), int(g * 255), int(bl * 255))
    return out


def results(out: Path) -> dict:
    r: dict = {"out": str(out), "exists": out.exists()}
    if not out.exists():
        return r
    pj = out / "pipeline.json"
    if pj.exists():
        s = json.loads(pj.read_text(encoding="utf-8"))
        r["timings"] = s.get("timings_s")
        r["total_minutes"] = s.get("total_minutes")
        r["peak_memory_gb"] = s.get("peak_memory_gb_max")
    vols = {}
    for name, pat in (("FA", "TENSOR/*_FA.nii.gz"), ("MD", "TENSOR/*_MD.nii.gz"), ("colour FA", "TENSOR/*_colourFA.nii.gz"),
                      ("brain mask", "TENSOR/*_mask.nii.gz"), ("preprocessed DWI", "PREPROCESSED/*_preproc.nii.gz"),
                      ("GQI QA", "GQI/*_gqi_qa.nii.gz"), ("GQI ISO", "GQI/*_gqi_iso.nii.gz"), ("GQI GFA", "GQI/*_gqi_gfa.nii.gz"),
                      ("CSD tissues (RGB)", "FOD/*_tissue_rgb.nii.gz"), ("T1 (bias-corrected)", "CONNECTOME/T1/T1w_n4.nii.gz"),
                      ("T1 tissues (PVE)", "CONNECTOME/T1/T1w_pve_csf-gm-wm.nii.gz")):
        f = _find(out, pat)
        if f:
            vols[name] = f[0]
    micro_names = {"DKI_MK": "DKI mean kurtosis", "DKI_AK": "DKI axial kurtosis", "DKI_RK": "DKI radial kurtosis",
                   "DKI_MKT": "DKI MKT", "DKI_KFA": "DKI kurtosis FA", "FW_F": "free-water fraction",
                   "FW_FA": "FW-corrected FA", "FW_MD": "FW-corrected MD", "NODDI_NDI": "NODDI NDI (ICVF)",
                   "NODDI_ODI": "NODDI ODI", "NODDI_FISO": "NODDI FISO", "DTI_AD": "AD", "DTI_RD": "RD"}
    for key, label in micro_names.items():
        f = _find(out, f"MICRO/*_{key}.nii.gz")
        if f:
            vols[label] = f[0]
    r["volumes"] = vols
    mj = _find(out, "MICRO/*_micro.json")
    if mj:
        r["micro"] = json.loads(Path(mj[0]).read_text(encoding="utf-8"))
        plan = r["micro"].get("plan") or {}
        r["micro_skipped"] = plan.get("skipped", {}) if isinstance(plan, dict) else {}
        r["micro_shells"] = plan.get("shells", []) if isinstance(plan, dict) else []
    r["micro_labels"] = [lab for lab in micro_names.values() if lab in vols]
    labels = {}
    for f in _find(out, "CONNECTOME/T1/T1w_atlas-*_space-dwi.nii.gz") or _find(out, "CONNECTOME/atlas-*_dseg.nii.gz"):
        name = Path(f).name.replace("T1w_atlas-", "").replace("_space-dwi.nii.gz", "").replace("atlas-", "").replace("_dseg.nii.gz", "")
        labels[name] = f
    r["parcellations"] = labels
    r["tractograms"] = {Path(f).stem.split("_")[-1]: f for f in _find(out, "TRACTOGRAPHY/*.tck")}
    for f in _find(out, "CONNECTOME/tractogram_*.tck"):
        r["tractograms"]["connectome (ACT)"] = f
    ts = {}
    for d in _find(out, "TRACTSEG/*"):
        if Path(d, "bundle_segmentations").exists():
            ts[Path(d).name] = {"dir": str(Path(d, "bundle_segmentations")),
                                "report": json.loads(Path(d, "tractseg.json").read_text(encoding="utf-8"))}
    r["tractseg"] = ts
    at = {}
    for d in _find(out, "AUTOTRACK/*"):
        if Path(d, "autotrack.json").exists():
            at[Path(d).name] = {"bundles": sorted(str(p) for p in Path(d).glob("*.tck")),
                                "summary": json.loads(Path(d, "autotrack.json").read_text(encoding="utf-8"))}
    r["autotrack"] = at
    fc = out / "FIBRE_CLUSTERS"
    if (fc / "clusters.json").exists() and (fc / "tracts.tsv").exists():
        from ..fibre_clusters import base, colours
        rows = [ln.split("\t") for ln in (fc / "tracts.tsv").read_text(encoding="utf-8").splitlines()]
        col = colours()
        r["clusters"] = {"dir": str(fc / "tracts"), "summary": json.loads((fc / "clusters.json").read_text(encoding="utf-8")),
                         "tracts": [{**dict(zip(rows[0], x)), "colour": col.get(base(x[0]), (200, 200, 200))} for x in rows[1:]]}
    r["tractometry"] = {Path(d).name: json.loads(Path(d, "tractometry.json").read_text(encoding="utf-8"))["metrics"]
                        for d in _find(out, "TRACTOMETRY/*") if Path(d, "tractometry.json").exists()}
    for d in _find(out, "MARKOV/*"):
        f = Path(d, "profiles.tsv")
        if f.exists() and Path(d).name != "connectome":
            mets = sorted({ln.split("\t")[2] for ln in f.read_text(encoding="utf-8").splitlines()[1:] if ln.count("\t") >= 3})
            if mets:
                r["tractometry"][f"markov_{Path(d).name}"] = mets
    from ..addons import results as addon_results
    r["addons"] = addon_results(out)
    for a in r["addons"]:
        for o in a["outputs"]:
            if o["type"] in ("map", "labels"):
                vols[f"{o['name']} ({a['title']})"] = o["path"]
            elif o["type"] == "streamlines":
                r["tractograms"][f"{o['name']} ({a['title']})"] = o["path"]
    cj = out / "CONNECTOME" / "connectome.json"
    if cj.exists():
        c = json.loads(cj.read_text(encoding="utf-8"))
        r["connectome"] = {"atlases": list(c.get("atlases", {})), "summary": c}
    qa = next((q for q in (out / "QA_report.html", out / "QA_report.pdf") if q.exists()), None)
    r["qa_report"] = str(qa) if qa else None
    imp = _find(out, "work/import/*_import.json")
    if imp:
        r["import_report"] = json.loads(Path(imp[0]).read_text(encoding="utf-8")).get("findings", [])
    return r


def connectome_data(out: Path, atlas: str, kind: str = "sift2") -> dict:
    d = out / "CONNECTOME" / atlas
    files = {"sift2": "connectome_sift2.txt", "count": "connectome_count.txt", "length": "edge_lengths.txt",
             "FA": "connectome_meanFA.txt", "MD": "connectome_meanMD.txt"}
    if kind == "markov":
        mf = out / "MARKOV" / "connectome" / atlas / "connectome_markov.txt"
        if not mf.exists():
            raise KeyError(f"no Markov connectome for {atlas} (tick 'Also a Markov connectome')")
        M = np.loadtxt(mf)
    else:
        M = np.loadtxt(d / files[kind])
    rows = [ln.split("\t") for ln in (d / "nodes.tsv").read_text(encoding="utf-8").splitlines()]
    nodes = [dict(zip(rows[0], r)) for r in rows[1:]]
    nm = [ln.split("\t") for ln in (d / "nodal_measures.tsv").read_text(encoding="utf-8").splitlines()]
    nodal = {k: [float(r[i + 1]) for r in nm[1:]] for i, k in enumerate(nm[0][1:])}
    graph = json.loads((d / "graph_measures.json").read_text(encoding="utf-8"))
    return {"matrix": np.round(M, 6).tolist(), "nodes": nodes, "nodal": nodal, "graph": graph, "kind": kind}


_CENTROIDS: dict = {}


def connectome_niivue(out: Path, atlas: str, density: float = 0.02) -> dict:
    """NiiVue connectome JSON: nodes at label centroids (world mm), strongest edges."""
    import nibabel as nib
    labf = out / "CONNECTOME" / "T1" / f"T1w_atlas-{atlas}_space-dwi.nii.gz"
    if not labf.exists():
        labf = out / "CONNECTOME" / f"atlas-{atlas}_dseg.nii.gz"
    key = str(labf)
    data = connectome_data(out, atlas)
    W = np.array(data["matrix"])
    n = len(W)
    if key not in _CENTROIDS:
        img = nib.load(str(labf))
        lab = np.asarray(img.dataobj).astype(int)
        from scipy import ndimage
        com = ndimage.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))
        _CENTROIDS[key] = [list(img.affine[:3, :3] @ np.array(c) + img.affine[:3, 3]) if not np.isnan(c[0]) else [0, 0, 0]
                           for c in com]
    cent = _CENTROIDS[key]
    strength = np.array(data["nodal"]["strength"])
    smax = max(float(strength.max()), 1e-9)
    struct_val = {"subcortex": 1, "cortex": 2, "cerebellum": 3}
    nodes = [{"name": nd["name"], "x": float(c[0]), "y": float(c[1]), "z": float(c[2]),
              "colorValue": struct_val.get(nd.get("structure"), 2), "sizeValue": 0.5 + 2.5 * float(s) / smax}
             for nd, c, s in zip(data["nodes"], cent, strength)]
    iu = np.triu_indices(n, 1)
    w = W[iu]
    k = max(1, int(density * (w > 0).sum()))
    top = np.argsort(-w)[:k]
    lw = np.log10(1 + w[top])
    edges = [{"first": int(iu[0][t]), "second": int(iu[1][t]), "colorValue": float(v)} for t, v in zip(top, lw)]
    return {"name": f"{atlas} (top {100 * density:.1f} % edges)", "nodeColormap": "warm", "nodeColormapNegative": "winter",
            "nodeMinColor": 0, "nodeMaxColor": 3, "nodeScale": 2.2, "edgeColormap": "warm",
            "edgeColormapNegative": "winter", "edgeMin": float(lw.min()) if len(lw) else 0,
            "edgeMax": float(lw.max()) if len(lw) else 1, "edgeScale": 1.0, "showLegend": False,
            "nodes": nodes, "edges": edges}


def label_lut(out: Path, atlas: str) -> dict:
    """NiiVue label colormap (random but stable colours) with node names."""
    rows = [ln.split("\t") for ln in (out / "CONNECTOME" / atlas / "nodes.tsv").read_text(encoding="utf-8").splitlines()]
    n = len(rows) - 1
    rng = np.random.default_rng(7)
    col = (rng.random((n + 1, 3)) * 200 + 55).astype(int)
    col[0] = 0
    return {"R": col[:, 0].tolist(), "G": col[:, 1].tolist(), "B": col[:, 2].tolist(),
            "A": [0] + [255] * n, "I": list(range(n + 1)), "labels": ["background"] + [r[1] for r in rows[1:]]}


def group_table(ws: Workspace) -> list:
    out = []
    for sid, s in ws.get()["subjects"].items():
        o = ws.out_dir(sid)
        row = {"subject": sid}
        pj = o / "pipeline.json"
        if pj.exists():
            p = json.loads(pj.read_text(encoding="utf-8"))
            row["minutes"] = p.get("total_minutes")
            row["peak_memory_gb"] = p.get("peak_memory_gb_max")
            try:
                ed = json.loads(Path(p["steps"]["eddy"]["report"]).read_text(encoding="utf-8"))
                row["max_motion_mm"] = ed.get("motion", {}).get("max_translation_mm")
                row["outlier_slices_pct"] = ed.get("outliers", {}).get("percent_of_dw_slices")
            except Exception:
                pass
            try:
                tr = json.loads(Path(p["steps"]["tensor"]["report"]).read_text(encoding="utf-8"))
                row["FA_median"] = tr.get("FA_median_brain")
                row["WM_MD"] = tr.get("MD_median_white_matter_mm2_s")
            except Exception:
                pass
            try:
                sd = json.loads(Path(p["steps"]["sdc"]["report"]).read_text(encoding="utf-8"))
                row["b0_agreement"] = f"{sd.get('agreement_before')}→{sd.get('agreement_after')}"
            except Exception:
                pass
        cj = o / "CONNECTOME" / "connectome.json"
        if cj.exists():
            c = json.loads(cj.read_text(encoding="utf-8"))
            for a, g in c.get("atlases", {}).items():
                if "400" in a or len(c["atlases"]) == 1:
                    row["SC_atlas"] = a
                    row["SC_Q"] = round(g.get("modularity_Q", float("nan")), 3)
                    row["SC_efficiency"] = round(g.get("global_efficiency", float("nan")), 3)
                    row["SC_unconnected"] = g.get("nodes_without_connections")
                    row["SC_outside_dwi_fov"] = len(g.get("nodes_outside_dwi_coverage", []))
                    row["SC_edge_reliability"] = g.get("split_half_reliability", {}).get("edge_r_full_tractogram_estimate")
        for mj in (o / "MICRO").glob("*_micro.json") if (o / "MICRO").exists() else []:
            mm = json.loads(mj.read_text(encoding="utf-8")).get("maps", {})
            for k in ("DKI_MK", "FW_F", "NODDI_NDI", "NODDI_ODI"):
                if k in mm:
                    row[f"WM_{k}"] = mm[k]["WM_median"]
        for d in (o / "TRACTSEG").glob("*/tractseg.json") if (o / "TRACTSEG").exists() else []:
            row[f"tractseg_{d.parent.name}_empty"] = len(json.loads(d.read_text(encoding="utf-8")).get("empty_bundles", []))
        row["status"] = "processed" if pj.exists() else "not processed"
        out.append(row)
    return out


def models_status() -> dict:
    root = models_root()
    st = {}
    try:
        from ..tractseg.models import model_paths as tsp
        tsp()
        st["tractseg"] = True
    except Exception:
        st["tractseg"] = False
    try:
        from ..autotrack_models import model_paths as atp
        atp()
        st["autotrack"] = True
    except Exception:
        st["autotrack"] = False
    st["atlases"] = (root / "atlases" / "NOTICE.txt").exists()
    st["t1_template"] = (root / "t1template" / "human_T1w.nii.gz").exists()
    try:
        from ..synb0.models import installed
        st["synb0"] = bool(installed())
    except Exception:
        st["synb0"] = False
    st["niivue_local"] = (root / "gui" / "niivue.umd.js").exists()
    import importlib.util
    importlib.invalidate_caches()   # a package installed from the Models tab after the server started
    st["kernels"] = importlib.util.find_spec("dmriplat_kernels") is not None   # used by new jobs
    st["greedy"] = importlib.util.find_spec("picsl_greedy") is not None
    from ..t1_parcellation import available as _bc
    st["brainchop"] = _bc()
    from ..synthseg import installed as _ss
    st["synthseg"] = _ss()
    from ..trackattacks import installed as _ta
    st["trackattacks"] = _ta()
    from ..fibre_clusters import installed as _fc
    st["tractcloud"] = _fc()
    st["fastwarp"] = importlib.util.find_spec("fastwarp") is not None
    from ..brain_figures import installed as _bf
    st["brainfigures"] = _bf()
    return st


# ----------------------------------------------------------------------------- HTTP
BIDS_LOCK = threading.Lock()
BRAIN_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    ws: Workspace = None
    runner: JobRunner = None
    niivue: Path | None = None
    allowed_hosts: set | None = None

    def log_message(self, fmt, *args):  # quiet
        pass

    # -- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._json({"error": msg}, code)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _file(self, path: Path):
        if not path.exists() or not path.is_file():
            return self._err(404, "not found")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.name.endswith(".gz"):
            ctype = "application/octet-stream"
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def _allowed(self, p: Path) -> bool:
        """Files may be served only from the workspace, subject output folders and input folders."""
        p = p.resolve()
        roots = [self.ws.root] + [self.ws.out_dir(s).resolve() for s in self.ws.get()["subjects"]]
        roots += [Path(v).resolve().parent for s in self.ws.get()["subjects"].values()
                  for k, v in s.items() if k in ("dwi", "reverse", "t1") and v]
        return any(p == r or r in p.parents for r in roots)

    def _host_ok(self) -> bool:
        """Reject requests whose Host header is not this server (DNS-rebinding protection)."""
        if self.allowed_hosts is None:
            return True
        host = (self.headers.get("Host") or "").lower()
        return host in self.allowed_hosts

    # -- routes
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        parts = [urllib.parse.unquote(x) for x in u.path.strip("/").split("/") if x]
        if not self._host_ok():
            return self._err(403, "unexpected Host header")
        try:
            if not parts:
                return self._file(STATIC / "index.html")
            if parts[0] == "static":
                if parts[1:] == ["niivue.umd.js"]:
                    if self.niivue and self.niivue.exists():
                        return self._file(self.niivue)
                    self.send_response(302)
                    self.send_header("Location", NIIVUE_CDN)
                    self.end_headers()
                    return
                return self._file(STATIC / "/".join(parts[1:]))
            if parts[0] == "files":  # /files/<abs path…>  (extension preserved for NiiVue)
                p = path_from_url(parts[1:])
                if not self._allowed(p):
                    return self._err(403, "outside workspace")
                return self._file(p)
            if parts[0] != "api":
                return self._err(404, "not found")
            api = parts[1:]
            if len(api) == 2 and api[0] == "bids":      # what the "Save as BIDS" window proposes
                from ..bids import split_id
                self.ws.subject(api[1])
                sub, ses = split_id(api[1])
                return self._json({"root": self.ws.get().get("bids_root") or str(self.ws.root / "bids"), "subject": sub, "session": ses})
            if api == ["dicom"]:
                return self._json(getattr(self.ws, "dicom", None) or {"running": False, "log": []})
            if api == ["fetch"]:
                f = self.ws.root / "fetch_status.json"
                return self._json(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"running": False, "log": []})
            if api == ["export"]:  # progress of the running export, or the last one
                f = self.ws.root / "export_status.json"
                return self._json(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"running": False, "log": []})
            if api == ["tracts", "options"]:  # tract profiles across the study: sources, bundles, metrics, columns
                from ..tract_cohort import options as tract_options
                try:
                    return self._json(tract_options(self.ws, q.get("sample", "analysis")))
                except ValueError as exc:
                    return self._err(400, str(exc))
            if api in (["tracts", "profiles"], ["tracts", "csv"]):
                from ..tract_cohort import profiles as tract_profiles, summary_csv
                try:
                    res = tract_profiles(self.ws, q.get("source", ""), q.get("bundle", ""), q.get("metric", "FA"),
                                         q.get("sample", "analysis"), q.get("by", ""), q.get("view", "bundle"),
                                         q.get("all", "0") != "1")
                except ValueError as exc:
                    return self._err(400, str(exc))
                if api[1] == "profiles":
                    return self._json(res)
                body = summary_csv(res).encode("utf-8")
                name = f"profiles_{res['bundle']}_{res['metric']}_{res['view']}.csv".replace("/", "_")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if api == ["export", "options"]:  # what an export of the sample would contain
                from ..export import available
                try:
                    return self._json(available(self.ws, q.get("sample", "analysis")))
                except ValueError as exc:
                    return self._err(400, str(exc))
            if api == ["brain", "options"]:  # what the Figures tab can draw
                from ..brain_figures import options as brain_options
                return self._json(brain_options(self.ws))
            if api == ["workflow", "modules"]:
                from ..addons import register
                from ..workflow import schema
                register()
                return self._json(schema())
            if api == ["workflow", "presets"]:
                from ..workflow import load_workflow, preset
                from ..workflow.presets import PRESETS
                out = {f"preset: {k}": preset(k) for k in PRESETS}
                for f in sorted((self.ws.root / "workflows").glob("*.toml")) if (self.ws.root / "workflows").is_dir() else []:
                    try:
                        out[f"saved: {f.stem}"] = load_workflow(f)
                    except Exception:
                        pass
                return self._json(out)
            if api == ["guide", "questions"]:
                from ..guide import questions
                return self._json(questions())
            if api == ["addons"]:
                from ..addons import home, list_addons
                return self._json({"folder": str(home()), "addons": list_addons()})
            if api == ["glossary"]:
                from ..glossary import as_dict
                return self._json(as_dict())
            if api == ["status"]:
                from .. import __version__
                from ..accel import describe
                return self._json({"version": __version__, "workspace": str(self.ws.root), "models": models_status(),
                                   "cpus": os.cpu_count(), "device": describe(),
                                   "parallel_jobs": self.runner.max_jobs if self.runner else 1,
                                   "threads_per_job": self.runner.threads if self.runner else os.cpu_count()})
            if api == ["workspace"]:
                w = self.ws.get()
                for sid, sub in w["subjects"].items():  # processed outside the GUI counts too
                    sub["processed"] = (self.ws.out_dir(sid) / "pipeline.json").exists()
                return self._json(w)
            if api == ["browse"]:
                p = Path(q.get("path") or Path.home()).expanduser()
                if p.is_file():
                    p = p.parent
                items = []
                for c in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:500]:
                    if c.name.startswith("."):
                        continue
                    items.append({"name": c.name, "path": str(c), "dir": c.is_dir(),
                                  "size": c.stat().st_size if c.is_file() else None})
                return self._json({"path": str(p), "parent": str(p.parent), "items": items})
            if api == ["rgb"]:  # float (X,Y,Z,3) colour map → RGB24 NIfTI that NiiVue shows in colour
                src = Path(q["path"])
                if not self._allowed(src):
                    return self._err(403, "outside workspace")
                cache = self.ws.root / "cache"
                cache.mkdir(exist_ok=True)
                dst = cache / (re.sub(r"[^A-Za-z0-9]", "_", str(src)) + "_rgb.nii.gz")
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                    import nibabel as nib
                    img = nib.load(str(src))
                    a = np.clip(np.nan_to_num(np.asarray(img.dataobj, np.float32)), 0, 1)
                    a = (a / max(np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1, 1e-6)).clip(0, 1)
                    u8 = (a * 255).astype(np.uint8)
                    rgb = np.zeros(u8.shape[:3], dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
                    rgb["R"], rgb["G"], rgb["B"] = u8[..., 0], u8[..., 1], u8[..., 2]
                    nib.save(nib.Nifti1Image(rgb, img.affine), str(dst))
                return self._json({"url": file_url(dst)})
            if api == ["labelrgba"]:  # parcellation → RGBA32 NIfTI (node colours, transparent background)
                src = Path(q["path"])
                if not self._allowed(src):
                    return self._err(403, "outside workspace")
                cache = self.ws.root / "cache"
                cache.mkdir(exist_ok=True)
                dst = cache / (re.sub(r"[^A-Za-z0-9]", "_", str(src)) + "_rgba.nii.gz")
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                    import nibabel as nib
                    img = nib.load(str(src))
                    lab = np.asarray(img.dataobj).astype(np.int64)
                    rng = np.random.default_rng(7)
                    col = (rng.random((int(lab.max()) + 1, 3)) * 200 + 55).astype(np.uint8)
                    rgba = np.zeros(lab.shape, dtype=[("R", "u1"), ("G", "u1"), ("B", "u1"), ("A", "u1")])
                    rgba["R"], rgba["G"], rgba["B"] = col[lab, 0], col[lab, 1], col[lab, 2]
                    rgba["A"] = np.where(lab > 0, 255, 0).astype(np.uint8)
                    nib.save(nib.Nifti1Image(rgba, img.affine), str(dst))
                return self._json({"url": file_url(dst)})
            if api == ["bundlergba"]:  # chosen TractSeg bundles → one RGBA32 NIfTI, one colour per bundle
                src = Path(q["dir"])
                if not self._allowed(src):
                    return self._err(403, "outside workspace")
                names = [n for n in q.get("names", "").split(",") if n and re.fullmatch(r"[A-Za-z0-9_.-]+", n)]
                allnames = sorted(p.name[:-7] for p in src.glob("*.nii.gz"))
                cols = _bundle_colours(allnames)
                cache = self.ws.root / "cache"
                cache.mkdir(exist_ok=True)
                import hashlib
                key = hashlib.sha1((str(src) + "|" + ",".join(sorted(names))).encode()).hexdigest()[:16]
                dst = cache / f"bundles_{key}_rgba.nii.gz"
                if names and not dst.exists():
                    import nibabel as nib
                    ref = None
                    rgba = None
                    for n in names:
                        f = src / f"{n}.nii.gz"
                        if not f.exists():
                            continue
                        img = nib.load(str(f))
                        m = np.asarray(img.dataobj) > 0.5
                        if rgba is None:
                            ref = img
                            rgba = np.zeros(m.shape, dtype=[("R", "u1"), ("G", "u1"), ("B", "u1"), ("A", "u1")])
                        c = cols.get(n, (255, 255, 255))
                        rgba["R"][m], rgba["G"][m], rgba["B"][m], rgba["A"][m] = c[0], c[1], c[2], 255
                    if rgba is None:
                        return self._err(404, "none of these bundles was found")
                    nib.save(nib.Nifti1Image(rgba, ref.affine), str(dst))
                return self._json({"url": file_url(dst) if names else None, "names": allnames,
                                   "colours": {n: cols[n] for n in allnames}})
            if api == ["tck"]:  # random subset of a tractogram for display (browser memory / speed)
                src = Path(q["path"])
                if not self._allowed(src):
                    return self._err(403, "outside workspace")
                n = int(q.get("n", 10000))
                cache = self.ws.root / "cache"
                cache.mkdir(exist_ok=True)
                dst = cache / (re.sub(r"[^A-Za-z0-9]", "_", str(src)) + f"_n{n}.tck")
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                    from ..tracking import load_streamlines, save_streamlines
                    sl = load_streamlines(src)
                    if len(sl) > n:
                        idx = np.random.default_rng(0).choice(len(sl), n, replace=False)
                        sl = [sl[i] for i in sorted(idx)]
                    save_streamlines(sl, dst)
                return self._json({"url": file_url(dst), "shown": n})
            if api == ["label_at"]:  # node name at a world position (mm)
                import nibabel as nib
                src = Path(q["path"])
                if not self._allowed(src):
                    return self._err(403, "outside workspace")
                img = nib.load(str(src))
                xyz = np.array([float(q["x"]), float(q["y"]), float(q["z"]), 1.0])
                v = np.rint(np.linalg.solve(img.affine, xyz)[:3]).astype(int)
                if np.any(v < 0) or np.any(v >= np.array(img.shape[:3])):
                    return self._json({"label": 0})
                return self._json({"label": int(np.asarray(img.dataobj[tuple(v)]))})
            if api == ["group"]:
                return self._json(group_table(self.ws))
            if api == ["cohort"]:
                from ..cohort import cohort
                return self._json(cohort(self.ws))
            if api == ["cohort", "export"]:  # CSV of the cohort table, or of the analysis sample
                import csv as _csv
                import io as _io
                from ..cohort import cohort, export_rows
                cols, rows = export_rows(cohort(self.ws), q.get("sample") == "1")
                buf = _io.StringIO()
                w = _csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow({k: ("" if v is None else v) for k, v in r.items()})
                body = buf.getvalue().encode("utf-8")
                name = "dmriplat_analysis_sample.csv" if q.get("sample") == "1" else "dmriplat_cohort.csv"
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if api[0] == "jobs" and len(api) == 1:
                jobs = self.ws.get()["jobs"]
                for j in jobs.values():
                    j.update(job_progress(self.ws.root / "jobs" / f"{j['id']}.log"))
                return self._json(sorted(jobs.values(), key=lambda j: -j["created"]))
            if api[0] == "jobs" and len(api) == 3 and api[2] == "log":
                log = self.ws.root / "jobs" / f"{api[1]}.log"
                text = log.read_text(errors="replace", encoding="utf-8") if log.exists() else ""
                off = int(q.get("offset", 0))
                return self._json({"text": text[off:], "offset": len(text)})
            if api[0] == "subjects" and len(api) == 3 and api[2] == "advice":
                from ..advisor import advise_files
                s = self.ws.subject(api[1])
                return self._json(advise_files(s["dwi"], bval=s.get("bval"), bvec=s.get("bvec"), sidecar=s.get("json"),
                                               reverse=s.get("reverse"), fieldmap=s.get("fieldmap"), t1=s.get("t1")))
            if api[0] == "subjects" and len(api) >= 3:
                sid = api[1]
                out = self.ws.out_dir(sid)
                if api[2] == "results":
                    return self._json(results(out))
                if api[2] == "methods":
                    if not (out / "pipeline.json").exists():
                        return self._err(404, "this subject has not been processed yet")
                    from ..methods import build_methods
                    m = build_methods(out)
                    if not (out / "METHODS.md").exists():
                        (out / "METHODS.md").write_text(m["markdown"], encoding="utf-8")
                    return self._json({"html": m["html"], "text": m["text"], "markdown": m["markdown"],
                                       "path": str(out / "METHODS.md")})
                if api[2] == "connectome" and len(api) == 4:
                    return self._json(connectome_data(out, api[3], q.get("kind", "sift2")))
                if api[2] == "connectome_groups" and len(api) == 4:
                    from ..connectome_groups import groups_data
                    if not api[3] or "/" in api[3] or "\\" in api[3] or ".." in api[3]:
                        raise KeyError("no such atlas")
                    return self._json(groups_data(out / "CONNECTOME" / api[3]))
                if api[2] == "connectome3d" and len(api) == 4:
                    return self._json(connectome_niivue(out, api[3], float(q.get("density", 0.02))))
                if api[2] == "tractometry" and len(api) == 4:
                    from ..tractometry import read_profiles
                    run = Path(api[3]).name
                    f = (out / "MARKOV" / run[len("markov_"):] / "profiles.tsv" if run.startswith("markov_")
                         else out / "TRACTOMETRY" / run / "profiles.tsv")
                    data = {}
                    for (b, m), v in read_profiles(f).items():
                        data.setdefault(b, {})[m] = [None if not np.isfinite(x) else round(float(x), 6) for x in v]
                    return self._json({"bundles": data})
                if api[2] == "lut" and len(api) == 4:
                    return self._json(label_lut(out, api[3]))
            return self._err(404, "unknown endpoint")
        except KeyError as exc:
            return self._err(404, f"unknown: {exc}")
        except Exception as exc:
            return self._err(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        parts = [x for x in urllib.parse.urlparse(self.path).path.strip("/").split("/") if x]
        if not self._host_ok():
            return self._err(403, "unexpected Host header")
        # a JSON content type forces a CORS pre-flight, which this server never answers, so other
        # web sites open in the same browser cannot start jobs or installs (cross-site request forgery)
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._err(415, "Content-Type must be application/json")
        try:
            body = self._body()
            api = parts[1:] if parts and parts[0] == "api" else []
            if api == ["subjects"]:
                sid = re.sub(r"[^A-Za-z0-9_.-]", "_", body.get("id") or f"sub-{uuid.uuid4().hex[:6]}")
                if not body.get("dwi") or not Path(body["dwi"]).exists():
                    return self._err(400, "a diffusion series (dwi) that exists is required")
                rec = {k: body.get(k) for k in ("dwi", "reverse", "t1", "fieldmap", "fieldmap_magnitude", "freesurfer", "bval",
                                                "bvec", "json", "pe_dir", "readout_time", "reverse_pe", "out", "notes")
                       if body.get(k)}
                rec["id"] = sid
                self.ws.update(lambda d: d["subjects"].__setitem__(sid, rec))
                return self._json(rec)
            if api == ["cohort", "metadata"]:
                from ..cohort import import_metadata
                text = body.get("text") or ""
                if not text.strip():
                    return self._err(400, "the participant table is empty")
                return self._json(import_metadata(self.ws, text, body.get("source", ""), body.get("id_column") or None,
                                                  body.get("session_column")))
            if api == ["cohort", "review"]:
                from ..cohort import set_decision
                try:
                    return self._json(set_decision(self.ws, body["scan"], body.get("decision") or None,
                                                   body.get("note", ""), body.get("reviewer", "")))
                except KeyError:
                    return self._err(404, "no such scan")
            if api in (["brain", "figure"], ["brain", "table"]):  # results on a template brain (yabplot)
                from .. import brain_figures as bf
                try:
                    if api[1] == "table":
                        return self._json({k: v for k, v in bf.read_stats(body.get("table") or "").items() if k[0] != "_"})
                    if not BRAIN_LOCK.acquire(blocking=False):
                        return self._err(409, "a figure is already being drawn")
                    try:
                        return self._json(bf.figure(self.ws, body))
                    finally:
                        BRAIN_LOCK.release()
                except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    return self._err(400, str(exc))
            if api == ["export"]:
                st = self.ws.root / "export_status.json"
                if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("running"):
                    return self._err(409, "an export is already running")
                run_export(self.ws, body, st)
                return self._json({"started": True})
            if api == ["fetch"]:
                st = self.ws.root / "fetch_status.json"
                if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("running"):
                    return self._err(409, "a download is already running")
                if not body.get("dataset"):
                    return self._err(400, "dataset required")
                fetch_and_add(self.ws, body, st)
                return self._json({"started": True})
            if api == ["bids"]:
                from ..bids import BidsError, save_bids
                if not str(body.get("root") or "").strip():
                    return self._err(400, "Choose a folder for the BIDS dataset.")
                if not BIDS_LOCK.acquire(blocking=False):
                    return self._err(409, "A scan is already being saved in BIDS. Try again in a moment.")
                try:
                    r = save_bids(self.ws.subject(body["scan"]), body["root"], body.get("subject", ""), body.get("session", ""), log=_log)
                    self.ws.update(lambda d: d.__setitem__("bids_root", r["root"]))
                    return self._json(r)
                except (BidsError, OSError) as exc:
                    return self._err(400, str(exc))
                finally:
                    BIDS_LOCK.release()
            if api == ["dicom"]:
                if (getattr(self.ws, "dicom", None) or {}).get("running"):
                    return self._err(409, "a DICOM folder is already being converted: wait until it is ready")
                p = Path(body.get("folder", "")).expanduser()
                if not p.is_dir():
                    return self._err(400, "not a folder")
                convert_dicom(self.ws, str(p), body.get("id", ""))
                return self._json({"started": True, "id": self.ws.dicom["id"]})
            if api == ["autodetect"]:
                p = Path(body.get("folder", "")).expanduser()
                if not p.is_dir():
                    return self._err(400, "not a folder")
                det = autodetect(p)
                if det.get("dwi") and not det.get("reverse"):
                    from ..fieldmap import find_fieldmap
                    fm = find_fieldmap(Path(det["dwi"]))
                    if fm:
                        det["fieldmap"] = str(fm["files"][0])
                        det["fieldmap_magnitude"] = str(fm["magnitude"]) if fm["magnitude"] else ""
                if not det.get("dwi"):
                    from ..dicom import has_dicom
                    det["dicom"] = has_dicom(p)
                return self._json(det)
            if api == ["workflow", "check"]:
                from ..workflow import plan
                s = self.ws.subject(body["subject"]) if body.get("subject") else {"dwi": "dwi"}
                ins = {k: s.get(k) for k in ("dwi", "reverse", "t1", "fieldmap", "fieldmap_magnitude", "bval", "bvec")}
                steps = [st for st in body["workflow"].get("steps", []) if st.get("enabled", True)]
                try:
                    p = plan({"name": "check", "steps": steps}, {k: v for k, v in ins.items() if v})
                except ValueError as exc:
                    return self._json({"ok": False, "problems": str(exc).split("\n  ")[1:] or [str(exc)]})
                return self._json({"ok": True, "modules": [m.name for m, _ in p]})
            if api == ["workflow", "save"]:
                from ..workflow import dump_workflow
                name = re.sub(r"[^A-Za-z0-9_.-]", "_", body.get("name") or "workflow")
                d = self.ws.root / "workflows"
                d.mkdir(exist_ok=True)
                wf = body["workflow"]
                (d / f"{name}.toml").write_text(dump_workflow({"name": name, "description": wf.get("description", ""),
                                                               "steps": [{"module": st["module"], "params": st.get("params", {})}
                                                                         for st in wf.get("steps", []) if st.get("enabled", True)]}), encoding="utf-8")
                return self._json({"saved": str(d / f"{name}.toml")})
            if api == ["jobs"]:
                created = []
                for sid in body.get("subjects", []):
                    self.ws.subject(sid)
                    jid = uuid.uuid4().hex[:10]
                    job = {"id": jid, "subject": sid, "options": body.get("options", {}), "status": "queued",
                           "created": time.time()}
                    self.ws.update(lambda d: d["jobs"].__setitem__(jid, job))
                    created.append(job)
                return self._json(created)
            if api == ["jobs", "clear"]:
                return self._json({"cleared": clear_jobs(self.ws, body.get("id"))})
            if len(api) == 3 and api[0] == "jobs" and api[2] == "cancel":
                return self._json({"cancelled": self.runner.cancel(api[1])})
            if len(api) == 3 and api[0] == "subjects" and api[2] == "update":  # edit fields of a subject
                allowed = ("reverse", "t1", "fieldmap", "fieldmap_magnitude", "freesurfer", "bval", "bvec", "json", "pe_dir",
                           "readout_time", "reverse_pe", "notes")
                upd = {k: v for k, v in body.items() if k in allowed}
                self.ws.subject(api[1])
                self.ws.update(lambda d: [d["subjects"][api[1]].update(upd),
                                          [d["subjects"][api[1]].pop(k) for k, v in upd.items() if not v]])
                return self._json(self.ws.subject(api[1]))
            if len(api) == 3 and api[0] == "subjects" and api[2] == "delete":
                self.ws.update(lambda d: d["subjects"].pop(api[1], None))
                return self._json({"deleted": api[1]})
            if api == ["shutdown"]:  # Quit button / app launcher; refuses while a job runs unless forced
                running = [j for j in self.ws.get()["jobs"].values() if j["status"] == "running"]
                if running and not body.get("force"):
                    return self._json({"stopped": False, "running": [j["subject"] for j in running]}, 409)
                for j in running:
                    self.runner.cancel(j["id"])
                self._json({"stopped": True})
                _log("stopping: Quit button (or the app asked the server to stop)")
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if api == ["guide"]:   # guided mode: plain answers -> explained pipeline for one subject
                from ..guide import plan
                adv, subj = None, {}
                sid = body.get("subject")
                if sid:
                    subj = self.ws.subject(sid)
                    try:
                        from ..advisor import advise_files
                        adv = advise_files(subj["dwi"], bval=subj.get("bval"), bvec=subj.get("bvec"),
                                           sidecar=subj.get("json"), reverse=subj.get("reverse"),
                                           fieldmap=subj.get("fieldmap"), t1=subj.get("t1"))
                    except Exception as exc:   # the plan still works, assuming single-shell data
                        adv = {"scheme": "single-shell", "label": f"diffusion data (could not read: {exc})"}
                return self._json(plan(body.get("goals", []), body.get("depth", "standard"), advice=adv,
                                       subject=subj, installed=models_status(),
                                       preprocessed=bool(body.get("preprocessed") or body.get("skip")), reuse=bool(body.get("skip"))))
            if api == ["trackattacks"]:                       # a separate program with its own browser tab
                from .. import trackattacks as ta
                from ..export import scan_maps, t1_route
                out, src = self.ws.out_dir(body["subject"]), Path(body.get("path") or "")
                if not self._allowed(src) or src.suffix != ".tck" or not src.exists():
                    return self._err(400, "choose a tractogram of this scan")
                now = ta.running()
                if now and not body.get("replace"):
                    return self._json({"running": now})
                space = "mni" if body.get("space") != "own" and t1_route(out) else "own"
                try:
                    r = ta.open_scan(out, src, scan_maps(out).get("FA"), space, open_browser=False)
                except (ta.TrackAttacksError, ValueError, OSError) as exc:
                    return self._err(400, str(exc))
                return self._json(r)
            if len(api) == 2 and api[0] == "addons":
                from .. import addons as ad
                from ..workflow import REGISTRY  # noqa: F401  (loads the registry)
                try:
                    if api[1] == "add":
                        r = ad.add(body.get("source") or "", bool(body.get("replace")), log=_log)
                    elif api[1] == "allow":       # only what the person has just seen
                        if not body.get("seen"):
                            return self._err(400, "nothing was shown")
                        r = ad.allow(body.get("name"), body["seen"], log=_log)
                    elif api[1] == "forbid":
                        r = ad.forbid(body.get("name"))
                    else:
                        return self._err(404, "unknown endpoint")
                except (ad.AddonError, OSError, subprocess.TimeoutExpired) as exc:
                    return self._err(400, str(exc))
                ad.register()
                return self._json(r)
            if api == ["models", "install"]:
                name = body.get("name")
                args = [sys.executable, "-m", "dmriplat.synb0.models", "install", name]
                if body.get("source"):
                    args += ["--from", body["source"]]
                r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", **NO_WINDOW, timeout=3600)
                return self._json({"returncode": r.returncode, "output": (r.stdout + r.stderr)[-4000:]})
            return self._err(404, "unknown endpoint")
        except KeyError as exc:
            return self._err(404, f"unknown: {exc}")
        except Exception as exc:
            return self._err(500, f"{type(exc).__name__}: {exc}")


def make_server(workspace, host="127.0.0.1", port=8765, start_runner=True, fetch_niivue=True):
    """Build (but do not start) the HTTP server; port 0 picks a free port."""
    ws = Workspace(workspace)
    runner = JobRunner(ws)
    # jobs left 'running' by a previous server process are marked interrupted
    ws.update(lambda d: [j.update(status="interrupted") for j in d["jobs"].values() if j["status"] == "running"])
    if start_runner:
        runner.start()
    handler = type("BoundHandler", (Handler,), {})
    handler.ws, handler.runner = ws, runner
    handler.niivue = ensure_niivue() if fetch_niivue else None
    httpd = ThreadingHTTPServer((host, port), handler)
    port = httpd.server_address[1]
    if host in ("127.0.0.1", "localhost", "::1"):
        handler.allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    return httpd, ws, runner


def _log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def serve(workspace, host="127.0.0.1", port=8765, open_browser=False):
    httpd, ws, runner = make_server(workspace, host, port)
    port = httpd.server_address[1]
    url = f"http://{host}:{port}/"
    from .. import __version__
    _log(f"dmriplat {__version__} GUI on {url}  (workspace {ws.root}, pid {os.getpid()}); Ctrl-C to stop")

    def _stop(signum, frame):  # say why the server stops, then stop cleanly
        _log(f"received signal {signal.Signals(signum).name}: stopping")
        threading.Thread(target=httpd.shutdown, daemon=True).start()
    for s in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if s is not None:
            try:
                signal.signal(s, _stop)
            except (ValueError, OSError):  # not in the main thread
                pass
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        _log("interrupted (Ctrl-C)")
    except BaseException as exc:  # pragma: no cover - logged so a silent death leaves a trace
        _log(f"server loop failed: {type(exc).__name__}: {exc}")
        raise
    httpd.server_close()
    _log("dmriplat GUI stopped")
    return httpd


def file_url(p) -> str:
    """URL under /files/ for a file on this computer. Windows paths (C:\\Users\\…) become
    /files/C:/Users/…, POSIX paths /files/Users/…; path_from_url() turns it back."""
    from pathlib import PurePath
    s = (p if isinstance(p, PurePath) else Path(p)).as_posix().lstrip("/")
    return "/files/" + "/".join(urllib.parse.quote(x) for x in s.split("/"))


def path_from_url(parts: list) -> Path:
    s = "/".join(parts)
    if re.match(r"^[A-Za-z]:(/|$)", s):     # a Windows drive: C:/Users/...
        return Path(s)
    return Path("/" + s)


def _detach(argv: list, log_path: str | None) -> int:
    """Start the server again as a separate program in its own session (setsid), with its output
    appended to `log_path`, and return. It then keeps running when whatever started it exits: on
    macOS a .app's launcher script is a launchd job, and when it exits launchd stops every
    process left in its process group, which silently killed the server started with
    `nohup … &` by the 0.22.0 app. A new program (not a fork) avoids forking a process that
    already has threads."""
    args = [a for a in argv if a != "--detach"]
    out = open(log_path, "a", buffering=1, encoding="utf-8") if log_path else subprocess.DEVNULL
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, "-c", "import sys; from dmriplat.gui.server import main; sys.exit(main(sys.argv[1:]))",
                          *args], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True, close_fds=True, cwd=str(Path.home()), env=env, **NO_WINDOW)
    print(f"dmriplat GUI started in the background (pid {p.pid})" + (f"; log: {log_path}" if log_path else ""), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-gui", description="Local web GUI for the whole dmriplat platform.")
    p.add_argument("--workspace", default=str(Path.home() / "dmriplat_workspace"))
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other machines (no authentication!)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="open the browser")
    p.add_argument("--detach", action="store_true",
                   help="run in the background, independent of the program that started it (used by the macOS app)")
    p.add_argument("--log", help="with --detach: append the server's messages to this file")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(argv)
    if a.detach:
        return _detach(argv, a.log)
    try:
        serve(a.workspace, a.host, a.port, a.open)
    except OSError as exc:
        _log(f"could not start: {exc} (is port {a.port} used by another program, or another dmriplat already running?)")
        return 1
    return 0


if __name__ == "__main__":   # python -m dmriplat.gui.server (the Windows launcher uses this)
    sys.exit(main())
