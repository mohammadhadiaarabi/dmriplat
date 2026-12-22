"""dmri-batch: run dmri-preproc on many subjects at once, using every CPU core and the GPU.

One subject's run spends much of its time in steps that use one or two cores, so the fastest way
through a large dataset is several subjects at the same time. ``dmri-batch`` finds the subjects
in a folder, starts as many runs as the computer's cores and memory allow, gives each run its
share of the cores, skips subjects that are already finished, and keeps a log per subject and
a status table, so it can be stopped and started again.

    dmri-batch ~/data/study -o ~/dmriplat_workspace/study --dry-run       # what was found
    dmri-batch ~/data/study -o ~/dmriplat_workspace/study -- --micro all --tractseg --connectome

Everything after ``--`` is passed to every dmri-preproc run. Subjects are found as BIDS
(``sub-*/[ses-*/]dwi/*_dwi.nii.gz``, T1 in ``anat/``, a reverse phase-encoded b=0 in ``dwi/``
or ``fmap/``) or, in other layouts, as any ``.nii(.gz)`` with a ``.bval`` next to it. When the
guess is wrong, give a ``--manifest`` table (tab-separated: subject, dwi, t1, reverse).
"""

from __future__ import annotations

from ._subproc import NO_WINDOW
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PEAK_GB_PER_RUN = 4.5      # measured peak 3.6–3.7 GB on 2 mm whole-brain data, plus margin
AUTOTRACK_GB_PER_CORE = 2.8  # AutoTrack runs one bundle per core; 2.6 GB measured per worker on an M5 Mac, + margin
SYSTEM_RESERVE_GB = 4.0
LOW_MEMORY_GB = 1.0        # below this much free memory the newest subject is paused


def run_memory_gb(extra=(), threads: int = 1) -> float:
    """Expected peak memory of one dmri-preproc run with these options."""
    gb = PEAK_GB_PER_RUN
    if "--autotrack" in extra:
        per = AUTOTRACK_GB_PER_CORE
        try:  # the per-worker peak measured by an earlier AutoTrack run on this computer
            import json
            from .autotrack import _calibration_file
            cal = json.loads(_calibration_file().read_text(encoding="utf-8"))
            if cal.get("data_gb", 0) > 0.05:       # a measurement from real data, not a test run
                per = max(per, 1.1 * cal["peak_gb"])
        except Exception:
            pass
        gb += per * max(1, threads)
    return gb


# ----------------------------------------------------------------------------- discovery
@dataclass
class Subject:
    id: str
    dwi: Path
    t1: Path | None = None
    reverse: Path | None = None
    notes: list = field(default_factory=list)
    bval: Path | None = None       # only when not <stem>.bval (HCP: bvals / bvecs)
    bvec: Path | None = None
    fieldmap: Path | None = None   # BIDS fmap (phasediff / phase1 / fieldmap), used when there is no reverse scan
    magnitude: Path | None = None
    options: list = field(default_factory=list)   # extra dmri-preproc options for this subject only


def _stem(p: Path) -> str:
    n = p.name
    for ext in (".nii.gz", ".nii"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return p.stem


def _sidecar(p: Path) -> dict:
    j = p.with_name(_stem(p) + ".json")
    try:
        return json.loads(j.read_text(encoding="utf-8")) if j.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _n_volumes(p: Path) -> int:
    try:
        import nibabel as nib
        s = nib.load(str(p)).shape
        return s[3] if len(s) > 3 else 1
    except Exception:
        return 0


def _pe(p: Path) -> str | None:
    pe = _sidecar(p).get("PhaseEncodingDirection")
    if pe:
        return pe
    m = re.search(r"(?:dir|acq)-(AP|PA|LR|RL|SI|IS)\b", p.name, re.I)
    return m.group(1).upper() if m else None


_OPPOSITE = {"AP": "PA", "PA": "AP", "LR": "RL", "RL": "LR", "SI": "IS", "IS": "SI"}


def _opposite(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    if a.upper() in _OPPOSITE:
        return _OPPOSITE[a.upper()] == b.upper()
    return a.rstrip("-") == b.rstrip("-") and (a.endswith("-") != b.endswith("-"))


def _bids_id(p: Path) -> str | None:
    s = re.search(r"(sub-[A-Za-z0-9]+)", p.name)
    if not s:
        return None
    ses = re.search(r"(ses-[A-Za-z0-9]+)", p.name)
    return s.group(1) + (f"_{ses.group(1)}" if ses else "")


def _subject_root(p: Path, top: Path) -> Path | None:
    """The sub-* folder above p; for other layouts the folder holding p's folder, unless that
    would be the top folder (then None: subjects share it, so only p's own folder is searched)."""
    for q in p.parents:
        if q.name.startswith("sub-"):
            return q
        if q == top:
            break
    root = p.parent.parent
    return root if (root != top and top in root.parents) else None


def _find_t1(dwi: Path, top: Path) -> Path | None:
    root = _subject_root(dwi, top)
    is_t1 = lambda c: (re.search(r"t1w?(?![0-9a-z])|mprage", c.name, re.I) and  # noqa: E731
                       c.name.endswith((".nii", ".nii.gz")) and "dwi" not in c.name.lower())
    if root is not None:
        cands = [c for c in root.rglob("*.nii*") if is_t1(c)]
    else:   # flat folder: same folder, and the file must share the DWI's first name token
        token = re.split(r"[_\-.]", dwi.name)[0]
        cands = [c for c in dwi.parent.glob("*.nii*") if is_t1(c) and c.name.startswith(token)]
    ses = re.search(r"(ses-[A-Za-z0-9]+)", dwi.name)
    if ses:   # same session first
        cands = [c for c in cands if ses.group(1) in c.name] or cands
    cands.sort(key=lambda c: ("T1w" not in c.name, "derivatives" in c.parts, len(c.name)))
    return cands[0] if cands else None


def discover(top: Path) -> list[Subject]:
    top = Path(top).expanduser().resolve()
    def grads(p):     # <stem>.bval/.bvec, or HCP-style bvals/bvecs beside a single data image
        if p.with_name(_stem(p) + ".bval").exists():
            return None, None
        if (p.parent / "bvals").exists() and (p.parent / "bvecs").exists():
            return p.parent / "bvals", p.parent / "bvecs"
        return False, False
    dwis = sorted(p for p in top.rglob("*.nii*")
                  if p.name.endswith((".nii", ".nii.gz")) and grads(p)[0] is not False
                  and "derivatives" not in p.parts and not p.name.startswith(("nodif", "mask")))
    # one subject per folder and subject key (BIDS sub-/ses- entities, else the first name token),
    # so a flat folder of many subjects' files is split correctly
    by_dir: dict[tuple, list[Path]] = {}
    for p in dwis:
        key = _bids_id(p) or re.split(r"[_\-.]", p.name)[0]
        by_dir.setdefault((p.parent, key), []).append(p)
    subjects: list[Subject] = []
    for (d, _key), files in by_dir.items():
        nv = {f: _n_volumes(f) for f in files}
        main = max(files, key=lambda f: nv[f])
        rest = [f for f in files if f != main]
        reverse = None
        # reverse phase-encoded scan: a short series with the opposite direction, in this folder
        # or in a sibling fmap/ folder
        cand = [f for f in rest if nv[f] <= 10]
        fmap = d.parent / "fmap"
        if fmap.is_dir():
            cand += sorted(fmap.glob("*epi.nii*"))
        for f in cand:
            if _opposite(_pe(main), _pe(f)):
                reverse = f
                break
        rel = main.relative_to(top).parent.parts
        sid = _bids_id(main) or (rel[0] if rel else _key)
        s = Subject(sid, main, _find_t1(main, top), reverse)
        s.bval, s.bvec = grads(main)
        if reverse is None:
            from .fieldmap import find_fieldmap
            fm = find_fieldmap(main)
            if fm:
                s.fieldmap, s.magnitude = fm["files"][0], fm["magnitude"]
        if not _pe(main):
            s.notes.append("phase-encoding direction unknown (no sidecar)")
        if reverse is None and cand and _pe(main):   # e.g. ds001226 sub-CON02: a "PA" scan whose sidecar says i-
            s.notes.append(f"{cand[0].name} was not used for distortion correction: its phase-encoding direction is "
                           f"{_pe(cand[0]) or 'not given'}, not the opposite of the diffusion series ({_pe(main)}). "
                           "If you know it is the reverse scan, choose it under Edit and give its direction")
        if rest and reverse is None and any(nv[f] > 10 for f in rest):
            s.notes.append(f"{len(rest)} other DWI series in this folder ignored")
        subjects.append(s)
    # unique ids
    seen: dict[str, int] = {}
    for s in subjects:
        if s.id in seen:
            seen[s.id] += 1
            s.id = f"{s.id}_{seen[s.id]}"
        else:
            seen[s.id] = 1
    return sorted(subjects, key=lambda s: s.id)


def read_manifest(path: Path) -> list[Subject]:
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"):
            g = lambda k: Path(row[k]).expanduser() if row.get(k) else None  # noqa: E731
            s = Subject(row["subject"], g("dwi"), g("t1"), g("reverse"))
            s.fieldmap, s.magnitude = g("fieldmap"), g("magnitude")
            s.options = (row.get("options") or "").split()
            out.append(s)
    return out


# ----------------------------------------------------------------------------- resources
def total_memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        try:   # macOS fallback
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
        except Exception:
            return 8.0


def plan_jobs(jobs: str | int, threads: int | None, cores: int | None = None, mem_gb: float | None = None,
              extra=()):
    """(concurrent runs, cores per run, runs that fit in memory). auto: half the cores, limited by
    the expected peak memory of a run with these options (AutoTrack adds ~2.8 GB per core)."""
    cores = cores or os.cpu_count() or 1
    mem_gb = mem_gb if mem_gb is not None else total_memory_gb()
    budget = mem_gb - SYSTEM_RESERVE_GB
    if str(jobs) == "auto":
        # memory per run grows with its cores (AutoTrack runs one worker per core): take the most
        # concurrent runs, up to half the cores, whose total expected peak fits in memory
        n = 1
        for k in range(max(1, min(cores // 2, 99)), 0, -1):
            if k * run_memory_gb(extra, threads or max(1, cores // k)) <= budget:
                n = k
                break
    else:
        n = max(1, int(jobs))
    t = threads or max(1, cores // n)
    by_mem = max(1, int(budget // run_memory_gb(extra, t)))
    return n, t, by_mem


# ----------------------------------------------------------------------------- running
def _done(out: Path, sid: str) -> bool:
    return (out / sid / "pipeline.json").exists()


def _write_status(path: Path, rows: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("subject\tstatus\tminutes\texit_code\tlog\n")
        for sid, r in rows.items():
            f.write(f"{sid}\t{r['status']}\t{r.get('minutes', '')}\t{r.get('code', '')}\t{r.get('log', '')}\n")
    tmp.replace(path)


def run_batch(subjects: list[Subject], out: Path, extra: list[str], jobs: int, threads: int,
              device: str | None = None, force: bool = False, log=print, command=None,
              memory_fn=None, poll_s: float = 2.0, memory_extra=None) -> dict:
    """``command``: the program to run per subject (default dmri-preproc: python -m dmriplat.pipeline).

    Memory guard: a new subject starts only when the free memory covers a run's expected peak;
    if free memory falls below LOW_MEMORY_GB, the newest running subject is paused (SIGSTOP)
    and resumed (SIGCONT) when memory is available again. One subject always keeps running, so
    the batch cannot stall. (Without this, four subjects in AutoTrack reached 56 GB of swap and
    froze a 32 GB Mac.)"""
    command = list(command or [sys.executable, "-m", "dmriplat.pipeline"])
    if memory_fn is None:
        from .accel import available_memory_gb as memory_fn
    need_gb = run_memory_gb(memory_extra if memory_extra is not None else extra, threads)
    paused: list[str] = []
    waited_for_memory = [False]
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    status_path = out / "batch_status.tsv"
    rows = {s.id: {"status": "done (earlier run)" if (not force and _done(out, s.id)) else "waiting"} for s in subjects}
    queue = [s for s in subjects if rows[s.id]["status"] == "waiting"]
    log(f"{len(subjects)} subjects: {len(subjects) - len(queue)} already done, {len(queue)} to run; "
        f"{jobs} at a time × {threads} core{'s' if threads > 1 else ''} each")
    _write_status(status_path, rows)
    running: dict[str, tuple] = {}
    t_start = time.time()
    finished = []
    env0 = dict(os.environ)

    def start(s: Subject):
        cmd = command + [str(s.dwi), "-o", str(out / s.id), "--threads", str(threads)]
        if s.t1:
            cmd += ["--t1", str(s.t1)]
        if s.reverse:
            cmd += ["--reverse", str(s.reverse)]
        if s.bval:
            cmd += ["--bval", str(s.bval), "--bvec", str(s.bvec)]
        if s.fieldmap and not s.reverse:
            cmd += ["--fieldmap", str(s.fieldmap)] + (["--fieldmap-magnitude", str(s.magnitude)] if s.magnitude else [])
        if device:
            cmd += ["--device", device]
        cmd += extra + list(s.options)
        env = dict(env0)
        for k in ("DMRIPLAT_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(threads)
        lf = open(logs / f"{s.id}.log", "w", encoding="utf-8")
        lf.write("$ " + " ".join(cmd) + "\n\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True, **NO_WINDOW)
        running[s.id] = (p, time.time(), lf)
        rows[s.id] = {"status": "running", "log": str(logs / f"{s.id}.log")}
        _write_status(status_path, rows)

    def signal_group(sid, sig):
        p = running[sid][0]
        try:
            os.killpg(p.pid, sig)
        except Exception:
            try:
                p.send_signal(sig)
            except Exception:
                pass

    def guard():
        free = memory_fn()
        active = [s for s in running if s not in paused]
        if free < LOW_MEMORY_GB and len(active) > 1:
            sid = max(active, key=lambda s: running[s][1])           # newest
            signal_group(sid, signal.SIGSTOP)
            paused.append(sid)
            rows[sid]["status"] = "paused (low memory)"
            log(f"memory low ({free:.1f} GB free): pausing {sid} until memory is available")
            _write_status(status_path, rows)
        elif paused and free > need_gb:
            sid = paused.pop(0)
            signal_group(sid, signal.SIGCONT)
            rows[sid]["status"] = "running"
            log(f"memory available again ({free:.1f} GB free): resuming {sid}")
            _write_status(status_path, rows)
        return free

    try:
        while queue or running:
            free = guard() if running else memory_fn()
            while queue and len(running) < jobs and not paused:
                if running and free < need_gb:
                    if not waited_for_memory[0]:
                        log(f"waiting to start more subjects: {free:.1f} GB free, a run needs ~{need_gb:.1f} GB")
                        waited_for_memory[0] = True
                    break
                start(queue.pop(0))
                free -= need_gb
            time.sleep(poll_s)
            for sid, (p, t0, lf) in list(running.items()):
                code = p.poll()
                if code is None:
                    continue
                lf.close()
                mins = round((time.time() - t0) / 60, 1)
                ok = code == 0 and _done(out, sid)
                rows[sid].update(status="done" if ok else "FAILED", minutes=mins, code=code)
                del running[sid]
                if sid in paused:
                    paused.remove(sid)
                finished.append(mins)
                n_done = sum(r["status"].startswith("done") for r in rows.values())
                n_fail = sum(r["status"] == "FAILED" for r in rows.values())
                left = len(queue) + len(running)
                rate = len(finished) / max(time.time() - t_start, 1)          # subjects per second
                eta = f", about {left / rate / 3600:.1f} h left" if left and len(finished) >= jobs else ""
                log(f"[{n_done} done, {n_fail} failed, {len(running)} running, {len(queue)} waiting] "
                    f"{sid} {'finished' if ok else 'FAILED (see its log)'} in {mins} min{eta}")
                _write_status(status_path, rows)
    except KeyboardInterrupt:
        log("stopping: ending the running subjects (they will be redone next time)")
        for sid, (p, _, lf) in running.items():
            try:
                if sid in paused:
                    os.killpg(p.pid, signal.SIGCONT)
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                p.terminate()
            rows[sid]["status"] = "interrupted"
            lf.close()
        _write_status(status_path, rows)
        raise
    return rows


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="dmri-batch", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Options after -- go to every dmri-preproc run (see dmri-preproc -h).")
    ap.add_argument("input", nargs="?", help="folder with the subjects (BIDS or any layout)")
    ap.add_argument("-o", "--out", required=True, help="output folder: one subfolder per subject, logs/, batch_status.tsv")
    ap.add_argument("--manifest", help="tab-separated table (instead of searching): columns subject, dwi, and optionally "
                                       "t1, reverse, fieldmap, magnitude, options (extra dmri-preproc options for that "
                                       "subject, e.g. --reverse-pe j); batch_subjects.tsv from --dry-run has this format")
    ap.add_argument("--jobs", default="auto", help="subjects at the same time (default auto: half the cores, "
                                                   "limited by memory: ~4.5 GB per run, +0.8 GB per core with "
                                                   "--autotrack); a memory guard also pauses runs when memory is low")
    ap.add_argument("--threads", type=int, help="cores per subject (default: all cores divided by --jobs)")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], help="passed to every run (default auto)")
    ap.add_argument("--workflow", help="run this workflow (file or preset name, see dmri-workflow presets) for every "
                                       "subject instead of dmri-preproc; options after -- then go to dmri-workflow run "
                                       "(e.g. --set eddy.iterations=3)")
    ap.add_argument("--subjects", help="only these subject ids (comma-separated) or a regular expression")
    ap.add_argument("--limit", type=int, help="only the first N subjects (e.g. a test on 4)")
    ap.add_argument("--no-t1", action="store_true", help="do not use T1 images even when found")
    ap.add_argument("--force", action="store_true", help="redo subjects that are already finished")
    ap.add_argument("--dry-run", action="store_true", help="list the subjects and the plan, run nothing")
    a = ap.parse_args(argv)
    if not a.input and not a.manifest:
        ap.error("give an input folder or --manifest")
    subjects = read_manifest(Path(a.manifest)) if a.manifest else discover(Path(a.input))
    if a.no_t1:
        for s in subjects:
            s.t1 = None
    if a.subjects:
        ids = set(a.subjects.split(","))
        subjects = [s for s in subjects if s.id in ids or re.fullmatch(a.subjects, s.id)]
    if a.limit:
        subjects = subjects[: a.limit]
    if not subjects:
        print("no subjects found (a DWI series needs a .bval file next to it); use --manifest for other layouts")
        return 2
    out = Path(a.out).expanduser()
    command = None
    plan_extra = list(extra)
    if a.workflow:
        from .workflow import plan as wf_plan
        from .workflow.cli import _apply_sets, _load
        sets = [extra[i + 1] for i, x in enumerate(extra) if x == "--set" and i + 1 < len(extra)]
        wf = _apply_sets(_load(a.workflow), sets)
        mods = [s["module"] for s in wf["steps"]]
        if "bundles.autotrack" in mods:
            plan_extra.append("--autotrack")
        problems = {}
        for s in subjects:
            ins = {"dwi": s.dwi, "t1": s.t1, "reverse": s.reverse, "fieldmap": s.fieldmap,
                   "fieldmap_magnitude": s.magnitude, "bval": s.bval, "bvec": s.bvec}
            try:
                wf_plan(wf, {k: v for k, v in ins.items() if v is not None})
            except ValueError as exc:
                problems[s.id] = str(exc).replace("workflow problems:\n  ", "").replace("\n  ", "; ")
        print(f"workflow {wf['name']!r}: " + " → ".join(mods))
        if problems:
            print(f"{len(problems)} subject(s) cannot run this workflow and will be skipped:")
            for sid, msg in list(problems.items())[:10]:
                print(f"  {sid}: {msg}")
            subjects = [s for s in subjects if s.id not in problems]
            if not subjects:
                return 2
        command = [sys.executable, "-m", "dmriplat.workflow.cli", "run", str(a.workflow)]
    jobs, threads, by_mem = plan_jobs(a.jobs, a.threads, extra=plan_extra)
    cores = os.cpu_count() or 1
    print(f"computer: {cores} cores, {total_memory_gb():.0f} GB memory (room for {by_mem} run{'s' if by_mem > 1 else ''} at once)")
    if jobs * threads > cores:
        print(f"note: {jobs} runs × {threads} cores = {jobs * threads} > {cores} cores (allowed: most steps use "
              "fewer cores than they are given)")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "batch_subjects.tsv", "w", encoding="utf-8") as f:
        f.write("subject\tdwi\tt1\treverse\tfieldmap\tmagnitude\toptions\tnotes\n")
        for s in subjects:
            f.write(f"{s.id}\t{s.dwi}\t{s.t1 or ''}\t{s.reverse or ''}\t{s.fieldmap or ''}\t{s.magnitude or ''}\t"
                    f"{' '.join(s.options)}\t{'; '.join(s.notes)}\n")
    n_t1 = sum(s.t1 is not None for s in subjects)
    n_rev = sum(s.reverse is not None for s in subjects)
    n_fm = sum(s.fieldmap is not None and s.reverse is None for s in subjects)
    print(f"{len(subjects)} subjects: {n_t1} with a T1, {n_rev} with a reverse phase-encoded scan, {n_fm} with a field map "
          f"(list: {out / 'batch_subjects.tsv'})")
    for s in subjects[:8]:
        print(f"  {s.id}: {s.dwi.name}" + (f" | T1 {s.t1.name}" if s.t1 else " | no T1")
              + (f" | reverse {s.reverse.name}" if s.reverse else "")
              + (f" | field map {s.fieldmap.name}" if s.fieldmap and not s.reverse else "")
              + (f"  ({'; '.join(s.notes)})" if s.notes else ""))
    if len(subjects) > 8:
        print(f"  … {len(subjects) - 8} more")
    print(f"plan: {jobs} subject{'s' if jobs > 1 else ''} at a time, {threads} core{'s' if threads > 1 else ''} each; dmri-preproc options: {' '.join(extra) or '(defaults)'}")
    if a.dry_run:
        print("dry run: nothing started. Check batch_subjects.tsv; fix with --manifest if needed.")
        return 0
    try:
        rows = run_batch(subjects, out, extra, jobs, threads, a.device, a.force, command=command,
                         memory_extra=plan_extra)
    except KeyboardInterrupt:
        return 130
    failed = [k for k, r in rows.items() if r["status"] == "FAILED"]
    print(f"finished: {sum(r['status'].startswith('done') for r in rows.values())} done, {len(failed)} failed"
          + (f" ({', '.join(failed[:10])}{' …' if len(failed) > 10 else ''})" if failed else "")
          + f"; status table: {out / 'batch_status.tsv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
