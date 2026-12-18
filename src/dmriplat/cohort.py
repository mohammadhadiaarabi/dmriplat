"""Study workspace: review a whole cohort, link scans to participant data, keep review decisions.

Everything here reads what the pipeline already wrote (``pipeline.json``, the step reports and
``qa_checks.json``) and two entries of the workspace file (``workspace.json``):

* ``metadata`` — a participant table (CSV/TSV, e.g. BIDS ``participants.tsv``) matched to the
  scans by participant and, when given, session;
* ``review`` — a decision per scan (accept, review, exclude, reprocess) with a note, the
  reviewer and the time, and the history of earlier decisions, so collaborators can rebuild how
  the final analysis sample was chosen.

The automatic status of a scan:

* ``failed`` — its last run failed (or was interrupted) and it has no finished result;
* ``not processed`` — never run (``running`` / ``queued`` while a job is under way);
* ``review`` — processed, but a QA check failed (the thresholds of the QA report) or a
  measure is unusual for the cohort: more than 3.5 robust standard deviations (median ± 1.4826 ×
  median absolute deviation) from scans with the same protocol, when there are at least 8 of them;
* ``pass`` — processed with no flag.

A reviewer's decision is kept beside the automatic status and never replaced by it.

    dmri-cohort summary ~/dmriplat_workspace
    dmri-cohort metadata ~/dmriplat_workspace participants.tsv
    dmri-cohort review ~/dmriplat_workspace sub-01 exclude --note "motion artefact in the b2800 shell"
    dmri-cohort export ~/dmriplat_workspace study.csv --sample      # the analysis sample only
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import time
from pathlib import Path

DECISIONS = ("accept", "review", "exclude", "reprocess")
OUTLIER_Z = 3.5
OUTLIER_MIN_N = 8

# cohort measures: column, label, which side is suspicious ("high", "low" or "both")
MEASURES = [
    ("max_translation_mm", "Max translation (mm)", "high"),
    ("mean_fd_mm", "Mean framewise displacement (mm)", "high"),
    ("outlier_slices_pct", "Slice dropouts (% of DW slices)", "high"),
    ("snr_b0", "SNR (b0)", "low"),
    ("b0_agreement_after", "Distortion: b0 agreement after", "low"),
    ("brain_volume_ml", "Brain mask volume (ml)", "both"),
    ("tensor_residual", "Tensor fit residual", "high"),
    ("FA_median", "FA median (brain)", "both"),
    ("WM_MD", "MD median, white matter (mm²/s)", "both"),
]


# ----------------------------------------------------------------------------- identifiers
def split_id(sid: str) -> tuple[str, str]:
    """'sub-01_ses-pre' → ('01', 'pre'); 'sub-01' → ('01', ''); 'P7' → ('P7', '')."""
    m = re.match(r"^(?:sub-)?(.+?)(?:_ses-([^_]+))?(?:_.*)?$", str(sid))
    if not m:
        return str(sid), ""
    return m.group(1), m.group(2) or ""


def _norm(x) -> str:
    s = str(x or "").strip()
    s = re.sub(r"^(sub|ses)-", "", s, flags=re.I)
    return s.lower()


def _num(x):
    s = _norm(x)
    return str(int(s)) if s.isdigit() else None


# ----------------------------------------------------------------------------- metadata
ID_COLS = ("participant_id", "participant", "subject_id", "subject", "sub", "id", "src_subject_id")
SES_COLS = ("session_id", "session", "ses", "visit", "timepoint")


def read_table(text: str) -> tuple[list[str], list[dict]]:
    """A CSV or TSV (decided from the header line) as column names and rows of strings."""
    text = text.lstrip("\ufeff")
    head = text.splitlines()[0] if text.strip() else ""
    delim = "\t" if head.count("\t") >= max(head.count(","), head.count(";")) and "\t" in head else (
        ";" if head.count(";") > head.count(",") else ",")
    rd = csv.DictReader(io.StringIO(text), delimiter=delim)
    cols = [c.strip() for c in (rd.fieldnames or [])]
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items() if k is not None} for r in rd]
    return cols, rows


def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def match_metadata(scan_ids: list[str], cols: list[str], rows: list[dict], id_col: str | None = None,
                   ses_col: str | None = None) -> dict:
    """Match table rows to scans. Returns the matches and everything that did not match cleanly:
    duplicate rows, rows without a scan, scans without a row, and matches made only by number
    (sub-007 ↔ 7), which are kept but listed so they can be checked."""
    id_col = id_col or _pick(cols, ID_COLS) or (cols[0] if cols else None)
    if id_col is None:
        raise ValueError("the table has no columns")
    ses_col = ses_col if ses_col is not None else _pick(cols, SES_COLS)
    keyed: dict = {}
    duplicates = []
    for i, r in enumerate(rows):
        if not r.get(id_col):
            continue
        key = (_norm(r[id_col]), _norm(r.get(ses_col, "")) if ses_col else "")
        if key in keyed:
            duplicates.append({"row": i + 2, "participant": r[id_col], "session": r.get(ses_col, "") if ses_col else "",
                               "first_row": keyed[key][0] + 2})
            continue
        keyed[key] = (i, r)
    matched, by_number, used = {}, [], set()
    for sid in scan_ids:
        p, s = split_id(sid)
        cand = [(p.lower(), s.lower()), (p.lower(), "")] if ses_col else [(p.lower(), "")]
        hit = next((k for k in cand if k in keyed), None)
        if hit is None and _num(p) is not None:  # sub-007 vs 7
            for k in keyed:
                if _num(k[0]) == _num(p) and (k[1] in (s.lower(), "")):
                    hit = k
                    by_number.append({"scan": sid, "row_id": keyed[k][1][id_col]})
                    break
        if hit is not None:
            matched[sid] = {c: v for c, v in keyed[hit][1].items() if c not in (id_col, ses_col)}
            used.add(hit)
    unmatched_rows = [{"row": i + 2, "participant": r[id_col], "session": r.get(ses_col, "") if ses_col else ""}
                      for k, (i, r) in keyed.items() if k not in used]
    return {"id_column": id_col, "session_column": ses_col,
            "columns": [c for c in cols if c not in (id_col, ses_col)], "matched": matched,
            "scans_without_metadata": [s for s in scan_ids if s not in matched],
            "rows_without_scan": unmatched_rows, "duplicate_rows": duplicates, "matched_by_number": by_number}


def import_metadata(ws, text: str, source: str = "", id_col=None, ses_col=None) -> dict:
    cols, rows = read_table(text)
    res = match_metadata(list(ws.get()["subjects"]), cols, rows, id_col, ses_col)
    rep = {k: v for k, v in res.items() if k != "matched"}
    rep.update(source=source, imported=time.time(), n_rows=len(rows), n_matched=len(res["matched"]))
    ws.update(lambda d: d.__setitem__("metadata", {"values": res["matched"], "report": rep}))
    return rep


# ----------------------------------------------------------------------------- per-scan facts
def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _last_job(jobs: dict, sid: str):
    js = [j for j in jobs.values() if j.get("subject") == sid]
    return max(js, key=lambda j: j.get("finished") or j.get("started") or j.get("created") or 0) if js else None


def scan_row(sid: str, rec: dict, out_dir: Path, last_job: dict | None) -> dict:
    """Acquisition, processing state and measures of one scan, from the files the pipeline wrote."""
    part, ses = split_id(sid)
    row = {"scan": sid, "participant": part, "session": ses,
           "has_t1": bool(rec.get("t1")), "has_reverse": bool(rec.get("reverse")),
           "has_fieldmap": bool(rec.get("fieldmap"))}
    pj = Path(out_dir) / "pipeline.json"
    p = _json(pj) if pj.exists() else {}
    st = p.get("steps", {})
    imp = _json(st.get("import", {}).get("report", "")) if st else {}
    if not imp:  # not processed yet: read what can be read from the series itself
        imp = {}
        try:
            sc = _json(Path(rec["dwi"]).with_name(Path(rec["dwi"]).name.replace(".nii.gz", ".json").replace(".nii", ".json")))
            imp = {"acquisition": {"metadata": sc}}
        except Exception:
            pass
    md = (imp.get("acquisition") or {}).get("metadata") or {}
    row["scanner"] = " ".join(str(x) for x in (md.get("Manufacturer"), md.get("ManufacturersModelName")) if x) or None
    row["field_T"] = _f(md.get("MagneticFieldStrength"))
    row["protocol_name"] = md.get("ProtocolName") or md.get("SeriesDescription")
    sh = (imp.get("gradients") or {}).get("shells") or []
    if sh:
        row["shells"] = "/".join(str(int(round(s.get("b", 0)))) for s in sh)
        row["n_directions"] = sum(int(s.get("n", s.get("count", 0)) or 0) for s in sh if s.get("b", 0) > 50) or None
    vox = (imp.get("image") or {}).get("voxel_sizes_mm")
    if vox:
        row["voxel_mm"] = "×".join(f"{v:g}" for v in vox[:3])
    # the protocol used to compare like with like: shells and voxel size (and scanner when known)
    row["protocol"] = " | ".join(str(x) for x in (row.get("shells"), row.get("voxel_mm"), row.get("scanner")) if x) or None

    # processing state
    js = (last_job or {}).get("status")
    if pj.exists():
        row["state"] = "processed"
    elif js in ("failed", "interrupted", "cancelled"):
        row["state"] = "failed" if js != "cancelled" else "not processed"
    elif js in ("running", "queued"):
        row["state"] = js
    else:
        row["state"] = "not processed"
    if js == "failed":
        row["last_error"] = (last_job or {}).get("error") or f"return code {(last_job or {}).get('returncode')}"
    if not pj.exists():
        return row

    row["minutes"] = _f(p.get("total_minutes"))
    row["peak_memory_gb"] = _f(p.get("peak_memory_gb_max"))
    row["qa_report"] = p.get("qa_report")
    ed = _json(st.get("eddy", {}).get("report", "")) if "eddy" in st else {}
    mo, ol = ed.get("motion") or {}, ed.get("outliers") or {}
    row["max_translation_mm"] = _f(mo.get("max_translation_mm"))
    row["max_rotation_deg"] = _f(mo.get("max_rotation_deg"))
    row["mean_fd_mm"] = _f(mo.get("mean_framewise_displacement_mm"))
    row["outlier_slices_pct"] = _f(ol.get("percent_of_dw_slices"))
    sd = _json(st.get("sdc", {}).get("report", "")) if "report" in st.get("sdc", {}) else {}
    row["b0_agreement_after"] = _f(sd.get("agreement_after"))
    row["distortion_route"] = sd.get("method") or ("reverse scan" if sd.get("reverse") else
                                                  ("field map" if st.get("sdc", {}).get("route") == "fieldmap" else
                                                   ("T1" if sd.get("t1") else ("none" if st.get("sdc", {}).get("skipped") else None))))
    tr = _json(st.get("tensor", {}).get("report", "")) if "tensor" in st else {}
    row["FA_median"] = _f(tr.get("FA_median_brain"))
    row["WM_MD"] = _f(tr.get("MD_median_white_matter_mm2_s"))
    row["tensor_residual"] = _f(tr.get("residual_rms_median"))
    qc = _json(Path(out_dir) / "qa_checks.json")
    if qc:
        row["snr_b0"] = _f((qc.get("metrics") or {}).get("snr_b0"))
        row["brain_volume_ml"] = _f(qc.get("brain_volume_ml"))
        row["qa_flags"] = [f"{c['label']}: {c['value']}" for c in qc.get("checks", []) if not c.get("ok")]
    else:  # reports written before 0.27: the checks that can be redone from the step reports
        flags = []
        if row["max_translation_mm"] is not None and (row["max_translation_mm"] >= 3 or (row["max_rotation_deg"] or 0) >= 3):
            flags.append(f"Head motion: max {row['max_translation_mm']} mm / {row['max_rotation_deg']}°")
        if (row["outlier_slices_pct"] or 0) >= 2:
            flags.append(f"Slice dropouts replaced: {row['outlier_slices_pct']} % of diffusion slices")
        if row["b0_agreement_after"] is not None and row["b0_agreement_after"] <= 0.9 and sd.get("reverse"):
            flags.append(f"Distortion: b0 agreement {row['b0_agreement_after']}")
        if (row["tensor_residual"] or 0) >= 0.08:
            flags.append(f"Tensor fit residual: {row['tensor_residual']}")
        gc = imp.get("gradient_check") or {}
        if gc and gc.get("status") != "ok":
            flags.append(f"Gradient orientation: {gc.get('status')}")
        row["qa_flags"] = flags
        row["qa_checks_source"] = "step reports (QA report from before 0.27)"
    out = Path(out_dir)
    for d in (out / "TRACTSEG").glob("*/tractseg.json") if (out / "TRACTSEG").exists() else []:
        tj = _json(d)
        row["bundles_empty"] = len(tj.get("empty_bundles", []))
    cj = _json(out / "CONNECTOME" / "connectome.json") if (out / "CONNECTOME" / "connectome.json").exists() else {}
    for a, g in (cj.get("atlases") or {}).items():
        if "400" in a or len(cj["atlases"]) == 1:
            row["connectome_atlas"] = a
            row["connectome_unconnected_nodes"] = g.get("nodes_without_connections")
            row["connectome_efficiency"] = _f(g.get("global_efficiency"))
    return row


# ----------------------------------------------------------------------------- cohort
def robust_z(values: list) -> list:
    v = [x for x in values if x is not None]
    if len(v) < 2:
        return [None] * len(values)
    s = sorted(v)
    med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
    dev = sorted(abs(x - med) for x in v)
    mad = (dev[len(dev) // 2] if len(dev) % 2 else 0.5 * (dev[len(dev) // 2 - 1] + dev[len(dev) // 2])) * 1.4826
    if mad <= 0:
        mad = 1e-12 * max(1.0, abs(med))
    return [None if x is None else (x - med) / mad for x in values]


def flag_outliers(rows: list[dict], z: float = OUTLIER_Z, min_n: int = OUTLIER_MIN_N) -> None:
    """Adds ``cohort_flags`` to processed rows: measures unusual within the same protocol."""
    groups: dict = {}
    for r in rows:
        if r.get("state") == "processed":
            groups.setdefault(r.get("protocol") or "?", []).append(r)
    for rs in groups.values():
        for r in rs:
            r.setdefault("cohort_flags", [])
        if len(rs) < min_n:
            for r in rs:
                r["cohort_note"] = f"only {len(rs)} scans with this protocol: no cohort comparison (needs {min_n})"
            continue
        for col, label, side in MEASURES:
            zs = robust_z([r.get(col) for r in rs])
            for r, zz in zip(rs, zs):
                if zz is None:
                    continue
                if (side in ("high", "both") and zz > z) or (side in ("low", "both") and zz < -z):
                    r["cohort_flags"].append(f"{label}: {r[col]:.4g}, unusual for the cohort ({zz:+.1f} robust SD)")


def auto_status(row: dict) -> str:
    st = row.get("state")
    if st != "processed":
        return st or "not processed"
    return "review" if (row.get("qa_flags") or row.get("cohort_flags")) else "pass"


def in_sample(row: dict) -> bool:
    """The analysis sample: processed scans a reviewer accepted, or that passed and were not
    excluded or sent back for review/reprocessing."""
    d = (row.get("decision") or {}).get("decision")
    if row.get("state") != "processed" or d in ("exclude", "reprocess", "review"):
        return False
    return d == "accept" or row.get("auto_status") == "pass"


def cohort(ws) -> dict:
    data = ws.get()
    subs, jobs = data.get("subjects", {}), data.get("jobs", {})
    meta = data.get("metadata") or {}
    review = data.get("review") or {}
    rows = []
    for sid, rec in subs.items():
        try:
            out = ws.out_dir(sid)
        except Exception:
            out = Path(rec.get("out") or "")
        r = scan_row(sid, rec, out, _last_job(jobs, sid))
        rows.append(r)
    flag_outliers(rows)
    for r in rows:
        r["auto_status"] = auto_status(r)
        r["reasons"] = (r.get("qa_flags") or []) + (r.get("cohort_flags") or [])
        r["metadata"] = (meta.get("values") or {}).get(r["scan"], {})
        r["decision"] = review.get(r["scan"])
        r["in_sample"] = in_sample(r)
    rows.sort(key=lambda r: r["scan"])
    n = lambda f: sum(1 for r in rows if f(r))
    summary = {
        "scans": len(rows), "participants": len({r["participant"] for r in rows}),
        "processed": n(lambda r: r["state"] == "processed"),
        "passed": n(lambda r: r["auto_status"] == "pass"),
        "need_review": n(lambda r: r["auto_status"] == "review"),
        "failed": n(lambda r: r["state"] == "failed"),
        "running_or_queued": n(lambda r: r["state"] in ("running", "queued")),
        "not_processed": n(lambda r: r["state"] == "not processed"),
        "reviewed": n(lambda r: bool(r["decision"])),
        "excluded": n(lambda r: (r["decision"] or {}).get("decision") == "exclude"),
        "to_reprocess": n(lambda r: (r["decision"] or {}).get("decision") == "reprocess"),
        "analysis_sample": n(lambda r: r["in_sample"]),
        "missing_t1": n(lambda r: not r["has_t1"]),
        "missing_distortion_scan": n(lambda r: not (r["has_reverse"] or r["has_fieldmap"])),
    }
    protocols: dict = {}
    for r in rows:
        k = r.get("protocol") or "unknown (not processed yet)"
        protocols.setdefault(k, {"protocol": k, "scans": 0, "scanner": r.get("scanner"), "shells": r.get("shells"),
                                 "voxel_mm": r.get("voxel_mm"), "field_T": r.get("field_T")})
        protocols[k]["scans"] += 1
    return {"summary": summary, "rows": rows, "measures": [{"key": k, "label": l, "side": s} for k, l, s in MEASURES],
            "protocols": sorted(protocols.values(), key=lambda p: -p["scans"]),
            "metadata": meta.get("report"), "metadata_columns": (meta.get("report") or {}).get("columns", []),
            "outlier_rule": f"robust z > {OUTLIER_Z} within a protocol with at least {OUTLIER_MIN_N} scans"}


def set_decision(ws, scan: str, decision: str | None, note: str = "", reviewer: str = "") -> dict:
    """Record a reviewer's decision (None clears it); earlier decisions stay in the history."""
    if decision is not None and decision not in DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")

    def upd(d):
        if scan not in d.get("subjects", {}):
            raise KeyError(scan)
        rv = d.setdefault("review", {})
        old = rv.get(scan) or {}
        same = (old.get("decision"), old.get("note", ""), old.get("reviewer", "")) == (decision, note, reviewer)
        hist = old.get("history", []) + ([{k: old[k] for k in ("decision", "note", "reviewer", "time") if k in old}]
                                         if old.get("decision") and not same else [])
        rv[scan] = {"decision": decision, "note": note, "reviewer": reviewer, "time": time.time(), "history": hist}
        if decision is None:
            rv[scan]["decision"] = None
    ws.update(upd)
    return ws.get()["review"][scan]


EXPORT_COLS = ["scan", "participant", "session", "auto_status", "decision", "decision_note", "reviewer",
               "in_sample", "reasons", "state", "scanner", "field_T", "shells", "n_directions", "voxel_mm",
               "has_t1", "has_reverse", "distortion_route", "max_translation_mm", "max_rotation_deg", "mean_fd_mm",
               "outlier_slices_pct", "snr_b0", "b0_agreement_after", "brain_volume_ml", "tensor_residual",
               "FA_median", "WM_MD", "bundles_empty", "connectome_atlas", "connectome_efficiency", "minutes"]


def export_rows(c: dict, sample_only: bool = False) -> tuple[list[str], list[dict]]:
    mcols = c.get("metadata_columns") or []
    out = []
    for r in c["rows"]:
        if sample_only and not r["in_sample"]:
            continue
        d = r.get("decision") or {}
        e = {k: r.get(k) for k in EXPORT_COLS}
        e.update(decision=d.get("decision"), decision_note=d.get("note"), reviewer=d.get("reviewer"),
                 reasons="; ".join(r.get("reasons") or []))
        e.update({m: (r.get("metadata") or {}).get(m) for m in mcols})
        out.append(e)
    return EXPORT_COLS + list(mcols), out


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-cohort", description="Study workspace: cohort QA, participant data "
                                "and review decisions for the subjects of a dmriplat workspace.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="counts, protocols and the scans that need review")
    s.add_argument("workspace")
    m = sub.add_parser("metadata", help="import a participant table (CSV/TSV, e.g. participants.tsv)")
    m.add_argument("workspace")
    m.add_argument("table")
    m.add_argument("--id-column")
    m.add_argument("--session-column")
    r = sub.add_parser("review", help="record a decision for one scan")
    r.add_argument("workspace")
    r.add_argument("scan")
    r.add_argument("decision", choices=DECISIONS + ("clear",))
    r.add_argument("--note", default="")
    r.add_argument("--reviewer", default="")
    e = sub.add_parser("export", help="write the cohort table (CSV)")
    e.add_argument("workspace")
    e.add_argument("csv")
    e.add_argument("--sample", action="store_true", help="only the analysis sample")
    a = p.parse_args(argv)
    from .gui.server import Workspace
    ws = Workspace(Path(a.workspace))
    try:
        if a.cmd == "summary":
            c = cohort(ws)
            for k, v in c["summary"].items():
                print(f"{k.replace('_', ' '):>26}: {v}")
            print("\nprotocols:")
            for pr in c["protocols"]:
                print(f"  {pr['scans']:>4} × {pr['protocol']}")
            rv = [r for r in c["rows"] if r["auto_status"] in ("review", "failed")]
            if rv:
                print("\nto look at:")
                for r in rv:
                    print(f"  {r['scan']}: {r['auto_status']}" + (f" — {'; '.join(r['reasons'])}" if r["reasons"] else
                                                                   f" — {r.get('last_error', '')}"))
        elif a.cmd == "metadata":
            rep = import_metadata(ws, Path(a.table).read_text(encoding="utf-8-sig"), str(a.table),
                                  a.id_column, a.session_column)
            print(f"{rep['n_matched']} scans matched ({rep['n_rows']} rows; id column '{rep['id_column']}'"
                  + (f", session column '{rep['session_column']}'" if rep["session_column"] else "") + ")")
            for k, lbl in (("scans_without_metadata", "scans without a row"), ("rows_without_scan", "rows without a scan"),
                           ("duplicate_rows", "duplicate rows (only the first is used)"),
                           ("matched_by_number", "matched by number only — check these")):
                if rep[k]:
                    print(f"{lbl}: {len(rep[k])}")
                    for x in rep[k][:20]:
                        print(f"   {x}")
        elif a.cmd == "review":
            d = set_decision(ws, a.scan, None if a.decision == "clear" else a.decision, a.note, a.reviewer)
            print(f"{a.scan}: {d['decision'] or 'decision cleared'}")
        elif a.cmd == "export":
            cols, rows = export_rows(cohort(ws), a.sample)
            write_csv(a.csv, cols, rows)
            print(f"wrote {len(rows)} rows to {a.csv}")
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
