"""dmri-workflow: build and run modular workflows.

    dmri-workflow modules                         # every module, its inputs and parameters
    dmri-workflow presets                         # ready-made workflows
    dmri-workflow new full -o my.toml             # write a preset with all parameters, to edit
    dmri-workflow check my.toml --t1 T1w.nii.gz   # validate without running
    dmri-workflow run my.toml dwi.nii.gz -o out --t1 T1w.nii.gz [--set eddy.iterations=3]

A workflow file lists modules in order ([[step]] module = "…" plus parameters); a step can be
switched off with ``enabled = false``. Re-running the same command resumes: steps whose module,
parameters and input files are unchanged are skipped (``--restart`` runs everything again).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(spec: str) -> dict:
    from . import load_workflow, preset
    from .presets import PRESETS
    if spec in PRESETS:
        return preset(spec)
    if not Path(spec).exists():
        raise SystemExit(f"error: {spec!r} is neither a workflow file nor a preset ({', '.join(PRESETS)})")
    return load_workflow(spec)


def _apply_sets(wf: dict, sets: list) -> dict:
    for s in sets or []:
        if "=" not in s or "." not in s.split("=", 1)[0]:
            raise SystemExit(f"error: --set expects module.param=value, got {s!r}")
        key, val = s.split("=", 1)
        mod, par = key.rsplit(".", 1)
        hits = [st for st in wf["steps"] if st["module"] == mod]
        if not hits:   # a unique prefix is enough: "connectome.atlases" for connectome.act
            hits = [st for st in wf["steps"] if st["module"].split(".")[0] == mod]
            if len({st["module"] for st in hits}) > 1:
                raise SystemExit(f"error: --set {key}: {mod!r} matches several modules "
                                 f"({', '.join(sorted({st['module'] for st in hits}))}); use the full name")
        if not hits:
            raise SystemExit(f"error: --set {key}: module {mod!r} is not in this workflow")
        try:
            v = json.loads(val)
        except json.JSONDecodeError:
            v = val
        for st in hits:
            st.setdefault("params", {})[par] = v
    return wf


def _inputs_parser(p):
    p.add_argument("--t1")
    p.add_argument("--reverse", help="reverse phase-encoded b0 scan")
    p.add_argument("--fieldmap", help="BIDS *_phasediff / *_phase1 / *_fieldmap")
    p.add_argument("--fieldmap-magnitude")
    p.add_argument("--bval")
    p.add_argument("--bvec")
    p.add_argument("--json", dest="sidecar")
    p.add_argument("--pe-dir")
    p.add_argument("--readout-time", type=float)
    p.add_argument("--reverse-pe")
    p.add_argument("--reverse-readout-time", type=float)
    p.add_argument("--models-dir", help="Synb0 models folder")
    p.add_argument("--tractseg-models")
    p.add_argument("--autotrack-models")
    p.add_argument("--connectome-atlas-dir")
    p.add_argument("--freesurfer-dir", help="FreeSurfer/FastSurfer subject folder for connectome.act cortex=surface")


def _inputs(a, dwi=None) -> tuple[dict, dict]:
    inputs = {"dwi": dwi, "t1": a.t1, "reverse": a.reverse, "fieldmap": a.fieldmap,
              "fieldmap_magnitude": a.fieldmap_magnitude, "bval": a.bval, "bvec": a.bvec, "sidecar": a.sidecar}
    settings = {k: v for k, v in {"pe_dir": a.pe_dir, "readout_time": a.readout_time, "reverse_pe": a.reverse_pe,
                                  "reverse_readout_time": a.reverse_readout_time, "models_directory": a.models_dir,
                                  "tractseg_models": a.tractseg_models, "autotrack_models": a.autotrack_models,
                                  "connectome_atlas_dir": a.connectome_atlas_dir,
                                  "freesurfer_dir": getattr(a, "freesurfer_dir", None)}.items() if v is not None}
    return {k: v for k, v in inputs.items() if v is not None}, settings


def main(argv=None) -> int:
    from . import REGISTRY, dump_workflow, plan, run_workflow, schema
    from .presets import PRESETS
    ap = argparse.ArgumentParser(prog="dmri-workflow", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modules", help="list the modules")
    m.add_argument("--json", action="store_true")
    sub.add_parser("presets", help="list the ready-made workflows")
    n = sub.add_parser("new", help="write a preset (all parameters, with notes) to a file to edit")
    n.add_argument("preset", choices=list(PRESETS))
    n.add_argument("-o", "--out", required=True)
    c = sub.add_parser("check", help="validate a workflow for the given inputs")
    c.add_argument("workflow")
    c.add_argument("dwi", nargs="?", help="the subject's DWI (optional: checks its inputs too)")
    c.add_argument("--set", action="append", default=[])
    _inputs_parser(c)
    r = sub.add_parser("run", help="run a workflow on one subject")
    r.add_argument("workflow", help="workflow file (.toml / .json) or preset name")
    r.add_argument("dwi")
    r.add_argument("-o", "--out", required=True)
    r.add_argument("--set", action="append", default=[], metavar="MODULE.PARAM=VALUE")
    r.add_argument("--restart", action="store_true", help="run every step again (no resume)")
    r.add_argument("--threads", type=int)
    r.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "torch-cpu"])
    _inputs_parser(r)
    a = ap.parse_args(argv)

    if a.cmd == "modules":
        if a.json:
            print(json.dumps(schema(), indent=1))
            return 0
        role = None
        for mod in REGISTRY.values():
            if mod.role != role:
                role = mod.role
                print(f"\n{role.upper()}")
            print(f"  {mod.name:<22} {mod.title}")
            need = ", ".join(x.replace("|", " or ") for x in mod.requires)
            print(f"  {'':<22} needs: {need or '-'}; gives: {', '.join(mod.provides) or '-'}")
            for k, p in mod.params.items():
                ch = f" [{', '.join(map(str, p.choices))}]" if p.choices else ""
                print(f"  {'':<22}   {k} = {p.default!r}{ch}  {p.help}")
        return 0
    if a.cmd == "presets":
        for k, v in PRESETS.items():
            print(f"{k:<22} {v['description']}\n{'':<22} " + " → ".join(s["module"] for s in v["steps"]))
        return 0
    if a.cmd == "new":
        from . import preset
        Path(a.out).write_text(dump_workflow(preset(a.preset), with_defaults=True), encoding="utf-8")
        print(f"wrote {a.out}: edit it (change parameters, add or remove [[step]] blocks), then: "
              f"dmri-workflow run {a.out} <dwi> -o <out>")
        return 0
    wf = _apply_sets(_load(a.workflow), a.set)
    inputs, settings = _inputs(a, getattr(a, "dwi", None) or "dwi")
    try:
        steps = plan(wf, inputs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if a.cmd == "check":
        print("workflow OK: " + " → ".join(m.name for m, _ in steps))
        return 0
    from .. import accel
    accel.set_device(a.device)
    accel.set_threads(a.threads)
    try:
        s = run_workflow(wf, inputs, a.out, settings=settings, resume=not a.restart,
                         log=lambda msg: print(msg, file=sys.stderr))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: s[k] for k in ("workflow", "modules", "total_minutes")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
