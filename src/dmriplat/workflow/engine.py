"""Module registry and workflow engine.

A *module* is one processing step with declared inputs ("requires"), outputs ("provides") and
parameters. A *workflow* is an ordered list of modules with their parameters, written as TOML:

    [workflow]
    name = "single-shell, field map"

    [[step]]
    module = "denoise.mppca"

    [[step]]
    module = "distortion.fieldmap"

    [[step]]
    module = "eddy"
    iterations = 3

The engine checks the whole workflow before running anything (every module's inputs must come
from the subject's files or from an earlier module), runs the steps, records each one, and on a
re-run skips steps whose module, parameters and input files are unchanged (``resume``).
Artifacts are named files or values shared between modules: "dwi" (the current series, with
"bval", "bvec", "sidecar"), "t1", "reverse", "fieldmap", "field_hz", "preprocessed", "mask",
"fa", "md", "wmfod", "peaks.csd", "peaks.gqi", "qa", …
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


# ----------------------------------------------------------------------------- modules
@dataclass
class Param:
    default: object
    help: str = ""
    choices: tuple | None = None          # allowed values (for lists: allowed items)
    kind: str | None = None               # "int", "float", "bool", "str", "list"

    def check(self, name, value):
        kind = self.kind or type(self.default).__name__
        if kind == "list":
            vals = value if isinstance(value, (list, tuple)) else [v for v in str(value).split(",") if v]
            if self.choices:
                bad = [v for v in vals if v not in self.choices]
                if bad:
                    raise ValueError(f"{name}: {bad} not in {list(self.choices)}")
            return list(vals)
        if kind == "bool":
            if isinstance(value, str):
                if value.lower() not in ("true", "false", "yes", "no", "1", "0"):
                    raise ValueError(f"{name}: expected true/false, got {value!r}")
                return value.lower() in ("true", "yes", "1")
            return bool(value)
        if kind in ("int", "float"):
            try:
                v = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name}: expected a number, got {value!r}") from None
            if kind == "int":
                if v != int(v):
                    raise ValueError(f"{name}: expected a whole number, got {value!r}")
                v = int(v)
            if self.choices and v not in self.choices:
                raise ValueError(f"{name}: {value!r} not in {list(self.choices)}")
            return v
        if self.choices and value not in self.choices:
            raise ValueError(f"{name}: {value!r} not in {list(self.choices)}")
        return value


@dataclass
class Module:
    name: str
    role: str                              # "input", "preprocessing", "model", "tractography", "bundles", "connectome", "report"
    title: str
    run: Callable                          # run(ctx, **params) -> dict of provided artifacts
    requires: tuple = ()                   # each item: an artifact, or "a|b" (any one of them)
    optional: tuple = ()                   # used when present
    provides: tuple = ()
    params: dict = field(default_factory=dict)
    doc: str = ""
    cache: bool = True                     # False: always re-run (cheap steps whose objects later steps need)
    stage: str = "any"                     # "pre" (before PREPROCESSED is written), "post", or "any"

    def resolve(self, given: dict) -> dict:
        unknown = set(given) - set(self.params)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                             f"known: {sorted(self.params) or 'none'}")
        return {k: (p.check(f"{self.name}.{k}", given[k]) if k in given else p.default) for k, p in self.params.items()}


REGISTRY: dict[str, Module] = {}


def module(name, role, title, requires=(), provides=(), optional=(), params=None, cache=True, stage="any"):
    """Decorator: register ``fn(ctx, **params)`` as a workflow module."""
    def wrap(fn):
        REGISTRY[name] = Module(name, role, title, fn, tuple(requires), tuple(optional), tuple(provides),
                                dict(params or {}), (fn.__doc__ or "").strip(), cache, stage)
        return fn
    return wrap


def schema() -> list:
    """All modules as plain data (for the GUI and ``dmri-workflow modules``)."""
    def p(x: Param):
        return {"default": x.default, "help": x.help, "choices": list(x.choices) if x.choices else None,
                "kind": x.kind or type(x.default).__name__}
    return [{"name": m.name, "role": m.role, "title": m.title, "doc": m.doc, "requires": list(m.requires),
             "optional": list(m.optional), "provides": list(m.provides), "params": {k: p(v) for k, v in m.params.items()}}
            for m in REGISTRY.values()]


# ----------------------------------------------------------------------------- workflow files
def load_workflow(path_or_text) -> dict:
    """TOML or JSON file (or text) → {"name", "description", "steps": [{"module", "params"}]}."""
    import tomllib
    p = Path(str(path_or_text))
    text = p.read_text(encoding="utf-8") if (len(str(path_or_text)) < 4096 and p.exists()) else str(path_or_text)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = tomllib.loads(text)
    wf = raw.get("workflow", {})
    steps = []
    for i, s in enumerate(raw.get("step", raw.get("steps", []))):
        s = dict(s)
        if "module" not in s:
            raise ValueError(f"step {i + 1}: no 'module'")
        name = s.pop("module")
        enabled = s.pop("enabled", True)
        if enabled:
            steps.append({"module": name, "params": s})
    return {"name": wf.get("name", p.stem if p.exists() else "workflow"), "description": wf.get("description", ""),
            "steps": steps}


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def dump_workflow(wf: dict, with_defaults: bool = False) -> str:
    """Workflow → TOML text (``with_defaults``: write every parameter, commented with its help)."""
    out = ["[workflow]", f"name = {_toml_value(wf.get('name', 'workflow'))}"]
    if wf.get("description"):
        out.append(f"description = {_toml_value(wf['description'])}")
    for s in wf["steps"]:
        m = REGISTRY.get(s["module"])
        out += ["", "[[step]]", f"module = {_toml_value(s['module'])}" + (f"   # {m.title}" if m else "")]
        params = dict(s.get("params", {}))
        if with_defaults and m:
            for k, p in m.params.items():
                v = params.pop(k, p.default)
                note = p.help + (f" (one of {', '.join(map(str, p.choices))})" if p.choices else "")
                out.append(f"{k} = {_toml_value(v)}" + (f"   # {note}" if note else ""))
        for k, v in params.items():
            out.append(f"{k} = {_toml_value(v)}")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- running
class _Steps(dict):
    """Step records that remember which ones the current module wrote."""

    def __init__(self, *a):
        super().__init__(*a)
        self.written: set = set()

    def __setitem__(self, k, v):
        self.written.add(k)
        super().__setitem__(k, v)


def earlier_records(out: Path, dwi) -> dict:
    """``pipeline.json`` of the run that made the preprocessed series ``dwi`` in this folder (or that
    analysed the same file), without the steps whose files are gone; {} if there is none."""
    try:
        prev = json.loads((Path(out) / "pipeline.json").read_text(encoding="utf-8"))
        here = Path(dwi).resolve().parent == (Path(out) / "PREPROCESSED").resolve()
        if not here and Path(prev.get("input") or "?").resolve() != Path(dwi).resolve():
            return {}
    except (OSError, ValueError, TypeError):
        return {}

    def there(rec):
        return not isinstance(rec, dict) or all(not isinstance(v, str) or not Path(v).is_absolute() or Path(v).exists()
                                                for v in rec.values())
    prev["steps"] = {k: v for k, v in (prev.get("steps") or {}).items() if there(v)}
    return prev


class Context:
    """What modules share: artifacts, QA step records, settings, the output folder and log."""

    def __init__(self, out: Path, inputs: dict, settings: dict, log):
        self.out = Path(out)
        self.work = self.out / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.art = {k: v for k, v in inputs.items() if v is not None}
        self.settings = settings
        self.steps: dict = _Steps()             # QA-compatible records (as dmri-preproc writes them)
        self.objects: dict = {}              # in-memory results (import report, tensor fit)
        self.log = log

    def has(self, name):
        return name in self.art and self.art[name] is not None


_HASHES: dict = {}


# Steps whose method changed: a result made before the change is computed again, not reused.
REVISIONS = {k: "0.35.0: FastWarp alignment to the template" for k in ("connectome.act", "cerebellum", "bundles.autotrack")}


def _fingerprint(v) -> str:
    """Files by content (SHA-256, cached per path/size/mtime): cheap steps such as the tensor fit
    re-run and rewrite their outputs unchanged, and an identical file must not make every later
    step look out of date."""
    if isinstance(v, (str, Path)) and Path(v).exists() and Path(v).is_file():
        st = Path(v).stat()
        key = (str(Path(v).resolve()), st.st_size, st.st_mtime_ns)
        if key not in _HASHES:
            h = hashlib.sha256()
            with open(v, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            _HASHES[key] = h.hexdigest()
        return _HASHES[key]
    return json.dumps(v, sort_keys=True, default=str)


def _available(req: str, have: set) -> bool:
    return any(r in have for r in req.split("|"))


def plan(wf: dict, inputs: dict) -> list:
    """Check the workflow before running: modules exist, parameters valid, every module's inputs
    available, preprocessing before analysis. Returns [(module, params)]; raises ValueError with
    every problem found."""
    errors, out = [], []
    have = {k for k, v in inputs.items() if v is not None}
    steps = list(wf["steps"])
    names = [s["module"] for s in steps]
    if not names or names[0] != "import":
        steps.insert(0, {"module": "import", "params": {}})
    if any(REGISTRY.get(n) and REGISTRY[n].stage == "post" for n in names) and "finalize" not in names:
        idx = next(i for i, s in enumerate(steps) if REGISTRY.get(s["module"]) and REGISTRY[s["module"]].stage == "post")
        steps.insert(idx, {"module": "finalize", "params": {}})
    if "tensor" not in [s["module"] for s in steps] and any(
            REGISTRY.get(s["module"]) and REGISTRY[s["module"]].stage == "post" for s in steps):
        idx = [s["module"] for s in steps].index("finalize") + 1
        steps.insert(idx, {"module": "tensor", "params": {}})
    finalized = False
    for i, s in enumerate(steps, 1):
        m = REGISTRY.get(s["module"])
        if m is None:
            close = [n for n in REGISTRY if n.split(".")[0] == s["module"].split(".")[0]]
            errors.append(f"step {i}: unknown module {s['module']!r}" + (f" (did you mean {', '.join(close)}?)" if close else ""))
            continue
        try:
            params = m.resolve(s.get("params", {}))
        except (ValueError, TypeError) as exc:
            errors.append(f"step {i} ({m.name}): {exc}")
            continue
        if m.stage == "pre" and finalized:
            errors.append(f"step {i} ({m.name}): preprocessing step after the data were finalised; move it earlier")
        missing = [r for r in m.requires if not _available(r, have)]
        if missing:
            errors.append(f"step {i} ({m.name}) needs {', '.join(r.replace('|', ' or ') for r in missing)}, "
                          "which no earlier step or input file provides")
        have |= set(m.provides)
        finalized |= m.name == "finalize"
        out.append((m, params))
    if errors:
        raise ValueError("workflow problems:\n  " + "\n  ".join(errors))
    return out


def run_workflow(wf: dict, inputs: dict, out_dir, *, settings: dict | None = None, resume: bool = True,
                 log=print) -> dict:
    """Run a workflow for one subject. ``inputs``: dwi, bval, bvec, sidecar, t1, reverse,
    fieldmap, fieldmap_magnitude; ``settings``: pe_dir, readout_time, reverse_pe, … Writes
    ``workflow.toml`` (what ran), ``workflow_state.json`` (for resuming), ``pipeline_progress.json``
    after every step and ``pipeline.json`` at the end, like dmri-preproc."""
    from ..logutil import stamped
    from . import modules  # noqa: F401  (registers the modules)
    log = stamped(log)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = plan(wf, inputs)
    ctx = Context(out, dict(inputs), dict(settings or {}), log)
    state_path = out / "workflow_state.json"
    old = {}
    if resume and state_path.exists():
        try:
            old = {s["key"]: s for s in json.loads(state_path.read_text(encoding="utf-8")).get("steps", [])}
        except (json.JSONDecodeError, KeyError):
            old = {}
    (out / "workflow.toml").write_text(dump_workflow({"name": wf.get("name"), "description": wf.get("description"),
                                                      "steps": [{"module": m.name, "params": p} for m, p in steps]}), encoding="utf-8")
    # analysis on an earlier preprocessing in this folder: start from that run's records, so the QA
    # report, the Methods and the study table keep the motion, noise, distortion and scanner
    # information and the results that are not computed again
    prev_run = {} if any(m.stage == "pre" for m, _ in steps) else earlier_records(out, inputs.get("dwi"))
    ctx.steps.update(prev_run.get("steps", {}))
    t_start = time.time()
    timings, records = {}, []
    from ..memory import PeakMemory, system_memory_gb
    mem = PeakMemory()
    ctx.objects["timings"] = timings
    ctx.objects["memory"] = mem
    ctx.objects["t_start"] = t_start

    def progress(current=None):
        rec = {"workflow": wf.get("name"), "input": str(inputs.get("dwi")),
               "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
               "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "running": current, "timings_s": timings,
               "peak_memory_gb": mem.peaks_gb, "minutes_so_far": round((time.time() - t_start) / 60, 1)}
        (out / "pipeline_progress.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    for m, params in steps:
        ins = {r: ctx.art.get(r) for req in m.requires + m.optional for r in req.split("|") if ctx.has(r)}
        key = hashlib.sha256(json.dumps([m.name, params, *([REVISIONS[m.name]] if m.name in REVISIONS else []), {k: _fingerprint(v) for k, v in sorted(ins.items())},
                                         sorted(ctx.settings.items())], default=str).encode()).hexdigest()[:16]
        prev = old.get(key)
        if m.cache and prev and all(not isinstance(v, str) or not v.startswith("/") or Path(v).exists()
                                    for v in prev["provides"].values()):
            ctx.art.update(prev["provides"])
            ctx.steps.update(prev.get("records", {}))
            log(f"── {m.title}: unchanged, reusing the earlier result")
            records.append(prev)
            continue
        t = time.time()
        log(f"── {m.title}")
        progress(m.name)
        before = json.loads(json.dumps(ctx.steps, default=str))
        ctx.steps.written.clear()
        with mem.step(m.title):
            provided = m.run(ctx, **params) or {}
        ctx.art.update(provided)
        timings[m.title] = round(time.time() - t, 1)
        now = json.loads(json.dumps(ctx.steps, default=str))
        new_records = {k: v for k, v in now.items() if before.get(k) != v or k in ctx.steps.written}
        if m.name == "import" and "import" in prev_run.get("steps", {}):
            ctx.steps["import"] = prev_run["steps"]["import"]     # the scanner's own series, not its processed copy
        rec = {"module": m.name, "params": params, "key": key,
               "provides": {k: (str(v) if isinstance(v, Path) else v) for k, v in provided.items()
                            if isinstance(v, (str, Path, int, float, bool, list, dict, type(None)))},
               "records": json.loads(json.dumps(new_records, default=str)), "seconds": timings[m.title]}
        records.append(rec)
        state_path.write_text(json.dumps({"workflow": wf.get("name"), "steps": records}, indent=1, default=str) + "\n", encoding="utf-8")
        progress(None)
    from ..accel import describe
    mem.stop()
    summary = {"input": str(inputs.get("dwi")), "workflow": wf.get("name"), "steps": ctx.steps, "timings_s": timings,
               "peak_memory_gb": mem.peaks_gb, "peak_memory_gb_max": mem.peak_gb, "system_memory_gb": system_memory_gb(),
               "compute_device": describe(), "total_minutes": round((time.time() - t_start) / 60, 1),
               "preprocessed": str(ctx.art.get("preprocessed", "")), "modules": [m.name for m, _ in steps]}
    if ctx.objects.get("qa_report"):
        summary["qa_report"] = str(ctx.objects["qa_report"])
    if prev_run:
        for k, v in (prev_run.get("timings_s") or {}).items():
            summary["timings_s"].setdefault(k, v)
        summary["preprocessing_from"] = prev_run.get("preprocessing_from") or prev_run.get("input")
    (out / "pipeline.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    try:                       # the Methods text describes the results that are now in the folder
        from ..methods import write_methods
        write_methods(out)
    except Exception as exc:  # noqa: BLE001
        log(f"[WARNING] could not write METHODS.md: {exc}")
    return summary
