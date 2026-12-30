"""Add-ons: use another program (from GitHub, or already on the computer) as a dmriplat step.

An add-on is a folder with one file, ``addon.toml``. It says which command to run, which files the
command needs, and which files it makes. dmriplat then shows the step among its own modules, runs it,
and puts the results in the Viewer, in the Methods text and in the export:

    [addon]
    name = "my-tool"
    title = "My tool"
    version = "1.0"
    licence = "MIT"
    homepage = "https://github.com/owner/my-tool"
    citation = "Author et al. 2026, doi:…"

    [environment]                      # optional: Python packages, installed for this add-on alone
    pip = ["my-tool==1.0"]

    [[module]]
    name = "map"
    title = "My map"
    needs = ["fa", "mask"]
    command = ["my-tool", "{fa}", "{mask}", "--level", "{level}", "-o", "{out}/map.nii.gz"]

    [module.params.level]
    default = 0.2
    help = "threshold"

    [[module.output]]
    type = "map"                       # map, labels, streamlines, table or file
    name = "My map"
    file = "map.nii.gz"

An add-on is somebody else's program and can do everything the person at the computer can do. So
nothing of it runs, and nothing is installed, before the person has allowed it; if a file of the
add-on changes afterwards, it must be allowed again. Commands are lists of words and never go
through a shell. The program stays separate: dmriplat contains none of its code.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

FILE = "addon.toml"
OUTPUTS = {"map": (".nii.gz", ".nii"), "labels": (".nii.gz", ".nii"), "streamlines": (".tck",), "table": (".tsv", ".csv"), "file": ()}
#: what a command can ask for: name → (what the workflow engine must provide, explanation)
NEEDS = {
    "dwi": ("preprocessed", "preprocessed diffusion series (NIfTI)"),
    "bval": ("preprocessed", "b-values of that series"),
    "bvec": ("preprocessed", "b-vectors of that series (FSL)"),
    "mask": ("mask", "brain mask in diffusion space"),
    "fa": ("fa", "FA map"),
    "md": ("md", "MD map (mm²/s)"),
    "t1": ("t1", "the scan's T1 image, as given"),
    "streamlines": (None, "whole-brain streamlines (.tck) that dmriplat made earlier"),
    "t1_to_dwi": (None, "4×4 matrix from T1 to diffusion space (mm), made with the connectome"),
}
ALWAYS = {"out": "the add-on's own output folder", "addon": "the add-on's folder", "python": "Python of the add-on, or dmriplat's",
          "threads": "number of processor cores to use", "scan": "name of the output folder of the scan"}
MAX_ZIP = 200 * 2 ** 20
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}\Z")
_FIELD = re.compile(r"\{([a-z0-9_]+(?:\.[A-Za-z0-9_]+)?)\}")


class AddonError(ValueError):
    """A problem that the person can understand and mend."""


def home() -> Path:
    return Path(os.environ.get("DMRIPLAT_ADDONS", Path.home() / ".dmriplat" / "addons"))


# ----------------------------------------------------------------------------- reading addon.toml
def _need(d, key, where, kind=str):
    v = d.get(key)
    if not isinstance(v, kind) or not v:
        raise AddonError(f"{FILE}: {where} needs '{key}'")
    return v


def _inside(name, where) -> str:
    p = PurePosixPath(str(name))
    if p.is_absolute() or ".." in p.parts or "\\" in str(name) or ":" in str(name) or not p.parts:
        raise AddonError(f"{FILE}: {where}: '{name}' must be a file inside the output folder")
    return str(p)


def read(folder) -> dict:
    """The checked description of the add-on in ``folder``."""
    import tomllib
    f = Path(folder) / FILE
    try:
        raw = tomllib.loads(f.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise AddonError(f"no {FILE} in {folder}") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise AddonError(f"{FILE} cannot be read: {e}") from None
    a = _need(raw, "addon", FILE, dict)
    name = _need(a, "name", "[addon]")
    if not _NAME.match(name):
        raise AddonError(f"{FILE}: the name '{name}' may hold only small letters, digits, - and _ (at most 40)")
    env = raw.get("environment") or {}
    pip = env.get("pip") or []
    if not isinstance(pip, list) or any(not isinstance(x, str) or not x.strip() or x.strip().startswith("-") for x in pip):
        raise AddonError(f"{FILE}: [environment] pip must be a list of package names")
    mods = []
    for m in _need(raw, "module", FILE, list):
        mn = _need(m, "name", "[[module]]")
        where = f"module '{mn}'"
        if not _NAME.match(mn):
            raise AddonError(f"{FILE}: {where}: use small letters, digits, - and _")
        cmd = _need(m, "command", where, list)
        if any(not isinstance(w, str) for w in cmd):
            raise AddonError(f"{FILE}: {where}: the command must be a list of words, e.g. [\"tool\", \"{{fa}}\"]")
        needs, opt = list(m.get("needs") or []), list(m.get("optional") or [])
        bad = [n for n in needs + opt if n not in NEEDS and not re.fullmatch(r"map\.\w+", str(n))]
        if bad:
            raise AddonError(f"{FILE}: {where}: unknown input {bad}; possible: {', '.join(NEEDS)}, map.NAME")
        params = {}
        for k, p in (m.get("params") or {}).items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", k) or k in ALWAYS or k in NEEDS:
                raise AddonError(f"{FILE}: {where}: '{k}' cannot be the name of a parameter")
            if not isinstance(p, dict) or not isinstance(p.get("default"), (bool, int, float, str)):
                raise AddonError(f"{FILE}: {where}: parameter '{k}' needs a default")
            params[k] = {"default": p["default"], "help": str(p.get("help", "")), "choices": p.get("choices")}
        known = set(ALWAYS) | set(needs) | set(opt) | set(params)
        used = {x for w in cmd for x in _FIELD.findall(w)}
        if used - known:
            raise AddonError(f"{FILE}: {where}: the command uses {sorted(used - known)}, which is not in needs, optional or params")
        outs = []
        for o in _need(m, "output", where, list):
            t = o.get("type")
            if t not in OUTPUTS:
                raise AddonError(f"{FILE}: {where}: output type '{t}' is not one of {', '.join(OUTPUTS)}")
            file = _inside(_need(o, "file", f"{where}, output"), where)
            if OUTPUTS[t] and not file.endswith(OUTPUTS[t]):
                raise AddonError(f"{FILE}: {where}: a {t} must end in {' or '.join(OUTPUTS[t])}, not '{file}'")
            outs.append({"type": t, "file": file, "name": str(o.get("name") or Path(file).name), "units": str(o.get("units", "")),
                         "optional": bool(o.get("optional", False))})
        mods.append({"name": mn, "title": str(m.get("title") or mn), "doc": str(m.get("doc", "")), "needs": needs, "optional": opt,
                     "command": cmd, "params": params, "outputs": outs, "timeout_minutes": float(m.get("timeout_minutes", 240))})
    if len({m["name"] for m in mods}) != len(mods):
        raise AddonError(f"{FILE}: two modules have the same name")
    return {"name": name, "folder": str(Path(folder)), "title": str(a.get("title") or name), "version": str(a.get("version", "")),
            "description": str(a.get("description", "")), "licence": str(a.get("licence") or a.get("license") or ""),
            "homepage": a["homepage"] if str(a.get("homepage", "")).startswith("https://") else "", "citation": str(a.get("citation", "")),
            "pip": pip, "modules": mods}


# ----------------------------------------------------------------------------- permission
def fingerprint(folder) -> str:
    """SHA-256 over every file of the add-on (without the installed packages)."""
    h, root = hashlib.sha256(), Path(folder)
    for p in sorted(x for x in root.rglob("*") if x.is_file() or x.is_symlink()):
        r = p.relative_to(root)
        if r.parts[0] == "env" or "__pycache__" in r.parts or p.name == ".DS_Store":
            continue
        if p.is_symlink():
            raise AddonError(f"the add-on holds a link ({r}); links are not allowed")
        h.update(r.as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _registry() -> dict:
    try:
        r = json.loads((home() / "allowed.json").read_text(encoding="utf-8"))
        return r if isinstance(r, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(r: dict) -> None:
    home().mkdir(parents=True, exist_ok=True)
    t = home() / "allowed.json.tmp"
    t.write_text(json.dumps(r, indent=1), encoding="utf-8")
    os.replace(t, home() / "allowed.json")


def env_python(folder) -> Path:
    return Path(folder) / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def status(folder) -> dict:
    """The add-on, and whether it may run: ready, ask (new), changed, install (packages missing) or broken."""
    folder = Path(folder)
    try:
        a = read(folder)
        if a["name"] != folder.name:
            raise AddonError(f"the folder must be called '{a['name']}', like the add-on")
        rec, fp = _registry().get(a["name"]) or {}, fingerprint(folder)
        a["fingerprint"], a["source"] = fp, rec.get("source", "")
        if not rec.get("allowed"):
            a["state"] = "ask"
        elif rec["allowed"] != fp:
            a["state"] = "changed"
        elif a["pip"] and not (rec.get("installed") == fp and env_python(folder).exists()):
            a["state"] = "install"
        else:
            a["state"] = "ready"
        a["missing_programs"] = [] if a["state"] != "ready" else sorted({m["command"][0] for m in a["modules"] if not _program(a, m["command"][0])})
        return a
    except (AddonError, OSError) as e:
        return {"name": folder.name, "folder": str(folder), "title": folder.name, "state": "broken", "problem": str(e), "modules": []}


def list_addons() -> list:
    if not home().is_dir():
        return []
    return [status(d) for d in sorted(home().iterdir()) if d.is_dir() and not d.name.startswith((".", "_"))]


def _get(name) -> dict:
    if not _NAME.match(str(name)) or not (home() / name).is_dir():
        raise AddonError(f"no add-on '{name}'")
    a = status(home() / name)
    if a["state"] == "broken":
        raise AddonError(a["problem"])
    return a


def allow(name, seen: str | None = None, log=print) -> dict:
    """The person allows this add-on, as it is now. ``seen``: the fingerprint of what was shown to them."""
    a = _get(name)
    if seen and seen != a["fingerprint"]:
        raise AddonError("the add-on has changed since it was shown; look at it again")
    r = _registry()
    r[name] = {**r.get(name, {}), "allowed": a["fingerprint"], "when": time.strftime("%Y-%m-%d %H:%M")}
    _save(r)
    if a["pip"]:
        _install(a, log)
    return status(home() / name)


def forbid(name) -> dict:
    """Take the permission back. The files stay."""
    _get(name)
    r = _registry()
    r[name] = {k: v for k, v in r.get(name, {}).items() if k == "source"}
    _save(r)
    return status(home() / name)


def _install(a: dict, log=print) -> None:
    """The add-on's Python packages, in its own folder: they cannot disturb dmriplat or another add-on."""
    folder = Path(a["folder"])
    py = sys.executable
    try:
        import ensurepip  # noqa: F401
        import venv  # noqa: F401
    except ImportError:                          # the Windows installer's private Python has neither
        py = next((p for p in map(shutil.which, ("python3", "python", "py")) if p and "WindowsApps" not in p), None)
        if not py:
            raise AddonError("this add-on needs Python packages. Install Python from python.org first, then try again") from None
    if (folder / "env").exists():
        shutil.rmtree(folder / "env")
    for words in ([py, "-m", "venv", str(folder / "env")],
                  [str(env_python(folder)), "-m", "pip", "install", "--disable-pip-version-check", *a["pip"]]):
        log("$ " + " ".join(words))
        p = subprocess.run(words, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600, env=_env(), **_hidden())
        if p.returncode:
            raise AddonError("the packages could not be installed: " + (p.stderr or p.stdout).strip()[-1200:])
    r = _registry()
    r[a["name"]]["installed"] = a["fingerprint"]
    _save(r)


# ----------------------------------------------------------------------------- adding
def _github(url: str) -> tuple[str, str]:
    """(address of the zip, folder inside) for https://github.com/owner/repo[/tree/branch[/folder]]."""
    u = urllib.parse.urlparse(url)
    p = [x for x in u.path.split("/") if x]
    if u.scheme != "https" or u.hostname != "github.com" or len(p) < 2 or any(not re.fullmatch(r"[\w.-]+", x) or x == ".." for x in p):
        raise AddonError("give a folder on this computer, or an address like https://github.com/owner/repository")
    repo = p[1].removesuffix(".git")
    ref, sub = (p[3], "/".join(p[4:])) if len(p) > 3 and p[2] == "tree" else ("HEAD", "")
    return f"https://codeload.github.com/{p[0]}/{repo}/zip/{ref}", sub


def add(source: str, replace: bool = False, log=print) -> dict:
    """Copy an add-on from a folder or a GitHub repository. Nothing of it is run or allowed by this."""
    source = str(source).strip().strip("\"'")
    tmp = home() / f"_new-{os.getpid()}-{time.time_ns()}"
    tmp.mkdir(parents=True)
    try:
        if re.match(r"[a-z]+://", source):
            url, sub = _github(source)
            log(f"downloading {url}")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dmriplat"}), timeout=120) as r:
                raw = r.read(MAX_ZIP + 1)
            if len(raw) > MAX_ZIP:
                raise AddonError("the repository is larger than 200 MB")
            z = zipfile.ZipFile(io.BytesIO(raw))
            if sum(i.file_size for i in z.infolist()) > 5 * MAX_ZIP:
                raise AddonError("the repository is too large when unpacked")
            z.extractall(tmp / "zip")             # zipfile keeps every file inside this folder
            commit = z.comment.decode("ascii", "ignore")
            root = next((tmp / "zip").iterdir())
            src, origin = root / sub, source + (f" @ {commit[:12]}" if commit else "")
        else:
            src, origin = Path(source).expanduser(), str(Path(source).expanduser())
            if src.name == FILE:
                src = src.parent
            if not src.is_dir():
                raise AddonError(f"no such folder: {src}")
        src = next((c for c in (src, src / "dmriplat-addon") if (c / FILE).is_file()), None)
        if src is None:
            raise AddonError(f"there is no {FILE} there. A program becomes an add-on with such a file: see 'dmri-addons new', "
                             "or the manual, section Add-ons")
        a = read(src)
        dst = home() / a["name"]
        if dst.exists():
            if not replace:
                raise AddonError(f"there is already an add-on '{a['name']}'; tick Replace to put this one in its place")
            old = home() / "_old" / f"{a['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
            old.parent.mkdir(exist_ok=True)
        if src.resolve() == dst.resolve():
            raise AddonError("this add-on is already in place")
        shutil.copytree(src, tmp / "ready", ignore=shutil.ignore_patterns(".git", "env", "__pycache__", ".DS_Store"), symlinks=True)
        fingerprint(tmp / "ready")                # refuses links
        if dst.exists():
            os.replace(dst, old)
        os.replace(tmp / "ready", dst)
        r = _registry()
        r[a["name"]] = {"source": origin}         # new files: ask again
        _save(r)
        return status(dst)
    except (urllib.error.URLError, zipfile.BadZipFile, TimeoutError) as e:
        raise AddonError(f"could not get the add-on: {e}") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


EXAMPLE_TOML = '''# A dmriplat add-on. Change the names, the command and the outputs, then: dmri-addons add THIS_FOLDER
[addon]
name = "{name}"
title = "Example: smoothed FA"
version = "1.0"
description = "Smooths the FA map and writes its average. A small example to start from."
licence = "MIT"
homepage = ""                       # https://github.com/owner/repository
citation = ""                       # how to cite the tool; goes into the Methods text

# Python packages for this add-on alone. Remove the # to use them.
# [environment]
# pip = ["scikit-image"]

[[module]]
name = "smooth"
title = "Smoothed FA (example)"
doc = "Averages FA over neighbouring voxels inside the brain."
needs = ["fa", "mask"]              # {needs}, map.NAME
command = ["{{python}}", "{{addon}}/smooth.py", "{{fa}}", "{{mask}}", "{{out}}", "{{width}}"]

[module.params.width]
default = 3
help = "width of the average, in voxels"
choices = [3, 5, 7]

[[module.output]]
type = "map"                        # map, labels, streamlines, table or file
name = "Smoothed FA"
file = "fa_smooth.nii.gz"

[[module.output]]
type = "table"                      # .tsv or .csv with one header line
name = "averages"
file = "averages.tsv"
'''
EXAMPLE_PY = '''"""The program of the example add-on: smooth.py FA MASK OUTPUT_FOLDER WIDTH"""
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import uniform_filter

fa_file, mask_file, out, width = sys.argv[1:]
img = nib.load(fa_file)
fa, mask = np.nan_to_num(img.get_fdata()), nib.load(mask_file).get_fdata() > 0
weight = uniform_filter(mask.astype(float), int(width))
smooth = np.where(mask, uniform_filter(fa * mask, int(width)) / np.maximum(weight, 1e-6), 0)
nib.save(nib.Nifti1Image(smooth.astype(np.float32), img.affine), f"{out}/fa_smooth.nii.gz")
with open(f"{out}/averages.tsv", "w", encoding="utf-8") as f:
    f.write("map\\tmean\\n" + f"FA\\t{fa[mask].mean():.5f}\\n" + f"smoothed FA\\t{smooth[mask].mean():.5f}\\n")
print("done")
'''


def new(name: str, where=".") -> Path:
    """A small working example to start from."""
    if not _NAME.match(name):
        raise AddonError("the name may hold only small letters, digits, - and _")
    d = Path(where).expanduser() / name
    if d.exists():
        raise AddonError(f"{d} exists already")
    d.mkdir(parents=True)
    (d / FILE).write_text(EXAMPLE_TOML.format(name=name, needs=", ".join(NEEDS)), encoding="utf-8")
    (d / "smooth.py").write_text(EXAMPLE_PY, encoding="utf-8")
    return d


# ----------------------------------------------------------------------------- running
def _hidden() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _env() -> dict:
    """The person's environment without the variables that point Python at dmriplat's own packages."""
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV")}


def _program(a: dict, word: str) -> str | None:
    if word in ("{python}", ""):
        return sys.executable
    if word.startswith("{addon}/"):
        p = Path(a["folder"]) / _inside(word[len("{addon}/"):], "command")
        return str(p) if p.is_file() else None
    b = env_python(a["folder"]).parent
    return shutil.which(word, path=str(b)) or shutil.which(word)


def _streamlines(out: Path):
    t = sorted((out / "CONNECTOME").glob("tractogram_*.tck")) + sorted((out / "TRACTOGRAPHY").glob("*.tck"))
    return t[0] if t else None


def _value(name: str, ctx):
    from .export import scan_maps, t1_route
    if name in ("bval", "bvec"):
        p = Path(re.sub(r"\.nii(\.gz)?$", "", str(ctx.art["preprocessed"])) + "." + name)
        return p if p.exists() else None
    if name == "streamlines":
        return _streamlines(ctx.out)
    if name == "t1_to_dwi":
        r = t1_route(ctx.out)
        return r / "T1w_to_dwi_world.txt" if r else None
    if name.startswith("map."):
        return scan_maps(ctx.out, addons=False).get(name[4:])
    return ctx.art.get(NEEDS[name][0])


def run(a: dict, m: dict, ctx, **params) -> dict:
    """Run one module of an add-on for the scan of ``ctx`` (a workflow context)."""
    now = status(a["folder"])                     # allowed, and unchanged since then
    if now["state"] != "ready":
        raise AddonError(f"the add-on '{a['name']}' is not allowed to run (state: {now['state']}); see Models → Add-ons")
    out = ctx.out / "ADDONS" / a["name"] / m["name"]
    fill = {"addon": a["folder"], "scan": ctx.out.name, "threads": os.environ.get("DMRIPLAT_THREADS") or os.cpu_count() or 1,
            "python": env_python(a["folder"]) if a["pip"] else sys.executable, **params}
    for n in m["needs"] + m["optional"]:
        v = _value(n, ctx)
        if v is None and n in m["needs"]:
            what = NEEDS[n][1] if n in NEEDS else f"the map {n[4:]}"
            raise AddonError(f"{m['title']} needs {what}, which this scan does not have yet")
        fill[n] = "" if v is None else v
    if out.exists():
        shutil.rmtree(out)                        # results of an earlier run of this same step
    out.mkdir(parents=True)
    fill["out"] = out
    prog = _program(a, m["command"][0])
    if prog is None:
        raise AddonError(f"the program '{m['command'][0]}' is not on this computer. Install it first" + (f": {a['homepage']}" if a["homepage"] else ""))
    word = lambda w: _FIELD.sub(lambda x: str(fill[x[1]]).lower() if isinstance(fill[x[1]], bool) else str(fill[x[1]]), w)  # noqa: E731
    words = [str(fill["python"]) if m["command"][0] == "{python}" else prog] + [word(w) for w in m["command"][1:]]
    ctx.log("  $ " + " ".join(words))
    t0, tail, env = time.time(), [], _env()
    bindir = env_python(a["folder"]).parent
    if bindir.is_dir():
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    if m["command"][0] == "{python}" and not a["pip"]:     # with dmriplat's Python, dmriplat itself can be imported
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env.update(PYTHONUTF8="1", OMP_NUM_THREADS=str(fill["threads"]))
    p = subprocess.Popen(words, cwd=out, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", **_hidden())
    import threading
    late = threading.Timer(m["timeout_minutes"] * 60, p.kill)
    late.start()
    try:
        with open(out / "log.txt", "w", encoding="utf-8") as f:
            for ln in p.stdout:
                f.write(ln)
                tail = (tail + [ln.rstrip()])[-15:]
                ctx.log("  | " + ln.rstrip())
        code, slow = p.wait(), not late.is_alive()
    finally:
        late.cancel()
        if p.poll() is None:
            p.kill()
    if code:
        why = f"it took longer than {m['timeout_minutes']:g} minutes" if slow else f"it ended with code {code}"
        raise AddonError(f"{m['title']} did not work: {why}. Last lines:\n" + "\n".join(tail))
    outs = [_check(out, o) for o in m["outputs"]]
    rec = {"addon": a["name"], "module": m["name"], "title": a["title"], "module_title": m["title"], "version": a["version"], "licence": a["licence"],
           "homepage": a["homepage"], "citation": a["citation"], "source": now["source"], "fingerprint": a["fingerprint"], "command": words,
           "params": params, "outputs": [o for o in outs if o], "seconds": round(time.time() - t0, 1), "when": time.strftime("%Y-%m-%d %H:%M")}
    (out / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    ctx.steps[f"addon.{a['name']}.{m['name']}"] = {"dir": str(out), "result": str(out / "result.json")}
    return {f"addon.{a['name']}.{m['name']}": str(out)}


def _check(out: Path, o: dict):
    f = out / o["file"]
    if not f.is_file() or not f.resolve().is_relative_to(out.resolve()):
        if o["optional"]:
            return None
        raise AddonError(f"the program ended without an error, but did not make '{o['file']}'")
    if o["type"] in ("map", "labels"):
        import nibabel as nib
        try:
            shape = nib.load(str(f)).shape
        except Exception as e:  # noqa: BLE001
            raise AddonError(f"'{o['file']}' is not a readable NIfTI image ({e})") from None
        if len([n for n in shape if n > 1]) != 3:
            raise AddonError(f"'{o['file']}' has the shape {shape}; a {o['type']} must be one 3D image")
    if o["type"] == "table" and len(f.read_text(encoding="utf-8", errors="replace").splitlines()) < 1:
        raise AddonError(f"the table '{o['file']}' is empty")
    return dict(o)


# ----------------------------------------------------------------------------- results
def results(out_dir) -> list:
    """What add-ons made for one scan: the result.json of each, with the full path of every output that is there."""
    res = []
    root = Path(out_dir) / "ADDONS"
    for j in sorted(root.glob("*/*/result.json")) if root.is_dir() else []:
        try:
            r = json.loads(j.read_text(encoding="utf-8"))
            r["outputs"] = [{**o, "path": str(j.parent / _inside(o["file"], "result"))} for o in r["outputs"] if (j.parent / o["file"]).is_file()]
            r["dir"] = str(j.parent)
            res.append(r)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return res


def register() -> list:
    """Put the modules of every allowed add-on into the workflow registry; a broken add-on never stops dmriplat."""
    from .workflow import engine
    for k in [k for k in engine.REGISTRY if k.startswith("addon.")]:
        del engine.REGISTRY[k]
        engine.REVISIONS.pop(k, None)
    found = list_addons()
    for a in found:
        if a["state"] != "ready":
            continue
        for m in a["modules"]:
            key = f"addon.{a['name']}.{m['name']}"
            asks = lambda names: tuple(dict.fromkeys(NEEDS[n][0] for n in names if n in NEEDS and NEEDS[n][0]))  # noqa: E731
            params = {k: engine.Param(p["default"], p["help"], tuple(p["choices"]) if p["choices"] else None) for k, p in m["params"].items()}
            engine.REGISTRY[key] = engine.Module(key, "add-on", f"{m['title']} [{a['title']}]", lambda ctx, a=a, m=m, **kw: run(a, m, ctx, **kw),
                                                 asks(m["needs"]) or ("preprocessed",), asks(m["optional"]), (key,), params,
                                                 m["doc"] or a["description"], cache=False, stage="post")
            engine.REVISIONS[key] = a["fingerprint"]
    return found


def show(a: dict) -> str:
    """What the person must see before allowing it."""
    s = [f"{a['title']} {a['version']}  ({a['name']})", f"  {a['description']}" if a.get("description") else "",
         f"  from:    {a.get('source') or a['folder']}", f"  licence: {a.get('licence') or 'NOT GIVEN: ask the authors before you use or publish results'}"]
    if a.get("pip"):
        s.append("  installs, for this add-on alone: " + ", ".join(a["pip"]))
    for m in a["modules"]:
        s += [f"  runs:    {' '.join(m['command'])}", f"           needs {', '.join(m['needs']) or 'nothing'}; makes {', '.join(o['name'] for o in m['outputs'])}"]
    return "\n".join(x for x in s if x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dmri-addons", description="Use other programs as steps of dmriplat.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the add-ons and whether they may run")
    n = sub.add_parser("new", help="make a small working example to start from")
    n.add_argument("name")
    n.add_argument("-d", "--dir", default=".")
    c = sub.add_parser("check", help=f"check the {FILE} of a folder")
    c.add_argument("folder")
    d = sub.add_parser("add", help="add from a folder or https://github.com/owner/repository; runs nothing")
    d.add_argument("source")
    d.add_argument("--replace", action="store_true")
    for k, h in (("allow", "look at an add-on and allow it to run"), ("forbid", "take the permission back (files stay)")):
        sub.add_parser(k, help=h).add_argument("name")
    o = ap.parse_args(argv)
    try:
        if o.cmd == "list":
            for a in list_addons():
                print(f"{a['name']:<20} {a['state']:<8} {a.get('problem') or a['title']}" + (f"  (missing: {', '.join(a['missing_programs'])})" if a.get("missing_programs") else ""))
        elif o.cmd == "new":
            print(f"made {new(o.name, o.dir)}; change it, then: dmri-addons add {Path(o.dir) / o.name}")
        elif o.cmd == "check":
            print(show(read(o.folder)) + "\nthe description is correct")
        elif o.cmd == "add":
            print(_added(o))
        elif o.cmd == "allow":
            a = _get(o.name)
            print(show(a) + "\n\nThis is somebody else's program. It can do everything you can do on this computer.")
            if input("Allow it? Type yes: ").strip().lower() != "yes":
                print("not allowed")
                return 1
            print(f"{allow(o.name, a['fingerprint'])['state']}: use it with dmri-workflow, or in Run pipeline → Workflow")
        else:
            print(forbid(o.name)["state"])
    except (AddonError, EOFError) as e:
        print(f"error: {e or 'no answer'}", file=sys.stderr)
        return 1
    return 0


def _added(o) -> str:
    a = add(o.source, o.replace)
    return show(a) + f"\n\nadded, but it may not run yet. Look at it, then: dmri-addons allow {a['name']}"


if __name__ == "__main__":
    sys.exit(main())
