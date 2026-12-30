"""Install and locate the Synb0-DisCo networks and the MNI template.

``dmri-models install synb0`` downloads the five trained checkpoints and the template
from the Synb0-DISCO GitHub repository (MIT licence; template © McConnell Brain Imaging
Centre, see TEMPLATE_NOTICE), converts the networks to ONNX with the restricted loader
(no PyTorch) and stores everything in the models folder.
"""

from __future__ import annotations

from .._subproc import NO_WINDOW

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path
import os

from .network import build_onnx
from .weights import load_checkpoint

REPO_RAW = "https://raw.githubusercontent.com/MASILab/Synb0-DISCO/master"
CHECKPOINTS = {
    1: "src/train_lin/num_fold_1_total_folds_5_seed_1_num_epochs_100_lr_0.0001_betas_(0.9, 0.999)_weight_decay_1e-05_num_epoch_97.pth",
    2: "src/train_lin/num_fold_2_total_folds_5_seed_1_num_epochs_100_lr_0.0001_betas_(0.9, 0.999)_weight_decay_1e-05_num_epoch_98.pth",
    3: "src/train_lin/num_fold_3_total_folds_5_seed_1_num_epochs_100_lr_0.0001_betas_(0.9, 0.999)_weight_decay_1e-05_num_epoch_90.pth",
    4: "src/train_lin/num_fold_4_total_folds_5_seed_1_num_epochs_100_lr_0.0001_betas_(0.9, 0.999)_weight_decay_1e-05_num_epoch_90.pth",
    5: "src/train_lin/num_fold_5_total_folds_5_seed_1_num_epochs_100_lr_0.0001_betas_(0.9, 0.999)_weight_decay_1e-05_num_epoch_88.pth",
}
TEMPLATES = {
    "template_1mm.nii.gz": "atlases/mni_icbm152_t1_tal_nlin_asym_09c.nii.gz",
    "template_brain_1mm.nii.gz": "atlases/mni_icbm152_t1_tal_nlin_asym_09c_mask.nii.gz",
    "template_2_5mm.nii.gz": "atlases/mni_icbm152_t1_tal_nlin_asym_09c_2_5.nii.gz",
}
TEMPLATE_NOTICE = (
    "MNI ICBM 2009c Nonlinear Asymmetric template. Copyright (C) 1993-2009 Louis Collins, "
    "McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. "
    "Permission to use, copy, modify, and distribute this software and its documentation for "
    "any purpose and without fee is hereby granted, provided that the above copyright notice "
    "appear in all copies. The authors and McGill University make no representations about the "
    "suitability of this software for any purpose. It is provided \"as is\" without express or "
    "implied warranty. Cite: Fonov et al., NeuroImage 2011;54:313-327 and NeuroImage 2009;47:S102."
)


def models_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "synb0"


def installed(directory: Path | None = None) -> bool:
    d = directory or models_dir()
    return all((d / f"synb0_fold{i}.onnx").exists() for i in CHECKPOINTS) and \
        all((d / n).exists() for n in TEMPLATES)


def model_paths(directory: Path | None = None) -> dict:
    d = directory or models_dir()
    if not installed(d):
        raise FileNotFoundError(
            f"Synb0 models are not installed in {d}. Run: dmri-models install synb0 "
            "(downloads about 400 MB from GitHub), or --from a local Synb0-DISCO folder.")
    return {"onnx": [d / f"synb0_fold{i}.onnx" for i in CHECKPOINTS],
            **{k.split(".")[0]: d / k for k in TEMPLATES}}


def _fetch(rel: str, source: Path | None, dest: Path, log) -> Path:
    if source is not None:
        src = source / rel
        if not src.exists():
            raise FileNotFoundError(f"{src} not found in the local Synb0-DISCO folder")
        shutil.copyfile(src, dest)
    else:
        url = REPO_RAW + "/" + urllib.request.quote(rel)
        log(f"downloading {rel.split('/')[-1][:60]}…")
        with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
    return dest


def install(source: Path | None = None, directory: Path | None = None, log=print) -> Path:
    import importlib.util
    missing = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
    if missing:  # checked before the ~400 MB download, not after it
        raise RuntimeError(f"the Synb0 networks need {' and '.join(missing)}: "
                           'pip install "dmriplat[synb0]"')
    d = directory or models_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "_download"
    tmp.mkdir(exist_ok=True)
    try:
        for fold, rel in CHECKPOINTS.items():
            pth = _fetch(rel, source, tmp / f"fold{fold}.pth", log)
            build_onnx(load_checkpoint(pth), d / f"synb0_fold{fold}.onnx")
            digest = hashlib.sha256(pth.read_bytes()).hexdigest()[:16]
            log(f"fold {fold}: converted to ONNX (checkpoint sha256 {digest}…)")
            pth.unlink()
        for name, rel in TEMPLATES.items():
            _fetch(rel, source, d / name, log)
        (d / "TEMPLATE_NOTICE.txt").write_text(TEMPLATE_NOTICE + "\n", encoding="utf-8")
        (d / "LICENSE_SYNB0.txt").write_text(
            "Synb0-DisCo network weights: MIT License, Copyright (c) 2025 Vanderbilt University. "
            "https://github.com/MASILab/Synb0-DISCO\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def _tractseg_ok(base) -> bool:
    from ..tractseg import models as ts
    try:
        ts.model_paths(base / "tractseg" if base else ts.models_dir())
        return True
    except FileNotFoundError:
        return False


def install_kernels(log=print) -> Path:
    """Compile and install the optional Rust kernels (tractography, AutoTrack distances) from the
    source shipped in the package. Needs the Rust toolchain (https://rustup.rs); without it
    dmriplat keeps using its NumPy code."""
    import os
    import shutil
    import subprocess
    import tempfile
    # an app started from the Dock does not get the Terminal's PATH: look where rustup and Homebrew put cargo
    cands = [shutil.which("cargo"), str(Path.home() / ".cargo/bin/cargo"), "/opt/homebrew/bin/cargo", "/usr/local/bin/cargo"]
    cargo = next((c for c in cands if c and Path(c).exists()), None)
    if cargo is None:
        raise RuntimeError("the Rust compiler is not installed (dmriplat keeps working with its NumPy code; the "
                           "kernels only make tracking faster). To add them, in Terminal run once:\n"
                           "  xcode-select --install          # Apple's command-line tools, if not already installed\n"
                           "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n"
                           "then press 'Compile and install' again (or run: dmri-models install kernels).")
    src = Path(__file__).resolve().parent.parent / "_kernels_src"
    env = dict(os.environ, PATH=str(Path(cargo).parent) + os.pathsep + os.environ.get("PATH", ""))
    with tempfile.TemporaryDirectory() as td:
        build = Path(td) / "dmriplat_kernels"
        shutil.copytree(src, build)
        log("compiling the Rust kernels (about a minute the first time)…")
        subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(build)],
                       check=True, env=env)
    import importlib
    importlib.invalidate_caches()
    return src


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmri-models", description="Manage downloadable models.")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("install", help="install a model set")
    i.add_argument("name", choices=["synb0", "tractseg", "autotrack", "atlases", "t1template", "viewer", "kernels", "greedy", "brainchop", "cerebellum", "brainfigures", "synthseg", "tractcloud", "trackattacks", "all"],
                   help="all = atlases + t1template + viewer (+ tractseg when --from is given or it is missing)")
    i.add_argument("--from", dest="source", help="synb0: local copy of the Synb0-DISCO repository; "
                                                 "tractseg: the downloaded best_weights_ep220.npz; "
                                                 "autotrack: DSI Studio's atlas/human/human.tt.gz")
    i.add_argument("--template", help="tractseg: local MNI_FA_template.nii.gz (from the TractSeg repository)")
    i.add_argument("--dir", help="models folder (default ~/.dmriplat/models or $DMRIPLAT_MODELS)")
    s = sub.add_parser("status", help="show what is installed")
    s.add_argument("--dir")
    a = p.parse_args(argv)
    from ..tractseg import models as ts
    base = Path(a.dir) if getattr(a, "dir", None) else None
    d = base / "synb0" if base else None
    if a.cmd == "status":
        print(f"synb0: {'installed' if installed(d) else 'not installed'} ({d or models_dir()})")
        dt = base / "tractseg" if base else ts.models_dir()
        try:
            ts.model_paths(dt)
            print(f"tractseg: installed ({dt})")
        except FileNotFoundError:
            print(f"tractseg: not installed ({dt})")
        from ..gui.server import models_status
        st = models_status()
        for k in ("atlases", "t1_template", "autotrack", "niivue_local"):
            if k in st:
                print(f"{k}: {'installed' if st[k] else 'not installed'}")
        from ..accel import kernels
        print(f"kernels (Rust): {'installed' if kernels() is not None else 'not installed (optional: dmri-models install kernels)'}")
        from ..greedy_backend import available as greedy_ok
        print(f"fast rigid registration (Greedy): {'installed' if greedy_ok() else 'not installed (optional: dmri-models install greedy)'}")
        from ..synthseg import installed as ss_ok
        print(f"brain regions without a T1 (SynthSeg): {'installed' if ss_ok() else 'not installed (optional: dmri-models install synthseg)'}")
        from ..trackattacks import installed as ta_ok
        print(f"tract selection by hand (TrackAttacks): {'installed' if ta_ok() else 'not installed (optional: dmri-models install trackattacks)'}")
        from ..fibre_clusters import installed as fc_ok
        print(f"fibre clusters (TractCloud): {'installed' if fc_ok() else 'not installed (optional: dmri-models install tractcloud)'}")
        from ..t1_parcellation import available as bc_ok
        print(f"T1 parcellation (BrainChop, for the dk-t1 atlas): "
              f"{'installed' if bc_ok() else 'not installed (optional: dmri-models install brainchop)'}")
        from ..surface_atlas import find_topofit
        print(f"cortical surfaces (TopoFit): {find_topofit() or 'not installed (optional: Neurodesk TopoFit standalone release)'}")
        return 0
    if a.name == "all":  # everything the GUI uses; each part independent, failures reported
        rc = 0
        parts = [["atlases"], ["t1template"], ["viewer"]]
        if a.source or not _tractseg_ok(base):
            parts.append(["tractseg"] + (["--from", a.source] if a.source else [])
                         + (["--template", a.template] if a.template else []))
        for part in parts:
            r = main(["install", *part] + (["--dir", str(base)] if base else []))
            if r != 0:
                print(f"warning: {part[0]} could not be installed now; retry later with: dmri-models install {part[0]}",
                      file=sys.stderr)
                rc = 1
        return rc
    try:
        if a.name == "kernels":
            out = install_kernels()
        elif a.name == "greedy":
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "picsl_greedy>=1.4"], check=True, **NO_WINDOW)
            out = Path(sys.prefix)
        elif a.name == "cerebellum":
            from ..cerebellum import install as cb_install
            out = cb_install()
        elif a.name == "synthseg":
            from ..synthseg import install as ss_install
            out = ss_install(a.source)
        elif a.name == "trackattacks":
            from ..trackattacks import install as ta_install
            out = ta_install(a.source)
        elif a.name == "tractcloud":
            from ..fibre_clusters import install as fc_install
            out = fc_install(a.source)
        elif a.name == "brainfigures":
            from ..brain_figures import install as bf_install
            out = bf_install()
        elif a.name == "brainchop":
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "brainchop>=1.1"], check=True, **NO_WINDOW)
            out = Path(sys.prefix)
        elif a.name == "t1template":
            from ..t1seg import install_templates
            out = install_templates(base / "t1template" if base else None)
        elif a.name == "viewer":
            from ..gui.server import ensure_niivue
            js = ensure_niivue()
            if js is None:
                raise OSError("NiiVue could not be downloaded (the GUI will load it from the CDN instead)")
            out = js.parent
        elif a.name == "atlases":
            from .. import parcellation as pc
            out = pc.install(directory=base / "atlases" if base else None)
        elif a.name == "autotrack":
            from .. import autotrack_models as at
            if not a.source:
                raise ValueError("autotrack needs --from <DSI Studio>/atlas/human/human.tt.gz")
            out = at.install(Path(a.source), base / "autotrack" if base else None,
                             Path(a.template) if a.template else None)
        elif a.name == "tractseg":
            out = ts.install(Path(a.source) if a.source else None, base / "tractseg" if base else None,
                             Path(a.template) if a.template else None)
        else:
            out = install(Path(a.source) if a.source else None, d)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # e.g. a failed compilation or pip install: show why, not a traceback
        import subprocess
        if isinstance(exc, subprocess.CalledProcessError):
            print(f"error: the command {' '.join(map(str, exc.cmd[:4]))}… failed (exit {exc.returncode}); "
                  "see the messages above", file=sys.stderr)
            return 3
        raise
    print(f"{a.name} models installed in {out}")
    return 0


if __name__ == "__main__":   # the GUI's Models tab runs: python -m dmriplat.synb0.models install <name>
    sys.exit(main())
