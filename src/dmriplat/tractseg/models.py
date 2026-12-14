"""Install and locate TractSeg's trained network and the FA template it is aligned to.

``dmri-models install tractseg`` downloads the bundle-segmentation weights from Zenodo
(record 3518348, TractSeg v2 'TractQuerier+' 72 bundles; Apache-2.0, MIC-DKFZ) and the MNI FA
template from the TractSeg GitHub repository, converts the network to ONNX with the
restricted checkpoint loader (no PyTorch), and stores everything in the models folder.
``--from FILE`` installs a weights file downloaded by hand (best_weights_ep220.npz).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

from ..synb0.weights import load_checkpoint
from .network import build_onnx

WEIGHTS_URL = "https://zenodo.org/record/3518348/files/best_weights_ep220.npz?download=1"
TEMPLATE_URL = "https://raw.githubusercontent.com/MIC-DKFZ/TractSeg/master/tractseg/resources/MNI_FA_template.nii.gz"
NOTICE = (
    "TractSeg network weights and MNI FA template: Copyright MIC-DKFZ (German Cancer Research Center), "
    "Apache License 2.0 (https://github.com/MIC-DKFZ/TractSeg). Converted to ONNX by dmriplat. "
    "Cite: Wasserthal J, Neher P, Maier-Hein KH. TractSeg - Fast and accurate white matter tract "
    "segmentation. NeuroImage 2018;183:239-253.\n")


def models_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "tractseg"


def model_paths(directory: Path | None = None) -> dict:
    d = Path(directory) if directory else models_dir()
    p = {"onnx": d / "tractseg_bundles.onnx", "template": d / "MNI_FA_template.nii.gz"}
    missing = [k for k, v in p.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(
            f"TractSeg is not installed in {d} (missing {', '.join(missing)}). Run: dmri-models install "
            "tractseg  (needs zenodo.org), or download best_weights_ep220.npz from "
            f"{WEIGHTS_URL} and run: dmri-models install tractseg --from best_weights_ep220.npz")
    return p


def install(source: Path | None = None, directory: Path | None = None, template: Path | None = None,
            log=print) -> Path:
    d = Path(directory) if directory else models_dir()
    d.mkdir(parents=True, exist_ok=True)
    wfile = d / "best_weights_ep220.npz"
    if source:
        shutil.copyfile(source, wfile)
    elif not wfile.exists():
        log(f"downloading TractSeg weights (~140 MB) from {WEIGHTS_URL}")
        urllib.request.urlretrieve(WEIGHTS_URL, wfile)
    tfile = d / "MNI_FA_template.nii.gz"
    if template:
        shutil.copyfile(template, tfile)
    elif not tfile.exists():
        log(f"downloading the MNI FA template from {TEMPLATE_URL}")
        urllib.request.urlretrieve(TEMPLATE_URL, tfile)
    weights = load_checkpoint(wfile)
    w = weights.get("unet", weights)
    if "conv_5.weight" not in w or w["conv_5.weight"].shape[0] != 72:
        raise ValueError(f"{wfile.name} is not the 72-bundle TractSeg segmentation network")
    build_onnx(w, d / "tractseg_bundles.onnx")
    (d / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    sha = hashlib.sha256(wfile.read_bytes()).hexdigest()
    (d / "weights.sha256").write_text(f"{sha}  {wfile.name}\n", encoding="utf-8")
    log(f"TractSeg installed in {d} (weights sha256 {sha[:16]}…)")
    return d
