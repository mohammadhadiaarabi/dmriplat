"""Install and locate the tractography atlas and QA template used by dmri-autotrack.

The population tractography atlas (DSI Studio's HCP-1065 'human.tt.gz' with its
'human.tt.gz.txt' bundle names) is not redistributed here: install it from your own DSI
Studio download (folder atlas/human/), observing its terms. The QA template
(human_QA.nii.gz) is downloaded from DSI Studio's public atlas repository
(github.com/frankyeh/data-atlas).
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

TEMPLATE_URL = "https://raw.githubusercontent.com/frankyeh/data-atlas/main/human/human_QA.nii.gz"


def models_dir() -> Path:
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "autotrack"


def model_paths(directory: Path | None = None) -> dict:
    d = Path(directory) if directory else models_dir()
    p = {"atlas": d / "atlas.tt.gz", "template": d / "human_QA.nii.gz"}
    missing = [k for k, v in p.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(
            f"AutoTrack data not installed in {d} (missing {', '.join(missing)}). Run: dmri-models install "
            "autotrack --from <DSI Studio>/atlas/human/human.tt.gz")
    return p


def install(atlas: Path, directory: Path | None = None, template: Path | None = None, log=print) -> Path:
    from .atlas_io import read_tt
    d = Path(directory) if directory else models_dir()
    d.mkdir(parents=True, exist_ok=True)
    atlas = Path(atlas)
    names = Path(str(atlas) + ".txt")
    shutil.copyfile(atlas, d / "atlas.tt.gz")
    if names.exists():
        shutil.copyfile(names, d / "atlas.tt.gz.txt")
    tfile = d / "human_QA.nii.gz"
    if template:
        shutil.copyfile(template, tfile)
    elif not tfile.exists():
        log(f"downloading the QA template from {TEMPLATE_URL}")
        urllib.request.urlretrieve(TEMPLATE_URL, tfile)
    a = read_tt(d / "atlas.tt.gz")
    log(f"AutoTrack atlas installed in {d}: {len(a.streamlines)} streamlines, {len(a.names)} bundles")
    return d
