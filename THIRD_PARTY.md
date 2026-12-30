# Third-party material

dmriplat's own code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
It contains **no code copied from GPL software**. External programs, networks and atlases
are either called as separate programs or downloaded by the user at install time
(`dmri-models`). They are **not redistributed in this repository** and keep their own
licences. `dmri-models` writes each one's notice next to the downloaded files
(`~/.dmriplat/models/*/NOTICE.txt`).

## Python packages (installed from PyPI)

| Package | Used for | Licence |
|---|---|---|
| numpy, scipy | arrays, linear algebra, optimisation | BSD-3-Clause |
| nibabel | NIfTI / tractogram input-output | MIT |
| matplotlib | figures | PSF-based (matplotlib licence) |
| threadpoolctl, psutil | thread and memory control | BSD-3-Clause |
| fastwarp | alignment to the MNI template (rigid, affine, SyN) | Apache-2.0 (includes ports of ITK and ANTs code, Apache-2.0) |
| dcm2niix | DICOM to NIfTI conversion (run as a separate program) | BSD-2-Clause; parts public domain, MIT, BSD, zlib and JasPer licences |
| onnx, onnxruntime (optional) | running the TractSeg / Synb0 / SynthSeg networks | Apache-2.0 / MIT |
| picsl_greedy (optional) | fast rigid registration (Greedy) | Apache-2.0 (Greedy, ITK, VTK: BSD-style) |
| brainchop (optional) | T1 parcellation network runner | MIT |
| torch (optional) | GPU acceleration | BSD-3-Clause |

## Networks and templates (downloaded by `dmri-models`)

| Material | Source | Licence |
|---|---|---|
| TractSeg weights and MNI FA template | MIC-DKFZ/TractSeg, Zenodo 3518348 | Apache-2.0 |
| Synb0-DisCo network weights | MASILab/Synb0-DISCO | MIT |
| BrainChop MindSnap-104 model | neuroneural/brainchop | MIT |
| SynthSeg 2.0 segmentation weights | MedMLX/synthseg-mlx (converted from FreeSurfer 8.2.0) | FreeSurfer Software License: research use; clinical use not advised |
| TractCloud weights | SlicerDMRI/TractCloud | 3D Slicer licence (BSD-style): research use; clinical use not advised |
| TrackAttacks (separate program, started by dmriplat) | BCBLab, doi:10.5281/zenodo.24012778 | preprint: MIT; Zenodo record: CC BY 4.0 |
| NiiVue viewer | niivue/niivue | BSD-2-Clause |
| ICBM 2009 / MNI152 templates | McConnell Brain Imaging Centre | MNI/McGill permissive licence |
| Common Hierarchical Atlas tissues | frankyeh/data-atlas | CC BY-SA 4.0 |

## Included in dmriplat

`src/dmriplat/data/tractcloud/tracts.json` holds the tract names, the clusters of each tract and the brain centre of
TractCloud (annotation of the ORG fibre clustering atlas), rearranged. It is under the 3D Slicer licence, in full in
`src/dmriplat/data/tractcloud/LICENSE.txt`.

## Atlases (downloaded on request)

| Atlas | Licence / terms |
|---|---|
| Schaefer 2018 (ThomasYeoLab/CBIG) | MIT |
| Melbourne Subcortex (Tian 2020) | as published at github.com/yetianmed/subcortex |
| SUIT cerebellar lobules (Diedrichsen 2009) | CC BY-NC 3.0 |
| DiedrichsenLab cerebellar atlases (lobules, MDTB, Buckner, Nettekoven) | CC BY 4.0 |
| Cerebellar tract atlas (Carrasco Guerrero et al. 2026, natividalb/cerebellar-tract-atlas) | no licence stated in the repository; downloaded on first use, not redistributed |
| Brainnetome | non-commercial, share-alike, attribution |
| HCP-MMP (Glasser 2016) | WU-Minn HCP open-access data use terms |
| HCPex | GPL-3.0 (data file, downloaded separately; not linked into dmriplat) |
| Julich-Brain 3.1, Brodmann (Pijnenburg 2021) | CC BY-NC-SA 4.0 |
| CerebrA | MNI/McGill permissive licence |
| THOMAS | CC0 |
| DKT protocol, ATAG | as published by their authors |

Methods written from published descriptions (no code used): MRtrix3 and DSI Studio
algorithms (GQI, AutoTrack-style bundle tracking), Synb0-DisCo preprocessing, PreQual QA
design, MPAT Markov tractography (BSD-2-Clause, design followed). Please cite the original
papers; each output's provenance JSON and the QA report list the references for the steps
that were run.

## Data

dmriplat downloads open data from [OpenNeuro](https://openneuro.org) (`dmri-fetch openneuro`)
and the Fiber Data Hub. Each dataset has its own licence (most OpenNeuro datasets are CC0):
check the dataset page before you publish results.
