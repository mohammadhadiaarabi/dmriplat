# dmriplat

[![tests](https://github.com/mohammadhadiaarabi/dmriplat/actions/workflows/tests.yml/badge.svg)](https://github.com/mohammadhadiaarabi/dmriplat/actions/workflows/tests.yml)

**Diffusion MRI from raw scan to tracts and connectomes, on a normal laptop, with a graphical interface.**

dmriplat downloads a dataset from [OpenNeuro](https://openneuro.org) (or takes your own
NIfTI files), tells you what the acquisition supports, preprocesses it, fits the models,
tracks bundles, builds connectomes, and writes an interactive QA report you open in any
browser. No FSL, FreeSurfer, MRtrix or MATLAB installation is needed: everything is
implemented in Python, with optional GPU acceleration (Apple Metal or NVIDIA CUDA).

> **New here? Follow the [step-by-step tutorial](docs/TUTORIAL.md)**: install, download a sample
> scan, plan the analysis in plain words, run it and read the results, then compare and export
> several people. No diffusion MRI or programming knowledge needed.

> **Status: beta (0.x).** Tested on OpenNeuro ds001226, AOMIC-PIOP2 and synthetic data, on
> macOS (Apple silicon), Windows 11 (Intel) and Linux. Please check the QA report of every
> subject, and [report problems](https://github.com/mohammadhadiaarabi/dmriplat/issues).

![Advice for this data in the Run tab](docs/images/gui_advice.png)

## What it does

| Step | Methods |
|---|---|
| **Advice for this data** | Single-shell, multi-shell or DSI-like? Which models it supports, what to switch on, what to change in the next scan |
| **Preprocessing** | Gradient-orientation check, MP-PCA denoising, Gibbs removal, susceptibility distortion correction (reverse phase-encoding, field map, or T1 + Synb0), eddy-current and motion correction with slice-dropout replacement, bias correction, signal drift |
| **Models** | DTI, DKI, free-water DTI, NODDI, multi-shell multi-tissue CSD, GQI |
| **Tracts** | Deterministic and probabilistic tracking, TractSeg 72 bundles, AutoTrack-style bundles, Markov-chain tractography, tract profiles |
| **Fibre clusters** | Every streamline sorted into 42 tracts, left and right, with **superficial white matter** (TractCloud, optional) |
| **Add-ons** | Use other programs, for example from GitHub, as steps of dmriplat with one small description file; nothing runs before you allow it |
| **By hand** | Opens streamlines in TrackAttacks, a separate viewer, to select tracts with your own regions; tractograms in MNI space |
| **Anatomy & connectomes** | Alignment to MNI with FastWarp (SyN), T1 tissue segmentation and the subject's own parcellation (BrainChop), Schaefer / Tian / SUIT and more atlases, ACT + SIFT2 connectomes, graph measures, groups of regions beside functional networks |
| **Regions without a T1** | Averages in 32 brain regions found on the b0 image (SynthSeg, optional) |
| **Cerebellum** | Lobules, functional atlases, 19 cerebellar tracts, cerebello-cerebral connectomes |
| **QA** | One self-contained interactive HTML report per subject: every check, a linked 3-plane viewer, motion, profiles and connectome charts |

## Install

### macOS (easiest)

1. Download `dmriplat-<version>-macOS.zip` from the [latest release](https://github.com/mohammadhadiaarabi/dmriplat/releases/latest) and unzip it.
2. Right-click **Install dmriplat.command** → **Open**. It takes about 10 minutes and needs no
   administrator password. You need Python 3.11–3.13 (python.org, Anaconda/Miniconda or Homebrew).
3. Open **dmriplat** from `~/Applications`. The app runs in your browser, only on your computer.

### Windows 10 and 11 (64-bit)

1. From the [latest release](https://github.com/mohammadhadiaarabi/dmriplat/releases/latest),
   download the file ending in **`-Windows-setup.exe`** and double-click it.
2. Windows may show **"Windows protected your PC"**, because the installer is not code-signed.
   Click **More info** → **Run anyway**.
3. Follow the installer (no administrator rights needed). It downloads the atlases and the
   TractSeg network, about 450 MB, once.
4. Open **dmriplat** from the desktop or the Start menu: it opens in your browser.

To upgrade, run the newer installer: it closes a running dmriplat first (it waits if an analysis
is running). To remove it: Settings → Apps → dmriplat → Uninstall; your workspace
(`dmriplat_workspace`) and downloaded models (`.dmriplat`) in your user folder are kept.

### Linux, or any Python ≥ 3.11

```bash
python -m pip install "dmriplat[tractseg,fastreg] @ git+https://github.com/mohammadhadiaarabi/dmriplat"
# or, from a clone of this repository:  python -m pip install -e ".[tractseg,fastreg]"
dmri-models install all                            # atlases, templates, viewer, TractSeg network (once)
dmri-gui --open                                    # the app, in your browser
```

## Analyse an OpenNeuro dataset

In the app: **+ Add → Or download open data**, type the dataset number (for example
`ds001226`), choose subjects, then **Run pipeline** → **Guided** → tick what you want to learn →
**Queue this pipeline**. When the job finishes, open the **Viewer** and the **QA report** tab.

## A whole study: the Study tab

With several subjects, the **Study** tab shows the cohort at a glance: how many scans were
processed, passed the automatic quality checks, need review (and why: a failed check, or a
measure unusual for the cohort), failed or are not processed yet. Import a participant table
(`participants.tsv` or any CSV with group, age, sex, site…), see every measure as a dot per scan
(click one to open that scan's QA report), record a decision per scan (accept, exclude, …) with
a note, and export the analysis sample. On the command line: `dmri-cohort`.

The **Export** tab hands the study to the statistics software you use (R, Python, SPSS, JASP,
FSL, SPM): every map warped to MNI space through each scan's own T1, and CSV tables (one row per
scan with all measures and the participant columns, tract profiles, region means, connectome
matrices). On the command line: `dmri-export`.

The **Tracts** tab shows a bundle across the whole study: every scan's profile along the tract,
each group's average with a 95 % band, left vs right and asymmetry, the tract's course in 3D,
and figures to save (SVG, PNG). On the command line: `dmri-tractometry cohort`.

## New to diffusion MRI? The guided mode

You do not need to know the methods to build a pipeline. **Run pipeline → Guided** asks three
questions in plain words:

1. **What do you want to learn?** Check the scan's quality · measure white-matter tissue (FA, MD…) ·
   study named tracts · see the fibre pathways in 3D · map connections between regions · sort all
   fibres, with superficial white matter · study the cerebellum.
2. **How much time?** Quick look · Standard · Thorough.
3. **Was the data already preprocessed elsewhere?**

dmriplat then reads the subject's files (b-values, T1, distortion scans), plans only what the data
can support, and draws the pipeline from data to report. Click any step to see what it does, why
it is on or off ("not possible: needs two or more b-values; your data has one"), what it produces
and where to look at it. It warns about what is missing (no distortion scan, no T1, a model to
install), estimates the time, and lists where to look after the run. **Adjust these options by
hand…** opens the same choices as checkboxes, for when you want to go further.

On the command line:

```bash
dmri-fetch openneuro ds001226 --list                                     # subjects
dmri-fetch openneuro ds001226 -o data --subjects CON01 --datatypes anat,dwi
dmri-advise data/sub-CON01/ses-preop/dwi/sub-CON01_ses-preop_acq-AP_dwi.nii.gz \
            --reverse data/sub-CON01/ses-preop/dwi/sub-CON01_ses-preop_acq-PA_dwi.nii.gz \
            --t1 data/sub-CON01/ses-preop/anat/sub-CON01_ses-preop_T1w.nii.gz
dmri-preproc data/.../sub-CON01_ses-preop_acq-AP_dwi.nii.gz \
             --reverse data/.../sub-CON01_ses-preop_acq-PA_dwi.nii.gz \
             --t1 data/.../sub-CON01_ses-preop_T1w.nii.gz \
             --recon csd --tractseg --tractometry --connectome -o out/sub-CON01
open out/sub-CON01/QA_report.html
```

Many subjects: `dmri-batch <BIDS folder> -o <output folder>` runs them in parallel and skips
finished ones. Your own data needs no BIDS layout: any `.nii.gz` with its `.bval`/`.bvec`
(and the dcm2niix `.json`, if you have it) works. A folder of **DICOM** files works too: choose it in
**+ Add**, or run `dmri-dicom <DICOM folder> -o <new folder>`. **Save as BIDS…** copies the scans into a BIDS dataset.

## Computer requirements

* **Recommended:** 16 GB RAM, 4 or more cores, about 20 GB free disk per few subjects; Apple
  silicon (M1 or newer) or an NVIDIA GPU speeds up the heavy steps.
* **8 GB laptops:** preprocessing and models are expected to work; the peak memory of the
  whole-brain connectome and cerebellum steps has not been measured on 8 GB yet (see the issues).
* **Time:** about 1.5 hours for one multi-shell subject with everything switched on
  (ds001226: 102 volumes at 2.5 mm, on a multi-core Linux machine), much less for
  preprocessing and models alone.

## The QA report

![Linked three-plane viewer in the QA report](docs/images/report_viewer.png)

`QA_report.html` is one file that works offline: acquisition summary and advice, every check
(filter to those that need attention), a linked three-plane viewer with region names under
the cursor, interactive motion, tract-profile and connectome charts, sortable tables, and
every figure. `--pdf-report` also writes the PDF.

For teaching and for papers, the report also has:

* **Methods & references**: a Methods section written from the run's own records (what ran,
  with which parameters, and its quality numbers), with numbered references and DOIs, and a
  *Copy text* button. The same text is saved as `METHODS.md` next to the report
  (`dmri-methods out/sub-XX` rewrites it).
* **Glossary**: what every map measures, its units, typical values and how to read it; the full
  names of the 72 TractSeg bundles and the cerebellar pathways; what each processing step does.
  The viewer shows the explanation of the selected map.
* **Figures** (optional): cortex, tracts, networks or your own statistics on a template brain, for talks and papers.

## Documentation

* [Tutorial](docs/TUTORIAL.md): step by step for beginners, with screenshots and exercises.
* [Validation](docs/VALIDATION.md): what has been checked, against what, with what result, and what not yet.
* [Manual](docs/MANUAL.md): every step, its options, how each method was validated, and known limits.
* [Changelog](CHANGELOG.md)
* `<command> -h` for any `dmri-*` command.

## Cite

Please cite dmriplat (see [CITATION.cff](CITATION.cff); a DOI will be added with the first
archived release) and the methods used in your run: the QA report and each output's
provenance JSON list the references for the steps that ran, and `METHODS.md` numbers them for you.

## Licence

dmriplat is free for research, teaching and other **non-commercial** use under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md). For commercial use, contact the authors.
Networks, templates and atlases are downloaded by you at install time and keep their own
licences: see [THIRD_PARTY.md](THIRD_PARTY.md). No code from FSL, FreeSurfer, DSI Studio or
MRtrix3 is included.
