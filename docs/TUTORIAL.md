# dmriplat tutorial: from installation to results

This tutorial takes you from an empty laptop to a processed diffusion MRI scan and its results:
maps of the white matter, named fibre tracts, a brain network and a Methods text with references.
You do not need to know diffusion MRI or programming. It takes about two hours, most of it
waiting for the computer.

**Contents**

1. [What you need](#1-what-you-need)
2. [Install dmriplat](#2-install-dmriplat)
3. [Open the app](#3-open-the-app)
4. [Download a sample scan](#4-download-a-sample-scan)
5. [Plan the analysis (Guided mode)](#5-plan-the-analysis-guided-mode)
6. [Run it and follow the progress](#6-run-it-and-follow-the-progress)
7. [Look at the results](#7-look-at-the-results)
8. [Exercises](#8-exercises)
9. [Analyse your own data](#9-analyse-your-own-data)
10. [When something goes wrong](#10-when-something-goes-wrong)
11. [Learn more and cite](#11-learn-more-and-cite)

---

## 1. What you need

| | Minimum | Better |
|---|---|---|
| Computer | Windows 10 or 11 (64-bit), or a Mac (Apple silicon or Intel), or Linux | |
| Memory (RAM) | 8 GB | 16 GB or more |
| Free disk space | 5 GB | 10 GB or more for several subjects |
| Internet | for installing and downloading data | |
| Browser | a recent Chrome, Edge, Firefox or Safari | |

The analysis runs on your own computer; your data are not sent anywhere. The app is shown in
your browser, but only your computer can reach it.

---

## 2. Install dmriplat

All installers are on the **[latest release page](https://github.com/mohammadhadiaarabi/dmriplat/releases/latest)**,
under **Assets**.

### Windows

1. Download the file ending in **`-Windows-setup.exe`** (about 125 MB).
2. Double-click it. Because the installer is not code-signed, Windows may show a blue
   **"Windows protected your PC"** screen. Click **More info**, then **Run anyway**.
3. Accept the licence (academic, non-commercial use), and choose:
   - **Put a dmriplat icon on the desktop** — leave it ticked;
   - **Also download Synb0** — tick it only if your scans have no reverse phase-encoded image
     (you can add it later from the app's **Models** tab).
4. The installer downloads the atlases, templates and the TractSeg network (about 450 MB, only
   the first time). This takes a few minutes.
5. Leave **Open dmriplat now** ticked and click **Finish**.

No administrator rights are needed. dmriplat brings its own Python, so it does not change
anything else on your computer.

### macOS

1. Download the file ending in **`-macOS.zip`** and unzip it (double-click).
2. **Right-click** **Install dmriplat.command** and choose **Open** (a normal double-click is
   refused because the file is not from the App Store). It takes about 10 minutes.
3. You need Python 3.10–3.13 installed (from python.org, Anaconda/Miniconda or Homebrew). The
   installer tells you if it cannot find one.
4. Open **dmriplat** from your **Applications** folder (`~/Applications`).

### Linux (or any computer with Python ≥ 3.10)

```bash
python -m pip install "dmriplat[tractseg,fastreg] @ git+https://github.com/mohammadhadiaarabi/dmriplat"
dmri-models install all     # atlases, templates, viewer, TractSeg network (once)
dmri-gui --open             # the app, in your browser
```

---

## 3. Open the app

Open **dmriplat** from the desktop or Start menu (Windows) or the Applications folder (Mac). The
app opens in your browser at `http://127.0.0.1:8765`.

- **Subjects** (left): the scans in your workspace.
- **Tabs** (top): what you can do with the selected subject — from *Overview* and *Run pipeline*
  to the results (*Viewer*, *Bundles*, *Connectome*, *QA report*).
- **Badges** (top right): the optional parts that are installed (green ✓), for example
  `tractseg ✓` or `synb0 ✓`. The **Models** tab installs the missing ones.
- **Quit** (top right): stops dmriplat. Closing the browser tab does *not* stop it: you can close
  the tab and come back later by opening dmriplat again.

Your data and results are kept in the folder **`dmriplat_workspace`** in your user folder.

---

## 4. Download a sample scan

We use one healthy control from a public dataset: OpenNeuro **ds001226**, subject **CON01**,
from a study of brain tumour patients and controls (Aerts et al., 2022). It was scanned on a
Siemens 3 T scanner with three diffusion weightings (b = 700, 1200 and 2800 s/mm²), a second scan
with the opposite phase-encoding direction (for distortion correction) and a T1-weighted
anatomical image. That makes it a good teaching example: every step of dmriplat can run on it.

1. Click **+ Add** (left).
2. Open **Or download open data (OpenNeuro, Fiber Data Hub)** at the bottom.
3. Source **OpenNeuro (raw BIDS)**, Dataset **`ds001226`**, Subjects **`CON01`**.
4. Click **Download and add**. The download is small (about 50 MB) and takes under a minute.

![The Add subject window with the open-data section filled in](images/tutorial/02_add_open_data.png)

The subject appears on the left as **sub-CON01_ses-preop** ("preop" is the session name in this
dataset). Click it. Because it has not been processed yet, the Overview shows a **Start here**
card with the four steps of this tutorial.

![Overview of a subject that has just been added](images/tutorial/03_overview_start.png)

> **Your own files** instead? See [section 9](#9-analyse-your-own-data).

---

## 5. Plan the analysis (Guided mode)

Open **Run pipeline**. Make sure **sub-CON01_ses-preop** is ticked under *Subjects* and that
**Guided** is selected (it is the default). Guided mode asks three questions in plain words:

1. **What do you want to learn?** Tick what interests you. For this tutorial tick:
   - **Measure white-matter tissue (FA, MD, …)**
   - **Study named white-matter tracts**

   (*Check that my scan is usable* is always included. *Map connections between brain regions*
   and *Study the cerebellum* add an hour or more; try them later.)
2. **How much time?** Choose **Standard**.
3. **Your data**: leave *My data was already preprocessed elsewhere* **unticked** — this is raw
   scanner data.

![Guided mode: the three questions](images/tutorial/04_guided_questions.png)

Below the questions, **Your pipeline** shows what dmriplat will do, from your data to the report.
dmriplat has read the subject's files: it knows this scan has three b-values, a reverse
phase-encoded scan and a T1, and plans only what the data can support.

![The planned pipeline, with one step selected](images/tutorial/05_guided_plan.png)

- **Solid** steps will run; **dashed** steps will not.
- **Click any step** to see what it does, why it is on or off, what it produces and where to find
  the result. Try *Neurite density and dispersion (NODDI)*: it runs here because the scan has
  several b-values. On a single-shell scan it would say *"Not possible: needs two or more
  b-values"*.
- **Warnings** (orange) tell you what is missing, for example a scan without distortion
  correction.
- **After the run, look at** lists the tabs and report sections for your results.
- **Adjust these options by hand…** opens the same choices as checkboxes, for later.

---

## 6. Run it and follow the progress

1. Click **Queue this pipeline** (bottom of the Run tab).
2. Open the **Jobs** tab. Your job shows its progress step by step; **Log** shows everything it
   writes.

How long it takes depends on the computer: about 20–60 minutes for these choices on a recent
laptop. While it runs:

- keep the computer **plugged in and awake** (a sleeping computer pauses the job);
- you can close the browser tab — the job continues; open dmriplat again to come back;
- do not click **Quit** (it would stop the job — it asks first).

When the job shows **done**, the subject on the left says *done*.

---

## 7. Look at the results

Click **sub-CON01_ses-preop** on the left, then open the result tabs one by one.

### 7.1 Viewer: the maps

![The viewer showing colour FA, with its explanation](images/tutorial/06_viewer.png)

- **Image**: choose a map. Under it, a box explains what the map measures, its units, typical
  values and how to read it. Maps are grouped as *Tensor (DTI)*, *Microstructure models* (free
  water, DKI, NODDI), *GQI* and *Other*. Models that could not be computed for this subject are
  listed greyed out, with the reason below.
- **Mouse**: click to move the red cross (all three views follow); scroll to move through the
  slices; drag with the right button to change brightness and contrast.
- **Overlay** shows a second image on top (for example a tract); **Streamlines** shows
  tractography in the 3D view (bottom right).

Start with **colour FA**: the colour is the main fibre direction — **red** left–right (the
corpus callosum), **green** front–back (the cingulum and long association tracts), **blue**
up–down (the corticospinal tract); brightness is FA, how directional water movement is.

### 7.2 Bundles: the named tracts

![The Bundles tab with five tracts selected](images/tutorial/07_bundles.png)

TractSeg outlined 72 tracts. Each is listed with its abbreviation, its full name and its volume
(ml). Tick tracts to show them, or use **All**, **None**, **Association**, **Projection**,
**Commissural**; **filter bundles** searches the full names. **Axial / Coronal / Sagittal /
Multi / 3D** change the view.

Below, **Tract profiles** plot a map (FA, MD, …) at 100 points along each tract — the numbers you
would compare between people or groups.

### 7.3 Connectome: the brain network

![The Connectome tab: matrix and graph measures](images/tutorial/08_connectome.png)

Only when you ticked *Map connections between brain regions*. The **matrix** shows how strongly
each pair of brain regions is connected (hover a cell for the two names). **Graph measures**
summarise the network: hover **ⓘ** for what each one means. **Hubs** are the most strongly
connected regions.

### 7.4 QA report: is the result trustworthy?

![The QA report inside the app](images/tutorial/09_qa_report.png)

The **QA report** tab shows one interactive page, also saved as `QA_report.html` in the subject's
folder (you can send it to someone). Look first at:

1. **Checks** — every automatic check; start with those marked *to check*.
2. **Advice for this data** — what this acquisition can and cannot support.
3. **Data quality** — head motion over the scan, and the slices that were replaced.
4. **Image viewer** — before/after distortion correction, the brain mask.
5. **Glossary** — every map, step and tract explained.

### 7.5 Methods & references: for your report or paper

![The Methods text with numbered references](images/tutorial/10_methods.png)

**QA report → Methods & references** gives a Methods section written from this run's own
records: what ran, with which settings, its quality numbers, and numbered references with DOIs.
**Copy text** puts it on the clipboard; it is also saved as `METHODS.md`. Edit it before use, and
add what dmriplat cannot know (participants, ethics approval, statistics).

---

## 8. Exercises

1. **Directions.** In the viewer, choose *colour FA*. Find the corpus callosum (red), the
   corticospinal tract (blue) and the cingulum (green). Click inside each and read the value.
2. **FA and MD.** Compare FA and MD in white matter, grey matter and the ventricles (CSF). Which
   map separates CSF best? Check your answer with the explanation box.
3. **Crossing fibres.** Find a region where FA is low inside the white matter (for example where
   the corpus callosum crosses the corticospinal tract). Compare it with *NODDI ODI*: what does
   that region look like there, and why?
4. **Left and right.** In *Bundles*, compare the volumes of the left and right arcuate fascicle
   (AF_left, AF_right). Are they the same? Then look at their FA profiles under *Tract profiles*.
5. **What the data allow.** Add a single-shell scan — OpenNeuro **`ds002790`**, subject **`0001`**
   — and open *Run pipeline → Guided*. Which steps become impossible, and what reasons does
   dmriplat give?
6. **Read the Methods.** In *Methods & references*, find how much the subject moved, how many
   slices were replaced, and which reference describes each correction.

---

## 9. Analyse your own data

### What files you need

| File | Needed? | Notes |
|---|---|---|
| Diffusion series (`.nii` or `.nii.gz`) | **yes** | 4D NIfTI |
| `.bval` and `.bvec` | **yes** | usually next to the NIfTI with the same name |
| Sidecar `.json` | strongly recommended | gives phase encoding and readout time (from dcm2niix) |
| Reverse phase-encoded b = 0 scan | recommended | for distortion correction |
| B0 field map | alternative to the above | `*_phasediff`, `*_phase1` or `*_fieldmap` |
| T1-weighted image | recommended | needed for the connectome and the cerebellum; allows distortion correction without the above (Synb0) |

From DICOM, convert with [dcm2niix](https://github.com/rordenlab/dcm2niix): it writes the NIfTI,
`.bval`, `.bvec` and `.json`. Your folder does **not** need to follow BIDS.

### Add the subject

1. **+ Add**, type a **Subject ID** (for example `sub-01`).
2. **Folder (auto-detect)** → **Browse…** → choose the folder with the subject's files →
   **Auto-detect files**. Check what it found; fix any field with its **…** button.
3. **Save**, then follow sections 5–7.

Several subjects: add each one, tick them together in *Run pipeline*; the **Study** tab then
shows the whole group: which scans passed the quality checks, which need a look and why, and
lets you record a decision (accept, exclude, …) for each. Import a participant table (CSV/TSV with
group, age, sex, …) there to see the groups side by side and export the analysis sample. The
**Export** tab then writes everything for your statistics software into `dmriplat_workspace/export`:
`tables/measures.csv` (one row per scan, open it in SPSS, JASP, R or Excel) and the maps in MNI
space for voxel-wise analysis. Its README explains each file. The **Tracts** tab draws one bundle
for the whole study (pick a bundle, a measure and *Group by* → group): each group's average
profile along the tract with its 95 % band; save the figure for a talk or paper.

Stuck? The **Ask** button (bottom right) answers questions about your study and explains terms.
The first time, it shows how to install Ollama and the recommended model (once, about 5 GB).

---

## 10. When something goes wrong

| What you see | What to do |
|---|---|
| **"Windows protected your PC"** when installing | Click **More info → Run anyway** (the installer is not code-signed). |
| macOS refuses to open the installer | Right-click it → **Open**. |
| **"The dmriplat server is not responding"** in the app | dmriplat was stopped (or the computer restarted). Open dmriplat again from the desktop, Start menu or Applications, then reload the page. |
| The app does not open at all | Its messages are in `dmriplat_workspace\gui.log` (Windows) or `~/dmriplat_workspace/gui.log` (Mac) in your user folder. Another program may use port 8765. |
| The download fails | Check the internet connection and the dataset number; for OpenNeuro, give subjects without `sub-` (e.g. `CON01`). |
| A job **failed** | **Jobs → Log**: the last lines say why. Please report it (below) with those lines. |
| The job is very slow | Keep the computer plugged in and awake; close other heavy programs. With 8 GB of memory, run one subject at a time. |
| A map is missing in the viewer | It is listed greyed out with the reason (for example DKI and NODDI need two or more b-values). |
| Upgrading on Windows says an analysis is running | Wait until the job is done (or cancel it in *Jobs*), then run the installer again. |

**Report a problem:** [github.com/mohammadhadiaarabi/dmriplat/issues](https://github.com/mohammadhadiaarabi/dmriplat/issues)
→ *New issue*. Include your system, the dmriplat version (top left of the app) and the end of the
job's log.

---

## 11. Learn more and cite

- **Glossary**: in the app (QA report → *Glossary*) — every map, processing step and tract.
- **Manual**: [docs/MANUAL.md](MANUAL.md) — every step and option in detail, and the command-line
  tools.
- **Changes**: [CHANGELOG.md](../CHANGELOG.md).

If you use dmriplat in a publication, cite it as described in
[CITATION.cff](../CITATION.cff), and cite the methods listed in your run's `METHODS.md`. For the
sample data used here, cite: Aerts H, Colenbier N, Almgren H, Dhollander T, Rasero Daparte J,
Clauw K, et al. *Pre- and post-surgery brain tumor multimodal magnetic resonance imaging data
optimized for large scale computational modelling.* Scientific Data. 2022;9:676.
[doi:10.1038/s41597-022-01806-4](https://doi.org/10.1038/s41597-022-01806-4)
