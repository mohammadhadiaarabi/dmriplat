# dmriplat tutorial: from installation to results

This tutorial takes you from an empty laptop to a processed diffusion MRI scan and its results:
maps of the white matter, named fibre tracts, a brain network and a Methods text with references.
Then it adds a second person and shows how a small study is checked, compared and exported.
You do not need to know diffusion MRI or programming.

- **Part A, one scan** (sections 1–8): about two hours, most of it waiting for the computer.
- **Part B, several people** (section 9): about two more hours, again mostly waiting.

Every number and picture below comes from really doing these steps. The images were cleaned and the
tracts found with dmriplat 0.33; the brain network, the brain regions and the export were done again
with 0.35, which aligns the brain to the standard (MNI) space much better. Section 8.2 is new in 0.39 and section 8.3 in 0.40; the groups of regions in section 7.3 are new in 0.41, and section 8.4 in 0.42. The number of replaced slices is from 0.43. Yours should be very close,
but small differences between computers are normal.

> **You already used dmriplat 0.42 or older?** If the QA report says that odd and even slices were
> "corrected" and also lists replaced slices, process that scan again from the raw data. The older
> correction could change healthy slices when the person moved.

> **You already used dmriplat 0.34 or older?** Process your scans again before you compare networks,
> atlas regions, the cerebellum or maps in MNI space: do not mix old and new results. Use *Already
> preprocessed here* ([section 8](#8-add-an-analysis-later-without-starting-again)), so the images are
> not cleaned again. FA and MD maps and the TractSeg tracts do not change. Kurtosis (DKI) maps changed in
> 0.36: process them again too, if you use them.

**Contents**

1. [What you need](#1-what-you-need)
2. [Install dmriplat](#2-install-dmriplat)
3. [Open the app](#3-open-the-app)
4. [Download a sample scan](#4-download-a-sample-scan)
5. [Plan the analysis (Guided mode)](#5-plan-the-analysis-guided-mode)
6. [Run it and follow the progress](#6-run-it-and-follow-the-progress)
7. [Look at the results](#7-look-at-the-results)
8. [Add an analysis later, without starting again](#8-add-an-analysis-later-without-starting-again)
9. [Several people: a small study](#9-several-people-a-small-study)
10. [Exercises](#10-exercises)
11. [Analyse your own data](#11-analyse-your-own-data)
12. [When something goes wrong](#12-when-something-goes-wrong)
13. [Learn more and cite](#13-learn-more-and-cite)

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
3. You need Python 3.11–3.13 installed (from python.org, Anaconda/Miniconda or Homebrew). The
   installer tells you if it cannot find one.
4. Open **dmriplat** from your **Applications** folder (`~/Applications`).

### Linux (or any computer with Python ≥ 3.11)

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
  to the results of one scan (*Viewer*, *Bundles*, *Connectome*, *QA report*) and of the whole
  study (*Study*, *Tracts*, *Figures*, *Export*).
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

> **Your own files** instead? See [section 11](#11-analyse-your-own-data).

---

## 5. Plan the analysis (Guided mode)

Open **Run pipeline**. Make sure **sub-CON01_ses-preop** is ticked under *Subjects* and that
**Guided** is selected (it is the default). Guided mode asks three questions in plain words:

1. **What do you want to learn?** Tick what interests you. For this tutorial tick:
   - **Measure white-matter tissue (FA, MD, …)**
   - **Study named white-matter tracts**

   (*Check that my scan is usable* is always included. We add *Map connections between brain
   regions* later, in section 8.)
2. **How much time?** Choose **Standard**.
3. **Your data**: leave both boxes **unticked** — this is raw scanner data that has not been
   processed yet.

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

![The Jobs tab: finished steps in green](images/tutorial/05b_jobs.png)

How long it takes depends on the computer: about 20–60 minutes for these choices on a recent
laptop (46 minutes on the two-core computer used for this tutorial). While it runs:

- keep the computer **plugged in and awake** (a sleeping computer pauses the job);
- you can close the browser tab — the job continues; open dmriplat again to come back;
- do not click **Quit** (it would stop the job — it asks first).

When the job shows **done**, the subject on the left says *done*.

To tidy the list later, click **Clear finished**. It removes only the history; your results stay.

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

![The Bundles tab with some tracts selected](images/tutorial/07_bundles.png)

TractSeg outlined 72 tracts. Each is listed with its abbreviation, its full name and its volume
(ml). Tick tracts to show them, or use **All**, **None**, **Association**, **Projection**,
**Commissural**; **filter bundles** searches the full names. **Axial / Coronal / Sagittal /
Multi / 3D** change the view.

Below, **Tract profiles** plot a map (FA, MD, …) at 100 points along each tract — the numbers you
would compare between people or groups.

### 7.3 Connectome: the brain network

![The Connectome tab: matrix and graph measures](images/tutorial/08_connectome.png)

This tab is empty until you ask for a network ([section 8](#8-add-an-analysis-later-without-starting-again)
shows how; come back here afterwards). The **matrix** shows how strongly
each pair of brain regions is connected (hover a cell for the two names). **Graph measures**
summarise the network: hover **ⓘ** for what each one means. **Hubs** are the most strongly
connected regions.

**Groups of regions** (lower in the tab) shows which regions belong together. Click **Play** and watch the
groups form.

![The connections of CON01, sorted by wiring (top) and by functional networks (bottom)](images/tutorial/23_connectome_groups.png)

Both rows show the **same connections**; only the order differs. Each dot in the square, and each line in the
circle, is one connection. Coloured ones stay inside a group, grey ones join two groups.

- **Top, wiring:** groups found in this person's own fibres. Look at the table under the picture: most groups
  lie in one half of the brain, and group 3 is the cerebellum.
- **Bottom, function:** networks known from functional MRI of other people, such as *Visual* or *Default*.
- There is much more grey at the bottom: regions that **work** together are often not directly **wired** together.
  Part of this comes from the method, which misses many long fibres.

Click a coloured region on a circle to see its connections. **Stability** tells how sure a group is: 100 % means
that it is always found again.

### 7.4 QA report: is the result trustworthy?

![The QA report inside the app](images/tutorial/09_qa_report.png)

The **QA report** tab shows one interactive page, also saved as `QA_report.html` in the subject's
folder (you can send it to someone). Look first at:

1. **Checks** — every automatic check; start with those marked *to check*. This scan has one:
   the head turned by up to 3.5° (dmriplat asks you to look from 3°). Section 9.3 decides what to
   do about it.
2. **Advice for this data** — what this acquisition can and cannot support.
3. **Data quality** — head motion over the scan, and the slices that were replaced.
4. **Image viewer** — before/after distortion correction, the brain mask.
5. **Anatomy & connectome** — after you add a network: is the brain well aligned? See section 8.
6. **Glossary** — every map, step and tract explained.

### 7.5 Methods & references: for your report or paper

![The Methods text with numbered references](images/tutorial/10_methods.png)

**QA report → Methods & references** gives a Methods section written from this run's own
records: what ran, with which settings, its quality numbers, and numbered references with DOIs.
**Copy text** puts it on the clipboard; it is also saved as `METHODS.md`. Edit it before use, and
add what dmriplat cannot know (participants, ethics approval, statistics).

### 7.6 What do my numbers mean?

These are the numbers of this scan, and how to read them:

| Number | Where | CON01 | How to read it |
|---|---|---|---|
| Distortion: b0 agreement | QA report → Checks | 0.10 → 0.98 | How well the two scans with opposite phase encoding match, before and after correction (1 = perfect). The correction worked. |
| SNR (b0) | QA report → Checks | 36.6 | Signal compared with noise. dmriplat flags values below 15. |
| Slice dropouts replaced | QA report → Checks | 1.2 % | Slices that lost signal when the head moved, and were estimated again. Flagged from 2 %. |
| Median FA in white matter | Export → `WM_DTI_FA` | 0.52 | From 0 (water moves equally in all directions) to 1 (one direction only). White matter is about 0.4–0.8. |
| Mean FA of the left arcuate fascicle | Bundles → Tract profiles | 0.44 | The average along one tract. |

Three rules protect you from the most common mistakes:

1. **One scan is not a diagnosis.** FA and MD depend on the scanner, the protocol and age. A value
   only means something next to other people scanned **the same way**.
2. **Lower FA does not always mean damage.** Crossing fibres, head motion and a mix of tissue and
   fluid in one voxel lower FA too.
3. **Tractography is not a count of axons.** Streamlines and connection strengths are model
   estimates, good for comparing and exploring.

---

## 8. Add an analysis later, without starting again

Cleaning the images (denoising, distortion, motion) was more than half of the waiting time. It is
kept, so you can add another analysis without repeating it. Here we add the brain network.

1. Click **sub-CON01_ses-preop**, open **Run pipeline**, **Guided**.
2. Question 1: tick **Map connections between brain regions**; untick the others.
3. Question 3: tick **Already preprocessed here: don't preprocess again**.
4. Look at *Your pipeline*: everything under **Clean the images** is now dashed (it will not run).
5. Click **Queue this pipeline**. It took 29 minutes here, on two cores and without a graphics card.

![Adding a network to a scan that was already preprocessed](images/tutorial/11_skip_preprocessing.png)

When it is done, open **Connectome** and go back to [section 7.3](#73-connectome-the-brain-network).
Your earlier maps, tracts and quality checks are still there.

**Check the alignment before you use the network.** The regions come from a standard brain (MNI),
which dmriplat fits to this person's T1. Open **QA report → Anatomy & connectome** and click the
picture *T1: template registration*:

![The alignment of CON01, with its numbers below](images/tutorial/19_alignment.png)

- The **red line** must follow the edge of the brain.
- The **yellow lines** must follow the shape of the brain in the FA map.
- Under the picture, in the line *template pass2*, *nonlinear r* must be higher than *affine r*
  (here 0.69 → 0.90). It says how similar the two brains are after the fit; 1 is identical.
- A red **WARNING** means the fit is poor: do not use the network, atlas regions or MNI maps.

> **My data was already preprocessed elsewhere** is a different box: use it for data that were
> cleaned with other software before you got them, for example from the Human Connectome Project.

### 8.1 Average values in brain regions (no T1 needed)

How high is FA in the thalamus, or MD in the hippocampus? dmriplat can find 32 brain regions on the
diffusion scan itself, so this works even for people **without a T1**.

1. Open **Models**, find **synthseg** and click **Install** (once; 53 MB). It needs about 4 GB of free
   memory when it runs.
2. **Run pipeline → Guided**: tick only **Compare brain regions (no T1 needed)**, and in question 3
   **Already preprocessed here**.
3. Click **Queue this pipeline**. When it is done, open **QA report → Anatomy & connectome**.

![The brain regions of CON01 and the average of each map](images/tutorial/18_regions.png)

Here are the averages of CON01, for the left and the right side of the brain:

| Region | FA left | FA right | MD left | MD right |
|---|---|---|---|---|
| Thalamus | 0.35 | 0.35 | 0.78 | 0.82 |
| Hippocampus | 0.17 | 0.16 | 1.06 | 1.11 |
| White matter | 0.41 | 0.41 | 0.72 | 0.73 |
| Fluid (lateral ventricle) | 0.19 | 0.17 | 2.74 | 2.69 |

MD is in 10⁻³ mm²/s. Water moves most freely in fluid, so MD is highest there.

Look at the picture first: the colours must fit the brain. Then use the table, or `REGIONS/regions.tsv`
in the subject's folder; the averages are also in the exported tables (section 9.5).

- Use the **averages**, not the region volumes: volumes from a diffusion scan are not exact.
- With a T1, the network step gives finer regions (section 8).
- Ignore NDI and ODI in the ventricles: they describe nerve fibres, and there are none in fluid.
- For research only, not for clinical use (licence of the SynthSeg model).

### 8.2 Sort all fibres, with superficial white matter

TractSeg shows the large, deep tracts. Just under the cortex there are also short fibres that join
neighbouring folds of the brain: the **superficial white matter**. This step gives every fibre pathway
(streamline) of the brain the name of its tract: 42 tracts, eight of them superficial.

1. Open **Models**, find **tractcloud** and click **Install** (once; 8 MB).
2. **Run pipeline → Guided**: tick **Sort all fibres, with superficial white matter** *and* **Map
   connections between brain regions**, and in question 3 **Already preprocessed here**. The network
   from section 8 is not computed again if its settings did not change; its streamlines are used, because they show more superficial fibres.
3. Click **Queue this pipeline**. When it is done, open **Bundles** and scroll to **Fibre clusters**.
4. Click **Superficial**, then **Left**. Turn the brain with the mouse.

![The superficial white matter of CON01, seen from the left](images/tutorial/21_clusters.png)

Red is frontal, light blue parietal, green temporal; the names start with `Sup-`. **Table of all
tracts** shows the numbers. Some of them for CON01:

| Tract | Streamlines left | right | FA left | FA right | MD left | MD right |
|---|---|---|---|---|---|---|
| Arcuate fasciculus (`AF`) | 885 | 382 | 0.47 | 0.43 | 0.69 | 0.69 |
| Corticospinal tract (`CST`) | 117 | 147 | 0.51 | 0.51 | 0.76 | 0.76 |
| Superficial frontal (`Sup-F`) | 1611 | 1730 | 0.37 | 0.37 | 0.70 | 0.69 |
| Superficial parietal (`Sup-P`) | 1073 | 1212 | 0.39 | 0.41 | 0.71 | 0.73 |
| Superficial temporal (`Sup-T`) | 916 | 1049 | 0.40 | 0.39 | 0.72 | 0.74 |

MD is in 10⁻³ mm²/s. FA is lower in superficial than in deep tracts: the fibres are short and curved,
and many cross.

- Compare the **averages**, not the number of streamlines: the number depends on the tracking.
- Use the **same steps for everyone** in a study: with another tracking method the averages change.
- Fibres **shorter than 40 mm are not included**, so this is not a complete map of the short fibres.
- For research only, not for clinical use (licence of the TractCloud model).

### 8.3 Select a tract by hand

So far the computer named the fibres. Anatomists also select them by hand: *keep only the fibres that
pass through this place*. **TrackAttacks**, a free viewer from the BCBLab in Bordeaux, is made for this.
dmriplat opens it for you. It is a separate program, so cite its authors if you use it.

1. Open **Models**, find **trackattacks** and click **Install** (once).
2. Open **Viewer**. Under *Streamlines* choose **connectome (ACT)** and click **Open in TrackAttacks**. A
   new browser tab opens. The first time, it needs about half a minute.
3. Click **New region** (right side) and give it the name `brainstem`.
4. In the picture at the bottom left (*Sagittal*), hold **Shift** and click on the brainstem, the thick
   stalk under the middle of the brain.
5. Set **Radius** (bottom left) to **10** and click **Sphere at cursor**.

![The fibres of CON01 that pass through the brainstem, selected in TrackAttacks](images/tutorial/22_trackattacks.png)

Only the fibres through the brainstem are left: 713 of 100,000 here. Your number will differ a little. They
fan out to the cortex; the corticospinal tract, which controls movement, is one of them.

Try also:

- Change the region from **AND** to **NOT**: now you see all fibres *except* these.
- Delete the region and click **Association, commissural, projection**. Green fibres join areas of one half
  of the brain, red ones cross to the other half, and blue ones go to or from the deep parts of the brain.
- **Save** (at the top, next to *Scene*) keeps your regions and the view. Do this **before** you close dmriplat.

> With a T1, the brain is shown in the standard (MNI) space, so its shape is slightly changed. Use it to look
> and to select, not to measure lengths or volumes.

### 8.4 Use a program from GitHub (add-on)

Researchers publish many useful programs. An **add-on** connects one of them to dmriplat, so you can use it with a
click. Here we make an *anisotropic power map* with **DIPY**: a picture that looks like a T1, made from the diffusion
scan alone. It helps you to see the anatomy when a person has no T1.

1. Open **Models** and go down to **Add-ons**.
2. Type `https://github.com/mohammadhadiaarabi/dmriplat/tree/main/examples/addons/dipy-powermap` and click **Add**.
3. Read what is shown. dmriplat tells you where the program comes from and what it will run.

![The add-on, before it is allowed](images/tutorial/24_addons.png)

4. Click **Allow and install**. It downloads about 270 MB, for this add-on alone.
5. Click **Run on sub-CON01_ses-preop**. It took two minutes here.
6. Open **Viewer** and choose the image **Anisotropic power**.

![The anisotropic power map of CON01: no T1 was used](images/tutorial/25_powermap.png)

> **An add-on is somebody else's program.** It can do everything that you can do on your computer. Allow only programs
> that you trust, and read their licence. The manual, section *Add-ons*, shows how to connect another program.

---

## 9. Several people: a small study

One scan shows how the method works. Research questions need groups of people. This section uses two
people to show every step; a real study needs many more.

### 9.1 Add and process a second person

1. **+ Add** → *Or download open data* → Dataset **`ds001226`**, Subjects **`CON03`** →
   **Download and add**. (For several at once, write a list: `CON03,CON04,CON05`.)
2. Run **exactly the same analysis** as for CON01: *Run pipeline → Guided*, tick *Measure
   white-matter tissue*, *Study named white-matter tracts* and *Map connections between brain
   regions*, **Standard**. This time leave both boxes in question 3 unticked.

> **Same choices for everyone.** If two people are processed differently, a difference between them
> may come from the processing. You can tick many scans under *Subjects* and queue them together:
> they run one after the other, for example overnight.

> **Why not CON02?** Its second scan is called "PA", but the file that describes it says the phase
> encoding was left–right. dmriplat cannot use it for distortion correction and says so in the
> scan's *Overview*. Real datasets contain surprises like this: always read the notes.

### 9.2 Add age, sex or group

The **Study** tab shows all scans together. To compare people you also need to tell dmriplat who
they are, with a table that has one row per person:

| participant_id | group | age | sex |
|---|---|---|---|
| sub-01 | control | 34 | F |
| sub-02 | patient | 37 | M |

You can make it in Excel and save it as **CSV**. Our dataset already brings such a table:

1. Open **Study**. Under *Participant data*, click **Choose File** and select
   `dmriplat_workspace/data/ds001226/participants.tsv`.
2. Click **Import**. It says *2 scan(s) matched from 36 row(s)*: the table describes all 36 people
   in the dataset, and we have two of them.

![The Study tab after importing the participant table](images/tutorial/12_study.png)

Always read this message. If a scan has no row, or a row has no scan, it is listed here; the usual
reason is a different spelling of the ID.

### 9.3 Decide which scans are good enough

At the bottom of the **Study** tab, the *Scans* table gives each scan a status:

- **pass**: no automatic check found a problem;
- **review**: something is unusual, and **you** must look and decide.

A scan marked *review* is **left out** of the study until you decide. CON01 is marked *review*
because of its head motion. Here is how to decide:

1. Click the scan's name: its QA report opens. Go to **Data quality**.
2. Look at the motion plot. The largest shift is around volume 46, and the head stayed within 2 mm.
   67 slices (1.2 %) lost signal and were replaced. (Versions before 0.43 say 91.)
3. Go to **Image viewer** and look at the FA map: are the tracts sharp, without stripes or shadows?

![Head motion of CON01 during the scan](images/tutorial/13_motion.png)

The motion was corrected and the maps look normal, so we keep the scan. Back in **Study**:

4. Write **your name** in *reviewer* and the reason in **note**, then choose **accept** under
   *decision*. The box *in the analysis sample* now says 2.

![The decision with its reason](images/tutorial/14_decision.png)

> Decide **before** you look at the results you are interested in, and use the same rule for
> everyone. Removing scans because they "spoil" a result is a serious error. dmriplat keeps each
> decision with its reason, name and date, so you can report them.

With eight or more scans of the same protocol, dmriplat also marks scans that differ strongly from
the others.

### 9.4 Compare tracts

Open **Tracts**. It shows one bundle for the whole study.

1. **Bundle**: `AF_left` (the left arcuate fascicle, important for language). **Measure**: `FA`.
2. **View**: *left and right side by side*.
3. Move the mouse along the curve: the 3D picture shows where that point is in the brain.
4. **Save figure (PNG)** for a talk, **(SVG)** for a paper, or **Save data (CSV)**.

![FA along the left and right arcuate fascicle for two people](images/tutorial/15_tracts.png)

The thin lines are the two people, the thick line their average. FA rises and falls along the tract
in both: this is normal anatomy, for example where other fibres cross.

With three or more scans a shaded band appears: the 95 % confidence interval of the average. In a
real study choose **Group by → group** to draw each group in its own colour. A gap between two bands
*suggests* a difference; you still need a statistical test (next step).

### 9.5 Export for statistics

dmriplat prepares the numbers; the statistics are done in the software you know (SPSS, JASP, R,
Excel, Python).

1. Open **Export**. *Scans*: **the analysis sample**.
2. Leave **Maps in MNI space** and **Tables (CSV)** ticked. Click **Export**.
3. Click the links to open the tables, or find them in `dmriplat_workspace/export`.

![The Export tab after exporting](images/tutorial/16_export.png)

| File | What is in it |
|---|---|
| `tables/measures.csv` | **Start here.** One row per person: age, sex, …, then every measure |
| `tables/measures_dictionary.csv` | What each column means |
| `tables/tract_profiles.csv` | The 100 points along each tract |
| `connectomes/` | One matrix per person and atlas |
| `sub-…/`, `group/` | Maps in standard (MNI) space, for voxel-wise analysis in FSL or SPM |
| `figures/` | One picture per scan to check the alignment. Look at every one |

(Maps in MNI space need the network step of section 8, which aligns each person's T1.) If the page says
that a scan was *aligned to MNI by dmriplat 0.34 or older*, process that scan again before you use its maps.

In our two people, mean FA is:

| | AF_left | AF_right |
|---|---|---|
| CON01 | 0.44 | 0.41 |
| CON03 | 0.48 | 0.46 |

Both people have a slightly higher value on the left. **Two people prove nothing**: this table only
shows where to find the numbers.

**In SPSS or JASP**: open `measures.csv`. For example, compare `bundle_tractseg_csd_AF_left_FA`
between groups, with `age` and `sex` as covariates.

**In R**, with a real study that has a `group` column:

```r
d <- read.csv("dmriplat_workspace/export/tables/measures.csv")
summary(lm(bundle_tractseg_csd_AF_left_FA ~ group + age + sex, data = d))
```

The table has more than 1000 measures. If you test many of them, some will look "significant" by
chance: choose your measures **before** you look, or correct for the number of tests.

### 9.6 Draw your results on a brain

The **Figures** tab makes pictures for a talk or a paper.

1. Open **Figures** and click **Install** (only the first time; about 800 MB).
2. Choose **Tracts**. *Scans*: the average of the analysis sample. *Measure*: `FA`. Click **Draw**.
3. Try **Cortex** and **Network** too.

![Mean FA of each tract on a template brain](images/tutorial/17_figures.png)

> The brain in the picture is a **standard brain**, not the brain of your participants. It shows
> *values*. To check a real scan, use the Viewer.

**Your statistics** draws a table you made in SPSS, JASP or R. It needs one row per tract and at
least one column with numbers, for example:

| tract | t | p |
|---|---|---|
| AF_left | 2.4 | 0.02 |
| AF_right | 0.6 | 0.55 |

Choose the file, choose which column gives the colour, and draw only the tracts with p below 0.05 if
you like. Correct p for the number of tests first. (The numbers in this small table are invented.)

**Copy caption and references** gives you the text to put under the figure, with the papers to cite.

---

## 10. Exercises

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
6. **Your own decision.** In *Study*, open the QA report of CON03 and compare its motion plot with
   CON01's. Which scan is better, and which numbers tell you?
7. **Another measure.** In *Tracts*, change *Measure* from FA to MD. Where FA is high, is MD high or
   low? Then try `NODDI_ODI`.
8. **Regions.** Do section 8.1 for CON03 as well. Compare FA and MD of the left and right thalamus and
   hippocampus in both people. Why must you not call a difference between two people a "finding"?
9. **Read the Methods.** In *Methods & references*, find how much the subject moved, how many
   slices were replaced, and which reference describes each correction.

---

## 11. Analyse your own data

### Files from the scanner (DICOM)

You do not need to convert anything. Unzip the folder if it is a `.zip`, then:

1. **+ Add**, type a **Subject ID** such as `sub-01`. Do not use the person's name.
2. **Folder (auto-detect)** → **Browse…** → choose the folder of **one person** → **Auto-detect files**.
3. dmriplat converts the files (this can take some minutes) and shows what it chose: the diffusion scan, the
   reverse scan and the T1. **Read the yellow notes and check the choice.**
4. **Save**, then follow sections 5–7.

![A DICOM folder, converted, with the chosen scans](images/tutorial/20_dicom.png)

Your DICOM files are not changed. Names, dates and hospital details are not copied, but the T1 still shows the
face: follow the rules of your hospital before you share it.

**Do you need BIDS?** dmriplat does not. If you want to open the scans in other programs or share them, click
**Overview → Save as BIDS…** and choose one study folder for all people.

### Or NIfTI files: what you need

| File | Needed? | Notes |
|---|---|---|
| Diffusion series (`.nii` or `.nii.gz`) | **yes** | 4D NIfTI |
| `.bval` and `.bvec` | **yes** | usually next to the NIfTI with the same name |
| Sidecar `.json` | strongly recommended | gives phase encoding and readout time (from dcm2niix) |
| Reverse phase-encoded b = 0 scan | recommended | for distortion correction |
| B0 field map | alternative to the above | `*_phasediff`, `*_phase1` or `*_fieldmap` |
| T1-weighted image | recommended | needed for the connectome and the cerebellum; allows distortion correction without the above (Synb0) |

Your folder does **not** need to follow BIDS.

### Add the subject

1. **+ Add**, type a **Subject ID** (for example `sub-01`).
2. **Folder (auto-detect)** → **Browse…** → choose the folder with the subject's files →
   **Auto-detect files**. Check what it found; fix any field with its **…** button.
3. **Save**, then follow sections 5–7.

Several people: add each one, tick them together in *Run pipeline*, then follow
[section 9](#9-several-people-a-small-study).

---

## 12. When something goes wrong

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
| **"no preprocessed series"** when you queue | You ticked *Already preprocessed here* for a scan that was never processed. Untick it. |
| **"no scans in the analysis sample"** in Export | Every scan still waits for a decision: open **Study** and accept or exclude them ([section 9.3](#93-decide-which-scans-are-good-enough)). |
| The reverse scan was not found | Read the note in the scan's *Overview*. If you know it is the right file, choose it under **Edit…**. |
| Export says **kurtosis maps were made in two ways** | Some scans were processed before 0.36. Process them again (*Already preprocessed here*) before you compare kurtosis. |
| **"the alignment to MNI is poor"** (or *not better than a simple linear one*) | Look at the alignment picture ([section 8](#8-add-an-analysis-later-without-starting-again)). If the red line does not follow the brain, check that the T1 belongs to this person and shows the whole head. Do not use networks, atlas regions or MNI maps of this scan. |
| The alignment takes several minutes | Normal without a graphics card (about 5 minutes per scan). The job's log says which device was used. |
| macOS: the installer cannot find Python | dmriplat 0.35 needs Python 3.11–3.13. Install it from [python.org](https://www.python.org/downloads/), then run the installer again. |
| Upgrading on Windows says an analysis is running | Wait until the job is done (or cancel it in *Jobs*), then run the installer again. |

**Report a problem:** [github.com/mohammadhadiaarabi/dmriplat/issues](https://github.com/mohammadhadiaarabi/dmriplat/issues)
→ *New issue*. Include your system, the dmriplat version (top left of the app) and the end of the
job's log.

---

## 13. Learn more and cite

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
