# Changelog

Versions before 0.22 were distributed as macOS installers; the repository history starts at 0.22.0.

## 0.43.0

Important correction: the odd/even slice step could damage scans of people who moved.

- **What was wrong (0.16 to 0.42).** The step that removes stripes between odd and even slices was fitted to each image alone. When the head moved and every second slice lost its signal, this looked like stripes, and healthy slices were changed too: up to a factor of two in one image of ds001226 CON01. It was also applied to scans without any stripes.
- **What is new.** The stripe pattern comes from the scanner and is the same in all images of one b-value, so it is now measured from the median of all of them. It is removed only if it is larger than 1% and has the same sign in at least 80% of the slices.
- **Tested.** Four AOMIC-PIOP2 scans with real stripes: removed as well as before. Three ds001226 scans without stripes: nothing is changed now. On CON01, 67 slices are replaced (91 before), and the median FA in the brain is 0.177 (0.182 before).
- **Which results to process again.** Look for "Odd/even slice intensity" in the QA report. If it says "corrected" and the QA report also lists replaced slices, process that scan again. If it says "not corrected", nothing changes. When a report is made again from such old results, it now shows a warning.

## 0.42.0

Add-ons: use other programs as steps of dmriplat.

- **Add-ons** (Models tab, or `dmri-addons`): connect a tool from GitHub, a Python package or a program on your computer with one small file, `addon.toml`. Its maps and streamlines appear in the Viewer, its maps and tables in the export, and its name, version and reference in the Methods text.
- **You decide what runs.** dmriplat shows the source, the licence, the packages and the exact command, and asks before anything is installed or run. If the add-on changes, it asks again. Python packages are installed for each add-on alone.
- `dmri-addons new` makes a small working example.
- First add-on: DIPY's **anisotropic power map**, an image that looks like a T1, made from the diffusion scan alone (`examples/addons/dipy-powermap`).

## 0.41.0

See how the regions of a connectome group together.

- **Groups of regions: wiring and function** (Connectome tab): the same connections as a matrix and a circle, sorted by the groups found in this person's fibres and by the functional networks of the Schaefer atlas. **Play** shows the groups form, a click selects a region, **Save picture** writes a PNG.
- The groups are the best of 100 starts, and every region gets a **stability**, because one start can give a different number of groups.
- New files `communities.tsv` and `communities.json` in `CONNECTOME/<atlas>/`. Existing measures do not change.
- Tutorial: section 7.3 explains the picture.

## 0.40.0

Select tracts by hand, and tractograms in MNI space.

- **Open in TrackAttacks** (Viewer and Bundles tabs, or `dmri-trackattacks`): opens the scan's streamlines in TrackAttacks, a separate viewer by the BCBLab in Bordeaux. Paint regions to keep or remove fibres, sort them into association, commissural and projection fibres, and save figures as scenes. Install it in the Models tab. dmriplat contains none of its code.
- **Tractograms in MNI space:** `dmri-trackattacks SCAN --convert-only` writes the streamlines and the person's own T1 on the MNI grid. It needs a scan processed with a T1.
- **Fibre clusters, a limit found with TrackAttacks:** association, superficial and commissural tracts agree with its anatomical rules for 96–100 % of the streamlines, but projection tracts only for 69–73 %. The manual says so now.
- Tutorial: new section 8.3, Select a tract by hand.

## 0.39.0

Fibre clusters, with superficial white matter.

- **New step: Fibre clusters.** Every streamline of the whole-brain tractogram gets the name of its tract: 42 tracts, left and right. Eight are superficial white matter, the short fibres just under the cortex. It uses the TractCloud network (Xue et al. 2023; Models tab → tractcloud, 8 MB) and takes one to two minutes, without a graphics card.
- **Bundles tab:** the tracts in 3D with one colour each, and a table with streamlines, length, volume, FA and MD. The averages of all maps are in the QA report and the exported tables. The Methods text describes the step.
- In Guided mode: **Sort all fibres, with superficial white matter**. For a finished scan: `dmri-clusters`.
- Checked on two people against TractSeg: about 90 % of a tract's points lie in the matching TractSeg bundle.
- Limits: streamlines shorter than 40 mm are not named, so the shortest U-fibres are missing. Use the same tracking method for everyone in a study.

## 0.38.0

Save scans as a BIDS dataset.

- **Overview → Save as BIDS…** (or the box in **+ Add**) copies the original diffusion scan, reverse scan, field map and T1 of a person into a BIDS dataset, for other programs (QSIPrep, micapipe) or OpenNeuro. It works for DICOM and NIfTI scans. On the command line: `dmri-dicom … --bids my_study --subject 01`.
- People and visits are added to the same dataset; nothing that is already there is overwritten.
- Checked with the official BIDS validator on four people: no errors.
- The T1 still shows the face: remove it before you share data. dmriplat does not do this.
- Fixed: **Edit…** kept no notes about a scan, and could show the DICOM table of another person.

## 0.37.0

DICOM import: use the scanner's files directly. (Not released separately: part of 0.38.0.)

- **+ Add → Folder → Auto-detect files now also reads DICOM folders.** dmriplat converts them with dcm2niix (installed with dmriplat, run as a separate program), chooses the diffusion scan, the reverse scan, the T1 or the field map, and shows its choice with notes to check before you save. Also `dmri-dicom` on the command line.
- The DICOM files are only read. The converted copy has no names, IDs, dates, scan times, hospital or scanner numbers. It is not a full anonymisation: a T1 shows the face.
- Philips and UIH scanners do not say whether phase encoding is AP or PA. It is read from the series name when possible, with a note; otherwise dmriplat asks for it.
- Several exams in one folder are kept apart. Shells saved as separate series are not joined yet.
- Checked on public test scans of Siemens XA30, GE, Philips and UIH: 21 images and their gradients identical to dcm2niix's own output.
- The Methods text names dcm2niix when it made the conversion.
- Fixed: when a scanner writes b = 1 or 5 for its b = 0 images, the Methods text called this a separate shell (“multi-shell”, “0 b = 0 volumes”). Only the text was wrong; the analysis already treated b ≤ 50 as b = 0.

## 0.36.0

Repair of impossible kurtosis values, and the tutorial for the new alignment.

- **Kurtosis (DKI): impossible voxels are now repaired.** In some voxels noise, ringing or motion makes the b = 0 signal too low, and kurtosis comes out negative, which is not possible in tissue. dmriplat used to set it to 0, which left dark holes in the maps. Now the b = 0 signal of these voxels is corrected after the MK-Curve method (Zhang et al., NeuroImage 2019) and they are fitted again. Written from the paper, not from the authors' program, and not compared with it.
- Only impossible voxels change (negative mean kurtosis, or negative kurtosis in more than 10 % of directions). The published rule would also change healthy voxels: 14.5 % of them on ds001226 CON01. On CON01 and CON03, 4.2 and 3.2 % of white matter and 15.9 and 7.3 % of deep grey matter were impossible; 92–98 % of these voxels could be repaired. Nothing is smoothed.
- **Averages change**, most in deep grey matter (mean kurtosis +8 % in CON01, +4 % in CON03; white matter about +2 %). **Do not mix kurtosis maps made before and after 0.36.0: process all scans again** (“Already preprocessed here” is enough). Other measures do not change. Export warns when a study mixes both, and `scans.csv` has a new column `kurtosis_maps`.
- On by default. To turn it off: “Repair impossible kurtosis values” in Run, `--no-dki-repair`, or `dki_repair = false` in a workflow. The QA report and the Methods text say how many voxels were impossible and repaired; `MICRO/*_DKI_repaired_mask.nii.gz` shows where.
- `METHODS.md` is now also written again after an analysis is added to a preprocessed scan. The file in the scan's folder kept the text of the first run; the text shown in the app was right.
- Tutorial: the network, brain-region and export steps were done again with the alignment of 0.35; new parts on checking the alignment and on brain regions without a T1.

## 0.35.0

Better alignment to the MNI template, and brain regions without a T1.

- **Alignment to MNI is now made by [FastWarp](https://github.com/WyssCenter/fastwarp)** (Wyss Center, Apache-2.0: rigid, affine and SyN, the methods of ANTs). dmriplat's own nonlinear method (demons) is removed. It was weaker than it should have been: on ds001226 CON01 and CON03, brain structures overlapped the template by 0.79 and 0.77 (Dice), now 0.88 and 0.87; in CON03 the old method was no better than a simple linear alignment.
- This changes the atlas regions placed through the template (Schaefer, Tian, SUIT…), the connectomes that use them, tissue maps from the T1, the cerebellum module, AutoTrack and the maps in MNI space. **Do not mix scans processed before and after 0.35.0 in one analysis of these results: process all scans again.** FA, MD and the other maps in the scan's own space, and TractSeg tracts, are not affected. A scan processed again with “Already preprocessed here” gets the new alignment (old results are not reused), and Export marks scans that still have the old one.
- FastWarp uses the graphics card when there is a usable one. Without one it takes about 5 minutes per scan on 2 cores (the old method took about 2).
- Cerebellum module: the cerebellum is aligned from the whole-brain result, with the same structures cut out on both sides. Overlap with the template's cerebellum: 0.93 in CON01 and CON03 (0.89 and 0.88 before). The reported overlap also counted the template's brain stem, so it was too low and could say wrongly that part of the cerebellum was outside the field of view; corrected.
- New check: the QA report says how well the brain matches the template, and warns when the alignment is poor or no better than a linear one.
- **Brain regions without a T1** (optional): SynthSeg finds 32 regions on the b0 image and dmriplat averages every map in them. Install it in the Models tab (53 MB); tick “Averages in 32 brain regions” in Run, choose “Compare brain regions” in Guided mode, or `dmri-regions` for a finished scan. The averages are in the QA report and in the exported tables. Good for averages, not for volumes; for research, not for clinical use (FreeSurfer licence).
- dmriplat now needs Python 3.11 or newer (the Windows installer brings its own Python; the macOS installer makes a new environment when needed).
- METHODS.md described the T1 alignment wrongly (it named a Greedy-style deformable step); it now says what was run.

## 0.34.1

- Jobs tab: **Clear finished** empties the list, and × removes one job. Only the history and its logs go; results, and queued or running jobs, stay.
- Jobs tab: a finished run says how long it took instead of “}”.

## 0.34.0

Figures of your results on a template brain, drawn with [yabplot](https://github.com/teanijarv/yabplot) (Anijärv 2026, MIT).

- New **Figures** tab (and `dmri-brain`): a measure on the cortex, tracts coloured by their average, the strongest connections of a network, or a column of a CSV from SPSS, JASP or R (t, effect size…, optionally only p below a threshold). For the average of the study, a group, or one scan. Each figure is saved as PNG with its values (CSV) and a caption with the references and acknowledgement to use.
- Optional: install it from the Figures or Models tab, or `dmri-models install brainfigures` (about 800 MB with its 3D library). Nothing else in dmriplat needs it.
- The figures show values on a standard brain, not the anatomy of the person scanned, and say so. Atlases: Schaefer 100–1000 (7 networks), Desikan-Killiany (`dk-t1`), and 70 of the 72 TractSeg bundles (not CA and the whole CC).
- The 3D page of the PDF report (AutoTrack) is drawn in its own process, so a graphics failure can no longer stop a report. On macOS `dmri-view` no longer uses “lines as tubes”, which Apple's OpenGL draws extremely slowly or not at all.
- A computer without a graphics (OpenGL) driver gets a message that says what to install.

## 0.33.1

A new step-by-step tutorial, and the problems found by following it on two public scans (OpenNeuro ds001226, CON01 and CON03).

- [Tutorial](docs/TUTORIAL.md): new chapters on what the numbers mean, adding an analysis without preprocessing again, and a small study (participant table, quality decisions, tract comparison, export for SPSS, JASP or R). All screenshots are new.
- “Already preprocessed here: don't preprocess again” keeps the scan's quality record. Before, the new QA report had no noise map, motion or distortion records: SNR and CNR were estimated in a cruder way (CON01: SNR 11.6 instead of 36.6), so a good scan could be marked “needs review” and left out of the study, and the scanner was shown as “?”. If you used this option with 0.31.3–0.33.0, process the scan once more to restore its record.
- A later run with fewer microstructure models no longer removes the earlier DKI, NODDI or free-water maps of the same series from the record; their columns in the exported tables were empty.
- Tracts: no 95 % confidence band with fewer than 3 scans (with 2 it was wider than the whole range of FA and flattened the curves).
- Adding scans: a possible reverse phase-encoded scan that cannot be used, because its phase-encoding direction is not the opposite one, is mentioned in the scan's Overview instead of being skipped silently (e.g. ds001226 sub-CON02).
- Guided mode: the names of the pipeline steps are no longer cut off. Overview: long file paths stay inside their box.

## 0.33.0

A lighter dmriplat: the assistant is removed.

- The **Ask** button, its language model (`dmri-models install assistant`) and the `assistant` extra are gone. Everything it did is in the tabs: Study (quality, decisions), Viewer (maps with their explanations), Bundles, Tracts, Connectome, Run and Export.
- An assistant model installed earlier is no longer used; delete `~/.dmriplat/models/assistant` to free about 0.46 GB.
- Processing, results and file formats are unchanged. “Skip preprocessing” stays in the Run tab.

## 0.32.3

- Assistant: questions about a scan's connectome (“which atlas was used?”, “how many streamlines?”, “what is the modularity of the connectome?”) are answered from its `CONNECTOME/connectome.json`: atlases with their number of regions, tracking, SIFT2, and the graph measures asked for. Before, “which atlas used?” gave the quality summary and “Which atlas did you use for the connectome analysis?” proposed running it.
- A question is never turned into a run: without a word like run, process or compute, the assistant does not propose processing.

## 0.32.2

- Assistant: “show connectome” (or the connectivity matrix, the QA report, all bundles, the jobs, the study table) opens that tab for the selected scan, instead of looking for a bundle called “connectome”.

## 0.32.1

Assistant fixes from use on a real workspace.

- “Can you run connectome analysis” (or AutoTrack, TractSeg, tract profiles, Markov, tractography, DKI, NODDI, free water, cerebellum) proposes only that analysis. On a scan that is already preprocessed it does not redo the preprocessing; the card says so. Say “preprocess again” to include it. Before, every such request became a full run starting with preprocessing.
- “Show tractography of AF” and “Show bundle of AF” ask which side instead of opening “None” or silently the left one; a request to show something without a usable name asks what to show.

## 0.32.0

Assistant: a better built-in model (round 4), AutoTrack names, and many more diffusion MRI terms.

- New built-in model (`dmriplat-assistant-2`; 29 of 30 real questions right, against 17 for the first model; 98 % on 400 new held-out wordings), trained further on 3,000 more examples: many more wordings of the same request (“how much”, “what's”, “give me”, “mean”/“average”, “this subject”, typos, no question mark), bundles named with or without a side, requests to analyse without preprocessing, AutoTrack's bundle names and the new glossary terms. Install it with `dmri-models install assistant`, then restart dmriplat; until then the first model keeps working and the assistant panel says a better one is available.
- AutoTrack bundles: “the left arcuate from AutoTrack”, “AutoTrack's frontal aslant”, “forceps major” or the name itself (`Association_ArcuateFasciculusL`) find AutoTrack's bundle; in a study with both, TractSeg's is used unless AutoTrack is named. Left/right views in the Tracts tab now pair AutoTrack bundles too (`…FasciculusL` ↔ `…FasciculusR`).
- Questions like “what is SIFT2?” are answered from the glossary even when the model reads them as a question about the scan.
- About 75 new glossary entries the assistant can explain: acquisition (shells, phase encoding, readout time, multiband), preprocessing (topup, eddy, outlier slices, slice-to-volume, gradient flips), models (tensor, ODF, response function, multi-tissue CSD, GQI/QA, fixels), tractography (deterministic and probabilistic, seeding, stopping criteria, ACT, SIFT2, TractSeg, AutoTrack, Markov), connectomics (parcellation, nodes, edges, strength, efficiency, modularity, rich club) and analysis (TBSS, voxel-based and ROI analysis, harmonization, covariates, multiple comparisons, effect size, normative modelling).

More ways to ask for a value:

- “How much …” questions work like “What is …”: “how much mean of FA value in AF_right?”, “how much MD in CST_left?”, “how much FA in this subject?”.
- The measure named in the question is used even when the model picks another one: “mean” alone no longer turns FA into MD (mean diffusivity); “mean diffusivity”, “radial diffusivity” and the other full names are understood.
- A bundle is used only when the question names it: “how much FA in this subject?” gives the whole-brain value, and a bundle named without a side (“the FA of AF”, “FA in CST”) asks which side instead of silently picking the left one.

## 0.31.3

- Preprocessing is now optional for a scan that was already processed: **Skip preprocessing** in the Run tab's simple options, and **Already preprocessed here** in guided mode, run only the chosen analysis steps on the scan's existing `PREPROCESSED` data, in the same output folder. The earlier preprocessing records (motion, outliers) stay in `pipeline.json`, so the QC tables keep them. A scan never preprocessed fails with a clear message.
- Assistant: “run the analysis without preprocessing” (or “no preprocessing”, “skip preprocessing”, “already preprocessed”) proposes the analysis only — tensor, microstructure, CSD, tractography, TractSeg and tract profiles — and the approval card says that preprocessing is not repeated. Before, it always proposed a full run starting with preprocessing.
- Workflows: an input that is itself a `*_preproc` series no longer gets a doubled `_preproc_preproc` name.
- Workflows load on Python 3.10 again (TOML read with tomli there).

## 0.31.2

- Assistant: bundle names are also taken from TractSeg and AutoTrack results, not only from tract profiles, so “show left AF” opens AF_left and a bare “AF_LEFT” is understood in a scan without profiles. When the viewer cannot find what was asked, the assistant asks which map or bundle was meant, and the answer completes the request.

## 0.31.1

Assistant fixes from the first use on a real workspace.

- “This subject”, “it”: the scan selected in the GUI is named for the model; in a study of one scan, that scan.
- Bundle names are checked by dmriplat: “AF” (two sides) asks “AF_left or AF_right?” for a value or the viewer, and shows both sides for a tract profile; full names (“arcuate fasciculus”, “corpus callosum”) are recognised; unknown names get suggestions. The viewer says so when it cannot find what was asked, instead of claiming to show it.
- Common model slips are repaired from the question's own words: a bundle given as the measure (“the average of AF”), a left/right or asymmetry view or a grouping the question did not ask for; a plain “run/process sub-…” becomes an approval card even when the model only replied in words.
- When the assistant does not understand, it suggests example questions with the study's own scan and bundle names.

## 0.31.0

The assistant gets its own model.

- Built in: IBM Granite 4 350M (Apache 2.0), fine-tuned only on dmriplat's tools (English), run with ONNX Runtime on the user's computer: `dmri-models install assistant` downloads it from the GitHub release (two checked pieces, 0.43 GB; 0.46 GB installed; about 1 GB of memory and 1–3 s per answer on a laptop CPU). No model server and no internet.
- The model chooses what to do; dmriplat writes the answer from the result (numbers copied from the data, explanations from the glossary), so values and definitions cannot be misquoted. A made-up action is refused; each question is handled on its own.
- Model servers are no longer used: Ollama, OpenAI-compatible servers and the settings panel are removed; the panel shows how to install the built-in model the first time.
- `tools/assistant_finetune/export_onnx.py` packages a fine-tuned model (ONNX with key/value cache; 8-bit weights, 4-bit embedding: within one request in 60 of full precision, 4 × smaller). The training data are English only.

## 0.30.0

An assistant: the **Ask** button.

- A chat on every tab that answers questions about the study in plain English with dmriplat's own functions: scans by status, a scan's quality summary, a measure with the study's mean and SD, terms from the glossary, a map in the viewer, a tract profile across the study.
- Processing and exports are only proposed: a card shows the exact request, and nothing runs before the user clicks Approve. The model sees only tool results — no files, shell or network.
- Runs on the user's computer with a local model server (Ollama, or any OpenAI-compatible server, also on a lab machine); first-time setup is explained in the panel. Recommended model: Gemma 4 E2B (Apache 2.0), chosen by testing models from 0.3 to 4 B parameters on typical requests on an 8 GB computer.
- `tools/assistant_finetune/`: generate training requests, fine-tune a small model on dmriplat's tools, and test it (a 350 M model reached 16/16 on the benchmark and 94 % on held-out requests).

## 0.29.0

Tract profiles across the study: a **Tracts** tab and `dmri-tractometry cohort`.

- One bundle and one measure for every scan: individual profiles, each group's average with a 95 % confidence band (group by any participant column; numeric columns such as age colour the curves), unreliable nodes left out.
- Left and right side by side, and the left–right asymmetry index along the tract; the two sides' nodes matched from the bundles' courses.
- Scans whose profile runs the other way round (oblique bundles) are detected from their bundle course and turned round, so node k is the same place in every scan.
- The bundle's mean course in 3D, coloured by the measure and linked to the plot; point at a curve to see its scan, click to open it.
- Save the figure (SVG for papers, PNG for slides) and the plotted averages and intervals (CSV); the same figure from the command line.
- Descriptive only: tests are left to the statistics software (`dmri-export` → `tract_profiles.csv`).

## 0.28.0

Export for analysis in other software: an **Export** tab and `dmri-export`. (The roadmap's statistics milestone becomes an export: group statistics are left to R, Python, SPSS, JASP, FSL or SPM.)

- **Maps in MNI space**: every scalar map (FA, MD, AD, RD, DKI, free water, NODDI…), brain mask and T1 of each scan, warped in one interpolation through the scan's own nonlinear T1 → template warp and T1 → diffusion registration, onto a 2 mm or 1 mm grid of the ICBM152 2009b template; BIDS-derivatives names; group mean, SD and coverage images; an alignment figure for every scan (T1 on the template's white matter, FA on the scan's own T1 white matter) and the same checks as numbers, with scans that fit less well than the others flagged.
- **CSV tables**: `measures.csv` (one row per scan, participant columns and every measure, with a data dictionary), tract profiles node by node, region means per atlas (in the scan's own space), nodal graph measures, connectome matrices with region names, and a per-scan record of what was exported.
- A README in the export folder explains every file and how to use it.

## 0.27.0

Cohort management (the second milestone of the roadmap): a **Study** tab and `dmri-cohort`.

- **Study overview** of every scan in the workspace: how many were processed, passed the automatic checks, need review, failed or are not processed yet; scans without a T1 or a distortion scan; the scanners and protocols in the study.
- **Automatic status per scan**: *review* when a check of the QA report failed or a measure is unusual for the cohort (more than 3.5 robust standard deviations from scans with the same protocol, from 8 scans on), with the reason written out, e.g. "FA median (brain): 0.378, unusual for the cohort (−6.6 robust SD)".
- **Measures across the cohort**: one strip per measure (motion, dropouts, SNR, distortion agreement, brain volume, tensor residual, FA, MD), a dot per scan; click a dot to open that scan's QA report; colour by any participant column.
- **Review decisions** (accept, review, exclude, reprocess) with a note and the reviewer's name; earlier decisions are kept, so the analysis sample can be traced. Export the cohort table or the analysis sample as CSV.
- **Participant data**: import a CSV/TSV (e.g. `participants.tsv`), matched by participant and session with or without `sub-`/`ses-`; scans without a row, rows without a scan, duplicate rows and matches by number only are listed.
- The QA report now also writes its checks as data (`qa_checks.json`). The Group table is kept inside the Study tab (*All measures per subject*).

## 0.26.0

Reliability (the first milestone of the roadmap).

- **Peak memory per step.** Every run records how much memory each step used, including the helper processes it starts (sampled twice a second, the same on Windows, macOS and Linux). It is in `pipeline.json` and `pipeline_progress.json`, next to each step's time in the QA report, at the end of the run's output, in the Methods text ("Processing took … minutes, with a peak memory use of … GB"), on the subject's Overview and in the Group table. Also for workflows.
- **Numerical reference tests.** A noise-free phantom with known answers (single fibres, free water, tissue with 30 % free water, a NODDI voxel, a 90° crossing) is fitted with DTI, DKI, free-water DTI, NODDI, CSD and GQI on every push. Each model must recover the known values, and every number must match a stored reference, so an unintended change to results fails the tests on all three systems.
- **Kurtosis FA** is now 0 where there is (almost) no kurtosis. It used to divide rounding noise by rounding noise there and could show any value between 0 and 1. Other DKI maps are unchanged.
- **[VALIDATION.md](docs/VALIDATION.md)**: what has been checked, against what, with what result, and what has not been checked yet. It also says plainly which validation results were obtained with development scripts that are not yet in this repository.
- **Distortion correction without a reverse scan: a second, experimental T1 route** (`dmri-sdc --t1 … --t1-method register`, `dmri-preproc --t1-sdc register`, workflow module `distortion.t1`). It registers the b0 to the subject's own T1 along the phase-encoding axis (the "fieldmap-less" idea of fMRIPrep/SDCFlows), needs no models and takes about 2 minutes. Checked on five ds001226 subjects against their real reverse scans, it is **not yet better than leaving the data uncorrected** (mean b0 match 0.867 vs 0.901; ANTs SyN with the same settings 0.906), so it is opt-in, prints a warning with these numbers, and the defaults are unchanged. On the same data dmriplat's Synb0 route failed on CON01 (synthetic b0 r 0.38 with the true undistorted b0); both are documented in the manual and VALIDATION.md.
- **Compared with FSL eddy** on one subject (CON01, same machine): the corrected images correlate 0.967 with FSL's, the per-shell residuals are equal, and dmriplat took 9 minutes against FSL's 127 (on 2 cores). Two newer fast tools, Eddeep and nifreeze, were faster still (4 and 2.5 minutes) but agreed less with FSL (0.908, 0.896). In VALIDATION.md.
- `dmri-models install synb0` now says `pip install "dmriplat[synb0]"` before downloading when onnx or onnxruntime is missing (it failed with a traceback after the download).
- The manual no longer says `pytest` runs 201 tests: the public repository has the tests listed in VALIDATION.md.
- A test compared a Windows path with forward slashes and failed on Windows; fixed (the app was not affected).

## 0.25.0

- **Windows installer** (`dmriplat-<version>-Windows-setup.exe`): one file to double-click, no Python or commands needed. It brings its own private Python with every library, installs for the current user without administrator rights, downloads the atlases and the TractSeg network (Synb0 optional), and adds dmriplat to the Start menu and the desktop. Upgrading closes a running dmriplat first and waits if an analysis is running; uninstalling (Settings → Apps) keeps the workspace and models. Built and smoke-tested (silent install, app answers, uninstall) by the release workflow on every tag.
- The desktop icon runs `dmriplat.gui.launch`: it starts the app in the background if needed and opens it in the browser; a second click just opens the page. If the app cannot start, a message says where its log is.
- On Windows, the app's jobs and installs no longer open console windows.
- `python -m dmriplat.gui.server` works (it had no entry point).
- **Windows: images and reports did not load in the app** (viewer, bundles, the QA report tab). File links were built from `/`-separated paths, so `C:\Users\…` became an invalid address; both the app and its server now convert Windows paths (`/files/C:/Users/…`). Found while writing the tutorial; covered by a new test.
- **Tutorial** ([docs/TUTORIAL.md](docs/TUTORIAL.md)): from installation to results for people new to diffusion MRI, with screenshots, a public sample scan (OpenNeuro ds001226), exercises, using your own data and troubleshooting. Linked from the README.
- Connectome tab: graph measures have plain names with an explanation on hover (ⓘ), whole numbers without decimals, and no longer print raw data for the "binary" and "units" entries.
- Messages that said "Applications folder" now also say where to find dmriplat on Windows.

## 0.24.1

First test on a real Windows computer (Windows 11, Intel, Python 3.12).

- **The pipeline stopped on Windows after about a minute** ("'charmap' codec can't encode character '\u2032'"). dmriplat wrote its text files in the system's default encoding, which on Windows (cp1252) cannot hold characters it writes (′ µ ≥ →). Every text file is now read and written as UTF-8 (113 places); program output follows when it goes to a log file; the jobs the app starts run in UTF-8 mode. A new test fails if a file is opened without `encoding="utf-8"`, on every platform.
- **AutoTrack** no longer crashes on Windows when it measures its memory use.
- Windows is listed as a supported system. Installation on Windows is with pip (see the README); there is no double-click installer for Windows yet.

## 0.24.0

For people new to diffusion MRI:

- **Guided mode** (Run pipeline → Guided, now the default). Three questions in plain words: what do you want to learn (scan quality, white-matter tissue, named tracts, 3D pathways, connectome, cerebellum, each with an example question), how much time (quick, standard, thorough), and whether the data was already preprocessed. dmriplat combines the answers with what the subject's data supports and what is installed, and shows:
  - a diagram of the pipeline from data to report, with the steps that will and will not run;
  - for every step: what it does, why it is on or off, what it produces and where to look at it;
  - warnings for what is missing (no distortion scan, no T1, TractSeg not installed), a rough time, and where to look after the run;
  - **Adjust these options by hand…**, which opens the same choices as checkboxes (or as a module workflow for preprocessed data).
- **Start here** card on the Overview tab: the four steps from adding a subject to reading the results.
- The acquisition advice is folded away in guided mode (the plan uses it); it stays open in the other modes.

## 0.23.2

- **The Install buttons of the Models tab did nothing.** They run `python -m dmriplat.synb0.models install …`, and that module had no entry point, so each button returned at once with no message and nothing installed. Fixed; the result (installed, or why not) now stays on screen.
- **Rust kernels:** the app also finds the Rust compiler where rustup or Homebrew put it (an app started from the Dock does not get Terminal's PATH), and when it is missing says exactly what to run once.
- **Viewer, Bundles, Connectome, QA tabs show a subject's new results without clicking it again.** The app kept the results it had read when the subject was selected; a subject processed afterwards still showed "Select a processed subject", and the viewer kept the previous subject's image list. Results are now read again whenever one of the subject's jobs has finished, and the viewer never lists another subject's images.

## 0.23.1

- **Viewer:** models that could not be computed for a subject (DKI and NODDI on single-shell data) are listed greyed out under "Microstructure models", pointing to the note that says why, instead of simply being absent.
- **Methods text:** single-shell runs are described as single-shell two-tissue CSD (white matter + CSF) with the right response functions; a run whose signal drift could not be estimated (one b = 0 volume) says so instead of "a none fit"; "1 b = 0 volume"; thousands separators in streamline counts.
- **Jobs tab:** the log box no longer shows "Select a job." in front of the log, and no longer shows only the end of the log after the table refreshes.

## 0.23.0

For teaching and for writing papers:

- **Methods section with references.** Every run writes `METHODS.md`: a Methods text built from the run's own records (steps that ran and those skipped with the reason, parameters, quality numbers), references numbered by first use with DOIs (all 52 DOIs checked against Crossref). Shown in the QA report (*Methods & references*, *Copy text*, *Download .md*) and in the GUI's QA report tab. New command `dmri-methods out/sub-XX` for earlier runs.
- **Glossary.** What every map measures, its units, typical values and how to read it (FA, MD, AD, RD, colour FA, DKI, free water, NODDI, GQI, CSD tissues, mask, T1); the full names of all TractSeg and cerebellar bundles; what each processing option does.
  - Viewer (GUI and report): the explanation of the selected map under the image list.
  - Bundles tab and report tract profiles: full bundle names next to the abbreviations, and the filter searches them.
  - Run tab: *Explain each option* shows a short explanation under every option.
  - QA report: a searchable *Glossary* section and a *How to read this report* card on the overview.

## 0.22.2

- **The real fix for the app's server stopping on macOS.** The 0.22.1 log showed the server receiving SIGTERM 2 s after the app's launcher exited, even in its own session: macOS stops every process an app started when the app's program ends. The launcher now stays running while the server runs (the dmriplat app shows as open in the Dock), and stops it cleanly when quit.

- **Viewer:** images grouped as Tensor (DTI), Microstructure models (DKI, free water, NODDI), GQI and Other; when a model was not computed for the subject, the viewer says which and why (for example NODDI and DKI on single-shell data).
- **Bundles tab:** the TractSeg bundles are now shown, not only listed: tick bundles (or All / Association / Projection / Commissural), each in its own colour over the FA, in 2D or 3D, with each bundle's volume.

## 0.22.1

- **The app's server no longer stops by itself on macOS.** The app's launcher started the server with `nohup … &`; when the launcher script ended, macOS stopped everything left in its process group, so the page loaded but every later action failed with "Failed to fetch". The server now starts in its own session (`dmri-gui --detach --log …`).
- The server log (`~/dmriplat_workspace/gui.log`) now has timestamps and says why the server stopped (Quit button, a signal, or a startup error such as the port already in use).
- The installer stops an idle dmriplat server before updating, so the browser no longer shows the old version after an update; it refuses to update while a job is running.
- Clear messages instead of "Failed to fetch" when the server is not responding, and when "Queue jobs" is clicked with no subject ticked.

## 0.22.0

First public release on GitHub: PolyForm Noncommercial licence, third-party notices, continuous tests (macOS, Linux, Windows), release builds, shorter README with the full manual in `docs/MANUAL.md`.

## 0.21.0

The QA report is now an interactive HTML page (one file, works offline, also in the app's QA tab): checks you can filter, a linked three-plane image viewer with region names, interactive motion, profile and connectome charts, sortable tables and every figure (PDF still available with --pdf-report). New acquisition advice (dmri-advise, the Run tab and the report): single-shell, multi-shell or DSI-like, what each analysis needs and whether this data supports it, the options that suit it (one click to apply), and what to change in the next scan.

## 0.20.0

The diffusion brain mask now keeps the brain stem and cerebellum when the coil leaves them dark (brain stem 18% → 96% covered; cerebellar tracts and cerebello-cerebral connections were missing without it), with a coverage warning in the cerebellum step; head motion between the AP and PA scans is estimated during distortion correction; T1 → DWI keeps the better of two registrations by mutual information; Markov tractography stops closed loops; cerebellar tracts share streamlines between DRTC and CTC and the cortico-ponto-cerebellar tracts are re-assigned by their cortical end; QA report crash fixed.

## 0.19.0

Cerebellum module (--cerebellum, dmri-cerebellum, GUI option): cerebellum-only (SUIT-style) registration; lobules and deep nuclei; functional atlases (MDTB-10, Buckner 7/17, Nettekoven 32/68); the 19 tracts of the multi-subject cerebellar tract atlas (Carrasco Guerrero et al. 2026) with profiles; cerebello-cerebral connectomes by peduncle, and a cerebellar-to-cerebral network check.

## 0.18.0

The subject's own parcellation from the T1 without FreeSurfer (BrainChop, MIT): the 84-node Desikan-Killiany atlas dk-t1, and functional atlases (Schaefer…) placed on the subject's own anatomical regions (--cortex-source t1, GUI option). BrainChop is installed by the installer (macOS 14+).

## 0.17.1

AutoTrack-based Markov bundles use wider corridors and end regions; weak Markov bundles are flagged (log, table, QA); the Markov connectome is also written thresholded at 1 expected streamline, with graph measures and a comparison figure against SIFT2; clearer figure titles; Greedy no longer prints a matrix after the run.

## 0.17.0

Markov tractography (after MPAT): exact bundle densities and density-weighted tract profiles for TractSeg / AutoTrack bundles, and a seed-free connectome, solved as an absorbing Markov chain instead of sampling streamlines (GUI option, --markov, dmri-markov). Faster with the Rust kernels.

## 0.16.2

Odd/even slice model follows the stripe size along the head more closely (every slab within ±0.9%); new QA checks for b0–T1 agreement, phase-encoding axis and slice intensity; AutoTrack logs why it uses few workers and notes sparse bundles.

## 0.16.1

Preprocessing fixes — odd/even slice stripes (present in the raw data) corrected, quality-guided field-map unwrapping (fixes the orbitofrontal field), no FW-corrected MD for single-shell data and empty FW maps in pure free water.

## 0.16.0

Schaefer parcels placed with the subject's own cortical surfaces (FreeSurfer folder or TopoFit), with a TopoFit-vs-FreeSurfer check; atlas building 20× faster with far less memory.

## 0.15.2

AutoTrack flags near-empty or one-sided bundles; safer first-run memory estimate; Greedy output kept out of the log; field-map axis test in the log.

## 0.15.1

Faster T1 registration with Greedy (T1 stage ~2.5× faster), independent b0–T1 and phase-encoding-axis checks for field maps, smaller QA reports, AutoTrack workers sized from measured memory.
