# Validation

What has been checked in dmriplat, against what, with what result, and what has **not** been
checked yet. Every method in dmriplat is an independent implementation written from the
published descriptions, so this page matters: please read it before relying on a result, and
check the QA report of every subject.

**How to read the "Re-run" column**

- **Test** — an automatic test in this repository (`tests/`); it runs on every push, on Linux,
  macOS and Windows (GitHub Actions). Anyone can re-run it with `pytest`.
- **Documented** — the check was run during development and its result is recorded in the
  [manual](MANUAL.md), but the script that produced it is **not in this repository yet**
  (the public history starts at 0.22.0; the development scripts, e.g. `tests/distort.py`,
  `tests/acquire.py` and the synthetic-brain phantoms, were not published). These results cannot
  be reproduced from the repository today. Publishing them as tests is the first item under
  [Not yet validated](#not-yet-validated).

Data: OpenNeuro [ds001226](https://openneuro.org/datasets/ds001226) (Aerts et al. 2022, Siemens
3 T, b = 700/1200/2800, reverse phase-encoded b0, T1), [ds000030](https://openneuro.org/datasets/ds000030)
(UCLA CNP, single shell), [ds000221](https://openneuro.org/datasets/ds000221) (MPI LEMON, single
shell, partial Fourier) and [ds002790](https://openneuro.org/datasets/ds002790) (AOMIC-PIOP2,
single shell, no reverse scan).

---

## 1. Numerical reference phantom (test, every push)

`tests/test_numerical_reference.py` builds a noise-free scan (b = 0 ×3, 1000 ×30, 2500 ×45) with
voxels whose answers are known, fits every model and checks two things: the known answers, and
that every number equals the stored reference (`tests/data/numerical_reference.json`,
relative tolerance 10⁻⁴), so any change to the results fails the tests until it is explained.

| Voxel (truth) | Model | Result |
|---|---|---|
| One fibre, λ = 1.7 / 0.3 / 0.3 µm²/ms, along x, y or the diagonal | DTI | FA 0.7990, MD 0.767 µm²/ms (exact to 10⁻⁴) |
| Free water, 3.0 µm²/ms | DTI | FA < 10⁻³, MD 3.0 µm²/ms |
| Gaussian voxels above | DKI | MK, AK, RK, MKT, KFA all < 10⁻⁶ |
| Tissue (1.5 / 0.4 / 0.4) + 30 % free water | Free-water DTI (multi-shell) | f 0.30, tissue FA 0.686 (truth 0.686) |
| NODDI voxel: NDI 0.6, ODI 0.2, FISO 0.1 | NODDI | 0.60 / 0.20 / 0.10 |
| Two fibres crossing at 90° | MSMT-CSD | 2 peaks, ≤ 0.3° from the truth; single fibre 100 % WM, free water 100 % CSF |
| Same crossing | GQI | 2 peaks within 4° (direction grid, then refined) |

## 2. Components

| Component | What was checked | Against | Result | Re-run |
|---|---|---|---|---|
| Gradient table check | Corrupted tables (6 kinds) on synthetic and real data | ground truth | all detected and restored exactly; ds001226 CON02: 46.4 mm vs 26.4 mm mean streamline length for the best wrong table | Documented |
| Import geometry | LAS, RAS, oblique and permuted storage | analytic phantom | world gradients to ~10⁻⁷ | Documented |
| MP-PCA denoising | phantom with known Gaussian noise; real scan | ground truth | σ within 1 % (SNR 15, 30), error ~4× lower; real CON02: removed part uncorrelated with anatomy (r −0.11), size 0.885 σ vs theoretical 0.886 | Documented |
| Gibbs ringing removal | truncated k-space objects | ground truth | residual ringing 15× lower (1D), 4–13× (2D); smooth images unchanged | Documented |
| Distortion correction (reverse scan) | b0 distorted by a known field with an independent simulator | ground truth | displacement RMSE 0.02 voxels (fields to 7 voxels), 0.08 at SNR ≈ 12; real ds001226: b0 agreement 0.61 → 0.97 (CON03), 0.67 → 0.93 (CON02), 0.096 → 0.978 (CON01, 5 mm head motion between scans) | Documented |
| Distortion correction (T1 only, Synb0) | field from the T1 route vs from the real reverse scan (CON03) | reverse-scan field | field r 0.66, 1.3 mm RMSE; b0 agreement 0.61 → 0.68 (reverse scan: 0.97). **Marked experimental**; on AOMIC-PIOP2 the b0–T1 match improves 0.38–0.58 → 0.56–0.75. CON01 (2026-12): the synthetic b0 matched the true undistorted b0 with r 0.38 only and the field was wrong (r 0.00 with the reverse-scan field) | Documented |
| Distortion correction (T1 only, registration; `--t1-method register`) | AP scan alone vs the reverse-scan correction of the same scan, 5 subjects (ds001226 CON01–03, PAT01–02), settings fixed from CON01 | reverse-scan field | field r 0.11–0.51 (mean 0.35), 2.7 mm RMSE; b0 match 0.867 vs 0.901 uncorrected (better in 1 of 5). ANTs SyN with the same settings: 0.906. **Marked experimental**; not a substitute for a reverse scan on these data | Documented (manual) + test of the registration on a known shift (`test_sdc_t1.py`) |
| Eddy currents and motion | whole series with known motion (to 3.4 mm / 3.9°), eddy currents, dropouts, Rician noise | ground truth | alignment 0.05 mm (b0), 0.48 / 0.54 / 0.90 mm (b700 / 1200 / 2800, worst corner); b-vectors 0.17° median; dropouts 9/9 found, 17 false alarms (0.5 %) | Documented |
| Eddy currents and motion vs FSL `eddy` | ds001226 CON01 raw AP series, both without outlier replacement or field, same 2-core machine; also Eddeep+ and nifreeze | FSL `eddy_cpu` 6.0 (default quadratic model) | corrected images r 0.967 with FSL's (Eddeep+ 0.908, nifreeze 0.896, uncorrected 0.876); per-volume rotations r 0.91 with FSL's; per-shell tensor-fit residual equal to FSL's (b700 0.118 vs 0.121, b1200 0.116 vs 0.114, b2800 0.199 vs 0.199); 9.0 min vs 127 min | Documented (one subject) |
| Brain mask | a synthetic head whose lower part is darker (coil fall-off); posterior fossa on CON01 | ground truth; T1 brain | dark region kept (test); CON01: Dice 0.927 → 0.956, brain stem 18 % → 96 % kept | Test (`test_brain_mask.py`) + documented |
| DTI | noise-free synthetic data | ground truth | exact (10⁻⁵) | **Test** (section 1) |
| DKI | model-generated signal; real CON03 | ground truth; DIPY | tensors to 10⁻⁹; MK/AK/RK/KFA median \|difference\| 0.001 vs DIPY (r 0.95–0.99); truncation bias identical to DIPY's | Test (section 1) + documented |
| Free-water DTI | simulation (SNR 60); real CON03 | ground truth; DIPY `FreeWaterTensorModel` | f within 0.04, FA within 0.06; vs DIPY r 1.000 (f), 0.9996 (FA), 0.996 (MD) where f < 0.7 | Test (section 1) + documented |
| Free water, single shell | phantom; CON03 reduced to one shell | ground truth; multi-shell result | tracks the truth (r ≥ 0.99, bias +0.02 to −0.07); r 0.72 with multi-shell. **Experimental**: compare only within one protocol | Documented |
| NODDI | 4 parameter sets at SNR 100 | ground truth | NDI within 0.05, ODI 0.04, FISO 0.05; CON03 white matter NDI 0.63, ODI 0.19 (published ranges) | Test (section 1) + documented |
| MSMT-CSD | crossings at SNR 30; solver; real data | ground truth; SciPy SLSQP; DIPY | 90° and 60° resolved in 100 % / 99 % of voxels (2.2° / 3.0° error), 45° is the limit at lmax 8; solver never worse than SLSQP; vs DIPY WM FOD r 0.998 (median), GM/CSF to 5 × 10⁻⁵ | Test (section 1) + documented |
| GQI | crossings; real data | ground truth; DIPY | 90° (100 %), 75° (96 %), not 60°; ODFs equal DIPY's to 10⁻⁶ | Test (section 1) + documented |
| Tractography | circular field on an oblique grid | analytic path | within 0.03 mm over 150 mm, no drift | Documented |
| TractSeg | network; real CON03 | numpy reference of the published network; CSD vs GQI input | ONNX = reference to 6 × 10⁻⁷; all 72 bundles found; CSD vs GQI Dice 0.93 median; all 62 lateralised bundles on the correct side | Documented |
| Tract profiles | synthetic bundles with a known metric; one real subject | ground truth | recovered; **not yet compared with pyAFQ or TractSeg's Tractometry** | Documented |
| Markov tractography | synthetic fibre fields | sampled random walks | exact solve matches the walks; passes a crossing; bundle density and profile; connectome counts each streamline once | Test (`test_markov.py`) |
| Connectome | 7 subjects, 3 datasets | split-half reliability | edge reliability 0.65–0.81 (Schaefer-400); single- vs multi-shell log-weights r 0.79 (Schaefer-100) | Documented |
| Cerebellum | atlas file reading, tract classification, network check, parcel filling | constructed cases | pass | Test (`test_cerebellum.py`) |
| T1 parcellation (BrainChop) | label tables (84 regions), swapped-hemisphere check, functional parcels moved into compatible regions | constructed cases | pass | Test (`test_t1_parcellation.py`) |
| GPU code (Metal, CUDA) | each GPU step vs the CPU code | NumPy reference | e.g. eddy motion within 0.07 mm / 0.05°, NODDI 99.99 % identical, TractSeg 1.8 × 10⁻⁷ | `dmri-gpu-check` on the user's machine |
| Export to MNI space and CSV (`dmri-export`) | maps that are linear in position through known affine + displacement + rigid transforms; region means; group mean/SD | analytic values | MNI values within 2 × 10⁻⁵; group mean and SD exact; region mean and median exact; real scan (ds001226 CON01) aligned with the template, FA–template correlation peaks at zero shift | Test (`test_export.py`) + documented |
| Tract profiles across a study (`dmri-tractometry cohort`, Tracts tab) | group mean and 95 % interval per node; unreliable nodes; left/right matching; scans with reversed profiles | SciPy t interval; constructed profiles and cores | mean, SD and interval equal SciPy's; reversed scans and partners turned round exactly (asymmetry 0, SD 0 where profiles are identical) | Test (`test_tract_cohort.py`) |
| Assistant (`dmriplat.assistant`, built-in model) | tools on a constructed study; conversation loop with a scripted model; prompt format against the training template; fine-tuned model on held-out requests and 16 typical requests, before and after 8-bit packaging | constructed values; scripted replies; transformers' chat template; expected tool calls | tools return the study's values; actions never run before approval; prompt identical to training; packaged model within one request in 60 of full precision | Test (`test_assistant.py`) + documented (`tools/assistant_finetune`) |
| Methods text, glossary, guided mode, file encoding, app launcher, Windows paths | behaviour | — | tested | Test |

## 3. Whole pipeline on real data

Seven subjects from three OpenNeuro datasets, every stage on (from the manual's *Verification*):

| Subject | Data | b0 agreement | TractSeg empty bundles | Connectome edge reliability (Schaefer-400) |
|---|---|---|---|---|
| ds001226 CON03 | 3 shells | 0.61 → 0.97 | 0 | 0.65 |
| ds001226 CON05 | 3 shells | 0.44 → 0.94 | 0 | 0.70 |
| ds001226 PAT01 | 3 shells, tumour | 0.67 → 0.95 | 0 | 0.68 |
| ds001226 CON02 | 3 shells, no T1 | 0.68 → 0.94 | 0 | 0.71 |
| ds001226 CON03, one shell | b0 + b1200 | 0.61 → 0.97 | 0 | 0.78 |
| ds000030 sub-10159 | single shell, no reverse scan | not corrected (flagged) | ICP L/R (+MCP), outside the 100 mm slab | 0.81 |
| ds000221 sub-010002 | single shell, partial Fourier | 0.72 → 0.95 | 0 | 0.81 |

**Platforms.** The full pipeline has run on macOS (Apple silicon, M1, 8 GB), Linux and Windows 11
(Intel i7, 32 GB; 0.24.1, default Windows settings: 21.6 min for preprocessing and the tensor on
ds001226 CON01, results identical to an earlier run on the same machine). The same subject and
command on Linux (2 cores) and on that Windows laptop:

| ds001226 CON01 | Linux, 0.26.0 | Windows 11, 0.24.1 |
|---|---|---|
| Distortion: agreement of the two b0 images | 0.096 → 0.978 | 0.096 → 0.978 |
| Largest displacement | 6.8 mm | 6.9 mm |
| Outlier slices replaced | 91 | 88 |

The small differences come from floating-point arithmetic on different processors and thread
counts in iterative steps (registration, outlier detection); they are far below the effects these
steps correct.

## 4. Memory and time

Since 0.26, every run records its peak memory per step (this program and its helper processes,
sampled twice a second) in `pipeline.json`, the QA report and the Methods text. Reference run
(ds001226 CON01, preprocessing with reverse-scan distortion correction, T1 for registration,
tensor; 2 CPU cores, Linux):

| Step | Time | Peak memory |
|---|---|---|
| import and checks | 34 s | 0.33 GB |
| MP-PCA denoising | 68 s | 1.24 GB |
| Gibbs ringing removal | 2.0 min | 1.14 GB |
| odd/even slice intensity | 8 s | 0.93 GB |
| susceptibility distortion (field estimation) | 7.0 min | 1.26 GB |
| eddy currents, motion, outliers | 8.8 min | 2.91 GB |
| tensor fit | 6 s | 2.87 GB |
| QA report | 7 s | 1.01 GB |
| **whole run** | **19.8 min** | **2.91 GB** |

The computer had 8.4 GB of memory, so this run would fit an 8 GB laptop with room to spare.

To keep the 8 GB laptop target, a step that needs more than about 6 GB on this subject is a bug.

## Not yet validated

In order of priority (see also the manual's *Known limitations*):

1. **Publish the development validation scripts as tests** (known-field distortion, known-motion
   eddy, denoising and Gibbs phantoms, gradient-corruption phantom), so the *Documented* rows
   above become re-runnable.
2. **Comparisons with the established tools**, which could not be run where dmriplat was
   developed: FSL `topup` (FSL `eddy` was compared on one subject, section 2), FSL `dtifit`, MRtrix3
   (`dwidenoise`, `dwi2fod`, `tckgen` + `tck2connectome`), the original TractSeg (Dice), pyAFQ and
   TractSeg Tractometry (tract profiles), AMICO (NODDI), DSI Studio (AutoTrack, GQI).
3. **T1 routes (no reverse scan)**: run the original Synb0-DisCo container on CON01 and CON03 and
   compare the synthetic b0 (dmriplat's failed on CON01); test both T1 routes on data with
   stronger distortion (7T, higher resolution), where the T1 may help more than on ds001226.
4. **Test–retest**: repeat scans of the same people, for the reliability of each measure.
5. **More subjects and scanners**, including GE, children, older adults and pathology beyond
   one tumour patient.
6. Not implemented, so not validated: slice-to-volume motion correction, susceptibility changes
   with head rotation, Rician noise-floor correction at high b, partial-Fourier-aware de-ringing.

If you compare dmriplat with another tool on your data, please share the result in an
[issue](https://github.com/mohammadhadiaarabi/dmriplat/issues): it helps everyone.
