# dmriplat manual

From-scratch diffusion MRI platform for academic, non-commercial research. Implemented so
far:

1. **Import** (`dmri-import`): NIfTI + gradients into one internal coordinate frame,
   consistency checks, automatic detection of flipped/swapped gradient axes.
2. **Denoising** (`dmri-denoise`): MP-PCA (Veraart 2016; Cordero-Grande 2019 estimator).
3. **Gibbs ringing removal** (`dmri-degibbs`): local subvoxel shifts (Kellner 2016).
4. **Susceptibility distortion correction** (`dmri-sdc`): reversed phase-encoding field
   estimation, the model of FSL topup (Andersson 2003), with an image-based check of the
   phase-encoding metadata. Without a reverse scan, two **experimental** T1-based routes:
   `--t1` uses a synthetic undistorted b0 from the Synb0-DisCo network, as PreQual does;
   `--t1 --t1-method register` registers the b0 to the T1 along the phase-encoding axis.
5. **Eddy-current and motion correction** (`dmri-eddy`): the model of FSL eddy
   (Andersson & Sotiropoulos 2016) with outlier-slice replacement and b-vector rotation;
   applies the `dmri-sdc` field in the same single resampling.
6. **Bias-field correction** (`dmri-biascorrect`): N4 (Tustison 2010), optional as in
   PreQual.
7. **Tensor fitting** (`dmri-tensor`): FA, MD, AD, RD, principal direction, colour FA,
   S0, residual maps.
8. **One command for all of it** (`dmri-preproc`) with an **interactive HTML QA report** (PDF on request)
   and **advice for the acquisition** (`dmri-advise`: single-shell, multi-shell or DSI-like, what it supports).
9. **Fibre orientations**: multi-shell multi-tissue CSD with automatic WM/GM/CSF responses
   (`dmri-fod`; Jeurissen 2014), and generalized q-sampling imaging with QA (`dmri-gqi`;
   Yeh 2010). FODs, responses and peaks are in MRtrix3's format and frame.
10. **Deterministic tractography** (`dmri-track`; Yeh 2013 QA-guided scheme) on either
    model's peaks, written as `.tck`/`.trk`.
11. **TractSeg** 72-bundle segmentation (`dmri-tractseg`; Wasserthal 2018) from CSD or GQI
    peaks, run through ONNX (no PyTorch, no FSL).
12. **AutoTrack-style bundle tracking** (`dmri-autotrack`): atlas-guided automatic tracking
    after DSI Studio's AutoTrack (Yeh), on GQI or CSD peaks, with nonlinear registration to
    the QA template, tolerance-based recognition and topology-informed pruning.
    **Fibre clusters** (`dmri-clusters`): every streamline sorted into 42 tracts, eight of them
    superficial white matter (TractCloud), with the average of each map.
13. **3D figures** (`dmri-view`): bundles and tractograms rendered off-screen with yabplot
    (or PyVista) over the subject's brain surface.
14. **Structural connectomes** (`dmri-connectome`; micapipe-style): probabilistic
    anatomically-constrained tracking, SIFT2-style weights, Schaefer/Tian/SUIT parcellations,
    weighted / edge-length / FA / MD matrices, graph measures and figures.
15. **Registration** (`dmriplat.register`, rigid/affine; `dmriplat.nonlinear`, FastWarp SyN), and
    **T1 preparation** (`dmriplat.anat`):
   rigid/affine alignment in world coordinates (mutual information or correlation ratio),
   template alignment, bias correction and white-matter normalisation.
16. **Microstructure** (`dmri-micro`, or `dmri-preproc --micro all`): DTI, DKI (MK, AK, RK, MKT,
    KFA), free-water DTI (multi-shell; single-shell experimental) and NODDI (NDI, ODI, FISO),
    with the models chosen by what the acquisition supports.
17. **Single-shell (DTI-protocol) data** run through the same chain: two-tissue CSD, GQI,
    tracking, TractSeg and connectomes; multi-shell-only models are skipped with a reason.
18. **Graphical interface** (`dmri-gui`): a local web application that ties all of the above
    together — add subjects, run and monitor the pipeline, and browse every result in an
    interactive 2D/3D viewer.

No BIDS layout is required: point it at any `.nii.gz` with its `.bval`/`.bvec`.

```bash
dmri-preproc dwi.nii.gz --reverse rev_b0.nii.gz --bias -o out/     # everything + QA_report.html
dmri-advise dwi.nii.gz --t1 T1w.nii.gz                              # what this acquisition supports
dmri-preproc dwi.nii.gz --t1 t1.nii.gz -o out/                     # no reverse scan (experimental)
dmri-preproc dwi.nii.gz --reverse rev_b0.nii.gz -o out/ \
             --recon csd,gqi --track 100000 --tractseg --autotrack \
             --connectome                                             # + FODs, GQI, tracts, bundles, connectome
```

Step by step, the same chain is:

```bash
dmri-import  dwi.nii.gz -o qa/                                   # check first
dmri-denoise dwi.nii.gz dwi_den.nii.gz --noise noise.nii.gz      # 1. denoise raw data
dmri-degibbs dwi_den.nii.gz dwi_dg.nii.gz --json dwi.json         # 2. then de-ring
cp dwi.bval dwi_dg.bval; cp dwi.bvec dwi_dg.bvec; cp dwi.json dwi_dg.json
dmri-sdc dwi_dg.nii.gz rev_b0.nii.gz -o sdc/                      # 3. estimate the field
dmri-eddy dwi_dg.nii.gz -o eddy/ --field sdc/dwi_dg_sdc_field_hz.nii.gz   # 4. all geometry, once
dmri-biascorrect eddy/dwi_dg_eddy.nii.gz dwi_pre.nii.gz --bval eddy/dwi_dg_eddy.bval  # 5. optional
cp eddy/dwi_dg_eddy.bval dwi_pre.bval; cp eddy/dwi_dg_eddy.bvec dwi_pre.bvec
dmri-tensor dwi_pre.nii.gz -o tensor/                              # 6. DTI maps
```

`dmri-eddy` takes the de-ringed series, not the `dmri-sdc` output: it applies the
susceptibility field together with motion and eddy currents, so the data are
interpolated only once. Use its `_eddy.bvec` (rotated) for everything downstream.

The order matters: denoising and de-ringing assume unprocessed data in the acquisition
grid, so they come before anything that moves signal, and denoising comes first because
it relies on the noise being untouched. Every output gets a `_provenance.json` listing
the chain of steps, parameters, and the papers to cite.

## Install and run

```bash
pip install -e .            # needs Python ≥ 3.11; installs numpy, scipy, nibabel
dmri-import dwi.nii.gz -o out/
```

Gradient files default to `dwi.bval` / `dwi.bvec` next to the image, and the dcm2niix
sidecar to `dwi.json`. Useful options:

| Option | Purpose |
|---|---|
| `--bval`, `--bvec` | FSL-format gradient files with other names |
| `--grad table.b` | MRtrix-format table (x y z b, world frame) instead |
| `--json sidecar.json` | dcm2niix/BIDS sidecar with other name |
| `--pe-dir j-`, `--readout-time 0.05` | acquisition values when there is no sidecar (override it if there is) |
| `--fix-gradients` | apply the gradient correction when the check finds a clear flip/swap |
| `--b0-reference` | b=0-only scan (e.g. reverse phase-encoded) for distortion correction |
| `--no-gradcheck`, `--no-value-check` | skip the slower checks |

Readout time comes from `TotalReadoutTime`, else `EffectiveEchoSpacing × (ReconMatrixPE − 1)`,
else (Philips, which writes neither) from `WaterFatShift`: TRT = WFS / (3.4 ppm × 42.576 MHz/T ×
B0), with 3 T assumed and reported when the sidecar has no `MagneticFieldStrength`.

Exit code is 0 when the dataset is usable, 1 when an error was found, 2 when files
could not be read.

### Output

* `<stem>_import.json` — full report: geometry, shells, acquisition, gradient check
  ranking and every finding.
* `<stem>.b` — gradient table in RAS+ world frame (MRtrix format).
* `<stem>.bval`, `<stem>.bvec` — clean FSL-format files for this image (corrected if
  `--fix-gradients` applied a fix).
* `<stem>_acqparams.txt` — topup/eddy acquisition line, when phase encoding and readout
  time are known.

### From Python

```python
from dmriplat import import_dwi
res = import_dwi("dwi.nii.gz", fix_gradients=True)
res.gradients.bvecs          # (N, 3) unit vectors, RAS+ world frame
res.gradcheck.status         # "ok", "likely_wrong" or "inconclusive"
res.save("out/")
```

## The coordinate convention

Everything inside the platform uses **RAS+ world coordinates in millimetres** (+x Right,
+y Anterior, +z Superior), the NIfTI sform/qform frame and MRtrix3's scanner frame.
Each image keeps its voxel-to-world affine. Other conventions are converted only at the
edges:

* **FSL bvecs** are relative to the on-disk voxel axes, and the first component is
  negated when the voxel-to-world rotation has a positive determinant (e.g. RAS
  storage): `g_world = R · F · g_fsl`, `F = diag(−1, 1, 1)` if `det R > 0`. This mirrors
  MRtrix3 (`core/dwi/gradient.cpp`).
* **topup acquisition lines** use the same first-axis flip (MRtrix3
  `core/metadata/phase_encoding.h`).
* **BIDS `PhaseEncodingDirection`** is in plain voxel axes (no flip). It is also stored as
  a world vector with the conventional label (`AP` = encoded from anterior to posterior).
* The sform is used when valid, otherwise the qform; disagreement is reported.
  Rotation is orthonormalised (polar decomposition), so header shear cannot distort
  directions.

## Gradient orientation check

Follows Jeurissen et al. (2014), *Medical Image Analysis* 18:953 — the idea behind
MRtrix3's `dwigradcheck`. A tensor is fitted once (b=0 plus shells ≤ 1600 s/mm²), then
deterministic tensor tractography is run for each of the 24 possible axis
permutation/flip combinations; wrong axes send streamlines out of their bundles, so the
right one gives the longest mean streamline. Because relabelling gradients by an
orthogonal matrix M turns the fitted tensor into M D Mᵀ exactly, only the tracking is
repeated per candidate. A correction is suggested only if it lengthens streamlines by
more than 10 %. The brain mask comes from the mean diffusion-weighted image (on b=0
images the ventricles are brightest, which misleads a histogram threshold), with holes
filled slice by slice in all three orientations so the ventricles, which are dark on
diffusion-weighted images and open to the outside in 3D, stay inside.

Fixes are reported as edits to the `.bvec` file (e.g. `x′=y, y′=x`), using the
equivalent form with the fewest negations.

## Denoising (`dmri-denoise`)

For each voxel, a window of neighbouring voxels × all volumes forms a matrix; components
whose eigenvalues fall inside the Marchenko–Pastur noise distribution are discarded and
the centre voxel is rebuilt from the rest. Also outputs the noise map σ.

* Window: smallest odd cube with at least as many voxels as volumes (`--extent` to set).
* Estimator: `exp2` (Cordero-Grande 2019, default, as in current MRtrix3) or `exp1`
  (Veraart 2016).
* Mask: automatic head mask, dilated 3 voxels (`--mask`, `--all-voxels`). Voxels outside
  are copied unchanged.
* `--residual` writes what was removed, for QA: it should look like pure noise.

## Gibbs ringing removal (`dmri-degibbs`)

Re-samples each line at subvoxel shifts in [−0.5, 0.5] voxel and keeps, per voxel, the
shift with the lowest local total variation; in 2D the image is split by smooth k-space
weights into parts corrected along x and along y. Runs slice by slice in the acquisition
plane (`--slice-axis`, default from the sidecar's `SliceEncodingDirection`, else 2).
Warns when the sidecar reports partial Fourier, where the method is only partly
effective.

## Odd/even slice intensity (`--slice-intensity auto|on|off`, workflow module `intensity.slices`)

In interleaved multi-slice EPI the slices excited in the second pass can carry a different
signal from those of the first (slice cross-talk). This shows as stripes in sagittal and
coronal views. When the offset differs between b-values it biases the maps. AOMIC-PIOP2
sub-0001 (Philips) shows it in the raw scanner data:
* odd slices 5.7% darker in the b=0 and 8.6% in the b=1000 volumes;
* 16% at the bottom of the head, about 5% at the top;
* as a result, MD 3.5% higher and FA 1.4% lower in odd slices.

For each shell, the log mean signal of each slice (the median over the volumes) is fitted as a smooth anatomical trend
along z plus an odd/even offset that may itself vary smoothly along z. The fit uses the whole
head signal, so the inferior slices count. Half the offset is then removed from each parity,
leaving the overall level unchanged. This runs after Gibbs removal and before distortion and
eddy correction, while slices are still in their acquired geometry.

In `auto` mode a shell is corrected when odd and even slices differ by more than 1% and the
difference has the same sign in at least 80% of the slices; `pipeline.json` records both per shell.
Until 0.42 the fit was made for each volume alone. In a volume with signal dropout in every second
slice (sudden motion) it took the dropout for stripes and scaled intact slices by up to a factor of
two, and it was also applied to scans without stripes. Process a scan again if an older version
corrected it and its report also lists replaced slices. Odd minus even slices, each compared with
its neighbours (range over shells and thirds of the head), measured after Gibbs removal:

| Scan | Before | 0.42 | 0.43 |
|---|---|---|---|
| AOMIC-PIOP2, four people (real stripes) | −17.0 to −3.4% | −0.8 to +0.7% | −0.8 to +0.7% |
| ds001226 CON01 (no stripes, 17 volumes with dropout) | −1.1 to +0.4% | −2.7 to +2.7% | not changed |

Earlier measurements on PIOP2 sub-0001 (per-volume fit; the 0.43 fit removes the same offset there):
* every head slab within ±1% afterwards (up to −16% before);
* MD slice ripple 2.77% → 1.03% (odd–even +3.51% → −0.44%), FA odd–even −1.43% → +0.49%;
* white-matter medians unchanged (FA 0.508, MD 0.768 × 10⁻³ mm²/s).

## Susceptibility distortion correction (`dmri-sdc`)

Three routes, in this order of preference: a **reverse phase-encoded scan** (below), a **B0
field map** (`dmri-preproc --fieldmap`), or one of the experimental **T1** routes (Synb0, or
registration to the T1; see their validation below before relying on either).

**B0 field maps** (`dmriplat.fieldmap`; BIDS `*_phasediff` + `magnitude1`, `*_phase1/2`, or
`*_fieldmap` with Units Hz / rad/s / T). Units are read from the values: radians, Philips maps
already in Hz that wrap at ±1/(2ΔTE) (AOMIC-PIOP2: ±100 Hz, ΔTE 5 ms), or vendor integer scales.
Phase is unwrapped by quality-guided region growing (Herráez et al. 2002, in 3D after
Abdul-Rahman et al. 2007). Each voxel's reliability is the inverse of its wrapped second
differences, times the magnitude. Unwrapping starts at the most reliable voxel and always adds
the most reliable neighbour next, so errors stay in unreliable voxels instead of forming
patches. (Until 0.16.0 the Laplacian method of Schofield & Zhu 2003 was used; on AOMIC-PIOP2
sub-0001 it left patches one cycle off in the orbitofrontal lobe, where the field reaches about
300 Hz, so the correction there fell several mm short. With quality-guided unwrapping, the
field-map/Synb0 agreement rose from r 0.901 to 0.931, the b0–T1 check from 0.563 to 0.573 on
the raw b0, and neighbouring voxels a cycle apart dropped from 0.44% to 0.003% in the brighter
half of the brain.) The map is smoothed (4 mm) and extended outside
the brain, registered rigidly to the b0 through its magnitude image, and resampled onto the
DWI grid; the sign linking field to shift (vendor-dependent) is chosen by unwarping the b0
both ways and keeping the one that matches the undistorted magnitude image better. The field
then goes to eddy like a field from the other routes. On PIOP2 sub-0001 the field-map and
Synb0 displacement maps agreed voxel by voxel (r 0.905, slope 1.02; 99th-percentile shift 9.3
vs 8.8 mm; measured with the earlier Laplacian unwrapping). `dmri-batch` uses a subject's `fmap/` automatically when there is no reverse scan.

**Mismatched sidecars**: a reverse scan whose sidecar names another phase-encoding axis than
the main scan (ds001226 sub-CON02: AP `j-`, PA `i-`) is taken to be a metadata error; the main
axis with the opposite sign is used, with a warning, and the image-based axis check confirms
it. An explicit `--reverse-pe` is never overridden.

Inputs: the main series and a scan with reversed phase encoding (usually one or two b0
volumes). Phase-encoding direction and readout time come from the `.json` sidecars, or
`--main-pe`/`--reverse-pe`/`--main-readout`/`--reverse-readout`.

1. **Intensity gain** of the reverse scan from the ratio of *total* signal over the head
   (distortion moves signal but conserves it). Histogram matching, as PreQual uses
   between runs, was biased by 4–7 % here because the two scans are distorted in
   opposite ways; it is still reported for comparison.
2. **Field estimation** (Andersson et al. 2003): the off-resonance field is a cubic
   B-spline; each scan's corrected image is `I(x + s·T·f(x)·e_pe) · (1 + s·T·∂f/∂pe)`;
   the field minimises the disagreement between corrected images plus a bending-energy
   penalty, over five levels (knot spacing 20 → 5 mm, smoothing 8 → 0 mm FWHM), by
   L-BFGS with an exact analytic gradient. Interpolation is a cubic spline along the
   phase-encoding axis only, so the derivative used by the optimiser is exact. A barrier
   keeps the Jacobian above 0.2, so the correction never folds.
3. **Phase-encoding check**: the field is also estimated assuming each other axis; if one
   fits better with a plausible field, a warning says the metadata may be wrong.
4. **Correction** of every volume of the main series with Jacobian modulation.
   Gradients are copied unchanged (displacement is along one axis only).

Outputs in the folder given by `-o`: `<stem>_sdc.nii.gz` (+ `.bval`, `.bvec`),
`_sdc_field_hz.nii.gz` (field; displacement = field × readout time along the PE
direction in voxel axes, as in topup), `_sdc_displacement_mm.nii.gz` (for the main
scan), `_sdc_b0pair.nii.gz` (both corrected b0s, for QA), `_sdc.json` (report) and
provenance.

### Without a reverse scan: T1 route (experimental)

```bash
pip install -e ".[synb0]"        # adds onnx + onnxruntime (no PyTorch needed)
dmri-models install synb0        # downloads ~400 MB from github.com/MASILab/Synb0-DISCO
dmri-sdc dwi_dg.nii.gz --t1 T1w.nii.gz -o sdc/
```

Reproduces Synb0-DisCo (Schilling et al. 2019, 2020) with every external tool replaced:

| Synb0-DisCo uses | dmriplat |
|---|---|
| FreeSurfer N3 + `mri_normalize` | `anat.bias_correct` + white matter scaled to 110 |
| FSL `bet` | template brain mask mapped through the T1 → template affine |
| FSL `epi_reg` (b0 → T1) | rigid registration, correlation ratio, started from the header |
| ANTs affine (T1 → MNI) | 12-parameter registration, mutual information |
| PyTorch, 5 networks | the same 5 trained networks (MIT licence) in ONNX Runtime |
| topup, synthetic image with readout 0 | `estimate_field` with readout 0, plus alternating rigid re-alignment |

The networks are converted once by `dmri-models`: a restricted reader extracts the weight
tensors from PyTorch checkpoints and refuses anything else in the file (checkpoints are
pickles, which can otherwise run code), and an ONNX graph is assembled from them.
Stride-1 transposed convolutions are rewritten as the equivalent ordinary convolutions,
because ONNX Runtime's transposed convolution needed > 10 GB of memory at this size
(now 1.5 GB, about 10 s per network). The outputs match the original PyTorch networks to
< 5×10⁻⁵ on all five. Outputs add `_sdc_synthetic_b0.nii.gz`.

**Validation, and why it is marked experimental.** sub-CON03 of ds001226 has both a T1
and a real reverse scan, so the T1 route can be checked against an independent field:

* T1-route field vs reverse-scan field: correlation 0.66, shape error 1.3 mm RMSE, and a
  uniform 1.2 mm shift along the phase-encoding axis. (A uniform shift cannot be
  determined with an undistorted reference; it is harmless for the corrected main
  series but counts in the test below.)
* Applying each field to both real b0 images and measuring their agreement: no
  correction 0.61, reverse-scan field 0.97, T1-route field 0.68 (0.53 with the shift).
* The pattern is right (strongest at the frontal lobe and above the sinuses) but the
  frontal displacement is underestimated by about 2 mm.

What was ruled out: the field estimation (given a known-good undistorted reference,
even blurred, it recovers the reverse-scan field with correlation 0.92 and agreement
0.91); sign and scale conventions (the field's spread matches, 1.1 vs 1.2 mm); and b0 → T1
alignment (now correct; it was initially wrong, see below). What remains is the synthetic
image itself: compressed contrast (dark regions +14 %, bright −7 %), a missing bright CSF
rim at the frontal lobe, and possibly geometry partly copied from the distorted b0 that
the network receives as input. Whether this comes from the network or from differences
between these input preparations and FreeSurfer/FSL/ANTs could not be tested here,
because those tools are not available; running the original Synb0 container on
sub-CON03 and comparing its synthetic b0 would settle it. `dmri-sdc --t1` reports a
warning with these numbers.

Two bugs found on the way, both fixed and covered by tests: registration started from
the images' centres of mass instead of their (same-session) header coordinates and,
scored by mutual information, which hardly changes for b0 vs T1 (1.003–1.016 over ±6 mm),
drifted up to 20 mm; the correlation ratio varies eightfold over the same range. And
an "oracle" experiment built on that broken alignment was briefly misleading.

### Without a reverse scan: T1 registration route (experimental)

```bash
dmri-sdc dwi_dg.nii.gz --t1 T1w.nii.gz --t1-method register -o sdc/
dmri-preproc dwi.nii.gz --t1 T1w.nii.gz --t1-sdc register -o out/     # in the pipeline
```

No models to install. The T1 is aligned rigidly to the mean b0 (mutual information), its
contrast is inverted inside the brain so that it resembles a b0, and the b0 is registered to
it by maximising local cross-correlation (Avants et al. 2008), deforming only along the
phase-encoding axis, with Gaussian smoothing of every update (σ 3 voxels) and of the field
(σ 2 voxels): the "fieldmap-less" idea of fMRIPrep/SDCFlows (evaluated for diffusion MRI by
Wang et al. 2017), written for dmriplat (`dmriplat.sdc_t1`). About 2 minutes and 0.7 GB for
a 96 × 96 × 60 × 102 series on 2 cores. Outputs add `_sdc_t1.nii.gz` (the T1 on the b0 grid);
`_sdc_b0pair.nii.gz` holds the corrected b0 and the inverted T1.

**Validation, and why it is experimental.** Five ds001226 subjects have a T1 and a real
reverse scan, so the T1 route was run on the AP scan alone and compared with the reverse-scan
correction of the same scan (settings fixed beforehand from CON01, unchanged for the other four):

| | CON01 | CON02 | CON03 | PAT01 | PAT02 | mean |
|---|---|---|---|---|---|---|
| real distortion, RMS in the brain (mm) | 1.8 | 3.2 | 2.0 | 2.1 | 2.1 | 2.2 |
| field correlation with the reverse-scan field | 0.44 | 0.11 | 0.36 | 0.51 | 0.31 | 0.35 |
| field error, RMS (mm) | 2.6 | 3.5 | 2.7 | 2.2 | 2.7 | 2.7 |
| b0 match to the reverse-scan correction, uncorrected | 0.889 | 0.943 | 0.898 | 0.904 | 0.871 | 0.901 |
| b0 match, T1 registration route | 0.914 | 0.868 | 0.850 | 0.885 | 0.820 | 0.867 |
| b0 match, ANTs SyN with the same settings | 0.941 | 0.902 | 0.895 | 0.913 | 0.876 | 0.906 |

The route finds the right pattern only weakly, and on four of five subjects the corrected b0
is further from the reverse-scan correction than the uncorrected one. ANTs' symmetric SyN with
the same settings finds the same pattern (field correlation 0.35 on average) with less noise,
but helps only marginally either (0.906 vs 0.901). On these scans (3T, 2.5 mm, distortion
mostly below 8 mm) registration to the T1 is not a substitute for a reverse scan. On the same
data the Synb0 route's synthetic b0 failed on CON01 (it matched the true undistorted b0 with
correlation 0.38). `dmri-sdc` prints a warning with these numbers whenever this route runs.

## Eddy-current and motion correction (`dmri-eddy`)

Model, per volume (Andersson & Sotiropoulos 2016): rigid head motion (6 parameters); an
eddy-current field displacing signal along the phase-encoding axis, linear (3) or
quadratic (9) in scanner coordinates; an intensity scale; the susceptibility field moving
with the head; Jacobian modulation for all displacements.

1. **Prediction**: each volume is predicted from the others in its shell by a
   regularised spherical-harmonic fit, leave-one-out computed exactly from one fit
   (eddy uses a Gaussian process for the same purpose); b0s are aligned to the first b0,
   which defines the corrected space.
2. **Alignment** of each volume to its prediction: Levenberg–Marquardt with an analytic
   Jacobian, coarse-to-fine smoothing, five passes.
3. **Gauge fixing** — found necessary in testing, each now covered by tests:
   * a constant eddy-current shift cannot be told from a translation along the
     phase-encoding axis, so the model has no constant term;
   * a shell can drift as a block (3–4 mm) because predictions only link volumes within
     a shell. As in eddy's post-alignment of shells, each shell is realigned: chained by
     b-value (b700 → b0, b1200 → b700, …; registering b2800 straight to b0 "found" 15–39 mm
     on perfectly aligned data) and averaged with a second, independent anchor from the
     interleaved b0s' motion over time;
   * eddy currents shared by a whole shell are invisible to the predictions (they grew
     to 0.5 voxels/100 mm with b-value); within each shell the parameters are modelled as
     linear in the gradient direction plus a constant, and the constant is removed.
4. **Outliers**: per slice, the mean signal loss against prediction is standardised per
   shell (median/MAD); slices beyond 4 (eddy's default) are replaced by their prediction.
   Only slices with at least a quarter of the largest slice's brain area are judged: the
   thin top and bottom slices produced nearly all false alarms.
5. **B-vectors** are rotated with the head (g_head = Rᵀ g_scanner).

Outputs: `_eddy.nii.gz`, `_eddy.bval/.bvec/.b`, `_eddy_parameters.tsv` (motion, eddy
currents, scale, framewise displacement per volume), `_eddy_outliers.tsv`, `_eddy.json`
(summary, per-pass history), provenance.

## Bias-field correction (`dmri-biascorrect`)

N4, written from Tustison et al. 2010 and Sled et al. 1998: in log space, each iteration
sharpens the intensity histogram (Wiener deconvolution of a Gaussian), maps each voxel to
its expected true intensity, and fits the difference with a cubic B-spline (100 mm
knots); the field is applied to every volume. Choices made from testing on real data:

* **Reference image: mean diffusion-weighted volume with b ≤ 1500**, not the mean b0
  (MRtrix `dwibiascorrect ants` uses b0). On b0, fluid is ~4× brighter than tissue and
  sharpening kept absorbing the ventricles; a known field added to sub-CON03 was
  recovered with 2.2–2.6 % error from b0 vs 0.1 % from the mean DWI.
* **1000 iterations, no early stop** (as in MRtrix's settings). Each step is small while
  progress continues; stopping on a small step gave correlation 0.76–0.91 with the true
  field vs 0.99–1.00.
* **Mask-aware shrinking**: block averages use brain voxels only; including background
  darkened edge blocks, which the fit took for bias (0.90 → 0.98).
* **Outside the mask** the field takes the value of the nearest brain voxel. The spline
  has no data there and, unconstrained, reached 10⁻⁷…10⁵ in the background of a real scan,
  which wrecked the background intensities and every mask computed afterwards.

## Tensor fitting (`dmri-tensor`)

Iteratively reweighted linear least squares (2 passes; Salvador 2005, Veraart 2013) on
volumes with b ≤ 1500 (the tensor model does not hold above). Outputs `_FA`, `_MD`,
`_AD`, `_RD` (mm²/s), `_V1` (world frame), `_colourFA` (red/green/blue by image axes),
`_S0`, `_tensor` (MRtrix order Dxx Dyy Dzz Dxy Dxz Dyz, RAS+ world frame), `_residual`
(RMS / S0), `_mask`, and `_tensor.json` with summary values. Use the rotated b-vectors
from `dmri-eddy`.

## Guided mode (for beginners)

**Run pipeline → Guided** (the default) builds the pipeline from plain answers: what the user
wants to learn (quality, tissue measures, named tracts, 3D pathways, connectome, cerebellum), how
much time (quick, standard, thorough), and whether the data was preprocessed elsewhere. The plan
(`dmriplat.guide.plan`, also `POST /api/guide`) combines these answers with the subject's data
(the `dmri-advise` analysis of the gradient table, and whether a T1, reverse phase-encoded scan or
field map is present) and with the installed models. For every step it gives: whether it runs,
the reason in plain words, what it produces, and where to look at the result. Steps the data
cannot support stay visible but are marked as not running, with the reason. Data preprocessed
elsewhere is run as a module workflow without the preprocessing steps. Times are rough laptop
estimates.

## Methods text and glossary (`dmri-methods`)

At the end of every run dmriplat writes `METHODS.md` in the subject's output folder and puts the
same text in the QA report (section *Methods & references*, with a *Copy text* button) and in
the GUI (QA report tab → *Methods & references*). It is built only from that run's records
(`pipeline.json` and each step's JSON report), so it names the steps that actually ran, gives
their parameters and quality numbers (distortion-correction agreement, slices replaced, motion,
SIFT2 fit, …), says which steps were skipped and why, and numbers the references by first use,
with DOIs. It states that the methods are dmriplat's own implementations of the cited papers
(FSL, MRtrix3, DSI Studio and TractSeg's code are not run). `dmri-methods out/sub-XX` rewrites
it, for example for runs made before 0.23.

Add what dmriplat cannot know (participants, ethics, statistics) and check it before use. Two
references have no DOI: the Dhollander 2019 ISMRM abstract (response functions) and the MPAT
software (Markov tractography).

`dmriplat.glossary` holds the teaching texts: for each map, what it measures, units, rough adult
typical values (not normative data) and how to read it; full names for the TractSeg and cerebellar
bundles; and a plain-language description of each processing option. The GUI shows them under the
viewer's image list, next to each bundle in the Bundles tab, and under each option of the Run
tab (*Explain each option*); the QA report has them in its *Glossary* section.

## Advice for the acquisition (`dmri-advise`)

From the gradient table, the image header and what else was supplied (reverse phase-encoded
scan, field map, T1), dmriplat says what the data supports, before and after processing (the
GUI's Run tab, the run log and the top of the QA report):

* **kind of acquisition**: DTI protocol (one shell, < 15 directions), single-shell HARDI,
  multi-shell, or many b-values with few directions each (DSI-like / Cartesian);
* per shell: volumes, unique directions (antipodal duplicates removed), the spherical-harmonic
  order they support ((l+1)(l+2)/2 directions for order l) and the largest gap on the sphere;
* each analysis marked *recommended*, *possible*, *caution* or *not possible*, with the reason:
  DTI (≥ 30 directions at b ≤ 1500 recommended; Jones 2004), CSD (three tissues need b0 + two
  shells; one shell gives white matter + CSF; angular contrast best at b ≥ 2000), GQI (any
  scheme; the model for DSI-like data), NODDI and DKI (≥ 2 non-zero shells; not possible from
  one shell), free-water DTI (multi-shell well posed; single shell experimental), bundles,
  Markov, connectome (single-shell needs a T1 for the tissue boundary), cerebellum (needs a T1),
  distortion correction (reverse scan > field map > Synb0 from the T1 > none), b0 count, direction
  coverage, voxel size, partial Fourier;
* the processing options that suit the data (one click in the GUI) and what to change in the
  next acquisition (a second shell, a T1, a reverse b0, smaller voxels).

## One command and the QA report (`dmri-preproc`)

`dmri-preproc` runs import checks → MP-PCA → Gibbs (skipped automatically if the sidecar
reports partial Fourier) → susceptibility field (`--reverse` or `--t1`) → eddy/motion with
the field → optional `--bias` → tensor fit. Output folder:

* `PREPROCESSED/<stem>_preproc.nii.gz`, `.bval`, `.bvec` (rotated), `_provenance.json`
* `TENSOR/` — the maps above
* `QA_report.html` — one self-contained page (no internet needed; also the GUI's QA tab):
  acquisition summary and **advice for this data**; every check, filterable to those that
  need attention; a linked three-plane viewer (b0, FA, MD, colour FA, microstructure maps,
  tissue map, brain-mask outline, every parcellation with region names under the cursor);
  interactive head-motion / framewise-displacement traces, slice-dropout map and per-volume
  tensor residual; tract profiles for any bundle and metric with the other hemisphere
  overlaid; connectome matrices with node names on hover; cerebellar bundle counts;
  sortable tables; and every figure of the PDF, click to enlarge. `--pdf-report` also
  writes `QA_report.pdf`, whose content is:
* `QA_report.pdf` (with `--pdf-report`) — first page: every check marked OK or CHECK (gradient orientation,
  SNR/CNR per shell, distortion agreement and phase-encoding axis, head motion, slice
  dropouts, brain-mask volume, tensor residual, negative eigenvalues, volumes with unusual
  residual) and warnings from each step. Following pages: gradient directions and the
  orientation ranking; noise map, denoising residual and SNR/CNR; Gibbs before/after;
  distortion before/after with field and displacement; motion and eddy-current traces
  with the dropout map; bias field; FA, MD, colour FA, residual; references to cite.
* With `--recon csd,gqi`: `FOD/`, `GQI/`; with `--track N`: `TRACTOGRAPHY/<stem>_{csd,gqi}.tck`;
  with `--tractseg`: `TRACTSEG/{csd,gqi}/`. The QA report then adds pages for tissues and
  peaks, QA and peaks, tractograms of each model, and bundles with the CSD-vs-GQI Dice.
* `pipeline.json` (all outputs, timings) and `work/` (every intermediate).

## Fibre orientations: multi-tissue CSD (`dmri-fod`)

1. **Response functions**, unsupervised (after Dhollander et al. 2019): eroded brain mask;
   voxels with non-decreasing signal across shells dropped; signal-decay metric
   ln(b0 / highest shell); FA > 0.2 is crude WM; Otsu on the decay metric splits GM from
   CSF; outliers removed; 10 % fastest-decaying CSF, 2 % most typical GM. Single-fibre WM by
   Tournier et al. 2013's iteration (CSD on the highest shell, score √p₁(1 − p₂/p₁)², best
   0.5 %, until the selection is stable); WM response per shell = rotationally symmetric fit
   about each voxel's peak (lmax 8, limited by the shell's directions).
2. **MSMT-CSD** (Jeurissen et al. 2014): WM FOD (lmax 8) + GM + CSF, least squares with hard
   non-negativity on 300 directions. Solved exactly through the dual problem: with
   AᵀA = LLᵀ the multipliers solve one small NNLS per voxel (shared matrix), ~2 ms/voxel.
   As many tissues as distinct b-values (b = 0 included): single-shell data get WM + CSF.
3. **Peaks**: local maxima on a 3000-point sphere, refined by Newton steps on the sphere;
   up to 3 per voxel, ≥ 10 % of the largest and ≥ 0.1 absolute.

Output (`-o DIR`): `_wmfod` (45 SH coefficients, **MRtrix3 basis, order and scanner frame**
— opens directly in mrview), `_gm`, `_csf` (l = 0 coefficient as MRtrix writes them),
`_tissue_rgb`, `_peaks` (x,y,z × amplitude per peak, as `sh2peaks`), `_residual`,
`_response_{wm,gm,csf}.txt` (MRtrix response format; pass group-average responses back with
`--wm/--gm/--csf`), `_response_voxels`, `_fod.json`, provenance.

## GQI and QA (`dmri-gqi`)

Written from Yeh et al. 2010/2013 (DSI Studio is CC BY-NC-SA; none of its code is used).
ψ(û) = Σ Sᵢ sinc(σ√(6Dbᵢ)⟨ĝᵢ,û⟩) with σ = 1.25 (`--length-ratio`) and 6D = 0.01506 mm²/s,
for any scheme (single/multi-shell, DSI). ISO = min ψ; QA per fibre = ψ(peak) − ISO, scaled
so free water (CSF) is 1; GFA. Peaks: local maxima on an 8-fold icosahedron (642
directions); by default refined off the grid on the closed-form ψ (`--grid-peaks` keeps grid
peaks as DSI Studio does). Outputs `_gqi_qa` (one volume per fibre), `_gqi_nqa`, `_gqi_iso`,
`_gqi_gfa`, `_gqi_peaks` (x,y,z × QA, world frame — same layout as `dmri-fod` peaks).

## Tractography (`dmri-track`)

Deterministic tracking after Yeh et al. 2013 on any peaks image (`dmri-gqi` → metric QA;
`dmri-fod` → FOD amplitude): each of the 8 voxels around the current point offers its
fibre closest to the incoming direction (if above threshold and within the angle); the
offers are averaged with trilinear weights, which also interpolate the metric used to
stop. Threshold default 0.6 × Otsu of the first-peak metric (Yeh's rule); angle 60°; step
0.5 voxel; length 30–300 mm; random seeds in the mask, tracked both ways. Steps use the
midpoint rule (`--euler` for the paper's single evaluation). Positions advance in voxel
space through the inverse affine, so oblique grids are exact; output `.tck` (MRtrix3) or
`.trk` (TrackVis) in world mm, with a JSON summary. About 7–10 s per 20 000 streamlines.

## TractSeg bundles (`dmri-tractseg`)

TractSeg's 2D U-Net (Apache-2.0, MIC-DKFZ) rebuilt as an ONNX graph from its checkpoint,
with TractSeg's inference reproduced: rigid FA → MNI FA template alignment (NMI), peaks
resampled to an MNI-aligned grid by nearest neighbour **with each vector rotated**, the
strongest three peaks cropped, padded and zoomed to 144³, every slice along x, y and z
normalised and segmented, the three orientations averaged, thresholded at 0.5, the CA/fornix
rule and small-blob removal, then back to the subject grid. Outputs per bundle
(`bundle_segmentations/<name>.nii.gz`), a 72-volume image in subject and MNI space,
`subject_to_MNI_world.txt`, volumes per bundle (`tractseg.json`). About 3 min for all three
orientations on two cores; peak memory 2.3 GB (ONNX Runtime's memory pool is turned off and
the probabilities are freed once thresholded; with the pool on, two TractSeg passes in one
pipeline run reached 6 GB and were killed on a 7 GB machine).

Install once: `dmri-models install tractseg` (downloads the weights from Zenodo record
3518348 and the template from GitHub), or download `best_weights_ep220.npz` yourself and
`dmri-models install tractseg --from best_weights_ep220.npz`.

Inputs: for **CSD** give the FOD (`dmri-tractseg <stem>_wmfod.nii.gz --fod --fa FA`): the
three largest FOD maxima are taken with **no amplitude threshold**, as MRtrix `sh2peaks`
produced TractSeg's training data. (The thresholded peaks of `dmri-fod`, made for tracking,
gave visibly smaller bundles: Dice 0.90 against the FOD input.) For **GQI** give
`<stem>_gqi_peaks.nii.gz` (its local maxima are already unthresholded). Each slice is
normalised before segmentation, so the absolute scale (FOD amplitude vs QA) does not matter.
`dmri-preproc --tractseg` does this automatically.

## AutoTrack-style bundle tracking (`dmri-autotrack`)

Written from Yeh's publications and AutoTrack's documented parameters (DSI Studio's licence
is now "all rights reserved", so none of its code is used):

1. **Registration** of the subject's QA (GQI; FA works too) to the HCP QA template:
   FastWarp (rigid, affine, SyN at 2 mm; see "Alignment to the MNI template").
2. **Atlas**: DSI Studio's population tractography atlas (HCP-1065, `human.tt.gz` + names),
   read by `dmriplat.atlas_io` — the `.tt.gz` format was decoded from the files themselves
   and is mapped through its `trans_to_mni` matrix, so atlas tracts arrive in RAS world mm.
3. **Tracking** per bundle in batches with randomised threshold (0.5–0.7 × Otsu), angle
   (45–75°), step (0.5–1.5 voxel) and smoothing (0–0.5), seeded where the mapped atlas bundle
   runs; length limits from the atlas bundle.
4. **Recognition**: symmetric Hausdorff distance to the bundle's atlas representatives within
   tolerance (22 → 26 → 30 mm, smallest that reaches the target count = 2 × bundle voxels) and
   no other atlas bundle closer.
5. **Topology-informed pruning** (Yeh et al. 2019): streamlines through voxels visited by no
   other streamline are removed, repeatedly.

Output per bundle `.tck`, `autotrack_stats.tsv` (streamlines, tolerance, length, volume, mean
FA/MD/QA with `--map`), `autotrack.json`.

**Running it** (0.14): bundles are tracked in parallel processes, as many as the cores and the
free memory allow (~0.8 GB each; `--workers` / `dmri-preproc --autotrack-workers` override).
Each bundle is written as soon as it is finished, with a progress line
(`[12/54] Arcuate_L: … , about 9 min left`) and an entry in `autotrack_progress.json`;
running the same command again after a stop resumes with the finished bundles (`--restart`
starts over). A bundle stops seeding after `--max-seconds` (300) and keeps what it found
(`time_limit_reached` in the stats). The recognition step compares each candidate with the
other 105 bundles' representatives in float32, in chunks of at most 64 MB, and skips bundles
whose bounding box is already farther away than the candidate's own bundle; the earlier
version built a ~4 GB array per worker, so four subjects in AutoTrack pushed a 32 GB Mac to
56 GB of swap. Install the atlas from your DSI Studio download:
`dmri-models install autotrack --from <dsi_studio>/atlas/human/human.tt.gz` (the QA template
is fetched from DSI Studio's public atlas repository).

## 3D figures (`dmri-view`)

`dmri-view AUTOTRACK/gqi --mask TENSOR/<stem>_mask.nii.gz -o bundles.png` renders bundles
(`.tck`/`.trk` files or folders) with yabplot (Anijärv, MIT; optional extra `viz3d`) in
left/superior/right/anterior views over a brain surface made from the subject's mask, all
offline and in subject space. Off-screen (software OpenGL), translucent surfaces were
dropped unpredictably from panels, so the surface is rendered opaque separately and blended
behind the tracts.

## Figures on a template brain (`dmri-brain`, Figures tab)

Results drawn with yabplot (Anijärv 2026, J Open Source Softw 11(128):11157; MIT; optional:
`dmri-models install brainfigures`). yabplot is installed and called, not copied.

* **Cortex**: the mean of a map in each region, read in the scan's own space (the same numbers as
  `tables/regions.csv` of the export), or a nodal measure of the connectome. Regions less than
  50 % inside the diffusion brain mask are left out (grey).
* **Tracts**: the mean along each TractSeg bundle (as in `tables/measures.csv`).
* **Network**: the strongest connections, in % of the connections above zero. SIFT2 weights and
  counts are coloured by log₁₀(weight + 1). Averages are made before the threshold.
* **Your statistics**: a CSV or TSV with one row per tract or region. The column of names, the atlas
  and the value and p columns are found automatically and can be changed. A name that is there twice
  is refused, because the table then has more than one test per tract.

Averages are over the scans that have the value; the CSV beside each figure says how many. Values
with both signs get a red–blue scale with zero in the middle. Set the same colour range for figures
that will be compared.

```
dmri-brain --workspace ~/dmriplat_workspace --kind tracts --metric FA -o fa.png
dmri-brain --table stats.csv --value t --p p_fdr --alpha 0.05 -o t_values.png
```

Drawing needs OpenGL. Computers with a screen have it; a Linux server may need
`sudo apt install libegl1 libgl1-mesa-dri`, and a Windows virtual machine without a graphics driver
cannot draw.

**Limits**: the surface, the regions and the bundles are templates, so the figures say nothing about
an individual's anatomy. The template's right bundles are mirror images of the left ones. Only
atlases with a matching template surface can be drawn (Schaefer 100, 200, 300, 400 and 1000 with 7
networks; `dk-t1`); subcortical and cerebellar regions are not drawn. The templates are downloaded
once (about 5 MB, github.com/teanijarv/yabplot-data) and keep their own licences: Schaefer (MIT and
BSD-3), Desikan-Killiany (BSD-3 and FreeSurfer), bundles (CC BY 4.0), surface (WU-Minn HCP open
access terms: cite and acknowledge as in the caption text).

## Tract profiles (`dmri-tractometry`, `--tractometry`, workflow module `tractometry`)

Every microstructure map the run produced (TENSOR: FA, MD, AD, RD; MICRO: DKI, free-water,
NODDI maps…) is sampled at 100 nodes along each TractSeg or AutoTrack bundle.

* **AutoTrack** bundles are profiled as they are. **TractSeg** gives bundle masks, so
  streamlines are first tracked inside each mask (seeded in the mask and stopped at its
  border; the mask is the anatomical constraint, so the peak threshold is low).
* Outlier streamlines are removed and a core is built (AFQ, Yeatman et al. 2012). Every
  point of every streamline is assigned to its nearest core node, so partial streamlines
  count only where they are (BUAN, Chandio et al. 2020). Points are weighted by a Gaussian
  of their Mahalanobis distance from the node.
* Profiles run in a fixed direction along the bundle's dominant MNI axis (left→right,
  posterior→anterior, inferior→superior; commissural bundles left→right), so node k is the
  same place in every subject.

```bash
dmri-preproc … --recon csd --tractseg --micro dti,fwdti --tractometry
dmri-tractometry run out/sub-01                     # on an existing output folder
dmri-tractometry group out/sub-*/TRACTOMETRY/tractseg_csd -o group_profiles.tsv
```

Outputs in `TRACTOMETRY/<tractseg|autotrack>_<csd|gqi>/`:
* `profiles.tsv` (long format: bundle, node, metric, value, streamlines per node, and `ok`:
  0 where the node has no value or fewer than 10 streamlines; drop those in group
  statistics). The log names the bundles concerned.
* `profiles_<metric>.csv` (bundles × nodes).
* `bundles/*.tck` (TractSeg bundle streamlines).
* `cores.json` and `tract_profiles.png`.

The QA report gets a page; the GUI's Bundles tab plots any bundles and metric. Nodes at the
very ends of a bundle can reach grey matter or CSF; many studies trim the first and last
5–10 nodes before group statistics.

### Tract profiles across the study (Tracts tab, `dmri-tractometry cohort`)

The Tracts tab shows one bundle and one measure for every scan of the analysis sample (or every
processed scan not excluded):

* **Every scan's profile** (thin lines) and the **average of each group** (thick lines) with
  its **95 % confidence band** (confidence interval of the mean at each node: t distribution,
  n − 1 degrees of freedom). Group by any participant column; a numeric column with more than
  six values (age, a score) colours the scans' curves instead and shows one overall average.
* **Unreliable nodes** (`ok` = 0) are left out of each scan's curve unless asked; the number of
  scans behind the average at each node is shown when pointing at the plot.
* **Views**: the bundle; **left and right** side by side; the **asymmetry** index
  (L − R) / ((L + R) / 2) per node and scan. Where the two sides' profiles run in opposite
  directions (bundles running along the left–right axis go medial → lateral on one side and
  lateral → medial on the other), the right side's nodes are reversed to match the left's
  mirror image, decided from the bundles' mean courses.
* **Direction check across scans**: each scan's profile direction follows its bundle's
  dominant MNI axis; for a bundle running obliquely that can differ between scans. Each scan's
  core is compared, forwards and reversed, with the mean course of the others, and a scan
  running the other way is turned round (the figure says how many).
* **3D**: the bundle's mean course (cores of all scans, in MNI), coloured by the first group's
  average, with the other bundles in grey; pointing at the profile marks that node on the course.
* Point at a curve to see its scan; click to open it. **Save** the figure as SVG (papers;
  editable) or PNG (slides, 3× resolution) and the plotted averages and intervals as CSV.

No statistical test is made: bands that are far apart over a stretch suggest a difference,
overlapping bands do not show that there is none. Tests (with covariates and correction over
nodes) belong in the statistics software, with `tables/tract_profiles.csv` from `dmri-export`.

```bash
dmri-tractometry cohort ~/dmriplat_workspace                                  # what is available
dmri-tractometry cohort ~/dmriplat_workspace --bundle AF_left --metric FA --by group -o af_fa.png
dmri-tractometry cohort ~/dmriplat_workspace --bundle CST_left --metric MD --view lr -o cst.svg --csv cst.csv
```

## Markov tractography (`dmri-markov`, `--markov`, workflow module `markov`)

Probabilistic tracking written as an absorbing Markov chain and solved exactly: bundle
densities, tract profiles and connectomes as expectations over infinitely many streamlines,
with no sampling noise. The idea follows **MPAT** (Markov probabilistic absorbing
tractography, J. Kruper / rokemlab, <https://github.com/rokemlab/mpat>, BSD-2-Clause) and the
absorbing-chain results it relies on (Kemeny & Snell 1960; transition path theory, E &
Vanden-Eijnden 2006). dmriplat's version is an independent implementation that works on
dmriplat's own FODs, tissues, TractSeg/AutoTrack bundles and parcellations. MPAT gets these
from pyAFQ; dmriplat uses no MPAT or pyAFQ code.

* **States**: (white-matter voxel, one of 26 direction classes). The class is the walker's
  memory, which is what lets it cross a crossing instead of turning at random.
* **Transitions**: the FOD's turning probabilities within the maximum angle (35°), with the
  heading spread within its class by X·Y, as MPAT does. Each hop is one voxel long, from a
  uniform point in the voxel, and is weighted by the next voxel's FOD ("doubleODF", similar to
  iFOD2).
* **Absorbing and blocked voxels**: grey matter, the brain edge and a bundle's end regions
  absorb the walker. CSF is never entered. White matter outside a bundle's corridor kills it.
  Transitions under 0.1% are dropped and each row is rescaled to its total. A per-step
  stopping probability of step ÷ 2 m acts as a geometric maximum length. Without it, white
  matter walled in by CSF (around the ventricles) forms closed loops that walkers never leave,
  and the solve diverges. On ds001226 CON01 this affected CC_2, CC_6, MLF_left and others:
  their densities came out NaN, and CC_2's Dice went from 0.00 to 0.60 once the stopping
  probability was added. It lowers a 150 mm bundle's expected count by about 7%.
* **Bundles**: two backward solves give, from every state, the probability of ending in each
  end region. Two forward solves give the visits of walkers whose partner half ends in the
  other region. Their product is the bundle's expected density.
* **Connectome**: one backward solve per parcel, from seeds at the GM–WM interface.
* **Solver**: fixed-point iteration, with BiCGSTAB as a fallback. It uses the Rust kernel
  (`chain_step`, parallel, float32) when installed.
* **Bundle definitions**: the corridor is the TractSeg mask, or the voxels of AutoTrack's
  recognised bundle, dilated by one voxel. The two end regions are the tips of the oriented
  reference streamlines.
* **Profiles**: every voxel within 12 mm of the density core counts with its expected visits,
  spread over neighbouring nodes. Nodes with less than 5% of the mean weight are `ok = 0`;
  these are usually the cortical ends, where the density thins out.

```bash
dmri-preproc dwi.nii.gz -o out --recon csd --tractseg --markov                 # bundles
dmri-preproc … --connectome --markov --markov-connectome schaefer-100-7          # + connectome
dmri-markov out/sub-01 --bundles AF_left,CST_left --connectome schaefer-100-7    # on finished results
```

**Flags and thresholds** (0.17.1, after the 0.17.0 field test). Some bundles get a `flag` in
`bundles.tsv`, a `[WARNING]` in the log and a red list on the QA page. The flag is set when:
* the bundle has fewer than 5 expected streamlines;
* Dice with the reference streamlines is under 0.25;
* more than 40 of the 100 profile nodes have little weight; or
* the bundle has less than 0.2 × the expected streamlines of its other-hemisphere counterpart.

AutoTrack has no bundle mask, so its corridor and end regions are widened by two voxels
instead of one. With one voxel, AutoTrack-based bundles came out nearly empty: on PIOP2
CST_left (80 streamlines), the expected streamlines went from 2.6 to 18.

The Markov connectome gives every pair of parcels some probability. For graph measures,
`connectome_markov_thresholded.txt` keeps the pairs with at least 1 expected streamline. On
PIOP2 that leaves a density of 0.29 (SIFT2: 0.40) and keeps 95% of the weight. The density,
the threshold, Q and efficiency are written to `markov_connectome.json` and
`graph_measures.json`. `markov_vs_sift2.png` shows the two matrices and a scatter plot of
their edges.

**Outputs** (`MARKOV/`): `<source>/densities/<bundle>_density.nii.gz`, which holds the
expected visits per voxel; `_endpoints.nii.gz`; `bundles.tsv` with expected streamlines,
length, volume and Dice against the reference streamlines; `profiles.tsv` with the same
columns as TRACTOMETRY plus a `weight` column; `profiles_<map>.csv`; `densities.png`;
`tract_profiles.png`; `connectome/<atlas>/connectome_markov.txt`; and `markov.json`. The QA
report has a page for each, and the GUI shows the profiles as `markov_<source>` and the
matrix as "Markov" in the connectome view.

**Checks.** On a synthetic crossing, the exact solves agree with 20,000 sampled walks from the
same chain: endpoints within 6% and voxel visits correlated at r > 0.99. A walker heading
into the crossing along x continues along x more than 80% of the time. Results on PIOP2
sub-0001 (2 mm, single shell, T1 tissues; 2 cores):

| | Markov | reference |
|---|---|---|
| AF_left | 10 s, Dice 0.61, MD profile r = 0.90 | 582 streamlines in the TractSeg mask |
| CST_left | 5 s, Dice 0.60, FA profile r = 0.58 | 828 streamlines |
| Schaefer-100 + Tian + SUIT (144 parcels) | 6 min (Rust); log-weight r = 0.71, node strength r = 0.88, 73% of the top-5% edges shared | SIFT2 connectome, 100,000 ACT streamlines |

The whole-brain chain (62,000 white-matter voxels) has 1.6 million states and 51 million
transitions, takes 1.7 GB to build and needs about 30 s.

**Limits.**
* The single-hop geometry restarts every step from a uniform point in the voxel. MPAT's exact
  intra-voxel paths (MITTENS) and spatial moments are not implemented, so densities are wider
  than streamline bundles and the cortical ends carry little weight.
* Bundles stop when they first enter an end region.
* Connectome weights are expected streamline counts per interface seed. They are not
  SIFT2/AFD-calibrated: MPAT's analytic SIFT2 is not implemented.
* A 400-parcel connectome takes about 3× as long as a 100-parcel one.

## Structural connectomes (`dmri-connectome`)

Follows micapipe's structural-connectome design (Cruces et al., NeuroImage 2022; MICA-MNI,
GPL-3.0 — design and parameters taken from its documentation and published settings, no
code used), with each step reimplemented from its method paper:

1. **FOD normalisation** (mtnormalise-like): the MSMT tissue fractions should sum to 1; their
   sum is fitted as a smooth log-polynomial field and divided out (tested: a known field is
   removed to within 2 %). FOD amplitudes then have MRtrix's scale (single-fibre WM peaks
   ≈ 0.5 on sub-CON03), so micapipe's cutoff 0.06 applies.
2. **Parcellations** in subject space: Schaefer 2018 (100–1000 parcels, 7/17 networks; MIT),
   Tian 2020 subcortex S1, SUIT cerebellum; nodes ordered subcortex · cortex · cerebellum as
   in micapipe. Mapped through the QA-template warp (FastWarp) by majority vote per
   voxel (a fine-to-coarse vote without background inflated a test region 2×; fixed and
   tested). `dmri-models install atlases`.
3. **Anatomical constraints** (ACT, Smith 2012): accept on reaching cortex (cropped at the
   GM–WM interface) or when the FOD ends in subcortical GM or at the brainstem exit; reject in
   CSF, outside the brain, or if the FOD ends in WM. Seeds on the GM–WM interface.
   **With `--t1` (recommended, as micapipe)** the tissue map and the parcellation come from the
   T1 (`dmriplat.t1seg`, below) at 1 mm; without it, from the MSMT fractions and the QA-template
   warp at diffusion resolution (coarser).
4. **Probabilistic tracking** (iFOD1-style): each step samples a direction within 22.5° of the
   current one with probability ∝ FOD amplitude (trilinear SH), step 0.5 mm, cutoff 0.06,
   10–400 mm — micapipe's settings. (MRtrix iFOD2 samples curved arcs; not reimplemented.)
5. **SIFT2-style weights** (Smith 2015): per-streamline weights fitted so streamline density
   matches fixel fibre density (lobe integrals), Tikhonov-regularised; recovers a known 3:1
   density ratio (2.97).
6. **Matrices** (tck2connectome-like, radial search 4 mm): SIFT2-weighted, count, mean edge
   length, mean FA and MD; node table; track-density image.
7. **Graph measures** (Brain Connectivity Toolbox definitions): strength, degree, Onnela
   clustering, characteristic path length, global efficiency, weighted betweenness, Louvain
   modularity, participation coefficient — equal to networkx to 10⁻¹². Weighted path length,
   efficiency and betweenness use lengths 1/w on w / max(w) (BCT convention), so global
   efficiency lies in [0, 1] and does not depend on the number of streamlines (on raw SIFT2
   sums it was 36 for Schaefer-100); binary versions are reported too, and
   `graph_measures.json` states the units.
8. **Figures**: matrices with network boundaries and a glass-brain connectogram.

### T1 route (`dmri-connectome … --t1 T1w.nii.gz`, `dmri-preproc … --t1 … --connectome`)

1. **Registration** to the ICBM152 2009b T1 template with FastWarp, twice (whole head at
   2 mm to find the brain, then bias-corrected and brain-only at 1 mm); labels and priors are
   pulled onto the 1 mm T1 grid through SyN's inverse warp. See "Alignment to the MNI template".
2. **N4** bias correction inside the brain.
3. **Tissue segmentation**: three-class Gaussian mixture with template tissue priors (CHA
   level-0 map) and a Potts MRF (mean field), as in SPM unified segmentation / FSL FAST.
   Phantom with misregistered priors: Dice ≥ 0.97. sub-CON03: GM 614 ml, WM 539 ml, CSF 190 ml.
4. **5TT image** (MRtrix layout: cGM, sGM, WM, CSF, pathological), subcortical GM from the
   Tian atlas through the T1 warp (MRtrix's 5ttgen uses FSL FIRST); usable by MRtrix itself.
5. **Parcellation on the subject's cortex**: Schaefer labels pulled through the warp, kept only
   on the segmented cortical ribbon and propagated along it (nearest label ≤ 6 mm) — the
   volumetric counterpart of micapipe's surface labels; Tian nodes in subcortical GM, SUIT in
   cerebellar GM. sub-CON03: 444/444 nodes, 98 % of the ribbon labelled.
6. **T1 → diffusion**: rigid registration of the mean b0 to the T1 (correlation ratio) applied
   to the image headers only, so tracking and endpoint assignment use the 1 mm tissue map and
   labels (FA–WM correlation 0.59 without, 0.71 with this alignment).

**Reliability** is reported for every run: the tractogram is split into two random halves and
their connectomes compared. sub-CON03, T1 route, 10⁵ streamlines: node strength r = 0.97
(both parcellations); edge weights r = 0.82 (Schaefer-100) and 0.65 (Schaefer-400), full-size
estimates. Fine parcellations need more streamlines (`--streamlines`; micapipe uses 4 × 10⁷).
T1 vs diffusion-only route on sub-CON03: streamlines assigned to two nodes 98 % vs 88 %;
unconnected nodes 3 vs 8 (the orbitofrontal / temporal-pole parcels that were lost are
connected); hemispheric, homotopic and network organisation unchanged.

Output `CONNECTOME/`: tractogram, `sift2_weights.txt`, `tdi_sift2.nii.gz`, tissue map,
`atlas-<name>_dseg.nii.gz`, and per atlas `connectome_sift2.txt`, `connectome_count.txt`,
`edge_lengths.txt`, `connectome_meanFA.txt`, `connectome_meanMD.txt`, `nodes.tsv`,
`graph_measures.json`, `nodal_measures.tsv`, `matrices.png`, `connectogram.png`.

Connectomes list, per node, the fraction inside the diffusion brain mask (`nodes.tsv`,
column `dwi_coverage`) and name the nodes under 50 % in `graph_measures.json`
(`nodes_outside_dwi_coverage`), with a warning: a short diffusion slab (e.g. 100 mm in CNP)
cuts off the cerebellum and temporal poles, and those nodes cannot have connections.


### Groups of regions: wiring and function (Connectome tab)

The same connections are drawn twice, as a matrix and as a circle:

* **Wiring:** groups (communities) found in this person's SIFT2 connectome with the Louvain method
  (Blondel et al. 2008, doi:10.1088/1742-5468/2008/10/P10008).
* **Function:** the seven networks that the Schaefer atlas gives each cortical region (Yeo et al. 2011),
  known from the resting-state fMRI of *other people*. dmriplat measures no function. An atlas without
  networks (`dk-t1`) shows the wiring only.

**Play** shows the groups form from a mixed order; a click on a circle selects a region; **Save picture**
writes a PNG. Only the strongest tenth of all possible pairs is drawn (at most 3,000); the groups use all
connections.

* **One start is not enough.** One start of the method gave 5 to 7 groups on the same Schaefer-100 connectome
  (CON01). dmriplat starts it 100 times and keeps the highest modularity. *Stability* is the mean overlap of a
  region's group with its group in each start. Do not interpret groups with a low stability.
  `graph_measures.json` still uses one start, so that values stay comparable with earlier versions.
* **Expect anatomy, not function.** On the cortex of CON01 and CON03 the groups agreed with the left and right
  halves (adjusted Rand index 0.30–0.63) far more than with the functional networks (0.07–0.11; 1 = the
  same, 0 = chance). Two scans only.
* The number of groups depends on the method, the atlas and the tracking. Compare people only with the
  same settings.

Files in `CONNECTOME/<atlas>/`, written when the tab is opened: `communities.tsv` (region, group, stability,
network) and `communities.json`.

### Schaefer parcels placed with the subject's cortical surfaces (`--cortex-source surface`)

Schaefer 2018 parcels (and the Yeo networks they belong to) were defined on the cortical
surface. By default dmriplat warps their MNI-volume version to the subject. With
`--cortex-source surface` (or `auto`), it places them with the subject's own white and pial
surfaces instead:

1. **Surfaces** come from a FreeSurfer/FastSurfer subject folder (`--freesurfer-dir`:
   `surf/lh.white`, `lh.pial`, `lh.sphere.reg`). Without one, TopoFit runs on the T1. TopoFit
   is a deep-learning surface reconstruction (BrainNet 0.5.1); install the Neurodesk standalone
   `topofit` command, a signed package for Apple silicon. dmriplat runs it as an external
   program and does not include it (GPL-3.0).
2. **Transfer:** each vertex takes the label of the nearest fsaverage vertex on the sphere
   registered to fsaverage.
3. **Ribbon:** the voxels inside the pial and outside the white surface are filled. Each
   takes the label of the nearest point between the white and pial vertices.
4. **Rest of the atlas:** subcortex (Tian) and cerebellum (SUIT) are added as before. Node
   names and order are the same as for the volume route, so matrices stay comparable.

```bash
dmri-preproc … --connectome --t1 T1w.nii.gz --cortex-source surface --freesurfer-dir freesurfer/sub-01
dmri-surfatlas run T1w.nii.gz -o out --atlas schaefer-400-7 --freesurfer freesurfer/sub-01 \
    --compare out/CONNECTOME/T1/T1w_atlas-schaefer-400-7.nii.gz     # against the MNI-warped version
dmri-surfatlas check T1w.nii.gz freesurfer/sub-01 -o check           # TopoFit against FreeSurfer, same T1
```

Checked on AOMIC-PIOP2 sub-0001 with the FreeSurfer outputs published on OpenNeuro:
* **Transfer:** the sphere transfer of fsaverage's Desikan-Killiany labels agrees with
  FreeSurfer's own labels on 94% of vertices.
* **Ribbon:** Dice 0.972 against FreeSurfer's `ribbon.mgz`, and 0.994 for the region inside
  the white surface.
* **Against the MNI-warped Schaefer-100:** median parcel Dice 0.61; where both label a voxel,
  75% agree. The two methods differ, as expected.
* **Cost:** the surface route adds about 50 s, plus 6–7 s per atlas.
* **Fit check:** the surfaces must come from this T1. If less than 90% of their ribbon falls
  inside the T1's brain, the volume route is used and the log says why.

TopoFit has not been compared with FreeSurfer here (its models could not be downloaded in the
test environment); `dmri-surfatlas check` does that on your computer. For scale: surfaces
displaced by 0.3 mm give a ribbon Dice of 0.93 and a parcel Dice of 0.91.

**Data sources** (downloaded on first use, not redistributed):
* Schaefer fsaverage annotations from the CBIG repository (MIT).
* FreeSurfer's fsaverage sphere (FreeSurfer licence), from the AOMIC-PIOP2 FreeSurfer outputs
  on OpenNeuro.

### The subject's own parcellation from the T1, without FreeSurfer (`dk-t1`, `--cortex-source t1`)

**BrainChop** (Plis lab) segments a T1 into FreeSurfer's aparc+aseg label set with its MindSnap-104
network. That set has:
* the 68 Desikan-Killiany cortical regions;
* 16 subcortical structures;
* white matter, ventricles and the brain stem;
* 5 corpus-callosum segments.

BrainChop is installed with `pip install brainchop`: MIT licence, weights embedded, no ML
framework, and Metal on Apple Silicon (macOS 14+). It takes a few seconds on a GPU and
about 40 s on 2 CPU cores. Its authors report Desikan-Killiany Dice 0.72 on Mindboggle-101,
against 0.71 for SynthSeg `--parc`. dmriplat calls it as an external program; install it with
`dmri-models install brainchop`, the Models tab or the installer.

* **`dk-t1` atlas**: the subject's own 84-node Desikan-Killiany connectome parcellation, with
  the node set of MRtrix's `fs_default`. That is 68 cortical regions, plus thalamus, caudate,
  putamen, pallidum, hippocampus, amygdala and accumbens per side, plus left and right
  cerebellar cortex. Use it like any other atlas: `--connectome-atlases dk-t1,schaefer-400-7`.
  It needs `--t1`. Its subcortical structures also become the sub-cortical grey matter of
  the five-tissue image.
* **Functional atlases on the subject's anatomy** (`--cortex-source t1`, GUI option "Place
  functional atlases on the subject's own anatomical regions"):
  1. The same network segments the MNI template, so both spaces have identical
     Desikan-Killiany labels.
  2. From the template, dmriplat counts which functional parcels (Schaefer, Brainnetome,
     HCP-MMP…, also Tian and SUIT) occur in each anatomical region.
  3. In the subject, the atlas is warped as before.
  4. Every voxel of the subject's cortex, subcortex and cerebellum whose warped parcel does not
     occur in the subject's region there takes the nearest compatible parcel of that region.
     Voxels the warp left unlabelled are filled the same way.

  So parcels follow the subject's own gyri and sulci and stay in the right hemisphere and
  region, while within a region the warp still decides their layout.

  On PIOP2 sub-0001 with Schaefer-100 + Tian + SUIT: 86% of the voxels kept the warped parcel,
  3% moved to a compatible one and 11% were filled; all 143 parcels are present.

  `t1.json` reports these fractions per atlas. `auto` uses surfaces when available, and this
  route otherwise when BrainChop is installed.

### Parcellations

| cortex (`--atlases`, comma-separated) | nodes | notes |
|---|---|---|
| `schaefer-N-7`, `schaefer-N-17` (N = 100…1000) | N | Schaefer 2018, MIT |
| `brainnetome` | 246 | Fan 2016; includes 36 subcortical regions |
| `hcp-mmp` | 360 | Glasser 2016 multimodal parcellation (volumetric) |
| `hcpex` | 426 | HCP-MMP extended with 66 subcortical regions (Huang 2022) |
| `dkt` | 62 | Desikan-Killiany-Tourville |
| `julich` | 414 | Julich-Brain 3.1 cytoarchitectonic maps, incl. subcortical nuclei |
| `brodmann` | 78 | Pijnenburg 2021 |
| `cerebra` | ~88 | CerebrA (Mindboggle on ICBM 2009c), incl. subcortex |

Subcortex (`--subcortex`): `tian-s1` … `tian-s4`, `dkt-subcortical`, `thomas` (24 thalamic
nuclei), `atag` (basal ganglia, STN, SN, red nucleus), or `''`. Cerebellum (`--cerebellum`):
`suit` or `''`. Atlases with their own subcortical regions (Brainnetome, HCPex, Julich,
CerebrA) ignore `--subcortex`. Nodes are always ordered subcortex → cortex → cerebellum.
Files are downloaded on first use from their public sources; each keeps its own licence
(several are non-commercial; HCP-MMP follows the HCP open-access terms), listed in
`~/.dmriplat/models/atlases/NOTICE.txt`.

## Cerebellum (`dmri-cerebellum`, `--cerebellum`, workflow module `cerebellum`)

A dedicated module for the cerebellum. It needs a T1, and CSD for the tracts.

**Registration.** The whole-brain warp is least accurate in the cerebellum, so the
subject's cerebellum (BrainChop's cerebellar cortex and white matter) is cut out of the T1 and
registered on its own. It goes to the cerebellum-only MNI152NLin2009cSym template of the
DiedrichsenLab collection with FastWarp, starting from the whole-brain alignment, as SUIT does with
its own code (Diedrichsen 2006). Overlap with the template's cerebellum on ds001226 CON01 and CON03:
0.93 (Dice).

**Parcellations.** Atlases are pulled through that warp and fitted to the subject's own anatomy:
* cortical parcels only in the subject's cerebellar cortex;
* left and right parcels only on their own side;
* deep nuclei only in cerebellar white matter;
* unlabelled cortex filled from the nearest parcel of the same side.

| name | kind | regions | source |
|---|---|---|---|
| `lobules` | structural | 28 lobules (vermis separate) + dentate, interposed and fastigial nuclei | Diedrichsen et al. 2009, 2011 |
| `mdtb10` | functional (task) | 10 regions × L/R | King et al. 2019, multi-domain task battery |
| `buckner7`, `buckner17` | functional (rest) | 7 or 17 Yeo networks × L/R | Buckner et al. 2011 |
| `nettekoven32`, `nettekoven68` | functional (hierarchical) | motor, action, demand and socio-linguistic regions per side | Nettekoven et al. 2024 |

These atlases come from github.com/DiedrichsenLab/cerebellar_atlases (CC BY 4.0) and are
downloaded on first use. Atlases distributed only in FSL MNI space are brought to MNI2009cSym
with the collection's own deformation.

**Cerebellar tracts.** These are the 19 bundles of the multi-subject cerebellar tractography
atlas: Carrasco Guerrero, Vidal Barraza et al., *Brain Struct Funct* 231:176 (2026),
github.com/natividalb/cerebellar-tract-atlas. They comprise:
* the three peduncles (SCP, MCP, ICP);
* per side, the contralateral cerebello-thalamo-cortical, dentato-rubro-thalamo-cortical,
  fronto-, parieto- and occipito-ponto-cerebellar, cerebello-ponto-hypothalamic and dorsal
  spinocerebellar tracts;
* the periaqueductal-grey–cerebellar tract.

They are tracked AutoTrack-style:
1. Each atlas bundle is mapped into the subject.
2. Deterministic peak tracking with randomised parameters runs inside it.
3. Streamlines close to that bundle, and closer to it than to any other, are kept. Their
   profiles go to `cerebellar_profiles.tsv`.

The atlas itself was built from deterministic GQI tracking. Classifying a probabilistic
tractogram with the atlas's own distance (Guevara et al. 2012: d_NE = d_ME + NT, per-bundle
thresholds) is available as `cerebellum.classify` for whole-brain tractograms. On PIOP2 it
found too few long cerebro-cerebellar streamlines among 40,000 cerebellar-seeded ones (0–13
per bundle for CTC, DRTC, FPC and OPC). The atlas files are in FSL MNI mm in the AIMS
orientation; dmriplat converts them, and 99.6% of their points fall inside the template
brain. The repository states no licence, so the files are downloaded on first use and not
redistributed.

**Connectomes.** A probabilistic ACT tractogram seeded in the cerebellar white matter, brain
stem and ventral diencephalon (default 100,000 streamlines) gives cerebellar parcels ×
cerebral parcels from the T1 route (a Schaefer 7-network atlas when present, otherwise
dk-t1). The connectome is computed in total and per pathway. Each streamline's pathway is the
peduncle it runs through (the atlas peduncle cores mapped to the subject):
* efferent: SCP;
* afferent cortico-ponto-cerebellar: MCP;
* spinal/brainstem: ICP.

**Network check.** With `buckner7` and a Schaefer-7 atlas, `connectome.json` reports how much
of each cerebellar network's streamlines reach the contralateral Yeo network of the same name,
against chance. Buckner et al. defined each cerebellar network by exactly that functional
coupling.

**Outputs** (`CEREBELLUM/`):
* `T1w_cerebellum-<atlas>[_space-dwi].nii.gz` and `cerebellum-<atlas>_nodes.tsv` (with volumes);
* `cerebellar_tractogram_*.tck`, `bundles/<bundle>.tck` and `_density.nii.gz`;
* `cerebellar_bundles.tsv` (counts, length, volume, mean FA/MD…) and `cerebellar_profiles.tsv`;
* `connectome_<atlas>+<cerebral>/` and figures;
* QA report pages.

**Limits.**
* The tract atlas was built from deterministic GQI on HCP data. Its own evaluation found the
  DRTC and CPH hardest to segment automatically (Dice near 0 in several configurations) and
  the PAG, peduncles and SPNC the most reliable.
* Acquisitions that stop above the medulla (PIOP2: 120 mm field of view) truncate the ICP,
  SPNC and the inferior lobules.
* Cerebro-cerebellar loops are polysynaptic. Streamlines trace the white-matter routes between
  the end regions, not synaptic connections.

## Microstructure (`dmri-micro`)

```bash
dmri-micro out/PREPROCESSED/dwi_preproc.nii.gz -o out/MICRO --mask out/TENSOR/dwi_preproc_mask.nii.gz
dmri-preproc dwi.nii.gz --reverse rev.nii.gz -o out/ --micro all      # or --micro dti,dki,fwdti,noddi
```

| Model | Maps | Needs | Method |
|---|---|---|---|
| DTI | FA, MD, AD, RD | ≥ 6 directions; b ≤ 1500 (lowest shell if none) | weighted log-linear (Veraart 2013) |
| DKI | MK, AK, RK, MKT, KFA | ≥ 2 shells, max b ≥ 1500 (b ≤ 3000 used) | weighted log-linear (Jensen 2005, Tabesh 2011); MKT (Hansen 2013), KFA (Glenn 2015); impossible voxels repaired (see below); K clipped to [0, 3] |
| Free-water DTI | FW_F, FW_FA, FW_MD (FW_MD multi-shell only) | any shell ≤ 2000 | multi-shell: grid over f with a tensor fit per f, refined (Hoy 2014); single-shell: **experimental**, Pasternak 2009-style spatial regularisation anchored to a tissue-MD prior. FW-corrected maps are empty (NaN) where f > 0.9 |
| NODDI | NDI (ICVF), ODI, FISO | ≥ 2 shells | Watson model (Zhang 2012), d∥ 1.7, d_iso 3.0 µm²/ms; μ from DTI, exhaustive search over (ODI, NDI) with closed-form FISO, then a local refinement (AMICO-like speed) |

Requested models the acquisition cannot support are skipped and the reason is written to
`<stem>_micro.json` (which also lists white-matter and low-FA-tissue medians of every map),
shown in the QA report and in the GUI.

**Repair of impossible kurtosis.** Kurtosis is positive in tissue. It comes out negative when noise,
Gibbs ringing or motion makes the b = 0 signal too low. A voxel is called impossible when its mean
kurtosis, before clipping, is negative, or when the apparent kurtosis is negative in more than 10 % of
directions. Only in these voxels the b = 0 signal is raised to half-way between the value that gives
zero and the value that gives the highest mean kurtosis (the MK-Curve of Zhang et al., NeuroImage
2019;196:68-80), and the model is fitted again. A voxel whose curve does not show both points, or
whose new fit is still not plausible, is left as it was and clipped. No smoothing.

* The code is written from the paper; the authors' program was not used and not compared.
* The published rule corrects every voxel whose b = 0 signal is below that half-way value. On ds001226 CON01 this
  also changes 14.5 % of healthy voxels (by about +0.06), so dmriplat uses the stricter rule.
* Test with a known answer: in 6000 healthy voxels per person (CON01, CON03) the b = 0 signal was
  lowered on purpose. Median error of MK in the repaired voxels, before → after: 0.29–0.31 → 0.08 (10 % lower), 0.51–0.53 → 0.07
  (20 % lower). AK, RK, MKT and KFA improve too. With only 5 % there is no gain (0.15–0.19 → the same),
  but few voxels are then called impossible (about 1 %).
* Averages change: MK in white matter +1.6 %, cortex +3 %, deep grey matter +4 to +8 %; KFA falls by 2 to 10 %. Use the same setting
  for every scan of a study. Tested on two healthy adults and one protocol only.
* Off: `--no-dki-repair`, or `dki_repair = false` for the `micro` module.

Validation:

* **DKI** recovers the tensors of a signal generated by the model exactly (1e-9), and on CON03
  agrees with DIPY's WLS DKI: median |difference| 0.001 for MK, AK, RK and KFA (r 0.95–0.99, the
  rest from voxel-wise weighting details). With two isotropic Gaussian pools (true K 0.75) it
  gives 0.737 / 0.609 / 0.535 for b ≤ 500 / 2000 / 3000 — the known b² truncation bias of DKI,
  identical to DIPY's values.
* **Free water (multi-shell)**: f within 0.04 and tissue FA within 0.06 on simulations (SNR 60,
  f 0–0.7); on CON03 r = 1.000 (f), 0.9996 (FA), 0.996 (MD) against DIPY's `FreeWaterTensorModel`
  wherever f < 0.7 (84 % of the brain); in near-pure CSF the tissue tensor is undefined (DIPY returns
  MD up to 0.31 mm²/s there, this implementation stays bounded).
* **Free water (single shell)** is ill-posed per voxel: on a phantom it tracks the true fraction
  (r ≥ 0.99) with a bias of +0.02 to −0.07 depending on how the tissue differs from the prior; on
  CON03 reduced to b0 + b1200 (30 directions) it correlates r 0.72 with the multi-shell estimate and
  gives lower white-matter values (0.06 vs 0.24). Use it for group comparisons within one protocol.
* **NODDI** recovers NDI within 0.05, ODI within 0.04 and FISO within 0.05 at SNR 100 for four
  parameter sets (b 700/1200/2800); the Watson tables reproduce the isotropic-stick closed form. On
  CON03: white matter NDI 0.63, ODI 0.19, FISO 0.12; low-FA tissue NDI 0.37, ODI 0.52 — within
  published ranges. Whole brain (79 k voxels, 2 cores): 3 min; DKI and free water 16 s each.
* **CSF handling.** Ventricular CSF often diffuses faster than the model's 3.0 µm²/ms (CON03:
  3.7 µm²/ms) and reaches the noise floor at high b. Free water: the tissue tensor must diffuse
  slower than 0.9 × d_iso, and a voxel whose plain tensor already exceeds that is free water
  (f = 1). Without this rule CON03's ventricles came out as f ≈ 0. NODDI: where FISO ≥ 0.99 the
  tissue compartment has no weight, so NDI and ODI are undefined and are reported as 0.

### Single-shell data

Tested on public single-shell data from OpenNeuro (see Verification): UCLA CNP ds000030
(b = 1000, 64 directions, no reverse scan) and MPI LEMON ds000221 (b = 1000, 60 directions, 7/8
partial Fourier, spin-echo fieldmap pair), plus CON03 of ds001226 reduced to b0 + b1200 (30
directions) to compare with the same subject's multi-shell result.

Without a reverse phase-encoded scan the T1 would drive the Synb0 route; if its models are not
installed the pipeline continues **without** distortion correction, says so in the log and on
the QA report's first page, and still uses the T1 for the connectome.

Nothing to set: the pipeline reads the shells. With one non-zero b-value, CSD uses two tissues
(WM + CSF: a single shell plus b = 0 cannot separate three), GQI and tracking are unchanged,
TractSeg and the connectome run on the two-tissue FODs, the tensor falls back to the lowest shell
if none is ≤ 1500, and DKI and NODDI are skipped with a reason.

Free-water DTI on one shell gives FW_F and FW_FA (experimental) but **no FW-corrected MD**. With a
single b-value the tissue diffusivity cannot be told apart from the free-water fraction, so
the fit keeps it at its prior. On AOMIC-PIOP2 the FW-corrected MD was 0.656 × 10⁻³ mm²/s in
white and grey matter alike: a flat map that looks plausible but carries no tissue
information (Golub, Neto Henriques & Gouveia, MRM 2021). Until 0.16.0 that map was written.

## Graphical interface (`dmri-gui`)

```bash
dmri-gui --workspace ~/dmri_ws --open        # http://127.0.0.1:8765/
```

The GUI is a small local web server (Python standard library) plus one HTML page; the
viewer is [NiiVue](https://github.com/niivue/niivue) (BSD-2), downloaded once into
`~/.dmriplat/models/gui/` (or loaded from a CDN if that is not possible). No other
dependencies. Tabs:

| Tab | What it does |
|---|---|
| Overview | inputs, import findings, step timings, key numbers of the selected subject |
| Run pipeline | every `dmri-preproc` option (denoise, de-ring, bias, eddy model, CSD/GQI, tracking, TractSeg, AutoTrack, connectome atlases and streamline count); queue one or many subjects |
| Jobs | queue, running step, live log, cancel |
| Viewer | FA/MD/QA/T1/… with any colour map; overlays: parcellation (node name under the cursor), TractSeg bundles, colour FA, CSD tissue map; tractograms (random subset for speed, seen through the volume in 3D, *Clip 3D* to cut it open); 3D connectome (nodes at parcel centroids, strongest edges) |
| Bundles | TractSeg volumes per model, AutoTrack summaries |
| Connectome | matrix heat map (weights, counts, lengths, FA, MD), graph measures incl. split-half reliability, hubs |
| Run | **Advice for this data** for the selected subject (what its acquisition supports and why) and *Apply recommended options* |
| QA report | the interactive HTML report (the PDF for older runs) |
| Tracts | one bundle across the study: every scan's profile, group averages with 95 % bands, left/right and asymmetry, mean course in 3D, figure export; see *Tract profiles across the study* |
| Export | everything for analysis in other software: maps in MNI space and CSV tables; see *Export for analysis* |
| Study | the whole cohort: counts (passed, need review, failed, not processed), scanners and protocols, participant data, measures across the cohort (click a dot to open that scan), review decisions, CSV export; see *Study workspace* |
| Models | status and installation of TractSeg / AutoTrack / atlases / T1 template / Synb0 |

*Add subject* has a file browser and *Autodetect*, for BIDS or non-BIDS folders: the DWI is
the series with a `.bval` and the most diffusion-weighted volumes; the reverse scan is chosen
from the sidecars (same phase-encoding axis, opposite sign; `IntendedFor` naming the DWI and
"dwi" in the name preferred — e.g. MPI LEMON's `fmap/…_acq-SEfmapDWI_dir-PA_epi`), falling back
to names (`PA`, `rev`, `blip`, `topup`) and b0-only series; the T1 is a `T1w`/MPRAGE/MP2RAGE
image. *Edit…* changes any field later (for example a wrong phase-encoding sidecar), and failed
jobs show a hint. The Study tab exports the cohort table and the analysis sample as CSV.

Jobs run one at a time as `python -m dmriplat.pipeline …` subprocesses, so the GUI can be
closed and reopened; the state is in `<workspace>/workspace.json` and the logs in
`<workspace>/jobs/`. The server listens on 127.0.0.1 only, serves files only from the
workspace and the subjects' folders, refuses foreign `Host` headers and non-JSON POSTs
(protection against other web pages driving it). `--host 0.0.0.0` exposes it to the
network **without authentication** — use an SSH tunnel instead
(`ssh -L 8765:127.0.0.1:8765 server`).

## Study workspace: cohort QA and participant data (`dmri-cohort`, Study tab)

For a study rather than one scan: which scans can be analysed, which need a look, and why.

**Automatic status of each scan** (from the files the pipeline wrote; nothing is recomputed):

| status | meaning |
|---|---|
| pass | processed; no QA check failed and nothing unusual for the cohort |
| review | processed, but a check of the QA report failed (its thresholds: motion < 3 mm / 3°, dropouts < 2 % of slices, b0 agreement > 0.9, SNR > 15, brain mask 700–2500 ml, tensor residual < 0.08, …) **or** a measure is unusual for the cohort |
| failed | the last run failed or was interrupted and there is no result |
| not processed | never run (or queued / running) |

*Unusual for the cohort*: more than 3.5 robust standard deviations (median ± 1.4826 × median
absolute deviation) from the scans with the same protocol (shells, voxel size, scanner), when
there are at least 8 of them; only the suspicious side counts (high motion, low SNR; both sides
for FA, MD and brain volume). Measures: maximum translation, mean framewise displacement, slice
dropouts, SNR (b0), b0 agreement after distortion correction, brain-mask volume, tensor residual,
FA and white-matter MD. Each flag says why, e.g. "FA median (brain): 0.378, unusual for the
cohort (−6.6 robust SD)". From 0.27 the QA report also writes its checks to `qa_checks.json`;
for scans processed earlier, the checks that can be redone from the step reports are used.

**Review decisions** — accept, review, exclude, reprocess — with a note and the reviewer's name.
A decision never changes the automatic status; earlier decisions stay in the history
(`workspace.json`, key `review`), so the final sample can be traced. **Analysis sample**:
processed scans that a reviewer accepted, or that passed and were not excluded, sent back for
review or marked for reprocessing.

**Participant data**: a CSV or TSV (BIDS `participants.tsv`, a spreadsheet export) with one row
per participant or per session. The ID column is found by name (`participant_id`, `subject`,
`id`, …; first column otherwise) and matched with or without `sub-` and case; a session column
(`session_id`, `session`, `visit`, …) matches `ses-` labels. Reported, not hidden: scans without a
row, rows without a scan, duplicate rows (the first is used) and matches made by number only
(`sub-007` ↔ `7`), to check. The columns then appear in the table, colour the cohort plots
(e.g. by group or site) and go into the exports.

```bash
dmri-cohort summary ~/dmriplat_workspace                      # counts, protocols, what to look at
dmri-cohort metadata ~/dmriplat_workspace participants.tsv    # import and match a participant table
dmri-cohort review ~/dmriplat_workspace sub-07 exclude --note "motion in the b2800 shell" --reviewer AA
dmri-cohort export ~/dmriplat_workspace cohort.csv            # every scan, measures, metadata, decisions
dmri-cohort export ~/dmriplat_workspace sample.csv --sample   # the analysis sample only
```

The **Study** tab shows the same: counts (click one to filter the table), scanners and
protocols, the participant-table import with its matching report, one strip per measure with a
dot per scan (click a dot to open that scan's QA report; red ring = unusual for the cohort;
colour by any participant column), and the table of scans with their reasons, decisions and
notes. The former Group table (every measure per subject, incl. microstructure and connectome
columns) is under *All measures per subject*. For analysis in other software, see *Export for analysis* (Export tab).

## Export for analysis (`dmri-export`, Export tab)

dmriplat does not run group statistics; it hands the study over to the software researchers
already use (R, Python, SPSS, JASP, Excel; FSL randomise, SPM, nilearn), as one folder
(`workspace/export/` by default) with a README explaining every file. The scans are the
analysis sample of the Study tab, or every processed scan not excluded.

**Maps in MNI space** (scans processed with a T1): every scalar map (DTI FA, MD, AD, RD and the
`dmri-micro` maps: DKI, free water, NODDI…), the brain mask and the bias-corrected T1, on one
grid in the space of dmriplat's T1 template (ICBM152 2009b nonlinear asymmetric,
`MNI152NLin2009bAsym`), 2 mm (default) or 1 mm, integer MNI coordinates. Each map goes from its
diffusion grid to MNI in a single trilinear interpolation through the transforms computed when
the scan was processed: the nonlinear T1 → template warp (FastWarp) and the rigid
T1 → diffusion registration. Values outside the brain mask are 0; the NIfTI header is marked
MNI (sform/qform code 4). Files are named in the BIDS derivatives style:

```
export/sub-01/ses-pre/dwi/sub-01_ses-pre_space-MNI152NLin2009bAsym_res-2_param-FA_dwimap.nii.gz
                          …_desc-brain_mask.nii.gz   …_T1w.nii.gz
export/group/space-MNI152NLin2009bAsym_res-2_param-FA_desc-mean_dwimap.nii.gz   (and desc-sd)
             space-…_desc-coverage_mask.nii.gz       (fraction of scans with brain in each voxel)
             space-…_desc-template_T1w.nii.gz        (the template T1, as an underlay)
```

**Alignment checks.** For every scan, `figures/<scan>_…_alignment.png` shows two rows: the T1
in MNI with the template's white matter outlined (the T1 → MNI warp) and the FA with the scan's
own T1 white matter outlined (the T1 → diffusion registration; residual distortion of the
diffusion data shows here, along the phase-encoding direction). The same checks as numbers in
`scans.csv`: `fa_t1_wm_correlation` (FA against the scan's own T1 white-matter probability,
inside the eroded brain mask) and `fa_group_correlation` (FA against the mean FA of the other
scans, inside the brain of ≥ 90 % of scans). A scan clearly below the others (robust z < −3.5;
for the group correlation also below 0.7) is flagged in the note column and in the Export tab.
On ds001226 CON01, whose distortion correction was weak (no reverse phase-encoded scan), the FA
fits its T1 white matter best after a 2 mm shift along the phase-encoding axis (correlation
0.647 vs 0.629 unshifted): below one diffusion voxel (2.5 mm), and visible in its figure.

Scans without a T1 get tables only (their maps are not warped through a
different template, which would mix two MNI spaces in one analysis).

**Tables** (`export/tables/`):

| file | contents |
|---|---|
| `measures.csv` | one row per scan: scan, participant, session, the participant-table columns, then every scalar measure: whole-brain FA and MD, white-matter medians of the microstructure maps, the mean of each bundle × metric (TractSeg, AutoTrack), connectome graph measures, cerebellar tracts, quality (motion, dropouts, SNR) |
| `measures_dictionary.csv` | each column of `measures.csv`: family, description, number of scans with a value |
| `tract_profiles.csv` | bundle profiles node by node (long: scan, source, bundle, metric, node, value, streamlines) |
| `regions.csv` | mean and median of each map in each region of each atlas the scan has (cortical/subcortical parcellations, cerebellar atlases), read in the scan's own space at every atlas voxel on its T1 grid, inside the diffusion brain mask; with the region's volume and the fraction covered by the mask |
| `nodal_measures.csv` | graph measures of each connectome node |
| `scans.csv` | per scan: status, review decision, whether maps were exported (and why not), T1 → template correlation, FA fit to its own T1 white matter and to the group, alignment figure, flags |
| `connectomes/*.csv` | one file per connectome matrix (atlas × weight: count, SIFT2, mean FA…), region names as row and column headers |

Column names use only letters, digits and `_` (accepted by SPSS, R, pandas); empty cells mean
not available. Long tables are pivoted in the analysis software (R `tidyr::pivot_wider`,
pandas `pivot_table`, SPSS *Restructure*).

```bash
dmri-export ~/dmriplat_workspace                          # analysis sample, maps (2 mm) and tables
dmri-export ~/dmriplat_workspace --res 1 --maps FA MD NODDI_NDI
dmri-export ~/dmriplat_workspace --no-maps --sample processed
```

**Validation.** Tests build scans whose maps are linear functions of position (which trilinear
interpolation reproduces exactly) with known template → T1 → diffusion transforms (affine,
displacement, oblique rotated diffusion grid): the exported MNI values equal the analytic values
to 2 × 10⁻⁵; group mean and SD equal those of the exported maps; region means and medians equal
the analytic values over each region. On ds001226 sub-CON01 (2.5 mm oblique DWI, T1), the
subject's warped white matter overlaps the template's (Dice 0.84) and its FA fits its own T1
white matter to within about 2 mm (above).

## Registration (`dmriplat.register`)

`register(fixed, fixed_affine, moving, moving_affine, dof=6|9|12, metric=nmi|correlation_ratio)`
returns a world → world transform; `resample(...)` applies it on any grid. Coarse-to-fine
(Gaussian smoothing, random sampling), Powell optimisation over mm and degrees, starting
from the header coordinates unless centre-of-mass alignment scores clearly better.
Recovers known transforms to 0.1–0.35 mm at the corners of a brain-sized box, across
grids of different orientation and voxel size and with inverted contrast.

## GPU acceleration (Apple Metal / NVIDIA CUDA)

PyTorch is optional (`pip install -e ".[gpu]"`; the macOS installer adds it on Apple
Silicon). When it is present, the data-parallel steps run on the GPU and everything else
stays on the CPU exactly as before.

| Step | On the GPU | Agreement with the CPU (NumPy) code |
|---|---|---|
| Gibbs de-ringing | sub-voxel shift search, batched FFTs | 99.9 % of voxels within 5.5 × 10⁻⁶ (CON03); the rest pick the neighbouring shift on a float32 near-tie |
| Eddy / motion | all volumes registered together (batched Levenberg–Marquardt, analytic Jacobians), batched trilinear resampling | CON03: motion within 0.07 mm / 0.05°, corrected images r ≥ 0.999, same residual RMS per iteration |
| NODDI | grid search + refinement for all voxels at once | CON03 tissue voxels (FISO < 0.9): 99.99 % identical, max difference 0.017 |
| ACT probabilistic tracking | thousands of streamlines stepped in parallel | statistically equivalent (random sampling); ACT phantom test passes |
| TractSeg | the U-Net in PyTorch (weights read from the ONNX file) | max difference 1.8 × 10⁻⁷ |
| Synb0 / other ONNX networks | ONNX Runtime with Core ML (float32, CPU + GPU) or CUDA | falls back to the CPU if the provider cannot load the model |

Stays on the CPU, on purpose:

* **CSD** — the exact non-negative least-squares fit. Two GPU solvers were tried (ADMM and a
  primal–dual active set); ADMM left a ~4 % error in the isotropic compartments and the active
  set method degenerates where the WM FOD is zero (grey matter, CSF). CSD uses all CPU cores.
* **MP-PCA denoising** — needs eigendecompositions, which Apple GPUs do not provide.
* Small steps (tensor, DKI, free water, SIFT2) — already seconds to a few minutes.

Choose the device with `--device` on `dmri-preproc`, `dmri-connectome` and `dmri-micro`, the
`DMRIPLAT_DEVICE` environment variable, or the "Use the GPU" switch in the GUI:

| Value | Meaning |
|---|---|
| `auto` (default) | Apple GPU (Metal) or NVIDIA GPU if present and a self-check passes, otherwise the CPU |
| `mps`, `cuda` | that GPU (error if unavailable) |
| `cpu` | the NumPy/SciPy reference code |
| `torch-cpu` | the PyTorch code on the CPU — for testing the GPU code without a GPU |

`pipeline.json` records which device was used (`compute_device`).

**Checking the GPU.** `dmri-gpu-check` (also run by the installer) runs each GPU step on small
synthetic data on the real device and compares it with the CPU code. Checking only that PyTorch
sees the GPU is not enough: 0.12.2 passed that check, but its eddy step converted a GPU tensor
to float64, which Apple GPUs do not support, and the first real subject crashed. Since 0.12.3:

* a GPU step that fails falls back to the CPU for that step, with a warning, instead of
  stopping the pipeline;
* the test suite runs all GPU code under the Apple GPU's float32-only rule, so a float64 tensor
  anywhere in it fails the tests here as it would on a Mac;
* `PYTORCH_ENABLE_MPS_FALLBACK` is set before PyTorch is imported (it had been set too late to
  have any effect), so operations Metal lacks run on the CPU.

Reference CPU times (NumPy, 2 cores, OpenNeuro CON03, 3 shells, 2 mm): denoising 68 s,
de-ringing 4 min, eddy 10 min, CSD 9 min, microstructure 3 min (mostly NODDI), TractSeg
5 min, connectome with T1 19 min (ACT tracking 17 min of it). The GPU timings could not be
measured here (no GPU in the build machine): run `dmri-preproc` once with `--device cpu`
and once with `--device auto` on your Mac to compare.

## DICOM files from the scanner (`dmri-dicom`)

In the app: **+ Add → Folder → Auto-detect files**. If the folder holds DICOM files, they are converted and the
fields are filled. Check the choice, then **Save**. From the command line:

```bash
dmri-dicom /path/to/DICOM -o converted/sub-01
```

The conversion is made by [dcm2niix](https://github.com/rordenlab/dcm2niix) (Li et al. 2016), run as a separate
program and installed with dmriplat. dmriplat then chooses, for each exam (one visit of one person):

* **diffusion**: the original series with the most directions (at least 6). ADC, FA and trace images are ignored.
* **reverse scan**: a similar EPI with the opposite phase encoding.
* **T1**: a 3D T1; one without contrast agent and with the smallest voxels first.
* **field map**: a phase difference with its two echo times, only when there is no reverse scan.

Everything it found and chose is listed in the app and in `dicom_import.json`; the other image series are kept
in `other/`, so you can choose another file yourself.

* **The DICOM files are only read.** The copy is written to `dicom/<subject>` in the workspace. An earlier import is
  never overwritten.
* **Phase encoding.** Some scanners (Philips, UIH) give only the axis, not AP or PA. dmriplat then reads AP or PA
  from the series name and says so. Without it, enter the direction yourself.
* **Several series.** Shells saved as separate series are not joined: only the largest one is used, with a note.
* **Personal data.** Names, IDs, dates, scan times, hospital and scanner numbers are not copied. **This is not full
  anonymisation**: a T1 shows the face, and series names are kept. Follow your hospital's rules before you share files.
* **Limits.** Zipped folders must be unzipped first.

Tested with the public dcm2niix test scans of Siemens (XA30), GE, Philips and UIH scanners: all 21 converted
images, with their gradient files, were identical to dcm2niix's own output.

### Save as a BIDS dataset

[BIDS](https://bids.neuroimaging.io) is a standard for the names and folders of scans. dmriplat does not need it, but
other programs (QSIPrep, micapipe) and OpenNeuro do. In the app: **Overview → Save as BIDS…**, or tick the box in
**+ Add**. It works for DICOM and for NIfTI scans. From the command line:

```bash
dmri-dicom /path/to/DICOM -o converted/sub-01 --bids my_study --subject 01 --session 01
```

| Scan | Name in the dataset |
|---|---|
| diffusion | `dwi/sub-01_dir-AP_dwi` with `.bval`, `.bvec`, `.json` |
| reverse scan with b = 0 images only | `fmap/sub-01_dir-PA_epi`, with `IntendedFor` |
| reverse scan with diffusion directions | `dwi/sub-01_dir-PA_dwi` |
| field map | `fmap/sub-01_phasediff` and `_magnitude1` (or `_fieldmap` and `_magnitude`) |
| T1 | `anat/sub-01_T1w` |

* The first person creates the dataset (`dataset_description.json`, `README`, `participants.tsv`); choose the same folder
  for the next ones. A person or visit that is already there is never overwritten.
* The original scans are copied, not dmriplat's results. The image values do not change. Sidecars keep acquisition
  settings only: no names, dates, hospital or scanner numbers.
* **Before you share the data:** remove the face from the T1 (dmriplat does not do this), write the README and add the
  authors.
* Not included: fMRI and other scans, diffusion series that dmriplat did not choose, and age or sex.
* Checked with the official BIDS validator on four people (Siemens, UIH and Philips scans, with a reverse scan, a field map or neither): no errors. It gives warnings
  for missing details, such as authors, and hospital and scanner numbers, which are left out on purpose.

## Downloading open data (`dmri-fetch`)

```bash
dmri-fetch openneuro ds002790 --list                                   # subjects
dmri-fetch openneuro ds002790 -o data --subjects 0001,0002 --datatypes anat,dwi,fmap
dmri-fetch fdh ds002790 --list                                         # Fiber Data Hub files
dmri-fetch fdh ds002790 -o data --subjects 0001                        # .sz → NIfTI + bval/bvec
dmri-fetch convert sub-0001_dwi.sz                                     # a file you already have (.sz/.src.gz/.fz/.fib.gz)
```

* **OpenNeuro.** Files come from the public S3 bucket. Only the chosen subjects and datatypes
  are downloaded, plus the top-level BIDS files that sidecars inherit from. Re-running skips
  finished files.
* **Fiber Data Hub** (brain.labsolver.org). Files are GitHub release assets; the hub's index
  is downloaded once to `~/.dmriplat/fdh_index.tsv`, so no GitHub account or API is needed.
  `.sz` files (DSI Studio's DWI + b-table, usually already eddy-corrected; the methods text is
  kept in the `.json`) become NIfTI in DSI Studio's LPS voxel order with FSL bvecs. On
  AOMIC-PIOP2 sub-0001 the converted gradients matched the raw OpenNeuro ones in world space
  (|cos| ≥ 0.9994), and the gradient check found no flip. `.fz` files give one NIfTI per
  scalar map.
* In the GUI: **+ Add → Or download open data** downloads and adds the subjects.

Fiber Data Hub data are already preprocessed; run them with
`dmri-workflow run already-preprocessed sub-0001_dwi.nii.gz -o out/sub-0001`.

## Choosing your own pipeline: modules and workflows (`dmri-workflow`)

Every processing step is a **module** with declared inputs, outputs and typed parameters. A
**workflow** is an ordered list of modules; you pick which ones run and with which settings.
`dmri-workflow` checks the whole workflow against the subject's files before anything runs
(unknown modules, invalid parameters, missing inputs, a preprocessing step after the data were
finalised) and reports every problem at once.

```bash
dmri-workflow modules                       # every module, its inputs, outputs and parameters
dmri-workflow presets                       # standard, full, single-shell, connectome, already-preprocessed, quick-qa
dmri-workflow new full -o my.toml           # start from a preset; every parameter written out and commented
dmri-workflow check my.toml sub-01_dwi.nii.gz --t1 sub-01_T1w.nii.gz
dmri-workflow run my.toml sub-01_dwi.nii.gz -o out/sub-01 --t1 sub-01_T1w.nii.gz
dmri-workflow run full sub-01_dwi.nii.gz -o out/sub-01 --set track.streamlines=50000 --set eddy.model=quadratic
```

A workflow file (TOML; JSON also accepted):

```toml
[workflow]
name = "my-study"

[[step]]
module = "denoise.mppca"

[[step]]
module = "distortion.fieldmap"      # or distortion.reverse, distortion.synb0, distortion.t1, distortion.auto

[[step]]
module = "eddy"
model = "quadratic"

[[step]]
module = "gibbs.subvoxel"
enabled = false                     # keep the step in the file, switched off

[[step]]
module = "odf.gqi"

[[step]]
module = "track.deterministic"
source = "gqi"
streamlines = 200000
```

`import`, `finalize` (write the preprocessed series) and `tensor` are added where needed.
Re-running the same command **resumes**: a step runs again only when its parameters or the
content of its inputs changed, and the change propagates to later steps (`--restart` runs
everything). In the GUI, *Run pipeline → Workflow (choose modules)* gives the same editor:
pick a module per step, edit parameters, reorder, *Check* against the selected subject and
*Save* for reuse; `dmri-batch --workflow FILE|PRESET` runs a workflow over a whole study.

### Data that are already preprocessed

Use the `already-preprocessed` preset: it has no preprocessing modules, so the input is taken
as is (with its `.bval`/`.bvec`), and only the models, tractography, bundles and QA run:

```bash
dmri-workflow run already-preprocessed sub-01_dwi_preproc.nii.gz -o out/sub-01
```

### Analysis again without preprocessing again (skip preprocessing)

A scan that was processed once can be analysed again, with other or more analysis steps,
without repeating the preprocessing. In the GUI's Run tab tick **Skip preprocessing** (simple
options) or **Already preprocessed here** (guided mode), then choose the analysis steps. The job runs only the
analysis modules on the scan's own `PREPROCESSED/*_preproc.nii.gz` (with its `.bval`/`.bvec`),
writes into the same output folder, and keeps the earlier preprocessing records (motion,
outliers) in `pipeline.json`, so the QC tables still show them. A scan without a
`PREPROCESSED` folder fails with a message: process it once first. From the command line:

```bash
dmri-workflow run already-preprocessed out/sub-01/PREPROCESSED/sub-01_dwi_preproc.nii.gz -o out/sub-01
```

## Alignment to the MNI template (FastWarp)

Since 0.35.0 every nonlinear alignment to a template (T1, QA, cerebellum) is made by
[FastWarp](https://github.com/WyssCenter/fastwarp) (Wyss Center, Apache-2.0), which is installed
with dmriplat: rigid, affine and SyN, the methods of ANTs. It replaces dmriplat's own demons code,
which was removed.

**Why.** On ds001226 CON01 and CON03, brain structures were labelled independently (SynthSeg) on
the T1 and on the template. Mean overlap (Dice) of 12 structures after each alignment:

| | CON01 | CON03 |
|---|---|---|
| linear step only | 0.70 | 0.77 |
| demons (dmriplat ≤ 0.34) | 0.79 | 0.77 |
| **FastWarp (0.35)** | **0.88** | **0.87** |

Two healthy adults of one study: not a validation for children, older people or lesions.

**Speed.** FastWarp uses the graphics card (Metal, Vulkan or DirectX 12) when there is a usable
one; its authors report about 2 s per registration on a large NVIDIA card. Without one it runs on
the processor: about 5 minutes for the two passes on 2 cores, with up to about 4 GB of memory.
When memory is short, a coarser grid (1.5 or 2 mm) is used and the log says so.

**Checks.** `t1.json` and the QA report give the match before and after the nonlinear step
(`alignment_check`): with BrainChop, the overlap of brain structures; otherwise the image
correlation. A warning appears when the nonlinear step did not help, when the match is poor, or
when the warp folds. If the first start fails, a second one from Greedy or dmriplat's own affine
code is tried, and the better result is kept.

**Settings.** With "Use the GPU" off in the app (`--device cpu`), FastWarp uses the processor.
`FASTWARP_ENGINE=cpu` or `gpu` overrides this.

**Scans processed before 0.35.0** keep their old warp, and it can still be read. Do not mix the two
in one group analysis in MNI space: process all scans again with one version.

## Faster T1 → DWI alignment (optional, Greedy)

When `picsl_greedy` is installed (the installer adds it; or `dmri-models install greedy`), Greedy
(Yushkevich et al., Apache-2.0) also computes the rigid T1 → DWI alignment.
`DMRIPLAT_REGISTRATION=native` switches it off.

T1 → DWI (0.20.0): Greedy's rigid result depends on where it starts. On ds001226 CON01 it
landed 4–12 mm off, and 36 Schaefer nodes then fell outside the diffusion mask. Both Greedy
and dmriplat's own registration now run, and the one whose result matches the T1 better
inside the brain (NMI) is kept: on CON01 NMI was 1.021 for dmriplat's own registration and
1.009 for Greedy. `t1.json` lists both candidates. This costs the native registration's
≈ 30 s.

## Fibre clusters and superficial white matter (`dmri-clusters`, `--clusters`, workflow module `bundles.clusters`)

TractCloud (Xue et al., MICCAI 2023) names every streamline of a whole-brain tractogram. It compares
the streamline with its 20 nearest neighbours and with a sample of the whole brain, and finds its
cluster in the ORG atlas (Zhang et al. 2018: 800 clusters, curated into 42 tracts). Eight of the 42
are **superficial white matter** (`Sup-F`, `Sup-FP`, `Sup-O`, `Sup-OT`, `Sup-P`, `Sup-PO`, `Sup-PT`,
`Sup-T`): short fibres just under the cortex that join nearby gyri, which TractSeg and AutoTrack do
not have. The brain does not have to be aligned to a template.

* Install once: Models tab → tractcloud, or `dmri-models install tractcloud` (8 MB, checked by
  SHA-256). No PyTorch and no graphics card are needed.
* Use: tick "Fibre clusters" in Run, or the goal "Sort all fibres, with superficial white matter" in
  Guided mode; for a finished scan: `dmri-clusters out/sub-01`. About one to two minutes for 100,000
  streamlines on two processor cores.
* Input: the connectome's tractogram when there is one (anatomically constrained), otherwise the
  whole-brain deterministic one (50,000 streamlines are tracked if you ask for none).
* Output `FIBRE_CLUSTERS/`: `tracts.tsv` (streamlines, mean length, volume, and the average of every
  TENSOR and MICRO map, per tract and side), `tracts/*.tck`, `streamlines.tsv.gz` (tract and atlas
  cluster 1–800 of every streamline, in the order of the tractogram), `clusters.png`, `clusters.json`.
  The Bundles tab shows the tracts in 3D; the averages are in the exported tables (family "fibre
  clusters").

**How it is run.** The original weights, in NumPy. The first layers take the largest value over the
neighbours, so each streamline is multiplied by the weights once instead of once per pair: the same
result with much less work (checked against the original PyTorch network: same class for all 500
streamlines compared). Different from TractCloud's command-line tool:

* The whole-brain sample has 500 streamlines, as in training; the tool uses 80. On the authors' own
  test streamlines (one person, 10,000 streamlines), tract accuracy was 0.92 with 500 and 0.86 with 80.
* The scores of three random samples are added. Over eight test people, tract accuracy was 0.92; on
  CON01 two different random seeds gave the same tract to 95 % of the streamlines. The seed is fixed,
  so a repeated run gives the same result.
* Streamlines shorter than 40 mm are left out: the atlas has almost none, so their names would be guesses.
* Tracts are split into left and right at the brain's own mid-plane, found by aligning the FA map to
  its mirror image (within 0.6 mm (SD) of the MNI mid-plane on CON01 and CON03). A one-sided tract's
  streamline that crosses the middle is left out.

**Checked** on ds001226 CON01 and CON03 against TractSeg, which was made independently: of the points of
a tract's streamlines, 90 % / 89 % (mean over 40 tract sides) lay in the matching TractSeg bundle
(widened by one voxel), against 12–13 % for any streamline. With deterministic tracking: 92 % / 94 %.
There is no such reference for the names of the superficial tracts: they were only looked at.

**Limits.**

* Superficial fibres **shorter than 40 mm are missing**, and those are many: 42–45 % of the
  streamlines of the two connectome tractograms. This is not a complete map of the U-fibres.
* **Use one tracking method for a whole study.** Deterministic tracking found far fewer superficial
  streamlines (5–6 % of the tractogram, against 12–13 % with the connectome's tracking) and gave tract FA averages 0.06–0.07 higher.
* **Projection tracts are the least certain.** TrackAttacks sorts fibres by anatomical rules, without a
  network. In MNI space it agreed with 96–97 % of the association, 98–99 % of the superficial and
  100 % of the commissural streamlines of CON01 and CON03, but only with 69–73 % of the projection
  ones: most of the others have both ends in the cortex (mainly `SF`, `SP`, `TP`, `TT`).
* Compare averages, not streamline counts: counts depend on the tracking. A tract with fewer than 10
  streamlines gets no average (often EC, EmC, CR-P and CPC).
* The names follow the ORG atlas and differ from TractSeg in places (`CC3` here covers part of
  TractSeg's `CC_4`; `CB` is the cingulum, `IOFF` the inferior fronto-occipital fasciculus).
* The model was trained on healthy young adults; tumours and large lesions were not tested here.
* 3D Slicer licence: research use, not clinical use.

## Add-ons: use other programs as steps (`dmri-addons`)

An add-on connects another program to dmriplat: a tool from GitHub, a Python package, or a program that is already on
your computer. You write one small file, `addon.toml`; you do not change dmriplat, and the program is not changed either.

What you get: the program is a step in *Run pipeline → Workflow* and a button in *Models → Add-ons*; its maps, labels
and streamlines are in the Viewer; its maps and tables are in the export; and its name, version and reference are in the Methods text.

**Use one**

1. *Models → Add-ons*: type a folder, or an address such as
   `https://github.com/mohammadhadiaarabi/dmriplat/tree/main/examples/addons/dipy-powermap`, and click **Add**. Nothing is run by this.
2. Read what is shown: where it comes from, its licence, what it installs and the exact command.
3. Click **Allow**. If it needs Python packages, they are installed for this add-on alone, so they cannot disturb dmriplat.
4. Choose a processed scan and click **Run on …**.

**Safety.** An add-on is somebody else's program and can do everything that you can do on this computer. Allow only
add-ons that you trust. If a file of the add-on changes, dmriplat asks again. Commands are lists of words and never go
through a shell. dmriplat does not check whether a program is correct: compare its results with known data first.

**Make one**

```
dmri-addons new my-tool          # a small working example to change
dmri-addons check my-tool        # is the description correct?
dmri-addons add my-tool          # or a GitHub address
dmri-addons allow my-tool        # shows what it runs and asks
dmri-workflow run my.toml dwi.nii.gz -o out      # module = "addon.my-tool.smooth"
```

The whole description of DIPY's anisotropic power map (`examples/addons/dipy-powermap`):

```toml
[addon]
name = "dipy-powermap"
title = "DIPY anisotropic power map"
version = "1.12.1"
licence = "BSD-3-Clause"
homepage = "https://github.com/dipy/dipy"
citation = "…"

[environment]
pip = ["dipy==1.12.1"]

[[module]]
name = "powermap"
title = "Anisotropic power map"
needs = ["dwi", "bval", "bvec", "mask"]
command = ["dipy_fit_powermap", "{dwi}", "{bval}", "{bvec}", "{mask}", "--sh_order_max", "{order}",
           "--out_dir", "{out}", "--out_powermap", "powermap.nii.gz", "--force"]

[module.params.order]
default = 8
choices = [4, 6, 8]
help = "detail of the model"

[[module.output]]
type = "map"
name = "Anisotropic power"
file = "powermap.nii.gz"
```

| `needs` / `optional` | What the command gets |
|---|---|
| `dwi`, `bval`, `bvec` | the preprocessed series and its gradients |
| `mask`, `fa`, `md` | brain mask and tensor maps |
| `t1` | the T1 as given; `t1_to_dwi`: the 4×4 matrix to diffusion space |
| `streamlines` | whole-brain streamlines (`.tck`) that dmriplat made earlier |
| `map.NAME` | any other map, for example `map.DKI_MK` or `map.NODDI_NDI` |

Always there: `{out}` (the output folder), `{addon}` (the add-on's folder), `{python}`, `{threads}` and `{scan}`.
Output types: `map` and `labels` (3D NIfTI), `streamlines` (`.tck`), `table` (`.tsv` or `.csv` with a header line) and `file`.
Results are in `ADDONS/<add-on>/<module>/`, with the program's messages (`log.txt`) and a record of the run (`result.json`).
A tool without a licence may not be used freely: ask its authors. Docker containers and programs with their own
window are not supported yet; a command can start them if they are installed. With the Windows installer, add-ons that
need Python packages also need Python from python.org.

## Select tracts by hand: TrackAttacks (`dmri-trackattacks`)

[TrackAttacks](https://doi.org/10.5281/zenodo.24012778) (Thiebaut de Schotten, Pacella and colleagues, BCBLab, 2026) is a
viewer in the web browser. You paint regions and keep the streamlines that pass through them (AND), avoid
them (NOT) or touch one of them (OR); figures are saved as scenes that rebuild them. It is a **separate
program**: dmriplat contains none of its code, and only starts it. Cite its authors if you use it.

* Install once: Models tab → trackattacks, or `dmri-models install trackattacks` (version 1.5.7 from the
  authors' Zenodo record, checked by SHA-256; 95 MB download, 9 MB kept). The authors' preprint gives the
  MIT licence, the Zenodo record CC BY 4.0.
* Open: Viewer tab → choose streamlines → **Open in TrackAttacks**; or Bundles tab → Fibre clusters →
  **Select by hand**; or `dmri-trackattacks out/sub-01`. One window at a time. It closes when dmriplat is
  closed, so **save your scene first**.
* 100,000 streamlines need about 1 GB of memory.

**MNI space.** With a T1, the streamlines are first moved to MNI space, because the atlas of TrackAttacks and
its button *Association, commissural, projection* need it. Without a T1 they open in the scan's own space, on
the FA map. `dmri-trackattacks out/sub-01 --convert-only` only writes the files:

| File | Content |
|---|---|
| `MNI/<name>_space-MNI152.tck` | the same streamlines, in the same order, in MNI millimetres |
| `MNI/T1w_space-MNI152_1mm.nii.gz` | the person's own T1 on the 1 mm MNI grid of FSL |
| `MNI/<name>_space-MNI152.json` | source, quality of the alignment, warnings |

Each point goes from diffusion to T1 space (rigid) and through the inverse of the nonlinear alignment to the
template. On CON01 and CON03, points moved to MNI and back returned within 0.09 mm (99 % of them), in
8–9 s for 100,000 streamlines.

* **Measure in the scan's own space.** Lengths, volumes and map averages change with the shape of the head.
* The template is MNI152NLin2009bAsym. The atlas of TrackAttacks was made on another MNI152 template; the
  two differ by a few millimetres in places.
* A scan aligned by dmriplat 0.34 or older gets a warning: process it again.

## Brain regions without a T1 (`dmri-regions`, `--regions`, SynthSeg)

SynthSeg (Billot et al. 2023) labels brain images of any contrast. dmriplat runs its segmentation
network on the mean b = 0 image and writes the average of every map in 32 regions, so a scan without
a T1 also gets values for the thalamus, hippocampus, and so on.

* Install once: Models tab → synthseg, or `dmri-models install synthseg` (53 MB; from the MedMLX
  conversion of the original weights, checked by SHA-256, converted to ONNX on your computer).
* Use: tick "Averages in 32 brain regions" in Run, or the goal "Compare brain regions" in Guided
  mode; for a finished scan: `dmri-regions out/sub-01`. It takes about a minute and 3–4 GB of
  memory.
* Output `REGIONS/`: `regions.tsv` (mean, median, SD per measure), `regions_space-dwi.nii.gz`,
  `regions_1mm.nii.gz`, `regions.png`. The means are also in the exported tables.

**How reliable.** b0-only labels against SynthSeg's own T1 labels, ds001226 CON01 / CON03 (Dice):
thalamus 0.88 / 0.89, white matter 0.85 / 0.84, caudate 0.84 / 0.84, putamen 0.83 / 0.84,
hippocampus 0.75 / 0.74, cortex 0.70 / 0.69. Volumes are biased (ventricles about 25 % too large,
hippocampus 17 % too small), so they are marked approximate and not exported. With a T1, use the T1
parcellation. The weights are under the FreeSurfer Software License: research use, not clinical use.

## Fast compiled kernels (optional, Rust)

The two hottest loops are also written in Rust (`src/dmriplat/_kernels_src`, PyO3 + rayon),
with exactly the algorithms of the NumPy code:
* peak-following tractography (used for whole-brain tracking, TractSeg bundle tracking and
  AutoTrack);
* the Hausdorff-to-set distance used by AutoTrack recognition;
* the Markov-chain step (`chain_step`) used by Markov tractography (6× faster on 2 cores
  for the connectome).

Seeds are tracked in parallel threads instead of processes. On PIOP2 sub-0001 (2 cores),
20,000 streamlines took 1.7 s against 14.5 s, with identical streamlines; Hausdorff matched to
3·10⁻⁵ mm and ran 7–13× faster. The kernels are optional: without them nothing changes.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh     # once (or: brew install rust)
dmri-models install kernels                                          # compiles (~1 min) and installs
DMRIPLAT_NO_RUST=1 dmri-preproc …                                    # force the NumPy code
```

The installer compiles them automatically when Rust is already present; the GUI's Models
tab has a button. `tests/test_kernels.py` checks Rust against NumPy.

## Using every core: many subjects at once (`dmri-batch`)

Much of one subject's run uses one or two cores (registrations, Synb0, parts of eddy), so a
large study goes fastest with several subjects at the same time. `dmri-batch` finds the
subjects, runs as many as the cores and memory allow, splits the cores between them, keeps a
log per subject and a status table, and skips subjects already finished, so it can be stopped
(Ctrl-C) and started again.

```bash
dmri-batch ~/data/study -o ~/dmriplat_workspace/study --dry-run          # check what was found
dmri-batch ~/data/study -o ~/dmriplat_workspace/study --limit 4 -- --micro all --tractseg --connectome
dmri-batch ~/data/study -o ~/dmriplat_workspace/study -- --micro all --tractseg --connectome
```

* **Plan** (`--jobs auto`): half the cores, at most one run per 4.5 GB of memory (measured
  peak 3.6–3.7 GB on 2 mm whole-brain data, 4 GB kept for the system); cores per run = all
  cores / runs. A 10-core, 32 GB Mac: 5 subjects at a time × 2 cores. `--jobs`, `--threads`
  override it. All runs share the GPU.
* **Finding subjects**: BIDS (`sub-*/[ses-*/]dwi/*_dwi.nii.gz`, T1 from `anat/`, a reverse
  phase-encoded b0 from `dwi/` or `fmap/` with the opposite direction), HCP style
  (`data.nii.gz` with `bvals`/`bvecs`), or any `.nii(.gz)` with a `.bval` beside it. The list
  is written to `batch_subjects.tsv`; if it is wrong, edit it and pass it back with
  `--manifest` (columns subject, dwi, t1, reverse).
* **Outputs**: `<out>/<subject>/` (as dmri-preproc), `<out>/logs/<subject>.log`,
  `<out>/batch_status.tsv` (done / FAILED / running, minutes, exit code).

The GUI uses the same plan: queued subjects run several at a time (shown at the top right as
"N jobs × M cores"; `DMRIPLAT_GUI_JOBS` overrides).

**Within one subject**, `--threads N` (or `DMRIPLAT_THREADS`) sets the cores every parallel
step uses; the default is all cores. Parallel steps: CSD (all cores; was capped at 8), MP-PCA
denoising, Gibbs removal, deterministic tractography (seed batches in parallel processes,
identical streamlines for any number of cores), AutoTrack (bundles in parallel; each bundle
has its own random generator, so results do not depend on the number of cores), and the GPU
steps. Worker processes start the macOS way ("spawn") on every system and use one BLAS thread
each.

## Memory and progress

* `dmri-batch` plans by the expected peak memory of a run with its options (4.5 GB, plus
  0.8 GB per core with `--autotrack`) and guards memory while running: a new subject starts
  only when the free memory covers a run, and if it falls below 1 GB the newest subject is
  paused (SIGSTOP) and resumed when memory frees up; one subject always keeps running. The GUI's
  job queue does the same.
* GPU probabilistic tracking (ACT) moves at most 5000 seeds at a time (fewer if memory is
  short) and returns cached GPU memory after each batch; 20000 at a time took ~18 GB on Metal.
* Every stage line in the log carries the time (`── eddy currents, motion, outliers
  [14:02:31]`), and `pipeline_progress.json` is rewritten after each stage, so a stopped run
  keeps its timings. `pipeline.json` is still written only at the end (dmri-batch takes it as
  "finished").
* **Peak memory per step** (0.26): a background thread samples the resident memory of the run and
  all its helper processes twice a second (`dmriplat.memory`, psutil, the same on every system) and
  keeps each step's maximum. It is written to `pipeline_progress.json` while the run goes,
  to `pipeline.json` (`peak_memory_gb` per step, `peak_memory_gb_max`, `system_memory_gb`), shown
  next to each step's time in the QA report, printed at the end of the run and stated in the
  Methods text. A spike shorter than half a second can be missed, so the values are a close lower
  bound. Reference values are in [VALIDATION.md](VALIDATION.md#4-memory-and-time).

## Signal drift

Scanner signal can drift during a long diffusion scan; a GE MR750 study reached 45 % (b0
902 → ~500 → 817). Eddy fits the drift from the interleaved b0 volumes (quadratic in
acquisition order; linear with two b0s; not estimable with one) and divides every volume,
b0 or diffusion-weighted, by the curve at its time point (Vos et al., MRM 2017), so the
diffusion contrast is untouched. The QA report shows the drift and checks that each shell's
DW/b0 ratio is the same before and after eddy.

**Bug in 0.12.3 and earlier**: the per-volume intensity factors from registration were applied
to the output. They scale the b0s to the first b0 but each diffusion-weighted volume to its own
shell's mean, so on a drifting scan the DW/b0 ratio fell by ~40 % and MD, free water and NODDI
came out about twice too high (white-matter MD 1.45 µm²/ms). Scans with little drift were
barely affected. Re-run eddy on data processed with 0.12.3 or earlier if the new QA line
"Signal drift" reports more than a few per cent.

## Verification

A summary of what has been validated, against what, and what has not, is in
[VALIDATION.md](VALIDATION.md). `pytest` runs the tests in this repository (under a minute),
including a numerical reference phantom that fails on any change to the model results. Many of
the results below were obtained with development scripts that are **not yet in this repository**
(`tests/distort.py`, `tests/acquire.py`, `tests/phantom.py` and the synthetic-brain phantoms are
named where they were used); publishing them as tests is planned.

**Full pipeline on seven subjects from three OpenNeuro datasets**, all run through the GUI's job
queue with every stage on (preprocessing with bias correction, CSD + GQI, 50 k streamlines,
TractSeg, microstructure, T1-based connectome with Schaefer-100/400):

| Subject | Data | Notes | Distortion (b0 agreement) | TractSeg empty | SC unconnected (outside DWI) | SC edge reliability (400) |
|---|---|---|---|---|---|---|
| ds001226 CON03 | 3 shells | | 0.61 → 0.97 | 0 | 3 (0) | 0.65 |
| ds001226 CON05 | 3 shells | | 0.44 → 0.94 | 0 | 1 (0) | 0.70 |
| ds001226 PAT01 | 3 shells, tumour | reverse scan on another grid (resampled); T1 with cropped field of view (registration fixed) | 0.67 → 0.95 | 0 | 0 (0) | 0.68 |
| ds001226 CON02 | 3 shells, no T1 | wrong reverse sidecar (`i-`), set to `j` with *Edit…* | 0.68 → 0.94 | 0 | 4 (diffusion-only route) | 0.71 |
| ds001226 CON03 → b0 + b1200 | single shell, 30 dirs | two-tissue CSD, lmax 6 | 0.61 → 0.97 | 0 | 2 (0) | 0.78 |
| ds000030 (CNP) sub-10159 | single shell b1000, 64 dirs | no reverse scan → not corrected (flagged); 100 mm slab | — | ICP L/R (+MCP) | 40 (all 40 of 83 outside) | 0.81 |
| ds000221 (LEMON) sub-010002 | single shell b1000, 60 dirs, PF 7/8 | Gibbs removal skipped (PF); fieldmap pair found by sidecars; defaced MP2RAGE T1 | 0.72 → 0.95 | 0 | 1 (3) | 0.81 |

Single- vs multi-shell for the same subject (CON03): FA r 0.98; principal fibre direction 4.7°
apart (white-matter median); TractSeg Dice 0.90 (CSD) and 0.94 (GQI) median over 72 bundles;
connectome log-weights r 0.79 (Schaefer-100; split-half ceiling ≈ 0.85) and 0.51 (Schaefer-400).
Microstructure in white matter (three multi-shell controls): MK 0.95–1.00, NODDI NDI 0.62–0.63, ODI 0.18–0.19;
the tumour patient PAT01: MK 0.90, NDI 0.57.

On the full pipeline (`dmri-preproc --reverse … --bias`, ds001226 sub-CON03, 17.6 min on
two cores): every QA check passes. SNR (b0) 41.8; CNR 1.76 / 1.60 / 1.12 for b700 / 1200 /
2800; b0 agreement 0.61 → 0.97; motion ≤ 1.6 mm / 0.9°; 37 slices replaced (0.6 %);
brain mask 1229 ml; tensor residual 0.038 of S0; negative eigenvalues 0.03 %; white-matter
MD 0.74 × 10⁻³ mm²/s. A known bias field added to the mean DWI is recovered with
correlation 0.99–1.00; tensor maps are exact (10⁻⁵) on noise-free synthetic data.

On fibre orientations, tractography and TractSeg:

* **SH convention**: basis matches an independent port of MRtrix3's Legendre recursion to
  10⁻¹⁰; orthonormal; convolution of a spike reproduces the kernel.
* **Constrained solver is exact**: never worse than SciPy's SLSQP on the same problem;
  pure GM, CSF and GM/CSF mixtures recovered to 10⁻⁶.
* **Crossings** (ds001226 gradient scheme, WM 0.8 / GM 0.1 / CSF 0.1, Rician SNR 30):
  MSMT-CSD resolves 90° and 60° in 100 % / 99 % of voxels with 2.2° / 3.0° mean error;
  45° is the limit for lmax 8. GQI resolves 90° (100 %) and 75° (96 %) with 4.3° / 8.5°
  error, not 60° (20 %) — GQI's lobes are broader.
* **Against DIPY** (independent implementation, cvxpy solver; used only as a test): same
  responses → GM/CSF identical to 5 × 10⁻⁵ and WM FOD amplitude correlation 0.998 (median),
  0.97 (5th percentile) on 1500 voxels of real data; in simulation the same tissue
  fractions to 0.003. GQI ODFs equal DIPY's to 10⁻⁶. Our solver is ~12× faster per voxel.
* **Known property of MSMT-CSD, reproduced by DIPY too**: a voxel of 50 % WM + 50 % GM is
  estimated as 63 % / 36 % — the non-negativity constraint cannot represent the negative
  side-lobes of a lmax-8 spike, and the WM spherical-mean decay resembles GM's.
* **Responses** on a synthetic brain (single/crossing WM, GM rim, CSF ventricle, SNR 40):
  only correct tissues are selected, single-fibre WM only from the single-fibre region;
  GM/CSF levels within 0.13 % of the expected magnitude signal, WM within 3.3 % (b2800,
  where the single-fibre score slightly favours upward noise). CSF at b2800 reads 12 % low:
  at SNR ≈ 0.03, choosing the fastest-decaying voxels selects favourable noise. On real
  data, CSF at b2800 sits on the Rician floor (37 vs ~1 noise-free), as in any magnitude data.
* **Real data** (sub-CON03, 78 626 brain voxels): responses 3.2 min, CSD 2.5 min, peaks 1.7
  min; WM response with growing anisotropy over b; tissue maps and peaks follow anatomy
  (callosum crossing corticospinal tract in the centrum semiovale). GQI: 18 s.
* **Tracking**: on a circular field on a 20°-oblique, anisotropic grid, streamlines stay
  within 0.03 mm of their circle over 150 mm (Euler: 1.1 mm) with no out-of-plane drift; at
  a 90° crossing streamlines continue straight. Whole brain 20 000 streamlines in 7–10 s
  for either model; corpus callosum, cingulum, corticospinal tract, pontine fibres visible.
* **TractSeg with the trained weights** (Zenodo 3518348, sha256 2723d8d3…): ONNX network
  equals the numpy reference to 6 × 10⁻⁷ with the real weights. On sub-CON03 all 72 bundles
  are found from either input; CSD-based vs GQI-based segmentations agree with **median Dice
  0.93** (IQR 0.91–0.94; total bundle volume 3094 vs 3238 ml), lowest for the thin fornix
  (0.78–0.89) and anterior commissure (0.87). Every one of the 62 lateralised bundles lies on
  the correct side of the midline (data stored LAS, so a flip would show). Bundle shapes
  follow anatomy (CST, arcuate, IFOF, ILF, uncinate hook, cingulum, optic radiation, fornix).
  This shows the two inputs give consistent results; accuracy against manual delineation is
  TractSeg's published result and has not been re-measured here.
* **TractSeg geometry**: the ONNX graph equals an independent numpy forward pass of TractSeg's
  network (written from its PyTorch module, including PyTorch's bilinear rule) to 6 × 10⁻⁷;
  vector rotation under resampling, crop/pad/zoom round trip, CA/fornix rule and blob
  removal tested; rigid FA alignment to the template checked visually on real data.

On eddy-current and motion correction:

* **Single volume**, real b0 distorted with known motion and eddy currents by an
  independent simulator (`tests/acquire.py`): recovered to 0.05–0.07 mm everywhere in a
  brain-sized box, parameters within 0.01 mm/°.
* **Whole series with known truth**: noise-free model of sub-CON03 (102 volumes, b = 0,
  700, 1200, 2800); each volume's signal computed for the rotated head; motion with
  drift and three jumps (up to 3.4 mm / 3.9°); eddy currents growing with b; Rician noise;
  9 slices with 70 % signal loss. Result after the gauge fixes: alignment error (worst
  corner of a brain-sized box, median) 0.05 mm for b0, 0.48 / 0.54 / 0.90 mm for
  b700 / 1200 / 2800; b-vector error 0.17° median, 0.6° max (uncorrected 0.8° / 4.8°);
  correlation with truth 0.847 → 0.956; dropouts found 9/9 with 17 false alarms (0.5 % of
  slices; those slices are replaced by predictions, so little is lost). Before the gauge
  fixes, the same test gave 3.8 mm and a b-vector error *worse* than not correcting.
  About 9 minutes on two cores.
* **Real scan** (sub-CON03, denoised, de-ringed, with the `dmri-sdc` field, about 10
  minutes): slow drift to 1.6 mm with coupled tilt up to 0.8° (nodding), 36 slices
  replaced in 19 volumes (0.6 %). Mean tensor streamline length: no geometric correction
  48.6 mm → susceptibility only 49.8 mm → susceptibility + motion + eddy 51.3 mm.
  Volume-to-volume jitter in the estimates is 0.07–0.19 mm/°, which inflates framewise
  displacement (reported mean 0.8 mm); the report says so.

On distortion correction:

* **Exact gradient**: analytic gradient matches finite differences to ~10⁻⁹ for each
  phase-encoding axis.
* **Known field** (`tests/distort.py`): a real b0 image (ds001226 sub-CON03) is
  distorted with a known field by a signal-conserving forward simulation independent of
  the correction code. The simulator is itself checked (zero field changes nothing; the
  true field undoes the distortion, 0.963 → 0.998 correlation with truth). Recovered
  displacement error, RMSE: 0.02 voxels for fields up to 7 voxels, along either in-plane
  axis; 0.08 voxels at SNR ≈ 12. Corrected images match the undistorted truth at
  0.98–0.995. 5–20 s per field estimate.
* **Real scans** (ds001226, about 80 s per subject including the phase-encoding check):
  sub-CON03: agreement of the two b0s 0.61 → 0.97; field −34 to +70 Hz (2nd–98th
  percentile), strongest above the sinuses, opposite sign in the temporal lobes;
  alternative axes fit worse and need implausible 13–34 mm displacements.
  sub-CON02: agreement 0.67 → 0.93 with axis `j`, confirming that its sidecar's `i-` is
  wrong. Head motion between the scans was measured at < 0.3 mm / 0.3° in both
  subjects, so it does not explain CON02's lower final agreement.
  sub-CON01 (0.20.0): the head moved about 5 mm between the AP and PA scans. Without
  modelling it, the field absorbed the motion: agreement 0.86, 22 mm displacement, and the
  impossible slice axis `k` fitted better. Motion between the scans is now estimated by
  alternating field estimation with a rigid alignment of the corrected reverse b0 to the
  corrected main b0, applied over-relaxed: each step recovers only part of the motion,
  because the field absorbs the rest. It runs whenever agreement is below 0.97. On CON01 it
  converged in 7 steps to agreement 0.98 with a 6.8 mm largest displacement, and `j` was
  again the best axis. `motion_between_scans` in the report lists each step.
* **Diffusion brain mask in the posterior fossa** (0.20.0). The head coil leaves the brain
  stem and lower cerebellum dark on ds001226 sub-CON01, and the plain Otsu mask of the
  mean diffusion-weighted image left out 82 % of the brain stem and 57 % of the right
  cerebellar white matter. Nothing is fitted or tracked outside the mask, so the
  cerebellar tractogram never left the cerebellum (0 cerebello-cerebral streamlines). The
  tensor step (whose mask every later step uses) now divides the image by its smoothed
  level inside the rough mask and keeps, by hysteresis, regions above 0.8 × Otsu that
  touch the core: 96 % of the brain stem and 100 % of the right cerebellar white matter
  kept, Dice with the T1 brain 0.927 → 0.956. The cerebellum step reports
  `mask_coverage` and warns when the brain stem or cerebellum coverage is under 80 %.

On denoising and de-ringing:

* **MP-PCA vs exact ground truth** (phantom with known Gaussian noise): estimated σ within
  1 % of the true value at SNR 15 and 30, both estimators; error against the noise-free
  signal reduced about 4×. Pure-noise matrices give the right σ.
* **Gibbs vs exact ground truth** (sharp objects with truncated k-space): residual ringing
  reduced about 15× in 1D and 4–13× in 2D depending on distance from edges; smooth and
  constant images are left unchanged.
* **Real scan** (ds001226 sub-CON02, 102 volumes, two CPU cores: denoising 1.2 min,
  de-ringing 2.3 min). The removed part is uncorrelated with anatomy (r = −0.11),
  follows the noise map (r = 0.83), is Gaussian, and has size 0.885 σ, matching the
  theoretical √(1 − 22/102) = 0.886 for 22 kept components. Mean tensor streamline
  length: raw 46.4 mm → denoised 47.6 mm → denoised + de-ringed 54.2 mm.

On the import side:

* **Hand-worked cases** of the FSL convention for LAS, RAS and permuted storage.
* **Synthetic phantom** (`tests/phantom.py`): three curved fibre bundles defined
  analytically in world space and sampled onto LAS, RAS, 15°/12° oblique and
  axis-permuted grids. Imported world gradients match ground truth to ~10⁻⁷ in every
  layout; the check accepts every correct table; four kinds of deliberate corruption
  are detected and repaired exactly in both LAS and oblique storage.
* **Real data** (optional, set `DMRIPLAT_REAL_DWI`): OpenNeuro
  [ds001226](https://openneuro.org/datasets/ds001226) (CC0), sub-CON02, Siemens Trio 3T,
  b = 700/1200/2800. The supplied table gives 46.4 mm mean streamlines vs 26.4 mm for
  the best alternative. Six deliberate corruptions (each axis negated, two swaps, a
  swap-plus-negation) were all detected and restored exactly.

## Known limitations / next steps

* The tracking used by the import-time gradient check is a quick nearest-neighbour one;
  `dmri-track` is the analysis tracker.
* TractSeg: trained weights must be installed (Zenodo). CSD- and GQI-based results agree
  (Dice 0.93 on one subject); more subjects would firm this up. Bundle segmentation is
  integrated; tract profiles track inside each bundle mask with the peaks (TractSeg's ending
  segmentation and TOM-based tracking are not implemented).
* Tract profiles: validated on synthetic bundles with a known metric and on one real subject
  (72 TractSeg bundles); not yet compared with AFQ or TractSeg's own Tractometry output.
* Fiber Data Hub reader: written from the file contents and checked on AOMIC-PIOP2; other
  DSI Studio versions may store records differently (unknown layouts are reported, not guessed).
* Rust kernels: built and tested on Linux here; on macOS they compile on the user's Mac
  (`dmri-models install kernels`), as no prebuilt macOS binaries are shipped.
* Fibre clusters: streamlines shorter than 40 mm are not named, so the shortest U-fibres are missing;
  no reference was available to check the superficial tracts.
* AutoTrack: needs DSI Studio's HCP-1065 atlas file (not redistributable here); tested on
  synthetic bundles and the registration on real data, not yet against DSI Studio's own output.
  Its nonlinear step is FastWarp SyN on QA, not DSI Studio's own registration.
* `dmri-import` takes phase encoding from metadata; the image-based check runs in
  `dmri-sdc`, where both scans are available. In ds001226 the sidecars of sub-CON02 and
  sub-PAT03 say `i-` for the "PA" scans; `dmri-sdc` stops on the mismatch and, with
  `--reverse-pe j`, confirms `j` from the images.
* Distortion correction: head motion between the two scans is estimated by alternating the
  field estimate with a rigid re-alignment (0.20.0).
  A reverse scan planned on another grid (re-centred or slightly rotated field of view, as
  in ds001226 sub-PAT01: 0.8°) is resampled onto the main grid in world coordinates; it is
  refused if its phase-encoding axis is more than 10° from the main one. Only the Jacobian method is implemented for
  applying the field (topup's least-squares restoration needs both polarities for every
  volume).
* DICOM import: one series per scan is analysed; diffusion shells saved as separate series are not joined.
* Denoising assumes magnitude data and Gaussian-like noise; Rician bias at very low SNR
  (high b-values) is not yet corrected. Partial-Fourier-aware de-ringing (Lee et al.
  2021) is a possible later addition.
* Eddy/motion correction, not yet implemented from FSL eddy: movement within a volume
  (slice-to-volume, `--mporder`), the change of the susceptibility field as the head
  rotates (`--estimate_move_by_susceptibility`), and least-squares combination of
  reversed-phase-encoding pairs. Alignment of high-b shells is ~0.5–0.9 mm (worst case at
  the brain's edge), with 0.1–0.2 mm/° jitter per volume; FSL eddy's own accuracy
  has not been compared, since it is not available here.
* Connectome: volumetric (not surface-based) cortical parcellation — FreeSurfer-like surface
  reconstruction is not implemented; iFOD1-style rather than iFOD2 sampling; GM–WM
  interface seeding rather than SIFT-based dynamic seeding; 10⁵ streamlines by default (micapipe
  uses 4 × 10⁷ with MRtrix's C++ speed) — results are a scaled-down version of micapipe's.
* Next: T1 tissue segmentation for ACT, functional/microstructural connectivity and gradients
  (micapipe's other modules), bundle-specific tracking with
  TractSeg's orientation maps, intensity normalisation across subjects (mtnormalise-like),
  and the anatomical side (segmentation, parcellation).

## Licence

[PolyForm Noncommercial 1.0.0](../LICENSE.md): free for research, teaching and other
non-commercial use. Third-party networks, templates and atlases are downloaded by the user and
keep their own licences: see [THIRD_PARTY.md](../THIRD_PARTY.md).
