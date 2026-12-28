"""Plain-language explanations for teaching: what each map measures, what each bundle is, and
what each processing step does. Used by the GUI (viewer, bundles, run options) and the QA report.

Typical values are rough ranges for healthy adult brain at common clinical b-values; they vary
with age, protocol, b-value and partial volume, and are given to help reading maps, not as
normative data.
"""

from __future__ import annotations

# map label (as the GUI names it) → explanation
MAPS = {
    "FA": dict(name="Fractional anisotropy (DTI)", units="0–1, no unit",
               what="How unequal diffusion is along different directions in a voxel. Water moves more easily along "
                    "axons than across them, so coherent white-matter bundles have high FA.",
               typical="White matter ~0.4–0.8 (corpus callosum highest); grey matter ~0.1–0.2; CSF near 0.",
               reading="Lower FA can mean damaged or less myelinated axons, but also crossing fibres, partial volume "
                       "with CSF, or noise. FA alone does not say which.",
               model="dti"),
    "MD": dict(name="Mean diffusivity (DTI)", units="µm²/ms (10⁻³ mm²/s)",
               what="Average amount of water diffusion in the voxel, over all directions.",
               typical="White and grey matter ~0.7–0.9 µm²/ms; CSF ~3 µm²/ms.",
               reading="Rises with oedema, tissue loss or more free water; falls in acute ischaemia (cytotoxic oedema).",
               model="dti"),
    "AD": dict(name="Axial diffusivity (DTI)", units="µm²/ms",
               what="Diffusion along the main direction of the tensor (largest eigenvalue).",
               typical="White matter ~1.1–1.5 µm²/ms.",
               reading="Often discussed as an axonal marker; changes also come from fibre crossing and partial volume.",
               model="dti"),
    "RD": dict(name="Radial diffusivity (DTI)", units="µm²/ms",
               what="Diffusion across the main direction (mean of the two smaller eigenvalues).",
               typical="White matter ~0.3–0.6 µm²/ms.",
               reading="Often discussed as a myelin-related marker; in crossing-fibre regions it rises for geometric "
                       "reasons alone.",
               model="dti"),
    "colour FA": dict(name="Direction-encoded colour FA", units="colour × FA",
                      what="Main fibre direction as colour (red left–right, green front–back, blue up–down), brightness = FA.",
                      typical="Corpus callosum red, corticospinal tract blue, cingulum and long association tracts green.",
                      reading="Shows tract orientation at a glance; useful to check gradient directions are correct.",
                      model="dti"),
    "DKI mean kurtosis": dict(name="Mean kurtosis (DKI)", units="no unit",
                              what="How far diffusion departs from a Gaussian (free) process: barriers such as membranes "
                                   "make the signal decay non-Gaussian.",
                              typical="White matter ~0.8–1.2; grey matter ~0.5–0.8; CSF ~0.",
                              reading="Higher kurtosis suggests more microstructural complexity; sensitive in grey matter "
                                      "where FA is low.", model="dki"),
    "DKI axial kurtosis": dict(name="Axial kurtosis (DKI)", units="no unit", what="Kurtosis along the main direction.",
                               typical="White matter ~0.6–0.9.", reading="Lower than radial kurtosis in coherent white matter.",
                               model="dki"),
    "DKI radial kurtosis": dict(name="Radial kurtosis (DKI)", units="no unit", what="Kurtosis across the main direction.",
                                typical="White matter ~1.0–2.0.", reading="High where many membranes hinder radial diffusion.",
                                model="dki"),
    "DKI MKT": dict(name="Mean kurtosis tensor (DKI)", units="no unit",
                    what="A fast, robust approximation of mean kurtosis computed directly from the kurtosis tensor.",
                    typical="Close to mean kurtosis.", reading="Preferred when MK is noisy.", model="dki"),
    "DKI kurtosis FA": dict(name="Kurtosis fractional anisotropy (DKI)", units="0–1",
                            what="Anisotropy of the kurtosis tensor, the kurtosis analogue of FA.",
                            typical="White matter ~0.3–0.6.", reading="Complements FA in crossing-fibre regions.",
                            model="dki"),
    "free-water fraction": dict(name="Free-water fraction (FW-DTI)", units="0–1",
                                what="Share of the voxel's signal from freely diffusing water (CSF-like, 3 µm²/ms).",
                                typical="Deep white matter ~0.05–0.15; ventricles ~1.",
                                reading="Rises with atrophy, oedema or neuroinflammation; single-shell estimates rely on a "
                                        "prior and are only for comparisons within one protocol.", model="fwdti"),
    "FW-corrected FA": dict(name="Free-water-corrected FA", units="0–1",
                            what="FA of the tissue compartment after removing free water.",
                            typical="Slightly higher than FA, especially next to the ventricles.",
                            reading="Less biased by CSF partial volume than plain FA.", model="fwdti"),
    "FW-corrected MD": dict(name="Free-water-corrected MD", units="µm²/ms",
                            what="MD of the tissue compartment after removing free water (multi-shell data only).",
                            typical="White matter ~0.6–0.8 µm²/ms.", reading="Less inflated by CSF than plain MD.",
                            model="fwdti"),
    "NODDI NDI (ICVF)": dict(name="Neurite density index (NODDI)", units="0–1",
                             what="Fraction of tissue signal from 'sticks' (axons and dendrites), the intra-neurite volume "
                                  "fraction.",
                             typical="White matter ~0.5–0.8; cortex ~0.3–0.5.",
                             reading="Lower in demyelination or axon loss. A model estimate: it assumes fixed diffusivities "
                                     "(1.7 µm²/ms along neurites).", model="noddi"),
    "NODDI ODI": dict(name="Orientation dispersion index (NODDI)", units="0–1",
                      what="How spread out the neurite orientations are: 0 = perfectly parallel, 1 = isotropic.",
                      typical="Corpus callosum ~0.05–0.15; crossing regions and cortex ~0.3–0.6.",
                      reading="High where fibres fan or cross, or in dendrite-rich grey matter.", model="noddi"),
    "NODDI FISO": dict(name="Isotropic volume fraction (NODDI)", units="0–1",
                       what="Fraction of free, CSF-like water.", typical="Tissue ~0–0.1; ventricles ~1.",
                       reading="Similar to the FW-DTI free-water fraction.", model="noddi"),
    "GQI QA": dict(name="Quantitative anisotropy (GQI)", units="arbitrary, normalised",
                   what="Amount of anisotropic diffusion along the main fibre direction, from generalized q-sampling.",
                   typical="High in white matter, near 0 in CSF.",
                   reading="Used for deterministic tracking; less affected by free water than FA.", model="gqi"),
    "GQI GFA": dict(name="Generalized fractional anisotropy (GQI)", units="0–1",
                    what="Anisotropy of the diffusion orientation distribution function (ODF).",
                    typical="Similar pattern to FA.", reading="ODF-based analogue of FA.", model="gqi"),
    "GQI ISO": dict(name="Isotropic component (GQI)", units="arbitrary",
                    what="The minimum of the ODF: the part of diffusion with no preferred direction.",
                    typical="High in CSF.", reading="Background diffusion; used to normalise QA.", model="gqi"),
    "CSD tissues (RGB)": dict(name="Tissue fractions (MSMT-CSD)", units="colour",
                              what="Signal fractions from three-tissue deconvolution: CSF red, grey matter green, white "
                                   "matter blue.", typical="Blue in white matter, green in cortex, red in ventricles.",
                              reading="Mixed colours show partial volume; single-shell data give only white matter and CSF.",
                              model="csd"),
    "brain mask": dict(name="Brain mask", units="0/1", what="Voxels treated as brain; nothing is fitted or tracked outside.",
                       typical="Should include brain stem and cerebellum.",
                       reading="Check it covers the whole brain: a cut-off mask silently removes results.", model=""),
    "mean b0": dict(name="Mean b = 0 image", units="scanner intensity",
                    what="Average of the volumes taken without diffusion weighting: a T2-weighted image.",
                    typical="CSF bright, white matter darker than grey matter.",
                    reading="Use it to judge distortion, signal dropout and the brain mask.", model=""),
    "preprocessed DWI": dict(name="Preprocessed diffusion series", units="scanner intensity",
                             what="The diffusion images after every correction step; all models are fitted to this.",
                             typical="—", reading="Step through volumes to look for residual motion or artefacts.",
                             model=""),
    "T1 (bias-corrected)": dict(name="T1-weighted image", units="intensity",
                                what="Anatomical image, aligned to the diffusion data, used for tissue types and atlases.",
                                typical="White matter bright, grey matter grey, CSF dark.",
                                reading="Check its alignment with the FA map at tissue edges.", model=""),
    "T1 tissues (PVE)": dict(name="Tissue probability maps from the T1", units="colour",
                             what="Partial-volume estimates of CSF, grey matter and white matter used to constrain "
                                  "tractography (streamlines must end in grey matter).",
                             typical="—", reading="Errors here change where connectome streamlines may end.", model=""),
}

# names used by the QA report viewer → the GUI names above
ALIASES = {"MD (µm²/ms)": "MD", "DKI MK": "DKI mean kurtosis", "DKI AK": "DKI axial kurtosis",
           "DKI RK": "DKI radial kurtosis", "DKI KFA": "DKI kurtosis FA", "free water f": "free-water fraction",
           "FW-corrected MD (µm²/ms)": "FW-corrected MD", "NODDI NDI": "NODDI NDI (ICVF)",
           "tissues (CSF red, GM green, WM blue)": "CSD tissues (RGB)", "DTI_AD": "AD", "DTI_RD": "RD"}


def map_entry(name: str) -> dict | None:
    return MAPS.get(name) or MAPS.get(ALIASES.get(name, ""))

# TractSeg's 72 bundles (Wasserthal et al. 2018): abbreviation → full name
BUNDLES = {
    "AF": "arcuate fascicle", "ATR": "anterior thalamic radiation", "CA": "anterior commissure",
    "CC_1": "corpus callosum — rostrum", "CC_2": "corpus callosum — genu", "CC_3": "corpus callosum — rostral body (premotor)",
    "CC_4": "corpus callosum — anterior midbody (primary motor)", "CC_5": "corpus callosum — posterior midbody (somatosensory)",
    "CC_6": "corpus callosum — isthmus", "CC_7": "corpus callosum — splenium", "CC": "corpus callosum (all)",
    "CG": "cingulum", "CST": "corticospinal tract", "MLF": "middle longitudinal fascicle", "FPT": "fronto-pontine tract",
    "FX": "fornix", "ICP": "inferior cerebellar peduncle", "IFO": "inferior occipito-frontal fascicle",
    "ILF": "inferior longitudinal fascicle", "MCP": "middle cerebellar peduncle", "OR": "optic radiation",
    "POPT": "parieto-occipital pontine tract", "SCP": "superior cerebellar peduncle",
    "SLF_I": "superior longitudinal fascicle I", "SLF_II": "superior longitudinal fascicle II",
    "SLF_III": "superior longitudinal fascicle III", "STR": "superior thalamic radiation", "UF": "uncinate fascicle",
    "T_PREF": "thalamo-prefrontal", "T_PREM": "thalamo-premotor", "T_PREC": "thalamo-precentral",
    "T_POSTC": "thalamo-postcentral", "T_PAR": "thalamo-parietal", "T_OCC": "thalamo-occipital",
    "ST_FO": "striato-fronto-orbital", "ST_PREF": "striato-prefrontal", "ST_PREM": "striato-premotor",
    "ST_PREC": "striato-precentral", "ST_POSTC": "striato-postcentral", "ST_PAR": "striato-parietal",
    "ST_OCC": "striato-occipital",
    # cerebellar tract atlas (Carrasco Guerrero et al. 2026)
    "CTC": "contralateral cerebello-thalamo-cortical pathway", "DRTC": "dentato-rubro-thalamo-cortical pathway",
    "CPH": "cerebello-ponto-hypothalamic pathway", "FPC": "fronto-ponto-cerebellar pathway",
    "PPC": "parieto-ponto-cerebellar pathway", "OPC": "occipito-ponto-cerebellar pathway",
    "SPNC": "dorsal spinocerebellar pathway", "PAG": "periaqueductal grey–cerebellar pathway",
}
BUNDLE_KIND = {"association": ["AF", "CG", "FX", "IFO", "ILF", "MLF", "SLF_I", "SLF_II", "SLF_III", "UF"],
               "commissural": ["CA", "CC", "CC_1", "CC_2", "CC_3", "CC_4", "CC_5", "CC_6", "CC_7"],
               "projection": ["ATR", "CST", "FPT", "OR", "POPT", "STR", "T_PREF", "T_PREM", "T_PREC", "T_POSTC", "T_PAR",
                              "T_OCC", "ST_FO", "ST_PREF", "ST_PREM", "ST_PREC", "ST_POSTC", "ST_PAR", "ST_OCC"],
               "cerebellar": ["ICP", "MCP", "SCP", "CTC", "DRTC", "CPH", "FPC", "PPC", "OPC", "SPNC", "PAG"]}


def bundle_name(abbrev: str) -> str:
    """'AF_left' → 'arcuate fascicle (left)'."""
    side = ""
    base = abbrev
    for suf, word in (("_left", "left"), ("_right", "right"), ("_L", "left"), ("_R", "right")):
        if abbrev.endswith(suf):
            base, side = abbrev[: -len(suf)], word
            break
    name = BUNDLES.get(base, base)
    return f"{name} ({side})" if side else name


# processing step / option → what it does and why (for the Run tab and the report)
STEPS = {
    "denoise": "MP-PCA denoising: removes thermal noise by keeping only the signal components that rise above the noise "
               "level predicted by random-matrix theory, in small local patches. Improves every later step; nearly "
               "always worth running on raw data.",
    "degibbs_auto": "Gibbs ringing removal: removes the ripples next to sharp edges (e.g. CSF–tissue) caused by the finite "
                    "k-space sampling. Skipped automatically for partial-Fourier data, where the standard method can blur.",
    "bias": "Bias-field correction (N4): removes the smooth brightness variation caused by the receive coil, which "
            "otherwise biases brain masks and tissue segmentation.",
    "sdc": "Susceptibility distortion correction: EPI images are stretched or compressed near air–tissue boundaries "
           "(sinuses, ear canals). A reverse phase-encoded b=0 scan, a field map or a T1 lets the field be estimated "
           "and undone.",
    "eddy": "Eddy-current and motion correction: aligns every volume to a model of the data, corrects the gradient-"
            "induced distortions, replaces slices lost to signal dropout, and rotates the gradient directions with the "
            "head.",
    "micro_dti": "Diffusion tensor imaging (DTI): one ellipsoid per voxel; gives FA, MD, AD and RD. Works on any data with "
                 "≥ 6 directions.",
    "dki_repair": "Noise, ringing or motion can make kurtosis negative, which is not possible in tissue. These voxels are "
                  "corrected and fitted again (after Zhang 2019); all others stay as they are. Off: they are set to 0.",
    "micro_dki": "Diffusion kurtosis imaging (DKI): adds how non-Gaussian diffusion is; needs ≥ 2 shells up to b ≈ 2000–3000.",
    "micro_fwdti": "Free-water DTI: splits each voxel into free water and tissue, so tissue FA/MD are not inflated by CSF.",
    "micro_noddi": "NODDI: a three-compartment model giving neurite density, orientation dispersion and free water; needs "
                   "≥ 2 shells.",
    "csd": "Constrained spherical deconvolution (CSD): estimates the full fibre orientation distribution in each voxel, "
           "so crossing fibres are resolved. Needed for tracking, TractSeg and connectomes.",
    "gqi": "Generalized q-sampling imaging (GQI): a model-free reconstruction of fibre orientations that works with any "
           "sampling scheme.",
    "track_on": "Whole-brain deterministic tractography: follows the main fibre direction from many seeds to draw "
                "streamlines (a model of white-matter pathways, not of individual axons).",
    "tractseg": "TractSeg: a neural network that outlines 72 named white-matter bundles directly from the fibre directions.",
    "autotrack": "AutoTrack: tracks named bundles guided by a population tractography atlas.",
    "clusters": "Fibre clusters: a network (TractCloud) names every streamline of the whole-brain tractogram, giving 42 "
                "tracts. Eight of them are superficial white matter: short fibres just under the cortex that join nearby gyri.",
    "tractometry": "Tract profiles: samples every microstructure map at 100 points along each bundle, so bundles can be "
                   "compared along their length between subjects or groups.",
    "markov": "Markov tractography: computes bundle densities exactly as the probabilities of a random walk on the fibre "
              "directions, instead of sampling streamlines.",
    "connectome": "Structural connectome: probabilistic tracking constrained by the anatomy (ACT), weighted so streamline "
                  "counts match the fibre densities (SIFT2), counted between brain regions of an atlas.",
    "t1_guided": "Places functional atlases (e.g. Schaefer) on the subject's own anatomy segmented from the T1.",
    "skip_preproc": "Skip preprocessing: run only the analysis steps you tick below (tensor, maps, fibres, tracts, "
                    "connectome) on the preprocessed data this workspace already has for the scan (its PREPROCESSED "
                    "folder), without denoising and correcting it again. The preprocessing records (motion, outliers) "
                    "are kept. A scan never preprocessed here fails with a message: process it once first.",
    "fix_gradients": "Gradient table check: if tracking shows that the b-vectors have a flipped or swapped axis "
                     "(a common conversion error), apply the correction automatically instead of only reporting it.",
    "use_gpu": "Runs the heaviest computations on the graphics card (Apple Metal or NVIDIA) when one is available. "
               "Results are the same within rounding; it only changes speed.",
    "surface_cortex": "Places the Schaefer cortical parcels using the subject's own cortical surfaces (from FreeSurfer, "
                      "or TopoFit when installed), which follows the folding of the cortex more closely.",
    "markov_connectome": "Also builds a connectome from the Markov random-walk densities: exact and independent of "
                         "the number of streamlines, but slower.",
    "cerebellum": "Cerebellum module: cerebellar lobules and functional atlases, the 19 cerebellar tracts of the "
                  "Carrasco Guerrero 2026 atlas, and cerebello-cerebral connectomes. Needs a T1.",
}


def as_dict() -> dict:
    """Everything, for the GUI (/api/glossary)."""
    return {"maps": MAPS, "aliases": ALIASES, "bundles": BUNDLES, "bundle_kind": BUNDLE_KIND, "steps": STEPS}
