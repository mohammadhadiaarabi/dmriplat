"""Diffusion MRI terms the assistant can explain: acquisition, preprocessing, models, tractography,
connectomics and analysis. name → (other names, plain explanation). The assistant copies these
texts; the model only picks the term."""

TERMS = {
    # acquisition
    "diffusion-weighted imaging": (["dwi", "diffusion weighted imaging", "diffusion mri", "dmri", "diffusion imaging"],
        "MRI that makes the signal depend on how water molecules move. Where water moves freely the signal drops more; "
        "where tissue restricts it (axons, cells) less, so the images carry information about tissue microstructure."),
    "gradient direction": (["bvec", "bvecs", "b-vector", "b-vectors", "diffusion direction", "gradient table", "gradient directions"],
        "The direction in which diffusion is measured in one volume. The .bvec file lists one direction per volume; "
        "many directions are needed to describe how diffusion depends on direction."),
    "shell": (["shells", "b-shell", "single-shell", "multi-shell", "multishell", "single shell", "multi shell"],
        "All volumes acquired with the same b-value form a shell. Single-shell data (one b-value) supports DTI and "
        "single-shell CSD; multi-shell data (several b-values) also supports DKI, NODDI and multi-tissue CSD."),
    "b0": (["b=0", "b0 image", "b zero", "non-diffusion-weighted image"],
        "A volume acquired without diffusion weighting (b = 0). It is the reference for the diffusion signal and is "
        "used for registration, distortion correction and brain masking."),
    "HARDI": (["high angular resolution diffusion imaging"],
        "High angular resolution diffusion imaging: many gradient directions (often 45 or more) on a shell, so that "
        "several fibre directions in one voxel can be resolved."),
    "DSI": (["diffusion spectrum imaging", "q-space", "q space"],
        "Diffusion spectrum imaging: samples many b-values and directions on a grid in q-space to reconstruct the full "
        "distribution of water displacements. Very rich, but long to acquire."),
    "phase-encoding direction": (["phase encoding", "pe direction", "phase encoding direction", "pe dir"],
        "The direction in which the image is spatially encoded by phase. Susceptibility distortions stretch or compress "
        "the image along this direction, which is why it must be known for distortion correction."),
    "reverse phase-encoding": (["reverse pe", "blip-up blip-down", "blip up blip down", "rpe", "reversed phase encoding"],
        "A short extra scan with the opposite phase-encoding direction. Its distortions go the other way, so comparing "
        "the two gives the field map used to correct susceptibility distortion."),
    "total readout time": (["readout time", "trt", "effective echo spacing", "echo spacing"],
        "How long it takes to read one image line by line along the phase-encoding direction. Distortions scale with it, "
        "so distortion correction needs its value (from the JSON sidecar)."),
    "field map": (["fieldmap", "b0 field map", "b0 map"],
        "A map of the magnetic-field inhomogeneity in the head. It tells how much each voxel is shifted by susceptibility "
        "distortion, so the shift can be undone."),
    "multiband": (["multi-band", "simultaneous multi-slice", "sms", "slice acceleration"],
        "Acquiring several slices at the same time to shorten the scan. It allows more directions or b-values in the same "
        "time, at some cost in noise and possible slice artefacts."),
    "voxel size": (["resolution", "spatial resolution", "voxel"],
        "The size of one image element, usually 1.5–2.5 mm in diffusion MRI. Larger voxels have more signal but mix "
        "more tissues (partial volume)."),
    "SNR": (["signal-to-noise ratio", "signal to noise ratio", "snr b0"],
        "Signal-to-noise ratio: how strong the signal is relative to the noise. Low SNR makes every measure noisier and "
        "biases some (FA is overestimated in noisy data)."),
    "JSON sidecar": (["sidecar", "json file", "bids sidecar"],
        "The .json file next to a NIfTI image (BIDS) with acquisition details: phase-encoding direction, readout time, "
        "slice timing, echo time. dmriplat reads it to set up distortion correction."),
    "BIDS": (["brain imaging data structure"],
        "Brain Imaging Data Structure: a standard way of naming and organising neuroimaging files and their JSON "
        "sidecars, so software can find the data and its parameters automatically."),
    # preprocessing
    "preprocessing": (["preprocess", "pre-processing", "preprocessed"],
        "The corrections applied before any model: denoising, Gibbs ringing removal, susceptibility distortion, eddy-current "
        "and motion correction, bias-field correction. Errors here carry into every later result."),
    "denoising": (["mp-pca", "mppca", "marchenko-pastur", "denoise", "noise removal"],
        "MP-PCA denoising removes thermal noise by keeping only the signal components of small patches that rise above the "
        "noise level predicted by random-matrix theory (the Marchenko–Pastur law)."),
    "Gibbs ringing": (["gibbs", "gibbs artefact", "gibbs artifact", "ringing", "degibbs", "truncation artefact"],
        "Ripples next to sharp edges (for example between CSF and tissue), caused by sampling k-space only up to a limit. "
        "They are removed by sub-voxel shift methods."),
    "susceptibility distortion": (["susceptibility", "epi distortion", "distortion correction", "topup", "sdc",
                                   "susceptibility artefact", "susceptibility artifact"],
        "Geometric stretching and signal pile-up near air–tissue boundaries (frontal sinus, temporal lobes), caused by "
        "field inhomogeneity in fast EPI imaging. It is corrected with a reverse phase-encoded scan, a field map or a T1."),
    "eddy current": (["eddy currents", "eddy", "eddy correction", "eddy current correction"],
        "Currents induced by the strong, fast-switching diffusion gradients. They shear and shift each volume differently; "
        "eddy correction registers every volume with a model of these distortions and of head motion."),
    "head motion": (["motion", "motion correction", "subject motion", "movement"],
        "Movement of the head during the scan. It misaligns volumes and corrupts slices; it is corrected by registering "
        "volumes, and scans with strong motion should be checked or excluded."),
    "framewise displacement": (["fd", "mean fd", "mean_fd_mm", "displacement"],
        "How much the head moves from one volume to the next, in mm. Mean FD summarises a scan's motion; values above "
        "about 0.5–1 mm deserve a look."),
    "outlier slices": (["outliers", "slice dropout", "signal dropout", "outlier replacement", "outlier"],
        "Slices whose signal dropped because of motion during the diffusion encoding. They are detected and replaced by a "
        "prediction from the other volumes."),
    "slice-to-volume correction": (["slice to volume", "s2v", "intra-volume motion"],
        "Correction of motion that happens within one volume, slice by slice, for scans where the head moved while the "
        "slices were being acquired."),
    "bias field": (["bias-field correction", "bias correction", "n4", "intensity inhomogeneity", "bias"],
        "A slow brightness variation across the image caused by the coil sensitivity. N4 bias-field correction removes "
        "it so intensities are comparable across the brain."),
    "brain mask": (["mask", "skull stripping", "brain extraction", "bet"],
        "A map of which voxels are brain. Models are fitted only inside it; a mask that cuts brain or includes skull "
        "affects every later result."),
    "gradient flip": (["flipped gradients", "bvec flip", "gradient check", "gradient table check", "swapped axis"],
        "An error in the gradient table where one axis has the wrong sign or two axes are swapped. Tensors still look fine, "
        "but tractography fails; dmriplat tests the possibilities and keeps the one giving the longest coherent tracts."),
    "registration": (["coregistration", "alignment", "normalisation", "normalization", "warp", "spatial normalisation"],
        "Aligning one image to another: rigid or affine (rotation, scaling) and non-linear (local deformation). Used to put "
        "a T1, atlases or templates in the diffusion space, or every subject in MNI space."),
    "T1-weighted image": (["t1", "t1w", "anatomical image", "structural image", "mprage"],
        "The anatomical MRI with good grey/white-matter contrast. It is used for tissue segmentation, anatomically "
        "constrained tractography, parcellation and registration to a template."),
    "quality control": (["qc", "quality check", "qa report", "quality assurance"],
        "Checking each scan for motion, artefacts, distortion and failed steps before using its results. dmriplat flags "
        "scans to review and writes a QA report per scan."),
    # models and maps
    "diffusion tensor": (["tensor model", "tensor fit", "diffusion tensor model", "eigenvalues", "eigenvectors"],
        "A 3×3 description of diffusion in a voxel as an ellipsoid. Its three eigenvalues give AD (largest) and RD (mean "
        "of the two smaller), and together FA and MD; its main eigenvector gives the fibre direction."),
    "colour FA": (["color fa", "colour-coded fa", "directionally encoded colour", "dec map", "rgb map"],
        "FA coloured by the main fibre direction: red left–right, green front–back, blue up–down. It shows the orientation "
        "of white-matter bundles at a glance."),
    "isotropic diffusion": (["isotropic", "isotropy"],
        "Diffusion equal in all directions, as in CSF. FA is close to 0 there."),
    "anisotropic diffusion": (["anisotropic", "anisotropy"],
        "Diffusion that depends on direction, as along coherent axons. FA measures how strong it is."),
    "kurtosis": (["dki", "diffusion kurtosis imaging", "mk", "mean kurtosis", "ak", "rk", "axial kurtosis", "radial kurtosis"],
        "Diffusion kurtosis imaging measures how much diffusion departs from a simple Gaussian, a sign of tissue "
        "complexity (membranes, compartments). It needs at least two non-zero b-values; MK, AK and RK are its maps."),
    "NODDI": (["neurite orientation dispersion and density imaging", "ndi", "odi", "fiso", "neurite density",
               "orientation dispersion", "isotropic volume fraction"],
        "A multi-compartment model giving neurite density (NDI), orientation dispersion (ODI) and the free-water fraction "
        "(FISO). It needs multi-shell data and relies on fixed diffusivity assumptions."),
    "free water": (["fw", "free-water", "free water dti", "fwdti", "free water fraction", "free-water elimination"],
        "Water that diffuses freely (CSF, oedema). Free-water DTI separates it from the tissue signal, giving a FW map and "
        "tissue FA/MD less affected by CSF partial volume."),
    "partial volume": (["partial volume effect", "partial voluming"],
        "When one voxel contains several tissues (white matter, grey matter, CSF), its measures are a mixture. It lowers "
        "FA near ventricles and in thin bundles."),
    "crossing fibres": (["crossing fibers", "fiber crossing", "fibre crossing", "crossing"],
        "Voxels where bundles with different directions cross; most white-matter voxels contain them. DTI averages them "
        "(lower FA); CSD, GQI and similar models resolve several directions."),
    "ODF": (["orientation distribution function", "fodf", "fiber odf", "fibre odf", "dODF"],
        "A function on the sphere giving, for each direction, how much diffusion (diffusion ODF) or how much fibre "
        "(fibre ODF) points that way. Its peaks are the fibre directions used by tractography."),
    "response function": (["response", "single fibre response", "single-fiber response"],
        "The signal of one bundle of parallel fibres, estimated from the data. CSD uses it as the kernel to deconvolve the "
        "signal into a fibre orientation distribution."),
    "multi-tissue CSD": (["msmt-csd", "msmt csd", "multi shell multi tissue", "multi-tissue", "ss3t"],
        "CSD that models white matter, grey matter and CSF separately, so the fibre ODF is cleaner and its size comparable "
        "between voxels. With single-shell data two tissues are used."),
    "GQI": (["generalized q-sampling imaging", "generalised q-sampling imaging", "qa", "quantitative anisotropy", "gfa"],
        "Generalized q-sampling imaging (DSI Studio): estimates the diffusion ODF from many kinds of acquisitions. Its "
        "quantitative anisotropy (QA) is defined per fibre direction and is less affected by crossings and free water than FA."),
    "fixel": (["fixels", "fixel-based analysis", "fba", "fibre density", "fiber density", "fd fdc"],
        "A specific fibre population in a specific voxel. Fixel-based analysis compares fibre density and cross-section "
        "per fixel, so crossing bundles in one voxel are analysed separately."),
    # tractography
    "deterministic tractography": (["deterministic tracking", "deterministic"],
        "Tracking that always follows the main fibre direction from a seed. Fast and repeatable, but it can stop or take "
        "a wrong turn at crossings."),
    "probabilistic tractography": (["probabilistic tracking", "probabilistic"],
        "Tracking that samples directions from the fibre ODF at each step, so many paths are explored. Better through "
        "crossings, but it produces more false-positive streamlines."),
    "seeding": (["seed", "seeds", "seed points", "seed region"],
        "Where streamlines start: everywhere in white matter, at the grey–white boundary, or in a region of interest. "
        "Seeding choices change how many streamlines each bundle gets."),
    "stopping criteria": (["termination", "fa threshold", "angle threshold", "angular threshold", "step size"],
        "Rules that end a streamline: low FA or QA, too sharp a turn (angle threshold), leaving the brain mask. They decide "
        "how far tracking goes and how many false paths survive."),
    "ACT": (["anatomically constrained tractography", "act"],
        "Anatomically constrained tractography: uses a T1 tissue segmentation so streamlines start and end in grey matter "
        "and never cross CSF, which makes connectomes more plausible."),
    "SIFT2": (["sift", "sift 2", "streamline weights", "spherical-deconvolution informed filtering"],
        "Gives each streamline a weight so that the streamline density matches the fibre density from CSD. Connectome "
        "edges then reflect fibre amount better than raw streamline counts."),
    "bundle segmentation": (["bundle", "bundles", "fibre bundle", "fiber bundle", "tract", "tracts", "white matter tract"],
        "Identifying named white-matter bundles (arcuate, corticospinal tract…) in a subject. dmriplat does it with "
        "TractSeg (72 bundles from the fibre peaks) and AutoTrack (atlas-guided)."),
    "TractSeg": (["tract seg", "tractseg bundles"],
        "A deep-learning method that segments 72 white-matter bundles directly from the fibre peaks. Its names are short "
        "abbreviations with a side, such as AF_left or CST_right."),
    "AutoTrack": (["auto track", "autotrack bundles", "dsi studio autotrack"],
        "Atlas-guided tracking (from DSI Studio's method): the HCP tractography atlas is warped to the subject and each "
        "bundle is tracked to match it. Its names are long, with a category and side, such as "
        "Association_ArcuateFasciculusL or ProjectionBrainstem_CorticospinalTractR."),
    "Markov tractography": (["markov", "markov chain tractography"],
        "dmriplat's exact, seed-free tractography: bundle densities and connections are computed from a Markov chain over "
        "the fibre directions instead of sampling streamlines, so results do not depend on the number of seeds."),
    "tractometry": (["along-tract analysis", "along tract", "tract profiling", "afq", "bundle analytics"],
        "Measuring FA, MD and other maps at many points along each bundle (a tract profile), so the same position can be "
        "compared between people. Effects are often local and are missed by a single bundle average."),
    "false positive streamlines": (["false positives", "spurious streamlines", "invalid streamlines"],
        "Streamlines that follow paths with no real bundle, common in tractography at crossings and bottlenecks. They are "
        "the main reason tractography results need anatomical checks."),
    # connectomics
    "structural connectome": (["connectome", "connectomics", "connectivity matrix", "structural connectivity"],
        "A matrix of how strongly each pair of brain regions is connected by white matter (streamline count, SIFT2 weight, "
        "mean FA). It depends on the parcellation and on the tractography choices."),
    "parcellation": (["atlas", "parcels", "brain atlas", "schaefer", "desikan", "dk atlas", "regions"],
        "A division of the brain into regions (nodes), such as Desikan–Killiany or Schaefer 100–1000. The same data gives "
        "different connectomes with different parcellations."),
    "node": (["nodes", "region of interest", "roi"],
        "One region of the parcellation: a row and column of the connectome matrix."),
    "edge": (["edges", "connection", "connection weight", "edge weight"],
        "The connection between two nodes; its weight is the streamline count, SIFT2-weighted density or a mean measure "
        "along the streamlines that join them."),
    "graph theory": (["graph measures", "network measures", "network analysis", "graph analysis"],
        "Describing a connectome as a network: degree and strength (how connected a node is), efficiency (how easily "
        "information can travel), clustering, modularity and hubs."),
    "node strength": (["strength", "degree", "node degree"],
        "Degree is how many connections a node has; strength is the sum of their weights. High-strength nodes are hubs."),
    "global efficiency": (["efficiency", "local efficiency", "path length", "characteristic path length"],
        "How short the paths between all pairs of nodes are on average (the inverse of path length). Higher efficiency "
        "means the network integrates information more easily."),
    "modularity": (["modules", "community structure", "communities"],
        "How well a network splits into groups of nodes that are densely connected inside and sparsely between."),
    "rich club": (["rich-club", "hubs", "hub"],
        "The tendency of highly connected nodes (hubs) to be more connected to each other than expected by chance."),
    # analysis
    "TBSS": (["tract-based spatial statistics", "skeleton", "fa skeleton"],
        "Tract-based spatial statistics (FSL): projects each subject's FA onto a mean white-matter skeleton and compares "
        "groups voxel by voxel. dmriplat exports maps in MNI space for such analyses."),
    "voxel-based analysis": (["vba", "voxelwise analysis", "voxel-wise", "voxelwise", "randomise", "permutation test"],
        "Comparing maps voxel by voxel after registration to a template, with correction for many comparisons (for "
        "example permutation testing with randomise)."),
    "region of interest analysis": (["roi analysis", "bundle average", "mean in a bundle", "atlas-based analysis"],
        "Averaging a measure in a region or bundle per subject and comparing these numbers between groups. Simple and "
        "robust, but local effects can be diluted."),
    "harmonization": (["harmonisation", "combat", "site effect", "scanner effect", "multi-site"],
        "Removing differences caused by scanner or site rather than biology, for example with ComBat, before pooling data "
        "from several sites."),
    "covariates": (["covariate", "confounds", "age and sex", "nuisance variables"],
        "Variables included in a statistical model to account for their effect, such as age, sex, site or head motion."),
    "multiple comparisons": (["fwe", "fdr", "family-wise error", "false discovery rate", "correction for multiple comparisons"],
        "When many tests are run (many voxels, bundles or edges), some are significant by chance. FWE or FDR correction "
        "controls this."),
    "effect size": (["cohen's d", "cohens d", "effect sizes"],
        "How large a group difference or association is, independent of sample size (for example Cohen's d). It says more "
        "than a p-value about how much a finding matters."),
    "normative modelling": (["normative model", "z-score", "z score", "normative", "deviation from normal"],
        "Comparing a person with the expected range of a reference group (accounting for age, sex…), as a z-score. Useful "
        "for single patients, where group statistics do not apply."),
    "white matter": (["wm", "white-matter"],
        "Brain tissue made of myelinated axons that connect regions; diffusion MRI is most informative there."),
    "grey matter": (["gm", "gray matter", "cortex", "cortical"],
        "Brain tissue made mostly of neuron cell bodies and dendrites (cortex and deep nuclei); diffusion there is less "
        "directional."),
    "myelin": (["myelination", "demyelination", "myelin sheath"],
        "The fatty sheath around axons. Changes in myelin affect RD and FA, but diffusion measures are not specific to "
        "myelin: axon loss, crossing fibres and oedema change them too."),
}
