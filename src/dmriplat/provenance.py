"""Record what was done to each file and which papers to cite for it."""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import __version__

CITATIONS = {
    "mppca": "Veraart J, Novikov DS, Christiaens D, Ades-Aron B, Sijbers J, Fieremans E. "
             "Denoising of diffusion MRI using random matrix theory. NeuroImage. "
             "2016;142:394-406. doi:10.1016/j.neuroimage.2016.08.016",
    "mppca_exp2": "Cordero-Grande L, Christiaens D, Hutter J, Price AN, Hajnal JV. Complex "
                  "diffusion-weighted image estimation via matrix recovery under general noise "
                  "models. NeuroImage. 2019;200:391-404. doi:10.1016/j.neuroimage.2019.06.039",
    "gibbs": "Kellner E, Dhital B, Kiselev VG, Reisert M. Gibbs-ringing artifact removal based "
             "on local subvoxel-shifts. Magn Reson Med. 2016;76(5):1574-1581. "
             "doi:10.1002/mrm.26054",
    "topup": "Andersson JLR, Skare S, Ashburner J. How to correct susceptibility distortions in "
             "spin-echo echo-planar images: application to diffusion tensor imaging. "
             "NeuroImage. 2003;20(2):870-888. doi:10.1016/S1053-8119(03)00336-7",
    "prequal": "Cai LY, Yang Q, Hansen CB, et al. PreQual: An automated pipeline for integrated "
               "preprocessing and quality assurance of diffusion weighted MRI images. Magn Reson "
               "Med. 2021;86(1):456-470. doi:10.1002/mrm.28678",
    "synb0": "Schilling KG, Blaber J, Huo Y, et al. Synthesized b0 for diffusion distortion "
             "correction (Synb0-DisCo). Magn Reson Imaging. 2019;64:62-70. "
             "doi:10.1016/j.mri.2019.05.008",
    "synb0_2020": "Schilling KG, Blaber J, Hansen C, et al. Distortion correction of diffusion "
                  "weighted MRI without reverse phase-encoding scans or field-maps. PLoS One. "
                  "2020;15(7):e0236418. doi:10.1371/journal.pone.0236418",
    "syn": "Avants BB, Epstein CL, Grossman M, Gee JC. Symmetric diffeomorphic image registration "
           "with cross-correlation: evaluating automated labeling of elderly and neurodegenerative "
           "brain. Med Image Anal. 2008;12(1):26-41. doi:10.1016/j.media.2007.06.004",
    "fastwarp": "Köhler RM, Payonk JP, Neumann W-J. FastWarp: the GPU registration engine of Wyss DBS Localizer "
                "[software]. https://github.com/WyssCenter/fastwarp",
    "synthseg": "Billot B, Greve DN, Puonti O, Thielscher A, Van Leemput K, Fischl B, Dalca AV, Iglesias JE. SynthSeg: "
                "segmentation of brain MRI scans of any contrast and resolution without retraining. Med Image Anal. "
                "2023;86:102789. doi:10.1016/j.media.2023.102789",
    "tractcloud": "Xue T, Chen Y, Zhang C, Golby AJ, Makris N, Rathi Y, Cai W, Zhang F, O'Donnell LJ. TractCloud: "
                  "registration-free tractography parcellation with a novel local-global streamline point cloud "
                  "representation. In: MICCAI 2023. Lect Notes Comput Sci. 2023:409-419. "
                  "doi:10.1007/978-3-031-43993-3_40",
    "org_atlas": "Zhang F, Wu Y, Norton I, Rigolo L, Rathi Y, Makris N, O'Donnell LJ. An anatomically curated fiber "
                 "clustering white matter atlas for consistent white matter tract parcellation across the lifespan. "
                 "NeuroImage. 2018;179:429-447. doi:10.1016/j.neuroimage.2018.06.027",
    "syn_sdc": "Wang S, Peterson DJ, Gatenby JC, Li W, Grabowski TJ, Madhyastha TM. Evaluation of "
               "field map and nonlinear registration methods for correction of susceptibility "
               "artifacts in diffusion MRI. Front Neuroinform. 2017;11:17. "
               "doi:10.3389/fninf.2017.00017",
    "mni2009c":"Fonov V, Evans AC, Botteron K, Almli CR, McKinstry RC, Collins DL. Unbiased "
                "average age-appropriate atlases for pediatric studies. NeuroImage. "
                "2011;54(1):313-327. doi:10.1016/j.neuroimage.2010.07.033",
    "eddy": "Andersson JLR, Sotiropoulos SN. An integrated approach to correction for "
            "off-resonance effects and subject movement in diffusion MR imaging. NeuroImage. "
            "2016;125:1063-1078. doi:10.1016/j.neuroimage.2015.10.019",
    "eddy_repol": "Andersson JLR, Graham MS, Zsoldos E, Sotiropoulos SN. Incorporating outlier "
                  "detection and replacement into a non-parametric framework for movement and "
                  "distortion correction of diffusion MR images. NeuroImage. 2016;141:556-572. "
                  "doi:10.1016/j.neuroimage.2016.06.058",
    "n4": "Tustison NJ, Avants BB, Cook PA, et al. N4ITK: improved N3 bias correction. IEEE Trans "
          "Med Imaging. 2010;29(6):1310-1320. doi:10.1109/TMI.2010.2046908",
    "dti": "Basser PJ, Mattiello J, LeBihan D. MR diffusion tensor spectroscopy and imaging. "
           "Biophys J. 1994;66(1):259-267. doi:10.1016/S0006-3495(94)80775-1",
    "dti_wls": "Veraart J, Sijbers J, Sunaert S, Leemans A, Jeurissen B. Weighted linear least "
               "squares estimation of diffusion MRI parameters: strengths, limitations, and "
               "pitfalls. NeuroImage. 2013;81:335-346. doi:10.1016/j.neuroimage.2013.05.028",
    "csd": "Tournier JD, Calamante F, Connelly A. Robust determination of the fibre orientation "
           "distribution in diffusion MRI: non-negativity constrained super-resolved spherical "
           "deconvolution. NeuroImage. 2007;35:1459-1472. doi:10.1016/j.neuroimage.2007.02.016",
    "msmt_csd": "Jeurissen B, Tournier JD, Dhollander T, Connelly A, Sijbers J. Multi-tissue "
                "constrained spherical deconvolution for improved analysis of multi-shell diffusion "
                "MRI data. NeuroImage. 2014;103:411-426. doi:10.1016/j.neuroimage.2014.07.061",
    "response_tournier": "Tournier JD, Calamante F, Connelly A. Determination of the appropriate b "
                         "value and number of gradient directions for high-angular-resolution "
                         "diffusion-weighted imaging. NMR Biomed. 2013;26:1775-1786. doi:10.1002/nbm.3017",
    "response_dhollander": "Dhollander T, Mito R, Raffelt D, Connelly A. Improved white matter "
                           "response function estimation for 3-tissue constrained spherical "
                           "deconvolution. Proc Intl Soc Mag Reson Med. 2019;27:555",
    "gqi": "Yeh FC, Wedeen VJ, Tseng WYI. Generalized q-sampling imaging. IEEE Trans Med Imaging. "
           "2010;29:1626-1635. doi:10.1109/TMI.2010.2045126",
    "qa_tracking": "Yeh FC, Verstynen TD, Wang Y, Fernandez-Miranda JC, Tseng WYI. Deterministic "
                   "diffusion fiber tracking improved by quantitative anisotropy. PLoS One. "
                   "2013;8:e80713. doi:10.1371/journal.pone.0080713",
    "tractseg": "Wasserthal J, Neher P, Maier-Hein KH. TractSeg - Fast and accurate white matter tract "
                "segmentation. NeuroImage. 2018;183:239-253. doi:10.1016/j.neuroimage.2018.07.070",
    "gradcheck": "Jeurissen B, Leemans A, Sijbers J. Automated correction of improperly rotated "
                 "diffusion gradient orientations in diffusion weighted MRI. Med Image Anal. "
                 "2014;18(7):953-962. doi:10.1016/j.media.2014.05.012",
    "dki": "Jensen JH, Helpern JA, Ramani A, Lu H, Kaczynski K. Diffusional kurtosis imaging: the "
           "quantification of non-gaussian water diffusion by means of magnetic resonance imaging. Magn "
           "Reson Med. 2005;53:1432-1440. doi:10.1002/mrm.20508",
    "dcm2niix": "Li X, Morgan PS, Ashburner J, Smith J, Rorden C. The first step for neuroimaging data analysis: DICOM to "
                "NIfTI conversion. J Neurosci Methods. 2016;264:47-56. doi:10.1016/j.jneumeth.2016.03.001",
    "dki_tabesh": "Tabesh A, Jensen JH, Ardekani BA, Helpern JA. Estimation of tensors and tensor-derived "
                  "measures in diffusional kurtosis imaging. Magn Reson Med. 2011;65:823-836. doi:10.1002/mrm.22655",
    "mk_curve": "Zhang F, Ning L, O'Donnell LJ, Pasternak O. MK-curve - Characterizing the relation between mean "
                "kurtosis and alterations in the diffusion MRI signal. NeuroImage. 2019;196:68-80. "
                "doi:10.1016/j.neuroimage.2019.04.015",
    "mkt": "Hansen B, Lund TE, Sangill R, Jespersen SN. Experimentally and computationally fast method for "
           "estimation of a mean kurtosis. Magn Reson Med. 2013;69:1754-1760. doi:10.1002/mrm.24743",
    "kfa": "Glenn GR, Helpern JA, Tabesh A, Jensen JH. Quantitative assessment of diffusional kurtosis "
           "anisotropy. NMR Biomed. 2015;28:448-459. doi:10.1002/nbm.3271",
    "fwdti": "Pasternak O, Sochen N, Gur Y, Intrator N, Assaf Y. Free water elimination and mapping from "
             "diffusion MRI. Magn Reson Med. 2009;62:717-730. doi:10.1002/mrm.22055",
    "fwdti_multishell": "Hoy AR, Koay CG, Kecskemeti SR, Alexander AL. Optimization of a free water "
                        "elimination two-compartment model for diffusion tensor imaging. NeuroImage. "
                        "2014;103:323-333. doi:10.1016/j.neuroimage.2014.09.053",
    "noddi": "Zhang H, Schneider T, Wheeler-Kingshott CA, Alexander DC. NODDI: practical in vivo neurite "
             "orientation dispersion and density imaging of the human brain. NeuroImage. 2012;61:1000-1016. "
             "doi:10.1016/j.neuroimage.2012.03.072",
    "amico": "Daducci A, Canales-Rodriguez EJ, Zhang H, Dyrby TB, Alexander DC, Thiran JP. Accelerated "
             "microstructure imaging via convex optimization (AMICO) from diffusion MRI data. NeuroImage. "
             "2015;105:32-44. doi:10.1016/j.neuroimage.2014.10.026",

}


def write_provenance(output: str | Path, step: str, inputs: list, parameters: dict,
                     citations: list, summary: dict | None = None) -> Path:
    """Write <output stem>_provenance.json; chains with the inputs' provenance if present."""
    output = Path(output)
    name = output.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    prov_path = output.with_name(name + "_provenance.json")
    history = []
    for inp in inputs:
        p = Path(inp)
        stem = p.name
        for ext in (".nii.gz", ".nii"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
        prev = p.with_name(stem + "_provenance.json")
        if prev.exists():
            try:
                history = json.loads(prev.read_text(encoding="utf-8")).get("history", [])
            except (OSError, json.JSONDecodeError):
                pass
    history = history + [{
        "step": step,
        "software": f"dmriplat {__version__}",
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": [str(i) for i in inputs],
        "output": str(output),
        "parameters": parameters,
        "summary": summary or {},
        "cite": [CITATIONS[c] for c in citations],
    }]
    refs = []
    for h in history:
        for c in h["cite"]:
            if c not in refs:
                refs.append(c)
    prov_path.write_text(json.dumps({"history": history, "references": refs},
                                    indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return prov_path
