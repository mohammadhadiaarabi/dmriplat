"""Every paper dmriplat cites, in one place (Vancouver style, with DOIs).

The per-file provenance uses the same texts (``provenance.CITATIONS``). Entries without a DOI
are conference abstracts or software, cited as their authors ask.
"""

from __future__ import annotations

import re

from .provenance import CITATIONS

EXTRA = {
    "vos_drift": "Vos SB, Tax CMW, Luijten PR, Ourselin S, Leemans A, Froeling M. The importance of correcting "
                 "for signal drift in diffusion MRI. Magn Reson Med. 2017;77(1):285-299. doi:10.1002/mrm.26124",
    "jones2004": "Jones DK. The effect of gradient sampling schemes on measures derived from diffusion tensor MRI: "
                 "a Monte Carlo study. Magn Reson Med. 2004;51(4):807-815. doi:10.1002/mrm.20033",
    "otsu": "Otsu N. A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern. "
            "1979;9(1):62-66. doi:10.1109/TSMC.1979.4310076",
    "ifod1": "Tournier JD, Calamante F, Connelly A. MRtrix: diffusion tractography in crossing fiber regions. "
             "Int J Imaging Syst Technol. 2012;22(1):53-66. doi:10.1002/ima.22005",
    "act": "Smith RE, Tournier JD, Calamante F, Connelly A. Anatomically-constrained tractography: improved "
           "diffusion MRI streamlines tractography through effective use of anatomical information. NeuroImage. "
           "2012;62(3):1924-1938. doi:10.1016/j.neuroimage.2012.06.005",
    "sift2": "Smith RE, Tournier JD, Calamante F, Connelly A. SIFT2: Enabling dense quantitative assessment of "
             "brain white matter connectivity using streamlines tractography. NeuroImage. 2015;119:338-351. "
             "doi:10.1016/j.neuroimage.2015.06.092",
    "micapipe": "Cruces RR, Royer J, Herholz P, et al. Micapipe: A pipeline for multimodal neuroimaging and "
                "connectome analysis. NeuroImage. 2022;263:119612. doi:10.1016/j.neuroimage.2022.119612",
    "schaefer": "Schaefer A, Kong R, Gordon EM, et al. Local-global parcellation of the human cerebral cortex from "
                "intrinsic functional connectivity MRI. Cereb Cortex. 2018;28(9):3095-3114. doi:10.1093/cercor/bhx179",
    "yeo2011": "Yeo BTT, Krienen FM, Sepulcre J, et al. The organization of the human cerebral cortex estimated by "
               "intrinsic functional connectivity. J Neurophysiol. 2011;106(3):1125-1165. doi:10.1152/jn.00338.2011",
    "tian": "Tian Y, Margulies DS, Breakspear M, Zalesky A. Topographic organization of the human subcortex unveiled "
            "with functional connectivity gradients. Nat Neurosci. 2020;23(11):1421-1432. "
            "doi:10.1038/s41593-020-00711-6",
    "desikan": "Desikan RS, Ségonne F, Fischl B, et al. An automated labeling system for subdividing the human "
               "cerebral cortex on MRI scans into gyral based regions of interest. NeuroImage. 2006;31(3):968-980. "
               "doi:10.1016/j.neuroimage.2006.01.021",
    "brainchop": "Masoud M, Hu F, Plis S. Brainchop: In-browser MRI volumetric segmentation and rendering. J Open "
                 "Source Softw. 2023;8(83):5098. doi:10.21105/joss.05098",
    "rubinov": "Rubinov M, Sporns O. Complex network measures of brain connectivity: uses and interpretations. "
               "NeuroImage. 2010;52(3):1059-1069. doi:10.1016/j.neuroimage.2009.10.003",
    "yeatman": "Yeatman JD, Dougherty RF, Myall NJ, Wandell BA, Feldman HM. Tract profiles of white matter "
               "properties: automating fiber-tract quantification. PLoS One. 2012;7(11):e49790. "
               "doi:10.1371/journal.pone.0049790",
    "autotrack": "Yeh FC. Population-based tract-to-region connectome of the human brain and its hierarchical "
                 "topology. Nat Commun. 2022;13(1):4933. doi:10.1038/s41467-022-32595-4",
    "mpat": "rokemlab. MPAT: Markov probabilistic tractography [software]. https://github.com/rokemlab/mpat "
            "(BSD-2-Clause).",
    "suit2006": "Diedrichsen J. A spatially unbiased atlas template of the human cerebellum. NeuroImage. "
                "2006;33(1):127-138. doi:10.1016/j.neuroimage.2006.05.056",
    "suit2009": "Diedrichsen J, Balsters JH, Flavell J, Cussans E, Ramnani N. A probabilistic MR atlas of the human "
                "cerebellum. NeuroImage. 2009;46(1):39-46. doi:10.1016/j.neuroimage.2009.01.045",
    "nuclei2011": "Diedrichsen J, Maderwald S, Küper M, et al. Imaging the deep cerebellar nuclei: a probabilistic "
                  "atlas and normalization procedure. NeuroImage. 2011;54(3):1786-1794. "
                  "doi:10.1016/j.neuroimage.2010.10.035",
    "king2019": "King M, Hernandez-Castillo CR, Poldrack RA, Ivry RB, Diedrichsen J. Functional boundaries in the "
                "human cerebellum revealed by a multi-domain task battery. Nat Neurosci. 2019;22(8):1371-1378. "
                "doi:10.1038/s41593-019-0436-x",
    "buckner2011": "Buckner RL, Krienen FM, Castellanos A, Diaz JC, Yeo BTT. The organization of the human "
                   "cerebellum estimated by intrinsic functional connectivity. J Neurophysiol. 2011;106(5):2322-2345. "
                   "doi:10.1152/jn.00339.2011",
    "nettekoven2024": "Nettekoven C, Zhi D, Shahshahani L, et al. A hierarchical atlas of the human cerebellum for "
                      "functional precision mapping. Nat Commun. 2024;15(1):8376. doi:10.1038/s41467-024-52371-w",
    "cerebellar_tracts": "Carrasco Guerrero D, Vidal Barraza N, Riquelme P, Castelló ME, Yang JYM, Bendersky M, "
                         "Hernández C, Guevara P. A multi-subject tractography atlas of human cerebellar connections. "
                         "Brain Struct Funct. 2026;231:176. doi:10.1007/s00429-026-03209-2",
    "guevara2012": "Guevara P, Duclap D, Poupon C, et al. Automatic fiber bundle segmentation in massive tractography "
                   "datasets using a multi-subject bundle atlas. NeuroImage. 2012;61(4):1083-1099. "
                   "doi:10.1016/j.neuroimage.2012.02.071",
    "greedy": "Yushkevich PA, Pluta J, Wang H, Wisse LEM, Das S, Wolk D. Fast automatic segmentation of hippocampal "
              "subfields and medial temporal lobe subregions in 3 Tesla and 7 Tesla T2-weighted MRI. Alzheimers "
              "Dement. 2016;12(7S):P126-P127. doi:10.1016/j.jalz.2016.06.205",
}
EXTRA = {k: v for k, v in EXTRA.items() if v}

REFS = {**CITATIONS, **EXTRA}


def doi_of(text: str) -> str | None:
    m = re.search(r"doi:\s*(10\.\S+?)\.?$", text)
    return m.group(1) if m else None
