"""Write a Methods section for one processed subject, with numbered references.

Everything is read from the subject's output folder (pipeline.json and the per-step reports), so
the text describes what was actually run, with the parameters and quality numbers of this run.

    dmri-methods out/sub-01            # writes out/sub-01/METHODS.md and prints it

dmriplat implements every method itself (in Python, with optional compiled kernels); it does not
run FSL, MRtrix3, DSI Studio or TractSeg's own code. The text says so, and cites the papers that
describe each method, because readers and reviewers need to know which method was implemented,
not only which program ran it.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from . import __version__
from .references import REFS, doi_of

REPO_URL = "https://github.com/mohammadhadiaarabi/dmriplat"
_TOKEN = re.compile(r"\[@([a-z0-9_,]+)\]")


# --------------------------------------------------------------------------- helpers
def _resolve(p, out_dir: Path) -> Path | None:
    """Paths in pipeline.json are relative to where the run started; rebase them on out_dir."""
    if not p:
        return None
    p = Path(p)
    if p.exists():
        return p
    parts = p.parts
    if out_dir.name in parts:
        i = len(parts) - 1 - parts[::-1].index(out_dir.name)
        q = out_dir.joinpath(*parts[i + 1:])
        if q.exists():
            return q
    return None


def _load(p, out_dir) -> dict:
    q = _resolve(p, out_dir)
    if q is None:
        return {}
    try:
        return json.loads(q.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _n(x, nd=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    s = f"{x:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _int(x):
    try:
        return f"{int(x):,}"
    except (TypeError, ValueError):
        return "?"


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _shells_text(shells) -> tuple[str, list]:
    # some scanners write b = 1 or 5 for the b = 0 volumes; up to 50 is b = 0 everywhere in dmriplat
    dw = [s for s in shells if s.get("b", 0) > 50]
    b0 = sum(s["count"] for s in shells if s.get("b", 0) <= 50)
    parts = [f"b = {_n(s['b'], 0)} s/mm² ({s['count']} directions)" for s in dw]
    txt = (", ".join(parts[:-1]) + " and " + parts[-1]) if len(parts) > 1 else (parts[0] if parts else "")
    return f"{txt}, with {b0} b = 0 volume{'s' if b0 != 1 else ''}", [s["b"] for s in dw]


# --------------------------------------------------------------------------- the text
def methods_sections(out_dir, summary: dict | None = None) -> list[tuple[str, list[str]]]:
    """[(heading, [paragraph, ...]), ...]; paragraphs carry [@key,...] citation tokens.

    `summary` is the pipeline summary (the content of pipeline.json), read from out_dir if omitted."""
    out_dir = Path(out_dir)
    pj = summary if summary is not None else json.loads((out_dir / "pipeline.json").read_text(encoding="utf-8"))
    st = pj.get("steps", {})
    S: list[tuple[str, list[str]]] = []

    # --- data
    imp = _load(st.get("import", {}).get("report"), out_dir)
    im, gr, acq = imp.get("image", {}), imp.get("gradients", {}), imp.get("acquisition", {})
    meta = acq.get("metadata", {})
    data = []
    if im:
        shell_txt, dw_b = _shells_text(gr.get("shells", []))
        scanner = " ".join(str(meta[k]) for k in ("Manufacturer", "ManufacturersModelName") if meta.get(k))
        field = f"{_n(meta['MagneticFieldStrength'])} T " if meta.get("MagneticFieldStrength") else ""
        te = f", TE = {_n(meta['EchoTime'] * 1000, 0)} ms" if meta.get("EchoTime") else ""
        tr = f", TR = {_n(meta['RepetitionTime'], 1)} s" if meta.get("RepetitionTime") else ""
        vox = " × ".join(_n(v, 2) for v in im.get("voxel_sizes_mm", []))
        kind = "multi-shell" if len(set(dw_b)) > 1 else "single-shell"
        s = (f"Diffusion-weighted images were acquired{' on a ' + field + scanner + ' scanner' if scanner else ''} "
             f"with {kind} sampling: {shell_txt} ({gr.get('n_volumes', '?')} volumes; voxel size {vox} mm{te}{tr}).")
        if acq.get("phase_encoding_label"):
            s += (f" The phase-encoding direction was {acq['phase_encoding_label']}"
                  + (f" and the total readout time {_n(acq['total_readout_time_s'] * 1000, 1)} ms"
                     if acq.get("total_readout_time_s") else "") + ".")
        if meta.get("ConversionSoftware") == "dcm2niix":
            s += f" DICOM images were converted to NIfTI with dcm2niix {meta.get('ConversionSoftwareVersion', '')}".rstrip() + " [@dcm2niix]."
        data.append(s)
    sdc_rep = _load(st.get("sdc", {}).get("report"), out_dir)
    if sdc_rep.get("reference", "").startswith("reverse"):
        n = len(sdc_rep.get("b0_volumes_used", {}).get("reverse", []))
        data.append(f"A second series with reversed phase encoding ({n} b = 0 volumes used) was acquired for "
                    "distortion correction.")
    cc = _load(st.get("connectome", {}).get("summary"), out_dir)
    if str(cc.get("route", "")).startswith("T1") or st.get("cerebellum"):
        data.append("A T1-weighted image was used for tissue segmentation, parcellation and anatomical constraints.")
    S.append(("Data", data))

    # --- software statement
    S.append(("Software", [
        f"Images were processed with dmriplat {__version__} ({REPO_URL}), an open-source platform in which each "
        "method below is an independent implementation written from the published descriptions; FSL, MRtrix3, "
        "DSI Studio and the original TractSeg code were not run. Each step wrote a provenance record (inputs, "
        "parameters, software version and references) beside its output."]
        + ([f"Processing took {_n(pj['total_minutes'], 0)} minutes"
            + (f" on {pj['compute_device']}" if isinstance(pj.get("compute_device"), str) else "")
            + (f", with a peak memory use of {_n(pj['peak_memory_gb_max'], 1)} GB" if pj.get("peak_memory_gb_max") else "")
            + (f" on a computer with {_n(pj['system_memory_gb'], 1)} GB" if pj.get("peak_memory_gb_max") and pj.get("system_memory_gb") else "")
            + "."] if pj.get("total_minutes") else [])))

    # --- preprocessing
    pre = []
    gc = imp.get("gradient_check", {})
    if gc:
        pre.append("The gradient table was checked by whole-brain fibre tracking under each of the 24 possible axis "
                   "permutations and sign flips, keeping the one giving the longest mean streamline length "
                   f"[@gradcheck] (result: {gc.get('best_instruction', gc.get('best', '?')).rstrip('.').lower()}).")
    if "denoise" in st:
        pre.append("Thermal noise was removed by Marchenko–Pastur principal component analysis (MP-PCA) in local "
                   "sliding windows [@mppca], with the noise level estimated as in Cordero-Grande et al. [@mppca_exp2].")
    dg = st.get("degibbs", {})
    if dg.get("skipped"):
        pre.append(f"Gibbs ringing removal was not applied: {dg['skipped']}.")
    elif dg:
        pre.append("Gibbs ringing was removed by local sub-voxel shifts [@gibbs].")
    sl = st.get("slice_intensity", {})
    if sl.get("applied"):
        pre.append(f"An odd/even slice intensity difference typical of interleaved acquisition (median "
                   f"{_n(sl.get('median_abs_percent'), 1)}%) was measured on each shell and corrected.")
    sdc = st.get("sdc", {})
    if sdc.get("skipped"):
        pre.append(f"Susceptibility-induced distortion was NOT corrected: {sdc['skipped']}.")
    elif sdc_rep.get("reference", "").startswith("reverse"):
        pre.append("Susceptibility-induced off-resonance was estimated from the b = 0 volumes of both phase-encoding "
                   "directions with a coarse-to-fine B-spline field model and a rigid-body motion term between the "
                   "scans, following the approach of topup [@topup]. The b = 0 images of the two series correlated at "
                   f"{_n(sdc_rep.get('agreement_before'), 3)} before and {_n(sdc_rep.get('agreement_after'), 3)} after "
                   f"correction; the largest displacement was {_n(sdc_rep.get('max_displacement_mm'), 1)} mm.")
    elif sdc.get("route") == "fieldmap":
        pre.append("Susceptibility-induced off-resonance was taken from the B0 field map, converted to a voxel "
                   "displacement along the phase-encoding axis and applied during eddy-current correction.")
    elif sdc_rep.get("method") == "t1_register":
        pre.append("No reverse phase-encoded scan or field map was available, so susceptibility distortion was "
                   "corrected without a field map: the T1-weighted image was rigidly aligned to the mean b = 0 "
                   "image, its contrast was inverted to resemble a b = 0 image, and the b = 0 image was registered "
                   "to it by maximising local cross-correlation [@syn] with deformation restricted to the "
                   "phase-encoding axis and a smooth displacement field [@syn_sdc]; the field was applied to "
                   "every volume with Jacobian intensity modulation. The correlation of the b = 0 image with the "
                   f"inverted T1 was {_n(sdc_rep.get('agreement_before'), 3)} before and "
                   f"{_n(sdc_rep.get('agreement_after'), 3)} after correction; the largest displacement was "
                   f"{_n(sdc_rep.get('max_displacement_mm'), 1)} mm.")
    elif sdc:
        pre.append("No reverse phase-encoded scan or field map was available, so an undistorted b = 0 image was "
                   "synthesised from the T1-weighted image (Synb0-DisCo) [@synb0,synb0_2020] in MNI152 2009c space "
                   "[@mni2009c] and used as the target for field estimation [@topup].")
    ed = _load(st.get("eddy", {}).get("report"), out_dir)
    if ed:
        mo, ol, dr = ed.get("motion", {}), ed.get("outliers", {}), ed.get("signal_drift", {})
        s = (f"Eddy-current distortions ({ed.get('eddy_current_model', 'linear')} model) and head motion were "
             f"corrected together by registering every volume to a Gaussian-process prediction of the data, over "
             f"{ed.get('iterations', '?')} iterations [@eddy]; the susceptibility field was applied in the same "
             "single resampling. Slices with signal dropout were detected and replaced by their predictions "
             f"[@eddy_repol] ({ol.get('slices_replaced', 0)} slices, {_n(ol.get('percent_of_dw_slices'), 2)}% of "
             "diffusion-weighted slices), and the b-vectors were rotated with the head. ")
        if mo:
            s += (f"Maximum translation was {_n(mo.get('max_translation_mm'), 2)} mm and maximum rotation "
                  f"{_n(mo.get('max_rotation_deg'), 2)}°. ")
        if dr and str(dr.get("model", "")).lower() in ("", "none"):
            s += f"Signal drift was not corrected ({dr.get('reason', 'it could not be estimated')})."
        elif dr:
            s += (f"Signal drift across the session was modelled with a {dr.get('model', 'quadratic')} fit to the "
                  f"interleaved b = 0 volumes and removed [@vos_drift].")
        pre.append(s.strip())
    if "bias" in st:
        pre.append("The receive-coil intensity bias was removed with N4 [@n4].")
    pre.append("A brain mask was made from the mean diffusion-weighted image: Otsu's threshold [@otsu] defined a core, "
               "and after dividing the image by its smoothed level, voxels above 0.8 × the threshold that connected "
               "to the core were added, which keeps the brain stem and cerebellum where the coil leaves them dark. "
               "Quality control followed the PreQual report layout [@prequal].")
    S.append(("Preprocessing", pre))

    # --- microstructure
    mic = []
    tj = _load(st.get("tensor", {}).get("report"), out_dir)
    if tj:
        mic.append(f"The diffusion tensor [@dti] was fitted by weighted linear least squares [@dti_wls] to the "
                   f"{tj.get('volumes_used', '?')} volumes with b ≤ {_n(tj.get('max_b', 1500), 0)} s/mm², giving "
                   "fractional anisotropy (FA), mean (MD), axial (AD) and radial (RD) diffusivity. Median FA in the "
                   f"brain was {_n(tj.get('FA_median_brain'), 3)} and median MD in white matter (FA > 0.5) "
                   f"{_n(float(tj.get('MD_median_white_matter_mm2_s', 0)) * 1000, 2)} µm²/ms.")
    mrep = {}
    mdir = st.get("micro", {}).get("dir")
    if mdir and (_resolve(mdir, out_dir) or Path("_none")).exists():
        js = sorted(_resolve(mdir, out_dir).glob("*_micro.json")) + sorted(_resolve(mdir, out_dir).glob("*.json"))
        for j in js:
            try:
                d = json.loads(j.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "plan" in d:
                mrep = d
                break
    plan = mrep.get("plan", {})
    run, skipped = plan.get("run", {}), plan.get("skipped", {})
    if "dki" in run:
        mic.append("Diffusional kurtosis imaging [@dki] was fitted by constrained weighted least squares "
                   f"[@dki_tabesh] to shells up to b = {_n(run['dki'].get('max_b', 3000), 0)} s/mm², giving mean, axial "
                   "and radial kurtosis, the mean kurtosis tensor [@mkt] and kurtosis fractional anisotropy [@kfa].")
        rp = run["dki"].get("repair")
        if rp and rp.get("on"):
            mic.append(f"In {rp.get('implausible_brain_percent')}% of brain voxels the fit was physically implausible "
                       "(negative mean kurtosis, or negative apparent kurtosis in more than 10% of directions). There the "
                       "b = 0 signal was raised to half-way between the values giving zero and maximum mean kurtosis, "
                       "after the MK-Curve method [@mk_curve], and the model was fitted again "
                       f"({rp.get('repaired')} of {rp.get('implausible')} voxels repaired); other voxels were not changed.")
        elif rp:
            mic.append(f"Implausible (negative) kurtosis, in {rp.get('implausible_brain_percent')}% of brain voxels, "
                       "was not repaired; apparent kurtosis was clipped to 0-3.")
    if "fwdti" in run:
        multi = str(run["fwdti"].get("method", "")).startswith("multi")
        mic.append("A free-water elimination model separated an isotropic free-water compartment (D = 3 µm²/ms) "
                   "from the tissue tensor " + ("using several shells [@fwdti,fwdti_multishell]" if multi else
                   "using the single-shell regularised fit [@fwdti]") + ", giving free-water fraction and corrected FA and MD"
                   + ("." if multi else "; with one shell the estimate depends on the fit's prior, so its values should "
                      "only be compared within one protocol."))
    if "noddi" in run:
        mic.append("Neurite orientation dispersion and density imaging (NODDI) [@noddi] was fitted with the "
                   "linearised AMICO approach [@amico] (intra-neurite parallel diffusivity 1.7 µm²/ms, isotropic "
                   "3 µm²/ms), giving the neurite density index (NDI), orientation dispersion index (ODI) and "
                   "isotropic volume fraction.")
    for m, why in skipped.items():
        mic.append(f"{m.upper()} was not fitted: {why}.")
    S.append(("Microstructure", mic))

    # --- orientations
    ori = []
    fj = _load(st.get("fod", {}).get("report"), out_dir)
    if fj:
        tissues = fj.get("tissues", [])
        nt = len(tissues)
        nshell = len([b for b in fj.get("shells", []) if float(b) > 0])
        sel = fj.get("response_estimation", {}).get("selected_voxels", {})
        names = {"wm": "white-matter", "gm": "grey-matter", "csf": "CSF"}
        kind = ("multi-shell multi-tissue" if nshell > 1 else f"single-shell {({2: 'two', 3: 'three'}).get(nt, nt)}-tissue") if nt > 1 else "single-tissue"
        ori.append(f"Fibre orientation distributions were estimated by {kind} constrained spherical deconvolution "
                   f"[@csd{',msmt_csd' if nt > 1 else ''}] with maximal harmonic order l = {fj.get('lmax', 8)} for "
                   "white matter"
                   + (f" and an isotropic {' and '.join(t.upper() for t in tissues if t != 'wm')} compartment" if nt > 1
                      else "")
                   + (" (with one shell, grey matter cannot be separated from white matter and CSF)"
                      if nshell == 1 and "gm" not in tissues else "")
                   + ". Tissue response functions were estimated from the data by unsupervised selection of "
                   f"single-fibre {_join([names.get(t, t) for t in tissues])} voxels [@response_dhollander] with "
                   "iterative refinement of the single-fibre set [@response_tournier]"
                   + (" (" + _join([f"{_int(sel.get(t))} {names.get(t, t)}" for t in tissues]) + " voxels)" if sel else "")
                   + ".")
    if "gqi" in st:
        ori.append("Generalized q-sampling imaging [@gqi] gave model-free orientation distribution functions and "
                   "quantitative anisotropy (QA).")
    S.append(("Fibre orientations", ori))

    # --- tractography and bundles
    trk = []
    if st.get("tracking"):
        for name, t in st["tracking"].items():
            n = (t.get("stats") or {}).get("streamlines") or (t.get("stats") or {}).get("n_streamlines")
            trk.append(f"Whole-brain deterministic tractography followed the {name.upper()} peaks "
                       f"[@qa_tracking]{f' ({_int(n)} streamlines)' if n else ''}.")
    if st.get("tractseg"):
        tsj = _load(next(iter(st["tractseg"].values())).get("report"), out_dir)
        reg = tsj.get("registration", {})
        trk.append("Seventy-two white-matter bundles were segmented with the TractSeg network [@tractseg], applied to "
                   "the unthresholded peaks of the white-matter FOD after rigid alignment to MNI space"
                   + (f" (FA–template correlation {_n(reg.get('fa_template_correlation'), 2)})" if reg else "")
                   + "; the published network weights were run with ONNX Runtime.")
    if st.get("autotrack"):
        trk.append("Named bundles were also reconstructed with atlas-guided tracking (AutoTrack) [@autotrack].")
    fcj = _load(st.get("clusters", {}).get("summary"), out_dir)
    if fcj:
        trk.append(f"The {_int(fcj.get('classified', 0))} whole-brain streamlines of at least {_n(fcj.get('min_length_mm', 40), 0)} mm were "
                   "sorted into the 42 tracts of the ORG fibre clustering atlas [@org_atlas], eight of them superficial white "
                   "matter, with the TractCloud network [@tractcloud] (published weights, scores added over "
                   f"{fcj.get('comparisons', {}).get('draws', 3)} random whole-brain samples); {_int(fcj.get('named', 0))} were named, "
                   "and streamlines judged implausible or in unnamed clusters were left out. Left and right were separated at "
                   "the mid-plane found by aligning the FA map to its mirror image. Each diffusion measure was averaged over "
                   f"all points of a tract's streamlines (tracts with fewer than {fcj.get('min_streamlines', 10)} streamlines were left out).")
    if st.get("tractometry"):
        tm = next(iter(st["tractometry"].values()))
        trk.append(f"Tract profiles [@yeatman] sampled {', '.join(tm.get('metrics', []))} at 100 points along each "
                   f"bundle ({tm.get('bundles', '?')} bundles), weighting voxels by their distance from the bundle core.")
    mk = _load(st.get("markov", {}).get("summary"), out_dir)
    if mk:
        trk.append("Bundle densities were also computed exactly as the visiting probabilities of an absorbing Markov "
                   f"chain on the fibre directions (turning limit {_n(mk.get('angle_deg'), 0)}°), after the MPAT method "
                   "[@mpat], instead of by sampling streamlines.")
    S.append(("Tractography and bundles", trk))

    # --- add-ons: other programs, described with their own words
    from .addons import results as addon_results
    ext = []
    for r in addon_results(out_dir):
        given = ", ".join(f"{k} = {v}" for k, v in (r.get("params") or {}).items())
        made = ", ".join(o["name"] for o in r["outputs"])
        ext.append(f"{r['module_title']} was run with the external program {r['title']}{' ' + r['version'] if r.get('version') else ''}"
                   f"{' (' + r['homepage'] + ')' if r.get('homepage') else ''}, as an add-on of dmriplat"
                   f"{' (' + given + ')' if given else ''}{'; it produced: ' + made if made else ''}."
                   + (f" Reference: {r['citation']}." if r.get("citation") else " [ADD THE REFERENCE OF THIS PROGRAM]"))
    if ext:
        S.append(("Additional programs", ext))

    # --- connectome
    con = []
    if cc:
        trk_p, par = cc.get("tracking", {}), cc.get("parameters", {})
        sf = cc.get("sift2", {})
        atl = list(cc.get("atlases", {}))
        names = {"dk": "Desikan–Killiany [@desikan]", "schaefer": "Schaefer [@schaefer] with Tian subcortex [@tian]",
                 "tian": "Tian subcortex [@tian]"}
        an = []
        for a in atl:
            for k, v in names.items():
                if a.startswith(k) and v not in an:
                    an.append(v)
        rg = cc.get("registration", {})
        q = rg.get("pass2") or rg
        fw = str(q.get("method", "")).startswith("FastWarp")
        bcs = " [@brainchop]"
        s = (("The T1-weighted image was aligned to the ICBM 2009b template with rigid, affine and symmetric "
              f"diffeomorphic (SyN [@syn]) registration in FastWarp {q.get('version', '')} [@fastwarp]. " if fw else
              "The T1-weighted image was aligned to the ICBM 2009b template (affine, then demons). ")
             + "It was segmented into five tissue types and rigidly aligned to the diffusion data"
             + (f"; the Desikan–Killiany regions came from the subject's own T1 (BrainChop{bcs})"
                if any(a.startswith("dk") for a in atl) else "") + ". "
             if str(cc.get("route", "")).startswith("T1") else "")
        s += (f"Anatomically constrained [@act] probabilistic tractography (second-order integration over FOD "
              f"samples, iFOD1-style [@ifod1]; step {_n(par.get('step_mm'), 2)} mm, angle {_n(par.get('angle_deg'), 1)}°, "
              f"FOD cutoff {_n(par.get('cutoff'), 2)}, length {par.get('length_mm', ['?', '?'])[0]}–"
              f"{par.get('length_mm', ['?', '?'])[-1]} mm, seeded at the {par.get('seeding', 'GM–WM interface')}) "
              f"produced {_int(trk_p.get('streamlines'))} streamlines. SIFT2 [@sift2] weighted the streamlines so their "
              f"density matched the FOD")
        if sf:
            s += (f" (fixel correlation {_n(sf.get('fixel_TD_FD_correlation_before'), 2)} → {_n(sf.get('after'), 2)})")
        s += (". Streamline ends were assigned to the nearest region within "
              f"{_n(par.get('assignment_radius_mm', 4), 1)} mm, following micapipe [@micapipe]"
              + (f", for the {' and '.join(an)} parcellations" if an else "") + ".")
        con.append(s)
        con.append("Global measures (density, characteristic path length, global efficiency, clustering, "
                   "modularity) were computed on the weighted connectomes [@rubinov].")
    S.append(("Structural connectome", con))

    # --- regions from the b0
    rg = _load(st.get("regions", {}).get("summary"), out_dir)
    if rg:
        S.append(("Brain regions", [
            f"{rg.get('regions', 32)} brain regions were labelled on the mean b = 0 image, without a T1-weighted image, with the "
            "SynthSeg 2.0 network [@synthseg]. Each diffusion measure was averaged over the voxels of a region "
            f"(regions with fewer than {rg.get('min_voxels', 10)} voxels were left out). Region volumes were not analysed, because "
            "volumes from a b = 0 image are biased."]))

    # --- cerebellum
    ce = _load(st.get("cerebellum", {}).get("summary"), out_dir)
    cer = []
    if ce:
        atl = ce.get("atlases", {})
        fn = []
        if "mdtb10" in atl:
            fn.append("the multi-domain task battery atlas [@king2019]")
        if any(a.startswith("buckner") for a in atl):
            fn.append("the resting-state networks of Buckner et al. [@buckner2011] (matching the cortical networks "
                      "of Yeo et al. [@yeo2011])")
        if any(a.startswith("nettekoven") for a in atl):
            fn.append("the hierarchical functional atlas [@nettekoven2024]")
        cer.append("The cerebellum was registered to the SUIT template [@suit2006] and labelled with its lobules "
                   "[@suit2009] and deep nuclei [@nuclei2011]" + (", and with " + _join(fn) if fn else "") + ".")
        tr = ce.get("tracking", {})
        cer.append(f"In total, {_int(tr.get('streamlines'))} streamlines were seeded in {tr.get('seeds', 'the cerebellar white matter')}"
                   f" and assigned to the {len(ce.get('bundles', {}))} cerebellar pathways of the cerebellar "
                   "tractography atlas [@cerebellar_tracts] with its multi-subject bundle classification "
                   "[@guevara2012]; cerebello-cerebral connectomes were built between cerebellar and cerebral "
                   "regions.")
    S.append(("Cerebellum", cer))
    return [(h, p) for h, p in S if p]


# --------------------------------------------------------------------------- numbering and rendering
def _number(sections):
    order: list[str] = []
    for _, paras in sections:
        for p in paras:
            for grp in _TOKEN.findall(p):
                for k in grp.split(","):
                    if k in REFS and k not in order:
                        order.append(k)
    num = {k: i + 1 for i, k in enumerate(order)}

    def repl(m):
        ns = sorted({num[k] for k in m.group(1).split(",") if k in num})
        if not ns:
            return ""
        runs, start = [], ns[0]
        for a, b in zip(ns, ns[1:] + [None]):
            if b != a + 1:
                runs.append(f"{start}" if start == a else (f"{start},{a}" if a == start + 1 else f"{start}–{a}"))
                start = b
        return "[" + ",".join(runs) + "]"

    out = [(h, [re.sub(r"\s+([.,;])", r"\1", _TOKEN.sub(repl, p)) for p in paras]) for h, paras in sections]
    return out, order


def build_methods(out_dir, summary: dict | None = None) -> dict:
    """{'sections': [(heading, [text])], 'references': [(n, key, text, doi)], 'markdown': str, 'html': str}."""
    secs, order = _number(methods_sections(out_dir, summary))
    refs = [(i + 1, k, REFS[k], doi_of(REFS[k])) for i, k in enumerate(order)]
    md = ["# Methods", ""]
    for h, paras in secs:
        md += [f"## {h}", ""] + [p + "\n" for p in paras]
    md += ["## References", ""] + [f"{n}. {t}" for n, _, t, _ in refs]
    md.append("")
    md.append("_Generated by dmriplat from this subject's processing records. Check it against your study before "
              "use, and add what dmriplat cannot know (participants, ethics, statistics)._")
    h = []
    for head, paras in secs:
        h.append(f"<h4>{html.escape(head)}</h4>")
        h += [f"<p>{html.escape(p)}</p>" for p in paras]
    h.append("<h4>References</h4><ol class='refs'>")
    for n, _, t, d in refs:
        txt = html.escape(t)
        if d:
            txt = txt.replace(html.escape(d), f"<a href='https://doi.org/{html.escape(d)}' target='_blank' "
                                              f"rel='noopener'>{html.escape(d)}</a>")
        h.append(f"<li>{txt}</li>")
    h.append("</ol>")
    plain = "\n\n".join(f"{hd}\n" + "\n\n".join(ps) for hd, ps in secs)
    plain += "\n\nReferences\n" + "\n".join(f"{n}. {t}" for n, _, t, _ in refs)
    return {"sections": secs, "references": refs, "markdown": "\n".join(md), "html": "\n".join(h), "text": plain}


def write_methods(out_dir, summary: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    m = build_methods(out_dir, summary)
    p = out_dir / "METHODS.md"
    p.write_text(m["markdown"], encoding="utf-8")
    return p


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="dmri-methods", description="Write a Methods section with references for "
                                 "one processed subject (from its pipeline.json).")
    ap.add_argument("out_dir", help="the subject's output folder (contains pipeline.json)")
    a = ap.parse_args(argv)
    p = write_methods(a.out_dir)
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")


if __name__ == "__main__":
    main()
