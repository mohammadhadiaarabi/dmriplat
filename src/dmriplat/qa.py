"""PreQual-style QA report for a dmri-preproc run: an interactive HTML page (default) and,
on request, the multi-page PDF.

Pages: summary with flagged checks · gradients · SNR/CNR and noise · Gibbs · distortion
correction · motion, eddy currents and outliers · bias field · tensor fit · references.
Every number on the summary page comes from the step reports written during the run.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .gradcheck import brain_mask  # noqa: E402
from .gradients import GradientTable  # noqa: E402

A4 = (8.27, 11.69)
OK, CHECK, INFO = "OK", "CHECK", "info"


def _load(p):
    return np.asarray(nib.load(str(p)).dataobj, np.float32)


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, TypeError, json.JSONDecodeError):
        return {}


def _mid(shape):
    return [s // 2 for s in shape[:3]]


def _show(ax, img, title, cmap="gray", vmin=None, vmax=None, rgb=False):
    ax.imshow(np.transpose(img, (1, 0, 2)) if rgb else img.T, origin="lower", cmap=None if rgb else cmap,
              vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def _three(fig, gs_row, vol, title, **kw):
    c = _mid(vol.shape)
    rgb = kw.pop("rgb", False)
    views = [(vol[:, :, c[2]], "axial"), (vol[:, c[1], :], "coronal"), (vol[c[0], :, :], "sagittal")]
    for i, (img, name) in enumerate(views):
        _show(fig.add_subplot(gs_row[i]), img, f"{title} · {name}", rgb=rgb, **kw)


class _Pages:
    """Stands in for PdfPages: every figure is kept as a PNG (with its title) for the HTML report
    and, when a PDF is wanted, also written to it."""

    def __init__(self, pdf=None, dpi: int = 96):
        self.pdf, self.dpi, self.pages = pdf, dpi, []

    def savefig(self, fig, **kw):
        import io
        if self.pdf is not None:
            self.pdf.savefig(fig, **kw)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.dpi, facecolor=kw.get("facecolor", fig.get_facecolor()))
        title = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) is not None else ""
        if not title and fig.texts:
            title = fig.texts[0].get_text()
        self.pages.append({"kind": "figure", "title": title, "png": buf.getvalue()})

    def text(self, title, lines):
        self.pages.append({"kind": "text", "title": title, "lines": list(lines)})


def _text_page(pdf, title, lines, size=8.5):
    if isinstance(pdf, _Pages):
        pdf.text(title, lines)
        if pdf.pdf is None:
            return
        pdf = pdf.pdf
    fig = plt.figure(figsize=A4)
    fig.text(0.06, 0.96, title, fontsize=14, weight="bold", va="top")
    y = 0.92
    for line in lines:
        wrapped = textwrap.wrap(line, 120) or [""]
        for w in wrapped:
            colour = "#b00020" if w.startswith("CHECK") else "black"
            fig.text(0.06, y, w, fontsize=size, va="top", family="monospace", color=colour)
            y -= 0.017
            if y < 0.04:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=A4)
                y = 0.96
    pdf.savefig(fig)
    plt.close(fig)


def snr_cnr(data, grad: GradientTable, mask, sigma_map=None) -> dict:
    """SNR = mean b0 / σ; CNR per shell = std across directions / σ (medians in the brain).
    σ: the MP-PCA noise map if available, else the spread between b0 volumes."""
    b0 = data[..., grad.is_b0]
    if sigma_map is not None and (mask & (sigma_map > 0)).sum() >= 10:
        sigma = np.median(sigma_map[mask & (sigma_map > 0)])
        src = "MP-PCA noise map"
    elif b0.shape[-1] > 1:
        sigma = np.median(np.std(b0[mask], axis=1, ddof=1))
        src = "spread between b0 volumes"
    else:
        return {"note": "no noise estimate available"}
    out = {"sigma": float(sigma), "sigma_source": src,
           "snr_b0": float(np.median(b0[mask].mean(1)) / sigma)}
    for sh in grad.shells():
        if grad.is_b0[sh["indices"][0]]:
            continue
        out[f"cnr_b{sh['b']:g}"] = float(np.median(np.std(data[mask][:, sh["indices"]], axis=1)) / sigma)
    return out


def build_report(out_dir, summary: dict, imported, fit, formats=("html",)) -> Path:
    """Write QA_report.html (interactive, self-contained) and, if "pdf" is in `formats`,
    QA_report.pdf. Returns the HTML path (or the PDF's when only a PDF is asked for)."""
    from contextlib import nullcontext
    out = Path(out_dir)
    pdf_path = out / "QA_report.pdf"
    steps = summary["steps"]
    pre = Path(summary["preprocessed"])
    img = nib.load(str(pre))
    data = np.asarray(img.dataobj, np.float32)
    grad = GradientTable.from_fsl(str(pre).replace(".nii.gz", ".bval"),
                                  str(pre).replace(".nii.gz", ".bvec"), img.affine)
    mask = fit.mask
    noise = _load(steps["denoise"]["noise"]) if "denoise" in steps and "noise" in steps["denoise"] else None
    metrics = snr_cnr(data, grad, mask, noise)
    imp_rep = _json(steps["import"]["report"])
    sdc_rep = _json(steps["sdc"].get("report")) if "report" in steps.get("sdc", {}) else None
    has_eddy = "report" in steps.get("eddy", {})
    eddy_rep = _json(steps["eddy"]["report"]) if has_eddy else {}
    tens_rep = _json(steps["tensor"]["report"])

    # ---- flagged checks ------------------------------------------------------------------
    checks = []

    def add(ok, label, value):
        checks.append((OK if ok else CHECK, label, value))
    gc = imp_rep.get("gradient_check") or {}
    add(gc.get("status") == "ok", "Gradient orientation", f"{gc.get('status')}: table as given "
        f"{gc.get('current_mean_length_mm')} mm vs best alternative "
        f"{(gc.get('ranking') or [{}, {}])[1].get('mean_length_mm') if len(gc.get('ranking', [])) > 1 else '-'} mm")
    if "snr_b0" in metrics:
        add(metrics["snr_b0"] > 15, "SNR (b0)", f"{metrics['snr_b0']:.1f} (σ from {metrics['sigma_source']})")
        for k, v in metrics.items():
            if k.startswith("cnr_b"):
                add(v > 1.0, f"CNR shell {k[5:]}", f"{v:.2f}")
    if steps.get("sdc", {}).get("warning"):
        add(False, "Distortion correction", "NOT corrected: " + steps["sdc"]["skipped"])
    if sdc_rep and steps.get("sdc", {}).get("route") == "fieldmap":
        gain = sdc_rep.get("agreement_after", 0) - sdc_rep.get("agreement_before", 0)
        add(gain > 0, "Distortion: B0 field map",
            f"b0 vs field-map magnitude {sdc_rep.get('agreement_before')} → {sdc_rep.get('agreement_after')}; "
            f"99th-pct shift {sdc_rep.get('max_displacement_mm')} mm; unwrapped {sdc_rep.get('wrapped_fraction')} "
            f"of voxels ({sdc_rep.get('units_detected', sdc_rep.get('units'))})")
        add(not sdc_rep.get("warning"), "Distortion: field sign decided",
            f"{sdc_rep.get('sign_note')}; other sign {sdc_rep.get('agreement_other_sign')}")
        pc = str(sdc_rep.get("pe_axis_check", ""))
        if pc and not pc.startswith("not tested"):
            add(not pc.startswith("WARNING"), "Distortion: phase-encoding axis", pc.replace("WARNING: ", ""))
        if sdc_rep.get("t1_agreement_after") is not None:
            b4, af = sdc_rep["t1_agreement_before"], sdc_rep["t1_agreement_after"]
            add(af >= b4 - 0.01, "Distortion: b0 vs T1 (independent)", f"{b4} → {af}")
    elif sdc_rep:
        add(sdc_rep.get("agreement_after", 0) > 0.9, "Distortion: b0 agreement",
            f"{sdc_rep.get('agreement_before')} → {sdc_rep.get('agreement_after')} "
            f"({sdc_rep.get('reference')})")
        susp = any(f.get("code") == "pe_axis_suspect" for f in sdc_rep.get("findings", []))
        add(not susp, "Distortion: phase-encoding axis vs images",
            f"axis {sdc_rep.get('pe_axis')} ({sdc_rep.get('agreement_after')}); other axes "
            + ", ".join(f"{k} {v.get('agreement')}" for k, v in (sdc_rep.get('pe_axis_check') or {}).items()))
    sl = steps.get("slice_intensity")
    if sl:
        shells = ", ".join(f"b={k}: {v:+.1f}%" for k, v in sl.get("odd_minus_even_percent_by_shell", {}).items())
        if sl.get("applied") and "same_sign_share_by_shell" not in sl:
            lost = (eddy_rep.get("outliers") or {}).get("slices_replaced", 0)
            add(not lost, "Odd/even slice intensity",
                f"corrected by a version before 0.43 ({shells})" + (
                    f"; with {lost} lost slices this can change healthy slices: process this scan again" if lost else ""))
        elif sl.get("applied"):
            add(sl.get("median_abs_percent_after", 0) < 1.0, "Odd/even slice intensity",
                f"odd vs even slices {shells}; corrected (now {sl.get('median_abs_percent_after')}%)")
        else:
            add(True, "Odd/even slice intensity", f"no constant difference between odd and even slices ({shells}); not corrected")
    mo = eddy_rep.get("motion", {})
    if has_eddy:
        add(mo.get("max_translation_mm", 0) < 3 and mo.get("max_rotation_deg", 0) < 3, "Head motion",
            f"max {mo.get('max_translation_mm')} mm / {mo.get('max_rotation_deg')}°, mean FD "
            f"{mo.get('mean_framewise_displacement_mm')} mm (incl. jitter)")
    else:
        add(True, "Motion and eddy correction", "not run in this workflow (data taken as already corrected)")
    dr = eddy_rep.get("signal_drift") or {}
    if dr.get("model") not in (None, "none"):
        add(dr.get("relative_change", 0) < 0.10, "Signal drift over the scan (b0)",
            f"{100 * dr['relative_change']:.1f} % ({dr['model']} fit to {dr['b0_volumes']} b0s; corrected"
            + (", unusually large: check the scanner/protocol" if dr.get("relative_change", 0) >= 0.10 else "") + ")")
    elif dr:
        add(True, "Signal drift over the scan (b0)", "not estimable (" + dr.get("reason", "") + ")")
    dc = eddy_rep.get("diffusion_contrast") or {}
    if dc:
        worst = max(abs(v["change"]) for v in dc.values())
        add(worst < 0.10, "Diffusion contrast kept by eddy (DW/b0)",
            ", ".join(f"b{b}: {v['before']:.3f} → {v['after']:.3f}" for b, v in dc.items()))
    ol = eddy_rep.get("outliers", {})
    if has_eddy:
        add(ol.get("percent_of_dw_slices", 0) < 2, "Slice dropouts replaced",
            f"{ol.get('slices_replaced')} slices in {ol.get('volumes_affected')} volumes "
            f"({ol.get('percent_of_dw_slices')} % of diffusion slices)")
    vol_ml = float(mask.sum() * np.prod(img.header.get_zooms()[:3]) / 1000)
    add(700 < vol_ml < 2500, "Brain mask volume", f"{vol_ml:.0f} ml (adult brain ≈ 1000–1600 ml)")
    add(tens_rep.get("residual_rms_median", 1) < 0.08, "Tensor fit residual (median, / S0)",
        f"{tens_rep.get('residual_rms_median')}")
    add(tens_rep.get("negative_eigenvalue_fraction", 1) < 0.01, "Negative eigenvalues",
        f"{100 * tens_rep.get('negative_eigenvalue_fraction', 0):.2f} % of brain voxels")
    vr = np.array(tens_rep.get("volume_residual", []))
    if vr.size:
        # compare each volume with others of the same b-value: b0 volumes fit S0 and
        # naturally sit at a different residual level (first version flagged every b0)
        vidx = np.array(tens_rep["volume_indices"], int)
        vb = np.round(grad.bvals[vidx] / 100) * 100
        bad = []
        for b in np.unique(vb):
            sel = np.flatnonzero(vb == b)
            if len(sel) < 5:
                continue
            r = vr[sel]
            med, mad = np.median(r), 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-6
            bad += [int(vidx[i]) for i in sel[(r - med) / mad > 4]]
        add(not bad, "Volumes with unusual tensor residual",
            (", ".join(map(str, sorted(bad))) + " (vs same b-value)") if bad else "none")

    findings = []
    for name, rep in (("import", imp_rep), ("distortion", sdc_rep or {})):
        for f in rep.get("findings", []):
            if f.get("level") in ("warning", "error"):
                findings.append(f"[{name}] {f['message']}")
    try:  # the same checks as data, for the study workspace (dmriplat.cohort)
        (out / "qa_checks.json").write_text(json.dumps({
            "checks": [{"ok": c[0] == OK, "label": c[1], "value": str(c[2])} for c in checks],
            "metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in metrics.items()},
            "brain_volume_ml": round(vol_ml, 1), "findings": findings}, indent=2) + "\n", encoding="utf-8")
    except Exception:  # never let this stop the report
        pass

    plt.rcParams["savefig.dpi"] = 150          # streamlines and peaks are rasterised at this resolution
    with (PdfPages(pdf_path) if "pdf" in formats else nullcontext()) as real_pdf:
        pdf = _Pages(real_pdf)
        im = imp_rep.get("image", {})
        acq = imp_rep.get("acquisition", {})
        lines = [f"Input: {Path(summary['input']).name}", f"Folder: {Path(summary['input']).parent}"[:110],
                 f"Image: {' × '.join(map(str, im.get('shape', [])))}, voxels "
                 f"{im.get('voxel_sizes_mm')} mm, stored {im.get('orientation')}",
                 "Shells: " + ", ".join(f"b={s['b']:g}×{s['count']}" for s in imp_rep.get("gradients", {}).get("shells", [])),
                 f"Phase encoding: {acq.get('phase_encoding_voxel')} ({acq.get('phase_encoding_label')}), "
                 f"readout {acq.get('total_readout_time_s')} s",
                 f"Scanner: {acq.get('metadata', {}).get('Manufacturer', '?')} "
                 f"{acq.get('metadata', {}).get('ManufacturersModelName', '')} "
                 f"{acq.get('metadata', {}).get('MagneticFieldStrength', '?')} T",
                 "", "Steps (seconds):"]
        mem = summary.get("peak_memory_gb") or {}
        for k, v in summary["timings_s"].items():
            lines.append(f"   {k:48s} {v:8.1f}" + (f"   {mem[k]:5.2f} GB" if k in mem else ""))
        for k in ("degibbs", "sdc"):
            if "skipped" in steps.get(k, {}):
                lines.append(f"   {k}: skipped ({steps[k]['skipped']})")
        lines += [f"   total {summary['total_minutes']} min"
                  + (f", peak memory {summary['peak_memory_gb_max']} GB" if summary.get("peak_memory_gb_max") else ""),
                  "", "Checks:"]
        for status, label, value in checks:
            lines.append(f"{status:5s} {label:42s} {value}")
        if findings:
            lines += ["", "Warnings from the steps:"] + [f"CHECK {f}" for f in findings]
        _text_page(pdf, "dmriplat QA report", lines)

        # ---- gradients
        fig = plt.figure(figsize=A4)
        fig.suptitle("Gradient table (world frame) and orientation check", fontsize=12)
        ax = fig.add_subplot(2, 1, 1, projection="3d")
        orig = GradientTable.from_fsl(steps["import"]["report"].replace("_import.json", ".bval"),
                                      steps["import"]["report"].replace("_import.json", ".bvec"),
                                      imported.image.affine)
        for sh in grad.shells():
            if grad.is_b0[sh["indices"][0]]:
                continue
            g0 = orig.bvecs[sh["indices"]]
            g1 = grad.bvecs[sh["indices"]]
            ax.scatter(*g0.T, s=14, label=f"b={sh['b']:g} as acquired")
            ax.scatter(*g1.T, s=4, marker="x", color="k")
        ax.set_title("dots: acquired; crosses: rotated with the head by eddy", fontsize=8)
        ax.legend(fontsize=7)
        ax2 = fig.add_subplot(2, 1, 2)
        rk = gc.get("ranking", [])[:8]
        ax2.barh([r["transform"] for r in rk][::-1], [r["mean_length_mm"] for r in rk][::-1])
        ax2.set_xlabel("mean streamline length (mm) for each axis flip/swap")
        ax2.set_title("Gradient orientation check: the table as given should be longest", fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- noise / SNR
        if noise is not None:
            fig = plt.figure(figsize=A4)
            fig.suptitle(f"Noise and SNR/CNR (σ = {metrics.get('sigma', 0):.2f}, {metrics.get('sigma_source')})", fontsize=11)
            gs = fig.add_gridspec(3, 3)
            _three(fig, [gs[0, i] for i in range(3)], noise, "noise σ (MP-PCA)", cmap="magma")
            res = _load(steps["denoise"]["residual"])
            vol = int(np.flatnonzero(~grad.is_b0)[len(np.flatnonzero(~grad.is_b0)) // 2])
            s = metrics.get("sigma", 1)
            _three(fig, [gs[1, i] for i in range(3)], res[..., vol], f"removed by denoising (vol {vol})",
                   cmap="RdBu_r", vmin=-3 * s, vmax=3 * s)
            ax = fig.add_subplot(gs[2, :])
            keys = [k for k in metrics if k.startswith(("snr", "cnr"))]
            bars = ax.bar(keys, [metrics[k] for k in keys])
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
            ax.set_title("SNR (b0) and CNR per shell (std across directions / σ, brain median)", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ---- Gibbs
        if "degibbs" in steps and "output" in steps["degibbs"]:
            before = _load(steps["degibbs"]["input"])[..., 0]
            after = _load(steps["degibbs"]["output"])[..., 0]
            fig = plt.figure(figsize=A4)
            fig.suptitle("Gibbs ringing removal (first volume)", fontsize=12)
            gs = fig.add_gridspec(3, 3)
            v = np.percentile(before, 99.5)
            _three(fig, [gs[0, i] for i in range(3)], before, "before", vmin=0, vmax=v * 0.7)
            _three(fig, [gs[1, i] for i in range(3)], after, "after", vmin=0, vmax=v * 0.7)
            d = before - after
            dm = np.percentile(np.abs(d), 99.5)
            _three(fig, [gs[2, i] for i in range(3)], d, "removed", cmap="RdBu_r", vmin=-dm, vmax=dm)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ---- distortion correction
        if sdc_rep:
            pair = _load(steps["sdc"]["b0_pair"])
            fig = plt.figure(figsize=A4)
            fig.suptitle(f"Susceptibility distortion correction ({sdc_rep.get('reference')})", fontsize=10)
            gs = fig.add_gridspec(3, 3)
            v = np.percentile(pair, 99.5)
            _three(fig, [gs[0, i] for i in range(3)], pair[..., 0], "main b0, corrected", vmin=0, vmax=v)
            _three(fig, [gs[1, i] for i in range(3)], pair[..., 1], "reference, corrected", vmin=0, vmax=v)
            if steps["sdc"].get("field_hz"):
                f = _load(steps["sdc"]["field_hz"])
                _three(fig, [gs[2, i] for i in range(3)], f * mask, "field (Hz)", cmap="RdBu_r", vmin=-100, vmax=100)
            if steps["sdc"].get("route") == "fieldmap":
                fig.axes[3].set_title("field-map magnitude (undistorted reference)", fontsize=7) if len(fig.axes) > 3 else None
            fig.text(0.06, 0.01, f"agreement {sdc_rep.get('agreement_before')} → {sdc_rep.get('agreement_after')}; "
                     f"99th-pct displacement {sdc_rep.get('max_displacement_mm')} mm; PE check {sdc_rep.get('pe_axis_check')}",
                     fontsize=7)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            pdf.savefig(fig)
            plt.close(fig)

        # ---- motion, eddy currents, outliers
        if has_eddy:
            par = np.genfromtxt(steps["eddy"]["params"], names=True, delimiter="\t")
            fig = plt.figure(figsize=A4)
            fig.suptitle("Head motion, eddy currents and slice dropouts", fontsize=12)
            ax = fig.add_subplot(4, 1, 1)
            for k in ("tx_mm", "ty_mm", "tz_mm"):
                ax.plot(par["volume"], par[k], ".-", lw=0.8, label=k)
            ax.set_ylabel("mm")
            ax.legend(fontsize=7, ncol=3)
            ax = fig.add_subplot(4, 1, 2)
            for k in ("rx_deg", "ry_deg", "rz_deg"):
                ax.plot(par["volume"], par[k], ".-", lw=0.8, label=k)
            ax.set_ylabel("degrees")
            ax.legend(fontsize=7, ncol=3)
            ax = fig.add_subplot(4, 1, 3)
            ax.plot(par["volume"], par["framewise_displacement_mm"], ".-", lw=0.8, color="k")
            ax.set_ylabel("FD (mm)")
            ax.set_title("framewise displacement (includes ~0.1–0.2 mm estimation jitter)", fontsize=8)
            ax = fig.add_subplot(4, 1, 4)
            ol_tab = np.genfromtxt(steps["eddy"]["outliers"], names=True, delimiter="\t")
            grid = np.zeros((len(par), data.shape[2]))
            if ol_tab.size:
                ol_tab = np.atleast_1d(ol_tab)
                grid[ol_tab["volume"].astype(int), ol_tab["slice"].astype(int)] = 1
            ax.imshow(grid.T, aspect="auto", origin="lower", cmap="Reds", interpolation="nearest")
            ax.set_xlabel("volume")
            ax.set_ylabel("slice")
            ax.set_title("slices replaced as signal dropouts", fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ---- bias field
        if "bias" in steps:
            fig = plt.figure(figsize=A4)
            fig.suptitle("Bias field (N4, estimated on the mean low-b DWI)", fontsize=12)
            gs = fig.add_gridspec(2, 3)
            bf = _load(steps["bias"]["field"])
            _three(fig, [gs[0, i] for i in range(3)], bf * mask, "field", cmap="coolwarm", vmin=0.5, vmax=1.5)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ---- tensor
        fig = plt.figure(figsize=A4)
        fig.suptitle("Tensor fit (b ≤ %g)" % tens_rep.get("max_b", 1500), fontsize=12)
        gs = fig.add_gridspec(5, 3)
        _three(fig, [gs[0, i] for i in range(3)], fit.fa * mask, "FA", vmin=0, vmax=1)
        _three(fig, [gs[1, i] for i in range(3)], fit.md * mask, "MD (mm²/s)", vmin=0, vmax=3e-3)
        cfa = np.clip(fit.colour_fa(img.affine) * 1.6, 0, 1)
        _three(fig, [gs[2, i] for i in range(3)], cfa, "colour FA", rgb=True)
        rr = fit.residual_rms * mask
        _three(fig, [gs[3, i] for i in range(3)], rr, "fit residual / S0", cmap="hot", vmin=0,
               vmax=float(np.percentile(rr[mask], 99)))
        ax = fig.add_subplot(gs[4, :])
        if vr.size:
            ax.bar(tens_rep["volume_indices"], vr, color="0.4")
            ax.set_xlabel("volume")
            ax.set_ylabel("median |residual| / S0")
            ax.set_title("per-volume tensor residual (outlying volumes are listed on page 1)", fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- fibre orientations, tractography, bundles (when run)
        _micro_page(pdf, steps, mask)
        _recon_pages(pdf, steps, img, fit.fa * mask)
        _autotrack_page(pdf, steps, steps["tensor"]["mask"])
        _tractometry_pages(pdf, steps)
        _markov_pages(pdf, steps)
        _clusters_page(pdf, steps)
        _regions_page(pdf, steps)
        _cerebellum_pages(pdf, steps)
        _t1_page(pdf, steps)
        _connectome_page(pdf, steps)

        # ---- references
        prov = _json(Path(summary["preprocessed"]).with_name(Path(summary["preprocessed"]).name.replace(".nii.gz", "_provenance.json")))
        tprov = _json(Path(steps["tensor"]["FA"]).with_name(Path(steps["tensor"]["FA"]).name.replace(".nii.gz", "_provenance.json")))
        refs = []
        for r in (prov.get("references", []) + tprov.get("references", [])):
            if r not in refs:
                refs.append(r)
        hist = [f"{i + 1}. {h['step']}: {json.dumps(h.get('parameters', {}))[:160]}"
                for i, h in enumerate(prov.get("history", []))]
        _text_page(pdf, "Processing history and references",
                   ["Steps applied to the preprocessed series:"] + hist + ["", "Cite:"] + [f"• {r}" for r in refs]
                   + ["", "Method design: PreQual (Cai et al., Magn Reson Med 2021)."], size=7.5)
    if "html" not in formats:
        return pdf_path
    from .qa_html import write_html
    ctx = {"summary": summary, "checks": checks, "findings": findings, "metrics": metrics, "import": imp_rep,
           "sdc": sdc_rep or {}, "eddy": eddy_rep, "tensor": tens_rep, "grad": grad, "img": img, "fit": fit,
           "mask": mask, "data": data, "history": hist, "references": refs}
    return write_html(out / "QA_report.html", ctx, pdf.pages)


def _recon_pages(pdf, steps: dict, img, fa_masked) -> None:
    """Pages for MSMT-CSD, GQI, tractography and TractSeg outputs, when present."""
    from .viz import show_peaks, show_streamlines
    aff = img.affine
    if "fod" in steps:
        o = steps["fod"]
        rep = _json(o["report"])
        fig = plt.figure(figsize=A4)
        fig.suptitle("Multi-shell multi-tissue CSD (Jeurissen 2014)", fontsize=12)
        gs = fig.add_gridspec(3, 3)
        rgb = _load(o["tissue_rgb"])
        pk = _load(o["peaks"])
        none = np.full(pk.shape, np.nan)
        for i, plane in enumerate(("axial", "coronal", "sagittal")):
            show_peaks(fig.add_subplot(gs[0, i]), rgb, none, aff, plane, rgb=True,
                       title=f"tissues ({plane}): red CSF, green GM, blue WM")
        show_peaks(fig.add_subplot(gs[1, :2]), fa_masked, pk, aff, "coronal", lw=0.8,
                   title="FOD peaks over FA, mid-coronal (colour = direction)")
        ax = fig.add_subplot(gs[1, 2])
        resp = rep.get("responses", {}).get("wm")
        if resp:
            from .models.sh import zonal_basis
            x = np.linspace(0, 1, 50)
            for b, row in zip(resp["shells"], resp["coefs"]):
                lm = 2 * (len(row) - 1)
                ax.plot(np.degrees(np.arccos(x)), zonal_basis(x, lm) @ np.array(row), label=f"b={b}")
            ax.set_xlabel("angle to fibre (°)")
            ax.set_title("WM response per shell", fontsize=8)
            ax.legend(fontsize=6)
        ax = fig.add_subplot(gs[2, :])
        ax.axis("off")
        txt = [f"tissues: {', '.join(rep.get('tissues', []))}; lmax {rep.get('lmax')}; voxels {rep.get('voxels')}",
               f"median tissue signal fractions: {rep.get('tissue_signal_fraction_median')}",
               f"residual RMS / b0 (median): {rep.get('residual_rms_median')}",
               f"voxels with 0/1/2/3 peaks (%): {rep.get('peaks_per_voxel_percent')}",
               f"timings (s): {rep.get('timings')}"]
        ax.text(0, 1, "\n".join(txt), va="top", fontsize=8, family="monospace")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    if "gqi" in steps:
        o = steps["gqi"]
        rep = _json(o["report"])
        fig = plt.figure(figsize=A4)
        fig.suptitle("Generalized q-sampling imaging (Yeh 2010)", fontsize=12)
        gs = fig.add_gridspec(3, 3)
        qa = _load(o["qa"])
        pk = _load(o["peaks"])
        none = np.full(pk.shape, np.nan)
        vmax = float(np.percentile(qa[..., 0][qa[..., 0] > 0], 99)) if (qa[..., 0] > 0).any() else 1
        for i, plane in enumerate(("axial", "coronal", "sagittal")):
            show_peaks(fig.add_subplot(gs[0, i]), np.clip(qa[..., 0] / vmax, 0, 1), none, aff, plane,
                       title=f"QA (first fibre), {plane}")
        show_peaks(fig.add_subplot(gs[1, :2]), np.clip(qa[..., 0] / vmax, 0, 1), pk, aff, "coronal", lw=0.8,
                   title="GQI peaks over QA, mid-coronal")
        iso = _load(o["iso"])
        show_peaks(fig.add_subplot(gs[1, 2]), iso, none, aff, "axial", title="ISO (free water = 1)")
        ax = fig.add_subplot(gs[2, :])
        ax.axis("off")
        ax.text(0, 1, "\n".join(f"{k}: {v}" for k, v in rep.items() if k != "conventions"), va="top",
                fontsize=8, family="monospace")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    tracks = steps.get("tracking", {})
    if tracks:
        from .tracking import load_streamlines
        fig = plt.figure(figsize=A4, facecolor="black")
        fig.suptitle("Deterministic tractography (Yeh 2013 scheme)", fontsize=12, color="white")
        gs = fig.add_gridspec(len(tracks), 3)
        for r, (name, t) in enumerate(tracks.items()):
            sl = load_streamlines(t["tck"])
            st = t.get("stats", {})
            for i, (view, slab) in enumerate((("axial", (5, 25)), ("coronal", (-15, 5)), ("sagittal", (-8, 8)))):
                ax = fig.add_subplot(gs[r, i])
                show_streamlines(ax, sl, view, slab=slab, n_max=15000, lw=0.3, alpha=0.7,
                                 title=f"{name.upper()}: {st.get('streamlines')} streamlines, {view}")
                ax.title.set_color("white")
        fig.tight_layout()
        pdf.savefig(fig, facecolor="black")
        plt.close(fig)
    segs = steps.get("tractseg", {})
    if segs:
        import nibabel as nib
        from .tractseg.pipeline import BUNDLES
        from .viz import canonical
        show = [("CST_left", 0), ("AF_left", 0), ("IFO_left", 0), ("ILF_left", 0), ("UF_left", 0),
                ("SLF_II_left", 0), ("CG_left", 0), ("OR_left", 2), ("CC", 2), ("MCP", 1), ("FX_left", 0),
                ("ATR_left", 0)]
        loaded = {}
        for name, t in segs.items():
            loaded[name] = canonical(np.asarray(nib.load(t["segmentation"]).dataobj) > 0, aff)[0]
        bg3, _ = canonical(fa_masked, aff)
        names = list(loaded)
        a = loaded[names[0]]
        b = loaded[names[1]] if len(names) > 1 else None
        fig = plt.figure(figsize=A4)
        title = "TractSeg bundles (Wasserthal 2018)"
        if b is not None:
            title += f" — yellow both, magenta {names[0].upper()} only, green {names[1].upper()} only"
        fig.suptitle(title, fontsize=9)
        gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, 1.1])
        for k, (bn, axis) in enumerate(show):
            ax = fig.add_subplot(gs[k // 3, k % 3])
            i = BUNDLES.index(bn)
            bg = bg3.max(axis=axis)
            rgb = np.repeat((bg / max(bg.max(), 1e-6))[..., None] * 0.55, 3, -1)
            pa = a[..., i].max(axis=axis)
            if b is not None:
                pb = b[..., i].max(axis=axis)
                rgb[pa & ~pb] = [0.95, 0.25, 0.75]
                rgb[pb & ~pa] = [0.2, 0.9, 0.3]
                rgb[pa & pb] = [1, 0.85, 0.2]
                d = 2 * (a[..., i] & b[..., i]).sum() / max(a[..., i].sum() + b[..., i].sum(), 1)
                lab = f"{bn}  Dice {d:.2f}"
            else:
                rgb[pa] = [1, 0.85, 0.2]
                lab = bn
            ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower")
            ax.set_title(lab, fontsize=7)
            ax.axis("off")
        ax = fig.add_subplot(gs[4, :])
        if b is not None:
            dice = [2 * (a[..., i] & b[..., i]).sum() / max(a[..., i].sum() + b[..., i].sum(), 1)
                    for i in range(len(BUNDLES))]
            ax.bar(range(len(BUNDLES)), dice, color="0.4")
            ax.set_xticks(range(len(BUNDLES)))
            ax.set_xticklabels(BUNDLES, rotation=90, fontsize=4)
            ax.set_ylim(0, 1)
            ax.set_title(f"Dice per bundle, {names[0].upper()} vs {names[1].upper()} input "
                         f"(median {np.median(dice):.2f})", fontsize=8)
        else:
            ax.axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def _bundle_projections(fig, cell, bundle_dir):
    """Side and top views of each bundle's streamlines (when the 3D renderer is not installed).
    Returns the left axis (for the caption)."""
    from matplotlib.collections import LineCollection
    from .tracking import load_streamlines
    files = sorted(Path(bundle_dir).glob("*.tck"))
    sub = cell.subgridspec(1, 2, wspace=0.05)
    colours = plt.cm.tab10(np.linspace(0, 1, 10))
    rng = np.random.default_rng(0)
    first = None
    for k, (title, i, j, flip) in enumerate((("side (left)", 1, 2, False), ("top", 0, 1, True))):
        a = fig.add_subplot(sub[k])
        first = first or a
        a.set_aspect("equal")
        a.axis("off")
        for c, f in enumerate(files):
            sl = load_streamlines(f)
            if not sl:
                continue
            pick = rng.choice(len(sl), min(300, len(sl)), replace=False)
            a.add_collection(LineCollection([np.asarray(sl[p])[:, [i, j]] for p in pick],
                                            colors=[colours[c % 10]], linewidths=0.3, alpha=0.6, rasterized=True,
                                            label=f.stem.replace("_", " ")[:34] if k == 1 else None))
        a.autoscale()
        if flip:
            a.invert_xaxis()
        a.text(0.5, -0.04, title, transform=a.transAxes, ha="center", va="top", fontsize=6)
        if k == 1 and files:
            a.legend(fontsize=4.5, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return first


def _tractometry_pages(pdf, steps: dict) -> None:
    """One page per tract-profile run: the profile figure and the method."""
    for name, r in (steps.get("tractometry") or {}).items():
        png = Path(r["dir"]) / "tract_profiles.png"
        if not png.exists():
            continue
        fig = plt.figure(figsize=A4)
        fig.suptitle(f"Tract profiles ({name.replace('_', ', ')}): {r.get('bundles', '?')} bundles", fontsize=11)
        ax = fig.add_axes([0.03, 0.08, 0.94, 0.86])
        ax.imshow(plt.imread(str(png)))
        ax.axis("off")
        fig.text(0.04, 0.03, "Each map sampled at 100 nodes along each bundle: outlier streamlines removed and node values "
                 "weighted by Mahalanobis distance from the bundle core (Yeatman 2012); every streamline point assigned "
                 "to its nearest core node (Chandio 2020). Nodes run L→R, P→A or I→S. Values: profiles.tsv.",
                 fontsize=6.5, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)


def _markov_pages(pdf, steps: dict) -> None:
    """Markov tractography: bundle densities, the table against the reference streamlines, the
    density-weighted profiles and the Markov connectome's agreement with SIFT2."""
    mk = steps.get("markov")
    if not mk:
        return
    d = Path(mk["dir"])
    try:
        rep = json.loads((d / "markov.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rep = {}
    for kind in mk.get("sources", []):
        sd = d / kind
        fig = plt.figure(figsize=A4)
        fig.suptitle(f"Markov tractography ({kind} bundles): exact densities, no streamline sampling", fontsize=11)
        y = 0.94
        if (sd / "densities.png").exists():
            ax = fig.add_axes([0.03, 0.47, 0.94, 0.46])
            ax.imshow(plt.imread(str(sd / "densities.png")))
            ax.axis("off")
            y = 0.45
        rows = [ln.split("\t") for ln in (sd / "bundles.tsv").read_text(encoding="utf-8").splitlines()] if (sd / "bundles.tsv").exists() else []
        if rows:
            keep = ["bundle", "expected_streamlines", "mean_length_mm", "volume_ml", "dice_with_reference", "low_weight_nodes"]
            idx = [rows[0].index(k) for k in keep if k in rows[0]]
            txt = "\n".join("  ".join(f"{r[i][:22]:<22}" if j == 0 else f"{r[i]:>11}" for j, i in enumerate(idx))
                            for r in rows[:46])
            fig.text(0.04, y, txt, va="top", fontsize=4.6, family="monospace")
            if "flag" in rows[0]:
                fi = rows[0].index("flag")
                fl = [f"{r[0]}: {r[fi]}" for r in rows[1:] if len(r) > fi and r[fi]]
                if fl:
                    fig.text(0.55, y, f"Check before use ({len(fl)}):\n" + "\n".join(fl[:40]), va="top",
                             fontsize=4.6, color="#b00020", wrap=True)
        fig.text(0.04, 0.025, "Tracking written as an absorbing Markov chain on (voxel, 26 directions) states with "
                 "doubleODF transitions and solved exactly (after MPAT, rokemlab). Expected streamlines: per one "
                 "streamline seeded in every white-matter voxel of the bundle. dice_with_reference: voxels above 1% "
                 f"of the peak density vs the reference streamlines. Tissues: {rep.get('tissues', '?')}.",
                 fontsize=6.5, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        png = sd / "tract_profiles.png"
        if png.exists():
            fig = plt.figure(figsize=A4)
            fig.suptitle(f"Density-weighted tract profiles (Markov, {kind})", fontsize=11)
            ax = fig.add_axes([0.03, 0.08, 0.94, 0.86])
            ax.imshow(plt.imread(str(png)))
            ax.axis("off")
            fig.text(0.04, 0.03, "Each voxel counts with its expected number of bundle-streamline visits; nodes with "
                     "under 5% of the mean node weight are ok = 0 in profiles.tsv (usually the cortical ends).",
                     fontsize=6.5, wrap=True)
            pdf.savefig(fig)
            plt.close(fig)
    con = {k: v for k, v in (rep.get("connectome") or {}).items() if k != "chain"}
    for name, info in con.items():
        fig = plt.figure(figsize=A4)
        fig.suptitle(f"Markov connectome: {name} (exact, seed-free)", fontsize=11)
        png = d / "connectome" / name / "markov_vs_sift2.png"
        if png.exists():
            ax = fig.add_axes([0.03, 0.62, 0.94, 0.3])
            ax.imshow(plt.imread(str(png)))
            ax.axis("off")
        g = info.get("graph") if isinstance(info.get("graph"), dict) else {}
        lines = [
            f"Interface seeds: {info.get('seed_voxels')}; {100 * info.get('fraction_of_seeds_connecting', 0):.0f}% of "
            f"their streamlines connect two parcels ({info.get('seconds')} s, {info.get('iterations')} iterations, "
            f"{info.get('engine', '?')} solver)",
            f"Edges: {info.get('edges_all')} with any probability; {info.get('edges_after_threshold')} with at least "
            f"{info.get('threshold_expected_streamlines')} expected streamline (density "
            f"{info.get('density_after_threshold')}, {100 * info.get('weight_kept_after_threshold', 1):.1f}% of the weight)"
            + (f"; SIFT2: {info['edges_sift2']} (density {info.get('density_sift2')})" if "edges_sift2" in info else ""),
        ]
        if "log_weight_r_with_sift2" in info:
            lines.append(f"Agreement with SIFT2 on shared edges: log-weight r = {info['log_weight_r_with_sift2']}")
        if g:
            lines.append("Graph measures on the thresholded matrix: " + ", ".join(f"{k} {v}" for k, v in g.items()))
        lines.append("Files: connectome_markov.txt (all pairs), connectome_markov_thresholded.txt (used for the graph "
                     "measures), graph_measures.json. Weights are expected streamlines with one streamline seeded per "
                     "grey/white interface voxel; they are not SIFT2-calibrated.")
        fig.text(0.05, 0.58, "\n\n".join(lines), va="top", fontsize=7.5, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)


def _clusters_page(pdf, steps: dict) -> None:
    fc = steps.get("clusters")
    if not fc or not (Path(fc["dir"]) / "tracts.tsv").exists():
        return
    d = Path(fc["dir"])
    rows = [ln.split("\t") for ln in (d / "tracts.tsv").read_text(encoding="utf-8").splitlines()]
    head = rows[0]
    rows = [dict(zip(head, r)) for r in rows[1:]]
    fig = plt.figure(figsize=A4)
    fig.suptitle("Fibre clusters: whole-brain streamlines sorted into named tracts (TractCloud)", fontsize=11)
    if (d / "clusters.png").exists():
        ax = fig.add_axes([0.08, 0.53, 0.84, 0.43])
        ax.imshow(plt.imread(str(d / "clusters.png")))
        ax.axis("off")
    by = {}
    for r in rows:
        by.setdefault(r["tract"].removesuffix("_left").removesuffix("_right"), []).append(r)

    def cell(r, k):
        v = r.get(k) or ""
        return "–" if not v else f"{1000 * float(v):.2f}" if k == "mean_MD" else f"{float(v):.2f}" if k.startswith("mean_") else v
    show = [("streamlines", "lines")] + [(k, n) for k, n in (("mean_FA", "FA"), ("mean_MD", "MD×10³")) if k in head]
    lines = [f"{'tract':<16}" + "".join(f"{n + ' L':>{w}}{n + ' R':>{w}}" for _, n in show for w in (len(n) + 4,))]
    for t, rr in by.items():
        lines.append(f"{t:<16}" + "".join(
            f"{cell(rr[0], k):>{len(n) + 4}}{cell(rr[1], k) if len(rr) > 1 else '':>{len(n) + 4}}" for k, n in show))
    half = (len(lines) + 2) // 2
    for x, part in ((0.05, lines[:half]), (0.52, lines[:1] + lines[half:])):
        fig.text(x, 0.51, "\n".join(part), va="top", fontsize=6, family="monospace")
    try:
        js = json.loads((d / "clusters.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        js = {}
    warn = js.get("warnings", [])
    fig.text(0.05, 0.20, "\n".join([f"[WARNING] {w}" for w in warn] + [
        f"{js.get('streamlines', 0):,} streamlines: {js.get('named', 0):,} named, {js.get('short', 0):,} shorter than "
        f"{js.get('min_length_mm', 40):g} mm (left out),",
        f"{js.get('implausible', 0):,} judged implausible, {js.get('unnamed', 0):,} in clusters without a name.",
        "Tracts that cross the middle have one value. Sup-…: superficial white matter. Counts depend on the tracking.",
        "All measures: FIBRE_CLUSTERS/tracts.tsv. Research use only."]),
        va="top", fontsize=7.5, color="C3" if warn else "k")
    pdf.savefig(fig)
    plt.close(fig)


def _regions_page(pdf, steps: dict) -> None:
    rg = steps.get("regions")
    if not rg or not (Path(rg["dir"]) / "regions.tsv").exists():
        return
    d = Path(rg["dir"])
    rows = [ln.split("\t") for ln in (d / "regions.tsv").read_text(encoding="utf-8").splitlines()]
    head, rows = rows[0], rows[1:]
    fig = plt.figure(figsize=A4)
    fig.suptitle("Brain regions found on the b0 image (SynthSeg, no T1)", fontsize=11)
    if (d / "regions.png").exists():
        ax = fig.add_axes([0.1, 0.56, 0.8, 0.38])
        ax.imshow(plt.imread(str(d / "regions.png")))
        ax.axis("off")
    show = [c for c in ("mean_FA", "mean_MD", "mean_NODDI_NDI", "mean_NODDI_ODI", "mean_DKI_MK", "mean_FW_F") if c in head][:4]
    side = {r[1]: r for r in rows}
    names = [n[5:] for n in side if n.startswith("Left-")]

    def cell(n, c):
        v = side.get(n, [""] * len(head))[head.index(c)]
        return "–" if not v else f"{1000 * float(v):.2f}" if c == "mean_MD" else f"{float(v):.2f}"
    short = {"mean_MD": "MD×10³", "mean_NODDI_NDI": "NDI", "mean_NODDI_ODI": "ODI", "mean_DKI_MK": "MK", "mean_FW_F": "free water"}
    lines = [f"{'region':<24}" + "".join(f"{short.get(c, c[5:]) + ' L':>13}{short.get(c, c[5:]) + ' R':>13}" for c in show)]
    lines += [f"{n:<24}" + "".join(f"{cell('Left-' + n, c):>13}{cell('Right-' + n, c):>13}" for c in show) for n in names]
    fig.text(0.05, 0.53, "\n".join(lines), va="top", fontsize=7, family="monospace")
    try:
        warn = json.loads((d / "regions.json").read_text(encoding="utf-8")).get("warnings", [])
    except (OSError, ValueError):
        warn = []
    fig.text(0.05, 0.31, "\n".join([f"[WARNING] {w}" for w in warn] + [
        "Average of each map in the region (MD in 10⁻³ mm²/s). All measures: REGIONS/regions.tsv.",
        "The regions come from the b0 image: use them to average measures, not as volumes. Research use only."]),
        va="top", fontsize=7.5, color="C3" if warn else "k", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def _cerebellum_pages(pdf, steps: dict) -> None:
    cb = steps.get("cerebellum")
    if not cb:
        return
    d = Path(cb["dir"])
    try:
        rep = json.loads((d / "cerebellum.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    fig = plt.figure(figsize=A4)
    fig.suptitle("Cerebellum: parcellations (cerebellum-only registration)", fontsize=11)
    if (d / "cerebellum_parcellations.png").exists():
        ax = fig.add_axes([0.03, 0.2, 0.94, 0.72])
        ax.imshow(plt.imread(str(d / "cerebellum_parcellations.png")))
        ax.axis("off")
    q = rep.get("registration", {})
    lines = [f"Cerebellum {q.get('cerebellum_ml')} ml; cerebellum-only registration: overlap with the template cerebellum "
             f"(Dice) {q.get('cerebellum_dice')}, intensity correlation {q.get('cerebellum_correlation')}, "
             f"{100 * (q.get('template_cerebellum_covered') or 0):.0f}% of the template cerebellum inside the field of view "
             f"({q.get('seconds')} s)"]
    for a, info in rep.get("atlases", {}).items():
        lines.append(f"{a} ({info['kind']}): {info['nodes']} parcels, {info['volume_ml']} ml — {info['description']}")
    fig.text(0.05, 0.17, "\n".join(lines), va="top", fontsize=7, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)
    bun = rep.get("bundles") or {}
    if bun:
        fig = plt.figure(figsize=A4)
        fig.suptitle("Cerebellar tracts (multi-subject atlas; Carrasco Guerrero et al. 2026)", fontsize=11)
        if (d / "cerebellar_bundles.png").exists():
            ax = fig.add_axes([0.03, 0.62, 0.94, 0.3])
            ax.imshow(plt.imread(str(d / "cerebellar_bundles.png")))
            ax.axis("off")
        def _s(v, nd=1):
            return "" if v is None or v == "" else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))
        txt = "\n".join(f"{b:<8} {r['name'][:46]:<46} {r['pathway'][:24]:<24} {r['streamlines']:>7}"
                        f" {_s(r.get('mean_length_mm')):>7} {_s(r.get('mean_FA'), 3):>8}"
                        for b, r in bun.items())
        fig.text(0.04, 0.6, f"{'bundle':<8} {'pathway name':<46} {'group':<24} {'stream.':>7} {'len mm':>7} {'FA':>8}\n"
                 + txt, va="top", fontsize=5.6, family="monospace")
        tr = rep.get("tracking", {})
        fig.text(0.04, 0.1, f"{tr.get('streamlines')} streamlines seeded in {tr.get('seeds')}; "
                 f"{100 * rep.get('classified_fraction', 0):.0f}% classified into an atlas bundle with the atlas's own "
                 "distance (d_NE) and per-bundle thresholds. Bundles reaching below the field of view (spinal, ICP) "
                 "are truncated when the acquisition stops above the medulla.", fontsize=6.5, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
    for a, info in (rep.get("connectomes") or {}).items():
        png = d / f"cerebellum_networks_{a}.png"
        if not png.exists():
            continue
        fig = plt.figure(figsize=A4)
        fig.suptitle(f"Cerebello-cerebral connectivity by network ({a} × {info.get('cerebral_atlas')})", fontsize=11)
        ax = fig.add_axes([0.03, 0.5, 0.94, 0.42])
        ax.imshow(plt.imread(str(png)))
        ax.axis("off")
        lines = [f"{g}: {v.get('streamlines', '')} streamlines, cerebello-cerebral {v.get('cerebello_cerebral')}"
                 for g, v in info.items() if isinstance(v, dict) and "cerebello_cerebral" in v]
        fig.text(0.05, 0.46, "\n".join(lines) + "\n\nBuckner et al. defined each cerebellar network by its coupling "
                 "with the contralateral cerebral network of the same name; a structural connectome that respects "
                 "that organisation has a contralateral same-network share above chance. Streamlines are inferred "
                 "routes through pons and thalamus, not synaptic connections.", va="top", fontsize=7, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)


def _autotrack_page(pdf, steps: dict, mask_path) -> None:
    ats = steps.get("autotrack", {})
    if not ats:
        return
    import subprocess
    import sys
    import tempfile
    from ._subproc import NO_WINDOW
    fig = plt.figure(figsize=A4)
    fig.suptitle("Atlas-guided bundle tracking (after DSI Studio AutoTrack)", fontsize=11)
    n = len(ats)
    gs = fig.add_gridspec(2 * n, 1, height_ratios=[1, 1.6] * n)
    for r, (name, t) in enumerate(ats.items()):
        try:
            with tempfile.TemporaryDirectory() as td:   # own process: a graphics crash must not stop the report
                png = f"{td}/v.png"
                subprocess.run([sys.executable, "-m", "dmriplat.viz3d", str(t["dir"]), "--mask", str(mask_path), "-o", png,
                                "--views", "left_lateral,superior,right_lateral", "--max-per-bundle", "300"],
                               check=True, capture_output=True, timeout=180, **NO_WINDOW)
                ax = fig.add_subplot(gs[2 * r])
                ax.axis("off")
                ax.imshow(plt.imread(str(png)))
        except Exception:  # 3D rendering is optional: draw 2D projections instead
            ax = _bundle_projections(fig, gs[2 * r], t["dir"])
        fig.text(0.5, ax.get_position().y1 + 0.01, f"{name.upper()} peaks — registration {t.get('registration')}",
                 ha="center", fontsize=7)
        ax = fig.add_subplot(gs[2 * r + 1])
        ax.axis("off")
        rows = [[c for j, c in enumerate(ln.split("\t")) if j < 9] for ln in open(t["stats"], encoding="utf-8").read().splitlines()]
        try:
            js = json.loads((Path(t["dir"]) / "autotrack.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            js = {}
        flagged, low = js.get("flagged") or {}, js.get("low") or {}
        note = []
        if flagged:
            note.append("Check before use: " + "; ".join(f"{b} ({', '.join(f)})" for b, f in flagged.items()))
        if low:
            note.append("Sparse (usable, noisier profiles): " + "; ".join(f"{b} ({v})" for b, v in low.items()))
        if note:
            ax.text(0, 1.0, "\n".join(note), va="bottom", fontsize=6, color="#b00020" if flagged else "#8a5a00",
                    wrap=True)
        ax.text(0, 1, "\n".join("  ".join(f"{c[:28]:<28}" if j == 0 else f"{c[:10]:>10}" for j, c in enumerate(row))
                                for row in rows[:45]), va="top", fontsize=4.5, family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


MICRO_DISPLAY = [("DTI_FA", "FA", (0, 1), "gray"), ("DTI_MD", "MD (µm²/ms)", (0, 3), "viridis"),
                 ("DKI_MK", "DKI MK", (0, 2), "magma"), ("DKI_AK", "DKI AK", (0, 2), "magma"),
                 ("DKI_RK", "DKI RK", (0, 2.5), "magma"), ("DKI_KFA", "DKI KFA", (0, 1), "gray"),
                 ("FW_F", "free water f", (0, 1), "Blues"), ("FW_FA", "FW-corrected FA", (0, 1), "gray"),
                 ("FW_MD", "FW-corrected MD (µm²/ms)", (0, 1.5), "viridis"), ("NODDI_NDI", "NODDI NDI", (0, 1), "hot"),
                 ("NODDI_ODI", "NODDI ODI", (0, 1), "cividis"), ("NODDI_FISO", "NODDI FISO", (0, 1), "Blues")]


def _micro_page(pdf, steps: dict, mask) -> None:
    m = steps.get("micro")
    if not m or "report" not in m:
        return
    import json as _json
    rep = _json.loads(Path(m["report"]).read_text(encoding="utf-8"))
    shown = [(k, t, lim, cm) for k, t, lim, cm in MICRO_DISPLAY if k in m]
    if not shown:
        return
    fig = plt.figure(figsize=A4)
    fig.suptitle("Microstructure — DTI, DKI, free-water DTI, NODDI (mid-axial slice)", fontsize=11)
    ncol = 4
    nrow = (len(shown) + ncol - 1) // ncol
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [0.9])
    for i, (k, title, (lo, hi), cmap) in enumerate(shown):
        img = nib.as_closest_canonical(nib.load(m[k]))
        a = img.get_fdata(dtype=np.float32)
        if k.endswith("MD"):
            a = a * 1000
        z = a.shape[2] // 2
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("black")
        sl = a[:, :, z].T
        im = ax.imshow(np.where(sl == 0, np.nan, sl), origin="lower", cmap=cm, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01).ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[nrow, :])
    ax.axis("off")
    lines = [f"shells {rep['plan']['shells']}; white matter = DTI FA > 0.4; low-FA tissue = FA < 0.2 and MD < 1.1 µm²/ms",
             f"{'map':12s} {'WM median':>12s} {'low-FA median':>14s}"]
    for k, v in rep["maps"].items():
        sc = 1000 if k.endswith(("MD", "AD", "RD")) else 1
        f = lambda x: "—" if x is None else f"{x * sc:.3f}"  # noqa: E731
        lines.append(f"{k:12s} {f(v['WM_median']):>12s} {f(v['low_FA_tissue_median']):>14s}")
    fwm = rep["plan"]["run"].get("fwdti")
    if fwm:
        lines.append(f"free water: {fwm['method']}")
    rp = (rep["plan"]["run"].get("dki") or {}).get("repair")
    if rp:
        lines.append(f"kurtosis: impossible (negative) in {rp['implausible_brain_percent']}% of the brain; "
                     + (f"{rp['repaired']} of {rp['implausible']} voxels repaired" if rp["on"] else "not repaired (option off)"))
    for k, why in rep["plan"]["skipped"].items():
        lines.append(f"{k.upper()} skipped: {why}")
    for note in rep.get("notes", []):
        import textwrap
        lines += textwrap.wrap("note: " + note, 110)
    if rep.get("fwdti_no_tissue_voxels"):
        lines.append(f"FW-corrected maps left empty where free water > 90% ({rep['fwdti_no_tissue_voxels']} voxels)")
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=6.8, family="monospace")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _registration_text(reg: dict) -> list:
    """Compact registration summary (the full numbers are in connectome.json)."""
    if not reg:
        return []
    out = [f"registration route: {reg.get('route', '')}"]
    for k in ("pass1", "pass2"):
        if isinstance(reg.get(k), dict):
            q = reg[k]
            out.append(f"  template {k}: affine r {q.get('affine_correlation')}, nonlinear r {q.get('nonlinear_correlation')}, "
                       f"scale det {q.get('affine_scale_det', '—')}" + (f" ({q['method']})" if q.get("method") else ""))
    if "affine_correlation" in reg:
        out.append(f"  template: affine r {reg.get('affine_correlation')}, nonlinear r {reg.get('nonlinear_correlation')}")
    if reg.get("t1_to_dwi"):
        t = reg["t1_to_dwi"]
        out.append(f"  T1 → DWI rigid: translation {t.get('translation_mm')} mm, rotation {t.get('rotation_deg')}°")
    if reg.get("brain_mask_ml") is not None:
        out.append(f"  T1 brain mask {reg['brain_mask_ml']:.0f} ml")
    return out


def _t1_page(pdf, steps: dict) -> None:
    """T1 route: brain mask on the T1, tissue classes, and the parcellation on FA in DWI space."""
    c = steps.get("connectome")
    if not c:
        return
    import json as _json
    from pathlib import Path as _P
    T = _P(c["dir"]) / "T1"
    if not (T / "t1.json").exists() or not (T / "T1w_n4.nii.gz").exists():
        return
    from nibabel.processing import resample_from_to
    rep = _json.loads((T / "t1.json").read_text(encoding="utf-8"))
    t1_raw = nib.load(str(T / "T1w_n4.nii.gz"))
    t1 = nib.as_closest_canonical(t1_raw)
    a = t1.get_fdata(dtype=np.float32)
    brain = np.asarray(nib.as_closest_canonical(nib.load(str(T / "T1w_brainmask.nii.gz"))).dataobj) > 0
    pve = nib.as_closest_canonical(nib.load(str(T / "T1w_pve_csf-gm-wm.nii.gz"))).get_fdata(dtype=np.float32)
    atl = sorted(T.glob("T1w_atlas-*_space-dwi.nii.gz"))
    fa_on = lab = None
    if atl and steps.get("tensor", {}).get("FA"):
        L = nib.load(str(atl[-1]))
        fa_on = resample_from_to(nib.load(steps["tensor"]["FA"]), (L.shape, L.affine), order=1).get_fdata(dtype=np.float32)
        # the DWI-space atlas is the T1 voxel grid with a DWI-world header: show it on the T1 grid
        fa_on = nib.as_closest_canonical(nib.Nifti1Image(fa_on, t1_raw.affine)).get_fdata()
        lab = np.asarray(nib.as_closest_canonical(nib.Nifti1Image(np.asarray(L.dataobj), t1_raw.affine)).dataobj)
    fig = plt.figure(figsize=A4)
    fig.suptitle("T1: template registration, brain mask, tissues and parcellation", fontsize=11)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.55])
    zs = [int(f * a.shape[2]) for f in (0.35, 0.5, 0.65, 0.78)]
    vmax = np.percentile(a[brain], 99.5) if brain.any() else a.max()
    for col, z in enumerate(zs):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(a[:, :, z].T, origin="lower", cmap="gray", vmax=vmax)
        ax.contour(brain[:, :, z].T, [0.5], colors="r", linewidths=0.8)
        ax.axis("off")
        if col == 0:
            ax.set_title("brain mask (red) on T1", fontsize=8, loc="left")
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(np.clip(pve[:, :, z, :3], 0, 1).transpose(1, 0, 2), origin="lower")
        ax.axis("off")
        if col == 0:
            ax.set_title("tissues: CSF red, GM green, WM blue", fontsize=8, loc="left")
        ax = fig.add_subplot(gs[2, col])
        ax.axis("off")
        if fa_on is not None:
            ax.imshow(fa_on[:, :, z].T, origin="lower", cmap="gray", vmax=0.8)
            ax.contour((lab[:, :, z] > 0).T, [0.5], colors="y", linewidths=0.5)
            if col == 0:
                ax.set_title("FA with parcel outlines (yellow)", fontsize=8, loc="left")
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    reg = rep.get("registration", {})
    lines = _registration_text({"route": "T1", **reg, "t1_to_dwi": rep.get("t1_to_dwi"),
                                "brain_mask_ml": rep.get("brain_mask_ml")})
    ck = rep.get("alignment_check") or {}
    if ck.get("dice_nonlinear") is not None:
        lines.append(f"  alignment check: brain structures overlap the template's by {ck['dice_nonlinear']:.2f} "
                     f"(Dice; {ck['dice_linear']:.2f} after the linear step alone)")
    lines.append(f"tissue volumes (ml): {rep.get('volumes_ml')}")
    lines.append("parcellation: " + "; ".join(f"{k}: {v['present']}/{v['nodes']} nodes" for k, v in rep.get("parcellation", {}).items()))
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=7.5, family="monospace")
    for i, w in enumerate(rep.get("warnings", [])):
        ax.text(0, 0.18 - 0.14 * i, "WARNING: " + w, va="top", fontsize=7.5, color="red", wrap=True)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _connectome_page(pdf, steps: dict) -> None:
    c = steps.get("connectome")
    if not c:
        return
    import json as _json
    from pathlib import Path as _P
    summ = _json.loads(_P(c["summary"]).read_text(encoding="utf-8"))
    for a in c["atlases"]:
        d = _P(c["dir"]) / a
        fig = plt.figure(figsize=A4)
        fig.suptitle(f"Structural connectome — {a} (+ Tian subcortex, SUIT cerebellum)", fontsize=11)
        gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1, 0.8])
        for k, img in enumerate(("matrices.png", "connectogram.png")):
            ax = fig.add_subplot(gs[k])
            ax.axis("off")
            if (d / img).exists():
                ax.imshow(plt.imread(str(d / img)))
        ax = fig.add_subplot(gs[2])
        ax.axis("off")
        g = summ["atlases"][a]
        lines = [f"streamlines {summ['tracking']['streamlines']} (seeds {summ['tracking']['seeds']}); "
                 f"assigned to two nodes: {100 * g['assigned_streamline_fraction']:.1f} %",
                 f"SIFT2: fixel TD–FD correlation {summ['sift2']['fixel_TD_FD_correlation_before']} → "
                 f"{summ['sift2']['after']}; weights 1/50/99 % {summ['sift2']['weight_percentiles_1_50_99']}",
                 *_registration_text(summ.get("registration", {})),
                 f"nodes {g['nodes']} (without connections: {g['nodes_without_connections']}; outside the diffusion "
                 f"coverage: {len(g.get('nodes_outside_dwi_coverage', []))}); density {g['density']:.3f}",
                 f"characteristic path length {g['characteristic_path_length']:.4g}; global efficiency "
                 f"{g['global_efficiency']:.4g}; mean clustering {g['mean_clustering']:.4g}",
                 f"modularity Q {g['modularity_Q']:.3f} ({g['n_modules']} modules, Louvain)",
                 f"route: {summ.get('route', '')}",
                 f"split-half reliability: edges r {g.get('split_half_reliability', {}).get('edge_log_weight_r')} "
                 f"(full-size ≈ {g.get('split_half_reliability', {}).get('edge_r_full_tractogram_estimate')}), node "
                 f"strength r {g.get('split_half_reliability', {}).get('node_strength_r')} — more streamlines raise "
                 "edge reliability"]
        ax.text(0, 1, "\n".join(lines), va="top", fontsize=7.5, family="monospace")
        warns = list(summ.get("registration", {}).get("warnings", []) or [])
        if g.get("nodes_outside_dwi_coverage"):
            out_n = g["nodes_outside_dwi_coverage"]
            warns.append(f"{len(out_n)} nodes lie mostly outside the diffusion field of view/brain mask "
                         f"({', '.join(out_n[:5])}{'…' if len(out_n) > 5 else ''}): exclude them from group analyses")
        for i, w in enumerate(warns):
            ax.text(0, 0.02 - 0.08 * i, "WARNING: " + w, va="top", fontsize=7.5, color="red")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
