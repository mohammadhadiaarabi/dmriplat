"""3D figures of bundles and tractograms: yabplot (Anijärv, MIT) when installed, else PyVista.

yabplot ships atlases and template meshes downloaded from OSF; here it is driven entirely
with local data — the subject's own bundles (.tck/.trk) and a brain surface built from the
subject's mask (marching cubes) split into left/right hemispheres — so it works offline and
in subject space. Rendering is off-screen (VTK falls back to software OpenGL when no display
is available).

    dmri-view BUNDLE_DIR_OR_FILES... --mask brain_mask.nii.gz -o figure.png [--views ...]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_VIEWS = ["left_lateral", "superior", "right_lateral", "anterior"]


def brain_mesh(mask_path, smooth_iter: int = 50):
    """Brain surface (world mm) from a brain mask, keyed for yabplot ('L'/'R')."""
    import nibabel as nib
    import pyvista as pv
    from scipy import ndimage
    from skimage import measure
    img = nib.load(str(mask_path))
    m = ndimage.gaussian_filter((np.asarray(img.dataobj) > 0).astype(float), 1.0)
    v, f, _, _ = measure.marching_cubes(m, 0.5)
    w = v @ img.affine[:3, :3].T + img.affine[:3, 3]
    mesh = pv.PolyData(w, np.hstack([np.full((len(f), 1), 3), f]).ravel()).smooth(n_iter=smooth_iter)
    # the whole surface for both keys: yabplot shows only one side's mesh in lateral views, and
    # a faint whole-brain silhouette is the usual context for bundle figures
    return {"L": mesh, "R": mesh}


def _collect(inputs, reference, max_per_bundle: int, workdir: Path) -> Path:
    """Write each input bundle as .trk into one folder (yabplot's custom-atlas layout)."""
    import nibabel as nib
    from .tracking import load_streamlines, save_streamlines
    ref = nib.load(str(reference))
    files = []
    for p in inputs:
        p = Path(p)
        files += sorted(p.glob("*.tck")) + sorted(p.glob("*.trk")) if p.is_dir() else [p]
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for f in files:
        sl = load_streamlines(f)
        if not sl:
            continue
        if len(sl) > max_per_bundle:
            sl = [sl[i] for i in rng.choice(len(sl), max_per_bundle, replace=False)]
        name = f.name.replace(".tck", "").replace(".trk", "")
        save_streamlines(sl, workdir / f"{name}.trk", reference_img=ref)
    return workdir


def _composite(tract_plotter, surface, surface_weight: float = 0.22):
    """Tracts over a faint brain surface, composited from two renders with one camera.

    Off-screen VTK (software OpenGL) dropped translucent surfaces unpredictably, so the
    surface is rendered opaque on its own and blended behind the tracts here."""
    import pyvista as pv
    tracts = tract_plotter.screenshot(transparent_background=True, return_img=True).astype(float) / 255
    cam = tract_plotter.camera
    sp = pv.Plotter(off_screen=True, window_size=tract_plotter.window_size)
    sp.set_background("white")
    sp.add_mesh(surface, color="#b4b4b4", smooth_shading=True)
    sp.camera.position, sp.camera.focal_point, sp.camera.up = cam.position, cam.focal_point, cam.up
    sp.camera.parallel_projection = cam.parallel_projection
    sp.camera.parallel_scale = cam.parallel_scale
    surf = sp.screenshot(return_img=True).astype(float)[..., :3] / 255
    sp.close()
    tract_plotter.close()
    bg = 1 - surface_weight * (1 - surf)
    a = tracts[..., 3:4]
    return np.clip(a * tracts[..., :3] + (1 - a) * bg, 0, 1)


def render_bundles(inputs, mask_path, out_png, views=None, max_per_bundle: int = 500,
                   orientation_colours: bool = False) -> Path:
    import pyvista as pv
    pv.OFF_SCREEN = True
    views = views or DEFAULT_VIEWS
    mesh = brain_mesh(mask_path)
    with tempfile.TemporaryDirectory() as td:
        d = _collect(inputs, mask_path, max_per_bundle, Path(td) / "bundles")
        try:
            import matplotlib.image as mpimg
            import yabplot as yab
            # lines as tubes need a geometry shader: missing or extremely slow on macOS
            lines = dict(line_width=1.0) if sys.platform == "darwin" else dict(render_lines_as_tubes=True, line_width=1.2)
            panels = [_composite(yab.plot_tracts(custom_atlas_path=str(d), bmesh=None, views=[v],
                                                 display_type="object", tract_kwargs=lines,
                                                 orientation_coloring=orientation_colours), mesh["L"])
                      for v in views]
            h = min(p.shape[0] for p in panels)
            mpimg.imsave(str(out_png), np.concatenate([p[:h] for p in panels], axis=1))
            return Path(out_png)
        except ImportError:
            pass
        # PyVista fallback: one row of views, bundles as coloured lines
        from .tracking import load_streamlines
        p = pv.Plotter(off_screen=True, shape=(1, len(views)), window_size=(500 * len(views), 500))
        cams = {"left_lateral": "yz", "right_lateral": "zy", "superior": "xy", "inferior": "yx",
                "anterior": "xz", "posterior": "zx"}
        bundles = sorted(d.glob("*.trk"))
        cols = (np.array([[0.9, 0.1, 0.1], [0.1, 0.5, 0.9], [0.1, 0.7, 0.2], [0.9, 0.5, 0.0], [0.6, 0.2, 0.8],
                          [0.0, 0.7, 0.7], [0.8, 0.8, 0.1], [0.9, 0.3, 0.6]] * 20))
        for j, v in enumerate(views):
            p.subplot(0, j)
            for h in mesh.values():
                p.add_mesh(h, color="lightgray", opacity=0.15)
            for b, c in zip(bundles, cols):
                for s in load_streamlines(b):
                    p.add_mesh(pv.lines_from_points(np.asarray(s)), color=c, line_width=1)
            getattr(p, f"view_{cams.get(v, 'xy')}")()
        p.screenshot(str(out_png))
        return Path(out_png)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dmri-view", description="3D figure of bundles/tractograms (yabplot if "
                                 "installed, else PyVista), in subject space with a brain surface from the mask.")
    ap.add_argument("inputs", nargs="+", help=".tck/.trk files or folders of them (e.g. AUTOTRACK/gqi)")
    ap.add_argument("--mask", required=True, help="brain mask (also the reference grid)")
    ap.add_argument("-o", "--out", required=True, help="PNG file")
    ap.add_argument("--views", default=",".join(DEFAULT_VIEWS))
    ap.add_argument("--max-per-bundle", type=int, default=500)
    ap.add_argument("--orientation-colours", action="store_true", help="colour by direction instead of by bundle")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    render_bundles(a.inputs, a.mask, a.out, a.views.split(","), a.max_per_bundle, a.orientation_colours)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
