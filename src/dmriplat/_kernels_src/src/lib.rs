//! Compiled kernels for dmriplat, the same algorithms as the NumPy code they replace
//! (dmriplat.tracking._seed_lines / _track_half / PeakField.direction and
//! dmriplat.autotrack.hausdorff_to_set, dmriplat.markov's chain step), parallel with rayon.
//! Python keeps the NumPy versions as the fallback and the reference in the tests.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

struct Field<'a> {
    u: &'a [f32],      // (V, K, 3) unit peak vectors (0 = none)
    m: &'a [f32],      // (V, K) metric (0 where no peak)
    mask: &'a [u8],    // (V,)
    shape: [i64; 3],
    k: usize,
    lin_inv: [[f64; 3]; 3],
}

impl<'a> Field<'a> {
    #[inline]
    fn flat(&self, i: i64, j: i64, k: i64) -> usize {
        ((i * self.shape[1] + j) * self.shape[2] + k) as usize
    }

    /// PeakField.direction for one point: trilinear vote of the 8 corner voxels, each giving
    /// its peak closest to v_prev (|cos| >= cos_max, metric > thr), sign-aligned.
    fn direction(&self, p: [f64; 3], v: [f64; 3], thr: f32, cos_max: f64) -> ([f64; 3], bool) {
        let base = [p[0].floor(), p[1].floor(), p[2].floor()];
        let frac = [p[0] - base[0], p[1] - base[1], p[2] - base[2]];
        let b = [base[0] as i64, base[1] as i64, base[2] as i64];
        let mut d = [0.0f64; 3];
        let mut mval = 0.0f64;
        for c in 0..8 {
            let ci = [(c >> 2) & 1, (c >> 1) & 1, c & 1];
            let idx = [b[0] + ci[0] as i64, b[1] + ci[1] as i64, b[2] + ci[2] as i64];
            let inside = (0..3).all(|a| idx[a] >= 0 && idx[a] < self.shape[a]);
            if !inside {
                continue;
            }
            let mut w = 1.0;
            for a in 0..3 {
                w *= if ci[a] == 1 { frac[a] } else { 1.0 - frac[a] };
            }
            if w <= 0.0 {
                continue;
            }
            let f = self.flat(idx[0], idx[1], idx[2]);
            let mut best = -1.0f64;
            let mut bk = usize::MAX;
            let mut bdot = 0.0f64;
            for kk in 0..self.k {
                let o = (f * self.k + kk) * 3;
                let met = self.m[f * self.k + kk];
                let dot = self.u[o] as f64 * v[0] + self.u[o + 1] as f64 * v[1] + self.u[o + 2] as f64 * v[2];
                if met > thr && dot.abs() >= cos_max && dot.abs() > best {
                    best = dot.abs();
                    bk = kk;
                    bdot = dot;
                }
            }
            if bk == usize::MAX {
                continue;
            }
            let o = (f * self.k + bk) * 3;
            let s = if bdot > 0.0 { 1.0 } else if bdot < 0.0 { -1.0 } else { 0.0 };
            for a in 0..3 {
                d[a] += w * s * self.u[o + a] as f64;
            }
            mval += w * self.m[f * self.k + bk] as f64;
        }
        let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let ok = nd > 1e-9 && mval > thr as f64;
        let nn = nd.max(1e-12);
        ([d[0] / nn, d[1] / nn, d[2] / nn], ok)
    }

    fn in_mask(&self, p: [f64; 3]) -> bool {
        let r = [p[0].round_ties_even() as i64, p[1].round_ties_even() as i64, p[2].round_ties_even() as i64];
        if (0..3).any(|a| r[a] < 0 || r[a] >= self.shape[a]) {
            return false;
        }
        self.mask[self.flat(r[0], r[1], r[2])] != 0
    }

    #[inline]
    fn step(&self, p: [f64; 3], d: [f64; 3], h: f64) -> [f64; 3] {
        let mut q = p;
        for a in 0..3 {
            q[a] += h * (self.lin_inv[a][0] * d[0] + self.lin_inv[a][1] * d[1] + self.lin_inv[a][2] * d[2]);
        }
        q
    }

    /// _track_half for one streamline (voxel coordinates, the seed point first).
    fn half(&self, p0: [f64; 3], v0: [f32; 3], prm: &Prm) -> Vec<[f64; 3]> {
        let mut pts = vec![p0];
        let mut p = p0;
        let mut v = v0;
        for _ in 0..prm.max_steps {
            let vp = [v[0] as f64, v[1] as f64, v[2] as f64];
            let (mut d, ok) = self.direction(p, vp, prm.thr, prm.cos_max);
            if prm.rk2 {
                let mid = self.step(p, d, 0.5 * prm.step_mm);
                let (d2, ok2) = self.direction(mid, d, prm.thr, prm.cos_max);
                if ok2 {
                    d = d2;
                }
            }
            if prm.smoothing > 0.0 {
                for a in 0..3 {
                    d[a] = (1.0 - prm.smoothing) * d[a] + prm.smoothing * v[a] as f64;
                }
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                for a in 0..3 {
                    d[a] /= n;
                }
            }
            let newp = self.step(p, d, prm.step_mm);
            if !(ok && self.in_mask(newp)) {
                break;
            }
            p = newp;
            v = [d[0] as f32, d[1] as f32, d[2] as f32]; // NumPy stores the direction in a float32 array
            pts.push(newp);
        }
        pts
    }
}

struct Prm {
    thr: f32,
    cos_max: f64,
    step_mm: f64,
    max_steps: usize,
    rk2: bool,
    smoothing: f64,
}

/// Track every seed both ways. Returns (line voxel coordinates concatenated (P, 3) float32,
/// offsets (n_seeds + 1,) — an empty line means no fibre above threshold at the seed).
#[pyfunction]
#[pyo3(signature = (u, m, mask, shape, lin_inv, seeds, thr, cos_max, step_mm, max_steps, rk2, smoothing))]
#[allow(clippy::too_many_arguments)]
fn track_seeds<'py>(
    py: Python<'py>,
    u: PyReadonlyArray3<'py, f32>,
    m: PyReadonlyArray2<'py, f32>,
    mask: PyReadonlyArray1<'py, u8>,
    shape: [i64; 3],
    lin_inv: PyReadonlyArray2<'py, f64>,
    seeds: PyReadonlyArray2<'py, f64>,
    thr: f32,
    cos_max: f64,
    step_mm: f64,
    max_steps: usize,
    rk2: bool,
    smoothing: f64,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i64>>)> {
    let ua = u.as_array();
    let k = ua.shape()[1];
    let us = u.as_slice()?;
    let ms = m.as_slice()?;
    let mk = mask.as_slice()?;
    let li = lin_inv.as_array();
    let mut lin = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            lin[a][b] = li[[a, b]];
        }
    }
    let sd = seeds.as_array();
    let seeds_v: Vec<[f64; 3]> = (0..sd.shape()[0]).map(|i| [sd[[i, 0]], sd[[i, 1]], sd[[i, 2]]]).collect();
    let prm = Prm { thr, cos_max, step_mm, max_steps, rk2, smoothing };
    let lines: Vec<Vec<[f64; 3]>> = py.allow_threads(|| {
        let f = Field { u: us, m: ms, mask: mk, shape, k, lin_inv: lin };
        seeds_v
            .par_iter()
            .map(|&p0| {
                // the seed's strongest peak at the nearest voxel (as _seed_lines)
                let r: Vec<i64> = (0..3).map(|a| (p0[a].round_ties_even() as i64).clamp(0, shape[a] - 1)).collect();
                let fl = f.flat(r[0], r[1], r[2]);
                let mut bk = 0;
                for kk in 1..k {
                    if f.m[fl * k + kk] > f.m[fl * k + bk] {
                        bk = kk;
                    }
                }
                let o = (fl * k + bk) * 3;
                let v0 = [f.u[o], f.u[o + 1], f.u[o + 2]];
                let nv = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
                if !(f.m[fl * k + bk] > thr && nv > 0.0) {
                    return Vec::new();
                }
                let fwd = f.half(p0, v0, &prm);
                let bwd = f.half(p0, [-v0[0], -v0[1], -v0[2]], &prm);
                let mut line: Vec<[f64; 3]> = bwd[1..].iter().rev().cloned().collect();
                line.extend(fwd);
                line
            })
            .collect()
    });
    let mut offs = Vec::with_capacity(lines.len() + 1);
    offs.push(0i64);
    let total: usize = lines.iter().map(|l| l.len()).sum();
    let mut flat = Vec::with_capacity(total * 3);
    for l in &lines {
        for q in l {
            flat.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32]);
        }
        offs.push(*offs.last().unwrap() + l.len() as i64);
    }
    Ok((flat.into_pyarray(py), offs.into_pyarray(py)))
}

/// Symmetric Hausdorff distance of each candidate (c, n, 3) to its nearest representative
/// (r, n', 3); distances at or above ``cutoff`` (per candidate) come back as inf, and
/// representatives whose bounding box is that far from a candidate point are skipped.
#[pyfunction]
fn hausdorff_to_set<'py>(
    py: Python<'py>,
    cands: PyReadonlyArray3<'py, f32>,
    reps: PyReadonlyArray3<'py, f32>,
    cutoff: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = cands.as_array();
    let r = reps.as_array();
    let (nc, n) = (c.shape()[0], c.shape()[1]);
    let (nr, m) = (r.shape()[0], r.shape()[1]);
    let cs = cands.as_slice()?;
    let rs = reps.as_slice()?;
    let cut = cutoff.as_slice()?;
    let out: Vec<f64> = py.allow_threads(|| {
        let boxes: Vec<([f32; 3], [f32; 3])> = (0..nr)
            .map(|j| {
                let mut lo = [f32::INFINITY; 3];
                let mut hi = [f32::NEG_INFINITY; 3];
                for q in 0..m {
                    for a in 0..3 {
                        let v = rs[(j * m + q) * 3 + a];
                        lo[a] = lo[a].min(v);
                        hi[a] = hi[a].max(v);
                    }
                }
                (lo, hi)
            })
            .collect();
        (0..nc)
            .into_par_iter()
            .map(|i| {
                let ci = &cs[i * n * 3..(i + 1) * n * 3];
                let cu = cut[i];
                let mut best = f64::INFINITY;
                let mut dmin_r = vec![f32::INFINITY; m];
                for j in 0..nr {
                    if cu.is_finite() {
                        let (lo, hi) = boxes[j];
                        let mut lb = 0.0f32;
                        for p in 0..n {
                            let mut g2 = 0.0f32;
                            for a in 0..3 {
                                let v = ci[p * 3 + a];
                                let g = (lo[a] - v).max(v - hi[a]).max(0.0);
                                g2 += g * g;
                            }
                            lb = lb.max(g2);
                        }
                        if (lb.sqrt() as f64) >= cu {
                            continue;
                        }
                    }
                    let rj = &rs[j * m * 3..(j + 1) * m * 3];
                    dmin_r.iter_mut().for_each(|x| *x = f32::INFINITY);
                    let mut h_cr = 0.0f32;
                    for p in 0..n {
                        let mut dmin = f32::INFINITY;
                        for q in 0..m {
                            let dx = ci[p * 3] - rj[q * 3];
                            let dy = ci[p * 3 + 1] - rj[q * 3 + 1];
                            let dz = ci[p * 3 + 2] - rj[q * 3 + 2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            dmin = dmin.min(d2);
                            if d2 < dmin_r[q] {
                                dmin_r[q] = d2;
                            }
                        }
                        h_cr = h_cr.max(dmin);
                    }
                    let h_rc = dmin_r.iter().cloned().fold(0.0f32, f32::max);
                    let h = (h_cr.max(h_rc)).sqrt() as f64;
                    if h < best {
                        best = h;
                    }
                }
                if best >= cu {
                    f64::INFINITY
                } else {
                    best
                }
            })
            .collect()
    });
    Ok(out.into_pyarray(py))
}



/// Number of rayon threads (for the GUI status line).

/// One fixed-point step of an absorbing Markov chain, for k right-hand sides at once:
/// y = b + Q x with Q in CSR form (float32), x and b (n, k) row-major. Returns y and
/// max |y − x| and max |y| (for the convergence test). Parallel over rows. The same as
/// dmriplat.markov._solve's NumPy step.
#[pyfunction]
fn chain_step<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    x: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
) -> PyResult<(Bound<'py, numpy::PyArray2<f32>>, f64, f64)> {
    let ip = indptr.as_slice()?;
    let ix = indices.as_slice()?;
    let dv = data.as_slice()?;
    let xs = x.as_slice()?;
    let bs = b.as_slice()?;
    let n = ip.len() - 1;
    let k = if n > 0 { xs.len() / n } else { 1 };
    if xs.len() != n * k || bs.len() != n * k {
        return Err(pyo3::exceptions::PyValueError::new_err("shape mismatch"));
    }
    let mut y = vec![0f32; n * k];
    let (dmax, ymax) = py.allow_threads(|| {
        y.par_chunks_mut(k)
            .enumerate()
            .map(|(r, row)| {
                row.copy_from_slice(&bs[r * k..(r + 1) * k]);
                for p in ip[r] as usize..ip[r + 1] as usize {
                    let c = ix[p] as usize;
                    let w = dv[p];
                    let xr = &xs[c * k..(c + 1) * k];
                    for j in 0..k {
                        row[j] += w * xr[j];
                    }
                }
                let mut d = 0f64;
                let mut m = 0f64;
                for j in 0..k {
                    let yy = row[j] as f64;
                    let dd = (yy - xs[r * k + j] as f64).abs();
                    if dd > d { d = dd; }
                    if yy.abs() > m { m = yy.abs(); }
                }
                (d, m)
            })
            .reduce(|| (0f64, 0f64), |a, b2| (a.0.max(b2.0), a.1.max(b2.1)))
    });
    let arr = numpy::ndarray::Array2::from_shape_vec((n, k), y)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((arr.into_pyarray(py), dmax, ymax))
}

#[pyfunction]
fn threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn dmriplat_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chain_step, m)?)?;
    m.add_function(wrap_pyfunction!(track_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(hausdorff_to_set, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
