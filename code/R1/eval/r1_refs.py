"""Reference extraction and loading for evaluator v2.1 (GSE R1).

extract: one directory per reference case, from a trainer data pack (.pt; archived H/K packs or IC-FERST packages):
  snap_<t>.npz    full snapshots (x, y, t, p, Sco2[, permeability]) at the protocol targets, the early-time series
                  (false-plume metrics, G2), and the validation/test time windows of the frozen holdout designs (G10).
                  Rows are those with t == level, in pack order: byte-identical to the protocol-v1 extraction.
  ring_<t>.npz    rows within 1.05 m of the producer for every level >= ring_from_frac * t_hi (breakthrough, G6).
  series.npz      every level: CO2 inventories int S dA [m^2] and phi int rho(p) S dA [kg/m] on a 256^2 midpoint grid
                  (linear interpolation of the native points, wells excluded), mean p and S on the injection band
                  r in [R, R + 0.05] m, and plume areas S > {0.01, 0.05, 0.10, 0.175}.  Used for the reference
                  cumulative CO2 production (G5) and the early-time reference (G2).
  manifest.json   pack identity, time range, selections, per-file SHA-256.
Levels follow the trainer exactly: rows with finite t <= analysis_t_max (same tolerance), levels = unique(t).
usage: python r1_refs.py extract --pack P --out D --t-max T [--targets-s a,b,..] [--workers 8] [--eos-record F]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
# scipy before torch: torch loads the system libstdc++, after which scipy's extensions fail (GLIBCXX_3.4.29 on the PC)
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator  # noqa: E402,F401
from scipy.spatial import Delaunay  # noqa: E402,F401

R1_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R1_DIR))

RW, L, PROD, PHI = 0.5, 5.0, (5.0, 5.0), 0.2
FRAC_TOL = 1.0e-6
HOLDOUT_FRACS = {"val_block_time": (0.30, 0.325, 0.35), "test_block_time": (0.50, 0.525, 0.55, 0.575, 0.60),
                 "val_future": (0.75,), "test_future": (0.85, 0.90, 0.95)}
WINDOWS = {"val_block_time": (0.30, 0.35), "test_block_time": (0.50, 0.60)}
PLUME_THR = (0.01, 0.05, 0.10, 0.175)


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _npy(a):
    import torch
    return a.numpy() if torch.is_tensor(a) else np.asarray(a)


def select_levels(tu, targets_s=None, targets_frac=(0.0, 0.25, 0.5, 0.75, 1.0), early_n=24, early_max_frac=0.15):
    t_lo, t_hi = float(tu[0]), float(tu[-1]); span = t_hi - t_lo
    near = lambda v: float(tu[np.argmin(np.abs(tu - v))])  # noqa: E731
    targets = [near(v) for v in targets_s] if targets_s else [near(t_lo + f * span) for f in targets_frac]
    pos = tu[(tu > t_lo) & (tu <= t_lo + early_max_frac * span + 1e-9)]
    early = [t_lo]
    if pos.size:
        g = np.geomspace(pos[0], pos[-1], early_n)
        early += sorted({near(v) for v in g})
    hold = {}
    frac = (tu - t_lo) / span
    for key, fr in HOLDOUT_FRACS.items():
        out = []
        w = WINDOWS.get(key)
        for f in fr:
            if w is not None and abs(f - w[0]) < 1e-12:          # window start: first level inside
                out.append(float(tu[np.nonzero(frac >= w[0] - FRAC_TOL)[0][0]]))
            elif w is not None and abs(f - w[1]) < 1e-12:        # window end: last level inside
                out.append(float(tu[np.nonzero(frac <= w[1] + FRAC_TOL)[0][-1]]))
            else:
                out.append(near(t_lo + f * span))
        hold[key] = out
    return dict(t_lo=t_lo, t_hi=t_hi, targets=targets, early=early, holdout=hold)


_G = {}


def _series_worker(args):
    lev, lo, hi = args
    idx = _G["rows"](lo, hi)
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import Delaunay
    A, eos_rec, n = _G["A"], _G["eos"], _G["n"]
    x = A["x"][idx].astype(np.float64); y = A["y"][idx].astype(np.float64)
    p = A["p"][idx].astype(np.float64); S = A["Sco2"][idx].astype(np.float64)
    u, inv, cnt = np.unique(np.column_stack([x, y]), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1)
    pu = np.bincount(inv, weights=p) / cnt; Su = np.bincount(inv, weights=S) / cnt
    h = L / n; g = (np.arange(n) + 0.5) * h; X, Y = np.meshgrid(g, g, indexing="xy")
    ok = (np.hypot(X, Y) >= RW) & (np.hypot(X - PROD[0], Y - PROD[1]) >= RW)
    tri = Delaunay(u)
    out = {}
    for key, val in (("S", Su), ("p", pu)):
        v = LinearNDInterpolator(tri, val)(X[ok], Y[ok]); bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = NearestNDInterpolator(u, val)(X[ok][bad], Y[ok][bad])
        out[key] = v
    Sg = np.clip(out["S"], 0.0, 1.0); pg = out["p"]
    import eos_r1
    rho = eos_r1.rho_numpy(eos_rec, pg)
    r = np.hypot(u[:, 0], u[:, 1]); band = (r >= RW) & (r <= RW + 0.05)
    d = np.hypot(u[:, 0] - PROD[0], u[:, 1] - PROD[1]); oband = (d >= RW) & (d <= RW + 0.05)
    rec = dict(t=float(lev), n_rows=int(idx.size), n_unique=int(u.shape[0]), inv_S=float(Sg.sum() * h * h),
               inv_rhoS=float(PHI * (rho * Sg).sum() * h * h), p_in=float(pu[band].mean()) if band.any() else np.nan,
               S_in=float(Su[band].mean()) if band.any() else np.nan, p_out=float(pu[oband].mean()) if oband.any() else np.nan,
               S_out_band=float(Su[oband].mean()) if oband.any() else np.nan, p_mean=float(pg.mean()),
               rho_in=float(eos_r1.rho_numpy(eos_rec, np.array([pu[band].mean()]))[0]) if band.any() else np.nan)
    for thr in PLUME_THR:
        rec["area_S%.3f" % thr] = float((Sg > thr).sum() * h * h)
    return rec


def extract(a):
    import torch
    T0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try:
        pack = torch.load(a.pack, map_location="cpu", weights_only=False, mmap=True); mm = True
    except Exception:
        pack = torch.load(a.pack, map_location="cpu", weights_only=False); mm = False
    A = {k: _npy(v).reshape(-1) for k, v in pack["arrays"].items() if k in ("x", "y", "t", "p", "Sco2", "permeability")}
    print(f"loaded {a.pack} mmap={mm} keys={list(A)} {time.time() - T0:.0f}s", flush=True)
    t = A["t"]; t64 = t.astype(np.float64)
    keep = np.isfinite(t64) & (t64 <= float(a.t_max) * (1.0 + 1e-12) + 1e-6)
    tu64 = np.unique(t64[keep]); del t64, keep
    if bool(np.all(t[1:] >= t[:-1])):          # packs stored dump by dump: no sort needed
        order = None; ts = t
    else:
        order = np.argsort(t, kind="stable"); ts = t[order]
    sel = select_levels(tu64, [float(v) for v in a.targets_s.split(",")] if a.targets_s else None,
                        early_n=a.early_n, early_max_frac=a.early_max_frac)
    full = sorted(set(sel["targets"]) | set(sel["early"]) | {v for vs in sel["holdout"].values() for v in vs})
    ring_lv = [float(v) for v in tu64 if v >= sel["t_lo"] + a.ring_from_frac * (sel["t_hi"] - sel["t_lo"]) - 1e-9]
    keys = [k for k in ("x", "y", "t", "p", "Sco2", "permeability") if k in A]
    tsrc = t.dtype.type

    def span(level):
        lv = tsrc(level)
        return int(np.searchsorted(ts, lv, "left")), int(np.searchsorted(ts, lv, "right"))

    def rows(lo, hi):
        return np.arange(lo, hi) if order is None else np.sort(order[lo:hi])

    def rows_at(level):
        return rows(*span(level))
    files = {}
    for lv in full:
        idx = rows_at(lv); f = out / ("snap_%.6f.npz" % lv)
        np.savez(f, **{k: A[k][idx] for k in keys}); files[f.name] = sha256_file(f)
    print(f"full snapshots: {len(full)} {time.time() - T0:.0f}s", flush=True)
    for lv in ring_lv:
        idx = rows_at(lv); mk = np.hypot(A["x"][idx].astype(np.float64) - PROD[0], A["y"][idx].astype(np.float64) - PROD[1]) <= 1.05
        f = out / ("ring_%.6f.npz" % lv)
        np.savez(f, **{k: A[k][idx[mk]] for k in ("x", "y", "t", "p", "Sco2")}); files[f.name] = sha256_file(f)
    print(f"ring snapshots: {len(ring_lv)} {time.time() - T0:.0f}s", flush=True)
    eos_rec = json.loads(Path(a.eos_record).read_text())
    _G.update(A=A, eos=eos_rec, n=a.series_n, rows=rows)
    jobs = [(float(lv), *span(lv)) for lv in tu64]           # index ranges only: rows are gathered in the worker
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            recs = pool.map(_series_worker, jobs, chunksize=4)
    else:
        recs = [_series_worker(j) for j in jobs]
    ser = {k: np.array([r[k] for r in recs]) for k in recs[0]}
    np.savez(out / "series.npz", **ser); files["series.npz"] = sha256_file(out / "series.npz")
    np.save(out / "time_unique.npy", tu64)
    st = os.stat(a.pack)
    man = dict(schema="gse-r1-ref-v21", pack=str(Path(a.pack).resolve()), pack_size=st.st_size, pack_mtime_ns=st.st_mtime_ns,
               pack_sha256=sha256_file(a.pack) if a.sha else None, t_max_s=float(a.t_max), n_levels=int(tu64.size),
               t_lo=sel["t_lo"], t_hi=sel["t_hi"], targets=sel["targets"], early=sel["early"], holdout=sel["holdout"],
               ring_from_frac=a.ring_from_frac, ring_levels=len(ring_lv), series_n=a.series_n,
               eos_record_sha256=eos_rec.get("record_sha256"), files=files, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"DONE levels={tu64.size} full={len(full)} ring={len(ring_lv)} {time.time() - T0:.0f}s", flush=True)


class Ref21:
    """Loader for an extracted reference directory."""

    def __init__(self, d):
        from r1_eval_v1core import load_ref
        self.d = Path(d); self.man = json.loads((self.d / "manifest.json").read_text()); self._load_ref = load_ref
        self.tu = np.load(self.d / "time_unique.npy")
        self.snaps = {float(f.name[5:-4]): f for f in self.d.glob("snap_*.npz")}
        self.rings = {float(f.name[5:-4]): f for f in self.d.glob("ring_*.npz")}
        z = np.load(self.d / "series.npz"); self.series = {k: z[k] for k in z.files}
        self.t_lo, self.t_hi = float(self.man["t_lo"]), float(self.man["t_hi"]); self._cache = {}

    def snap(self, t):
        k = self._key(self.snaps, t)
        if k not in self._cache:
            self._cache[k] = self._load_ref(self.snaps[k])
        return self._cache[k]

    @staticmethod
    def _key(index, t):
        ks = np.array(sorted(index)); return float(ks[np.argmin(np.abs(ks - t))])

    def ring_source(self, t):
        if isinstance(t, str):
            return sorted(self.rings)
        return self._load_ref(self.rings[self._key(self.rings, t)])

    def snap_index(self):
        return dict(self.snaps)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--pack", required=True); e.add_argument("--out", required=True); e.add_argument("--t-max", type=float, required=True)
    e.add_argument("--targets-s", default=""); e.add_argument("--early-n", type=int, default=24)
    e.add_argument("--early-max-frac", type=float, default=0.15); e.add_argument("--ring-from-frac", type=float, default=0.5)
    e.add_argument("--series-n", type=int, default=256); e.add_argument("--workers", type=int, default=8)
    e.add_argument("--eos-record", default=str(R1_DIR.parents[1] / "configurations" / "R1" / "eos_r1_record.json"))
    e.add_argument("--sha", action="store_true")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a)


if __name__ == "__main__":
    main()
