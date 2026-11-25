"""I0: space-time linear interpolation of the training labels (data-only baseline for R2-3 / R4-14; gap G1).

Uses exactly the training partition of a PINN run configuration (same dataset crop, holdout design and label budget
as the trainer, partition rebuilt by r1_holdout or read from the trainer cache) and the same training targets
(S at t0 forced to S_ic, S clipped to [0, 1 - Sw_irr]; pressure labels as stored).  Two modes:
  level      (dense labels) per labelled time level a Delaunay piecewise-linear interpolant in (x, y); linear in t
             between the bracketing labelled levels; constant beyond the first/last labelled level (persistence).
  spacetime  (label budgets) one Delaunay piecewise-linear interpolant in (x/L, y/L, t/T_ref); the known initial
             condition S = S_ic at t = 0 (33 x 33 points), S = S_inj on the injection arc, and p = p_out on the
             production arc are added as analytic labels, as the data-only network N1 also receives them.
Outside the convex hull of the labels the nearest label is used.  The interpolant is a torch module with
forward(x~, y~, t~) -> (p~, S): barycentric weights are formed in torch, so gradients are those of the
piecewise-linear interpolant and every evaluator diagnostic (closure, local balance, inlet flux) applies unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree  # noqa: F401  (before torch: libstdc++ clash on the PC)
import torch

R1_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R1_DIR))
import eos_r1  # noqa: E402
import r1_holdout as HO  # noqa: E402
from r1_config import canonical_json, load_run_config  # noqa: E402
from r1_fields import load_permeability  # noqa: E402
from r1_physics import R1Physics  # noqa: E402


class _PL:
    """Piecewise-linear Delaunay interpolant of several value columns in d = 2 or 3 dimensions (numpy geometry,
    torch barycentric weights)."""

    def __init__(self, pts, vals):
        from scipy.spatial import Delaunay, cKDTree
        pts = np.asarray(pts, np.float64); vals = np.asarray(vals, np.float64)
        u, inv, cnt = np.unique(pts, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1)
        self.v = np.stack([np.bincount(inv, weights=vals[:, j]) / cnt for j in range(vals.shape[1])], 1)
        self.pts = u; self.d = u.shape[1]
        self.tri = Delaunay(u); self.kd = cKDTree(u)

    def __call__(self, X):  # X: torch (N, d) -> torch (N, n_vals)
        xn = X.detach().cpu().numpy()
        s = self.tri.find_simplex(xn)
        out = torch.empty((X.shape[0], self.v.shape[1]), dtype=X.dtype, device=X.device)
        ins = s >= 0
        if ins.any():
            si = s[ins]; Tm = torch.as_tensor(self.tri.transform[si, :self.d], dtype=X.dtype, device=X.device)
            r = torch.as_tensor(self.tri.transform[si, self.d], dtype=X.dtype, device=X.device)
            idx = torch.as_tensor(np.nonzero(ins)[0], device=X.device)
            lam = torch.einsum("nij,nj->ni", Tm, X[idx] - r)
            lam = torch.cat([lam, 1.0 - lam.sum(1, keepdim=True)], 1)                  # (n, d+1)
            V = torch.as_tensor(self.v[self.tri.simplices[si]], dtype=X.dtype, device=X.device)   # (n, d+1, k)
            out[idx] = torch.einsum("ni,nik->nk", lam, V)
        if (~ins).any():
            nn_ = self.kd.query(xn[~ins])[1]
            out[torch.as_tensor(np.nonzero(~ins)[0], device=X.device)] = torch.as_tensor(self.v[nn_], dtype=X.dtype, device=X.device)
        return out + 0.0 * X[:, :1]          # keeps the output in the graph (zero gradient outside the hull)


class I0Interpolant(torch.nn.Module):
    def __init__(self, mode, level_t=None, level_loader=None, st_s=None, st_p=None, cache=6):
        super().__init__()
        self.mode = mode; self.level_t = None if level_t is None else np.asarray(level_t, np.float64)
        self.loader = level_loader; self.cache = OrderedDict(); self.cache_n = cache; self.st_s = st_s; self.st_p = st_p
        self.builds = 0

    def _level(self, j):
        if j in self.cache:
            self.cache.move_to_end(j); return self.cache[j]
        xy, p, S = self.loader(j); f = _PL(xy, np.column_stack([p, S])); self.builds += 1
        self.cache[j] = f
        if len(self.cache) > self.cache_n:
            self.cache.popitem(last=False)
        return f

    def forward(self, x_t, y_t, t_t):
        if self.mode == "spacetime":
            X = torch.cat([x_t, y_t, t_t], 1)
            return self.st_p(X)[:, :1], self.st_s(X)[:, :1].clamp(0.0, 1.0)
        tq = t_t.detach().cpu().numpy().ravel(); lt = self.level_t; nL = lt.size
        a = np.clip(np.searchsorted(lt, tq, side="right") - 1, 0, nL - 1); b = np.minimum(a + 1, nL - 1)
        below = tq <= lt[0]; above = tq >= lt[-1]
        a[below] = 0; b[below] = 0; a[above] = nL - 1; b[above] = nL - 1
        ta = torch.as_tensor(lt[a], dtype=t_t.dtype, device=t_t.device).view(-1, 1)
        dt = torch.as_tensor(np.where(b > a, lt[b] - lt[a], 1.0), dtype=t_t.dtype, device=t_t.device).view(-1, 1)
        w = torch.where(torch.as_tensor((b > a).reshape(-1, 1), device=t_t.device), (t_t - ta) / dt, torch.zeros_like(t_t))
        wn = w.detach().cpu().numpy().ravel()
        XY = torch.cat([x_t, y_t], 1); out = torch.zeros((XY.shape[0], 2), dtype=x_t.dtype, device=x_t.device)
        for j in np.unique(np.concatenate([a[wn < 1.0], b[wn > 0.0]])):
            ia = np.nonzero((a == j) & (wn < 1.0))[0]; ib = np.nonzero((b == j) & (wn > 0.0))[0]
            idx = np.concatenate([ia, ib]); f = self._level(int(j))
            v = f(XY[torch.as_tensor(idx, device=XY.device)])
            wt = torch.cat([1.0 - w[torch.as_tensor(ia, device=XY.device)], w[torch.as_tensor(ib, device=XY.device)]], 0)
            out = out.index_add(0, torch.as_tensor(idx, device=XY.device), v * wt)
        return out[:, :1], out[:, 1:2].clamp(0.0, 1.0)


def _cached_sha(path, cache_dir):
    rec = Path(cache_dir) / f"sha256_{Path(path).name}.json"
    st = Path(path).stat()
    if rec.is_file():
        c = json.loads(rec.read_text())
        if c["path"] == str(path) and c["size"] == st.st_size and c["mtime_ns"] == st.st_mtime_ns:
            return c["sha256"]
    return None


def build_i0(run_cfg, device, mode="auto", min_level_labels=50, log=print):
    """run_cfg: path of a run.json (as given to the trainer) or a dict of the same form.
    Returns (model, cfg_eval, conf, ph, info)."""
    if isinstance(run_cfg, (str, os.PathLike)):
        cfg = load_run_config(run_cfg)
    else:
        with tempfile.TemporaryDirectory() as td:
            raw = dict(run_cfg); raw.setdefault("run_dir", td)
            p = Path(td) / "run.json"; p.write_text(json.dumps(raw)); cfg = load_run_config(p)
    case, phys, hoc = cfg["case"], cfg["physics"], cfg["holdout"]
    data = Path(case["data_pt"]).resolve()
    pack = torch.load(data, map_location="cpu", weights_only=False, mmap=True); A = pack["arrays"]
    npy = lambda k: (A[k].numpy() if torch.is_tensor(A[k]) else np.asarray(A[k])).reshape(-1)  # noqa: E731
    t_all = npy("t").astype(np.float64)
    keep = np.isfinite(t_all) & (t_all <= float(case["analysis_t_max_s"]) * (1.0 + 1e-12) + 1e-6)
    rows = np.nonzero(keep)[0]
    t_s = t_all[keep]; x_m = npy("x")[keep].astype(np.float64); y_m = npy("y")[keep].astype(np.float64)
    tu = np.unique(t_s)
    cache_dir = Path(os.environ.get("PINN_R1_CACHE", str(Path(case["data_pt"]).parent / "r1_cache")))
    sha = _cached_sha(data, cache_dir)
    spec_sha = hashlib.sha256(canonical_json({"holdout": hoc, "rows": int(t_s.size), "t_max": case["analysis_t_max_s"]})).hexdigest()[:16]
    pf = cache_dir / f"part_{str(sha)[:16]}_{spec_sha}.npy" if sha else None
    if pf is not None and pf.is_file():
        part = np.load(pf); src = f"trainer cache {pf.name}"
    else:
        part = HO.partition(x_m, y_m, t_s, tu, hoc); src = "recomputed"
    tr = np.nonzero(part == HO.TRAIN)[0]
    tid = HO.time_level_ids(t_s[tr], tu)
    order = np.argsort(tid, kind="stable"); tr = tr[order]; tid = tid[order]
    levels = np.unique(tid); starts = np.searchsorted(tid, levels, "left"); ends = np.searchsorted(tid, levels, "right")
    counts = ends - starts
    eos_rec = json.loads(Path(phys["eos_record"]).read_text())
    eos, rho_ref = eos_r1.torch_module(eos_rec, torch.float64, device)
    perm, _ = load_permeability(case["permeability"], base_dir=Path(cfg["run_config_path"]).parent)
    T_REF = float(case["t_ref_s"]); L_REF = float(case["geometry"]["L_m"]); U_REF = float(case["u_in_m_s"])
    ph = R1Physics(case, phys, eos=eos, rho_c_ref=rho_ref, perm=perm.to(device), u_ref=U_REF, t_ref=T_REF)
    fl = case["fluid"]; S_IC = float(fl["s_ic"]); S_MAX = 1.0 - float(fl["sw_irr"]); t_min = float(tu[0])
    force = bool(cfg["data"]["force_t0_s_to_s_ic"]) and abs(t_min) <= 1e-10
    p_all = npy("p"); s_all = npy("Sco2")

    def targets(idx):          # idx into the cropped arrays
        g = rows[idx]
        S = s_all[g].astype(np.float64)
        if force:
            S = np.where(t_s[idx] == t_min, S_IC, S)
        S = np.clip(S.astype(np.float32), 0.0, S_MAX).astype(np.float64)
        p = (p_all[g].astype(np.float64) - ph.p0) / ph.P_ref
        return p, S
    if mode == "auto":
        mode = "level" if counts.min() >= min_level_labels else "spacetime"
    info = dict(mode=mode, partition_source=src, partition_sha256=HO.partition_sha256(part), train_rows=int(tr.size),
                labelled_levels=int(levels.size), min_labels_per_level=int(counts.min()), holdout=hoc, data=str(data))
    if mode == "level":
        lt = tu[levels] / T_REF

        def loader(j):
            idx = tr[starts[j]:ends[j]]; p, S = targets(idx)
            return np.column_stack([x_m[idx] / L_REF, y_m[idx] / L_REF]), p, S
        model = I0Interpolant("level", level_t=lt, level_loader=loader)
    else:
        p, S = targets(tr)
        X = np.column_stack([x_m[tr] / L_REF, y_m[tr] / L_REF, t_s[tr] / T_REF])
        g = (np.arange(33) + 0.5) / 33; GX, GY = np.meshgrid(g, g); GX, GY = GX.ravel(), GY.ravel()
        r = ph.R / L_REF; ok = (np.hypot(GX, GY) >= r) & (np.hypot(GX - 1, GY - 1) >= r)
        ic = np.column_stack([GX[ok], GY[ok], np.full(ok.sum(), t_min / T_REF)])
        tt = np.linspace(t_min / T_REF, tu[-1] / T_REF, 33)[1:]; th = (np.arange(16) + 0.5) / 16 * 0.5 * math.pi
        TT, TH = np.meshgrid(tt, th); TT, TH = TT.ravel(), TH.ravel()
        arc = np.column_stack([r * np.cos(TH), r * np.sin(TH), TT])
        out = np.column_stack([1 - r * np.cos(TH), 1 - r * np.sin(TH), TT])
        st_s = _PL(np.vstack([X, ic, arc]), np.concatenate([S, np.full(len(ic), S_IC), np.full(len(arc), float(fl["s_inj"]))])[:, None])
        st_p = _PL(np.vstack([X, out]), np.concatenate([p, np.full(len(out), ph.p_out_tilde)])[:, None])
        model = I0Interpolant("spacetime", st_s=st_s, st_p=st_p)
        info["analytic_labels"] = dict(ic=int(len(ic)), inj_arc=int(len(arc)), outlet=int(len(out)))
    TP_MIN_S, TP_MAX_S = HO.physics_time_window(hoc, float(tu[0]), float(tu[-1]))
    conf = {"schema": "gse-r1-i0", "r1": cfg, "seed": int(cfg["run"]["seed"]),
            "physical_parameters": {"L_ref": L_REF, "T_ref": T_REF, "U_ref": U_REF, "P_ref": ph.P_ref, "p0": ph.p0,
                                    "vn_in_target": ph.vn_in_target, "physics_t_window_tilde": [TP_MIN_S / T_REF, TP_MAX_S / T_REF],
                                    "fv_dt_tilde": float(case["fv_dt_tilde"]) if case["fv_dt_tilde"] != "data_median" else float(np.median(np.diff(tu))) / T_REF},
            "records": {"eos_record": eos_rec, "i0": info, "time_range_s": [float(tu[0]), float(tu[-1])]}}
    cfg_eval = dict(r1=True, p0=ph.p0, P_ref=ph.P_ref, L_ref=L_REF, T_ref=T_REF, dtype=torch.float64, vn_target=ph.vn_in_target,
                    U_ref=U_REF, role="I0", seed=int(cfg["run"]["seed"]))
    log(f"[I0] {case['name']} mode={mode} train_rows={tr.size} levels={levels.size} min/level={counts.min()} partition={src}")
    return model.to(device), cfg_eval, conf, ph, info
