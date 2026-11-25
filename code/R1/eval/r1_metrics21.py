"""Evaluator v2.1 metrics added to protocol v1 (gaps G2, G4, G5, G6, G10 of the R1 review-coverage check).

  regions   (G10, R4-9/R4-11/R4-13)  errors by holdout region: train, validation, test = space-only, time-only, both
  early     (G2,  R2-10/R4-7)        false plume at t = 0 and early times: max S, areas above 0.05/0.10/0.175,
                                     false area/inventory outside the reference plume, equivalent injection time,
                                     duration
  bt21      (G6,  R4-12)             breakthrough with explicit left/right censoring on an extended window
  velocity  (G5,  R4-5/R2-6)         Darcy velocity implied by p and S (same operator for prediction and reference)
  closure   (G10, R2-5/R4-4)         two-phase global closure + leakage (r1_closure) and well fluxes vs the
                                     reference cumulative CO2 production obtained from the reference mass balance
  localbal  (G4,  R4-3)              independent local control-volume balance: 4x4 Gauss storage, 4-point Gauss
                                     faces, 2-point Gauss in time, several CV sizes and time increments, both phases
"""
from __future__ import annotations

import math

import numpy as np
import torch

import r1_eval_v1core as V1
import r1_holdout as HO

TOL = 1.0e-6
_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy < 2 on the PC
FALSE_S, FALSE_REF, A_TOL = 0.05, 0.01, 0.01     # false plume: S_pred > 0.05 where S_ref < 0.01; duration tolerance 0.01 m^2
EARLY_THR = (0.05, 0.10, 0.175)
SMOOTH_CELLS = 3.0                                # Gaussian sigma (cells of the 256^2 grid = 0.059 m) for the _s variants
LB_SETTINGS = ((1 / 128, 1.0), (1 / 64, 1.0), (1 / 32, 1.0), (1 / 16, 1.0), (1 / 64, 4.0))   # (h~, dt / fv_dt)


# ------------------------------------------------------------------------------------------------ regions (G10)
def region_masks(hoc, x, y, t, t_lo, t_hi):
    x = np.asarray(x, float).ravel(); y = np.asarray(y, float).ravel(); one = np.ones(x.shape, bool)
    out = {"all": one}
    mode = (hoc or {}).get("mode", "none")
    if mode == "block_time":
        r = HO.region_masks(x, y, np.full(x.shape, float(t)), np.array([t_lo, t_hi]), hoc)
        ts, vs, tt, vt = r["test_space"], r["val_space"], r["test_time"], r["val_time"]
        test = ts | tt; val = (vs | vt) & ~test
        out.update(train=~test & ~val, val=val, test=test, test_space_only=ts & ~tt, test_time_only=tt & ~ts, test_both=ts & tt)
    elif mode == "future_time":
        f = (float(t) - t_lo) / (t_hi - t_lo); f_tr, f_va = (float(v) for v in hoc["future_fracs"])
        lab = "train" if f <= f_tr + TOL else ("val" if f <= f_va + TOL else "test")
        out[lab] = one
    return out


def prepare_regions(R21, REF, times, n=500):
    """Reference grids (n x n endpoint grid of protocol v1) and native points at the region-reporting times."""
    xs, X, Y, v = REF["G"][n]; prep = {}
    for t in times:
        if (t, n) in REF["RG"]:
            Sg, pg = REF["RG"][(t, n)]; nat = REF["refs"][t]
        else:
            nat = R21.snap(t); ip = V1.Interp(nat); Sg, pg = ip("S", X, Y), ip("p", X, Y)
        prep[t] = (Sg, pg, nat)
    return dict(n=n, grid=(xs, X, Y, v), times=list(times), prep=prep)


def eval_regions(m, cfg, dev, RP, hoc, t_lo, t_hi, name):
    xs, X, Y, v = RP["grid"]; rows = []
    for t in RP["times"]:
        Sg_r, pg_r, nat = RP["prep"][t]
        pg, Sg = V1.predict(m, cfg, X, Y, t, dev); Sg = Sg.reshape(X.shape); pg = pg.reshape(X.shape)
        pn, sn = V1.predict(m, cfg, nat["x"], nat["y"], t, dev)
        gmask = region_masks(hoc, X, Y, t, t_lo, t_hi); nmask = region_masks(hoc, nat["x"], nat["y"], t, t_lo, t_hi)
        band = (Sg_r >= V1.BAND[0]) & (Sg_r <= V1.BAND[1])
        for reg, gm in gmask.items():
            mk = v & gm.reshape(X.shape); nm = nmask[reg]
            if not mk.any():
                continue
            d = Sg[mk] - Sg_r[mk]; ep = (pg[mk] - pg_r[mk]) / 1e6; bm = mk & band
            r = dict(ckpt=name, t_s=t, frac=(t - t_lo) / (t_hi - t_lo), region=reg, n_cells=int(mk.sum()),
                     sse_S=float(np.sum(d ** 2)), RMSE_S=float(np.sqrt(np.mean(d ** 2))),
                     RelL2_S=float(np.linalg.norm(d) / max(np.linalg.norm(Sg_r[mk]), 1e-300)),
                     n_band=int(bm.sum()), sse_S_band=float(np.sum((Sg[bm] - Sg_r[bm]) ** 2)),
                     RMSE_S_band=float(np.sqrt(np.mean((Sg[bm] - Sg_r[bm]) ** 2))) if bm.any() else np.nan,
                     sse_p=float(np.sum(ep ** 2)), RMSE_p_MPa=float(np.sqrt(np.mean(ep ** 2))), bias_p_MPa=float(ep.mean()),
                     n_native=int(nm.sum()))
            if nm.any():
                r.update(RMSE_S_native=float(np.sqrt(np.mean((sn[nm] - nat["S"][nm]) ** 2))),
                         RMSE_p_MPa_native=float(np.sqrt(np.mean(((pn[nm] - nat["p"][nm]) / 1e6) ** 2))))
            rows.append(r)
    return rows


def summarize_regions(rows):
    out = {}
    for reg in sorted({r["region"] for r in rows}):
        rr = [r for r in rows if r["region"] == reg]; n = sum(r["n_cells"] for r in rr); nb = sum(r["n_band"] for r in rr)
        out[f"reg_{reg}_RMSE_S"] = math.sqrt(sum(r["sse_S"] for r in rr) / n) if n else np.nan
        out[f"reg_{reg}_RMSE_S_band"] = math.sqrt(sum(r["sse_S_band"] for r in rr) / nb) if nb else np.nan
        out[f"reg_{reg}_RMSE_p_MPa"] = math.sqrt(sum(r["sse_p"] for r in rr) / n) if n else np.nan
        out[f"reg_{reg}_n_times"] = len(rr)
    return out


# ------------------------------------------------------------------------------------------------ early / false plume (G2)
def prepare_early(R21, n=256):
    xs, X, Y, v = V1.grid(n); prep = {}
    for t in R21.man["early"]:
        nat = R21.snap(t); prep[t] = V1.Interp(nat)("S", X, Y)
    ser = R21.series; tt, inv = ser["t"], ser["inv_S"]
    w = (tt > R21.t_lo) & (tt <= R21.t_lo + 0.15 * (R21.t_hi - R21.t_lo))
    q = float(np.sum(inv[w] * (tt[w] - R21.t_lo)) / np.sum((tt[w] - R21.t_lo) ** 2)) if w.any() else np.nan   # LS through origin
    return dict(n=n, grid=(xs, X, Y, v), times=sorted(prep), prep=prep, q_ref_m2_s=q)


def eval_early(m, cfg, dev, EP, name):
    xs, X, Y, v = EP["grid"]; dA = (xs[1] - xs[0]) ** 2; rows = []
    for t in EP["times"]:
        Sr = EP["prep"][t]; _, Sg = V1.predict(m, cfg, X, Y, t, dev); Sg = Sg.reshape(X.shape)
        fm = v & (Sr < FALSE_REF)
        r = dict(ckpt=name, t_s=t, Smax_pred=float(Sg[v].max()), Smax_ref=float(Sr[v].max()),
                 inv_pred_m2=float(Sg[v].sum() * dA), inv_ref_m2=float(Sr[v].sum() * dA),
                 A_false_m2=float(((Sg > FALSE_S) & fm).sum() * dA), M_false_m2=float((np.clip(Sg - Sr, 0, None) * fm).sum() * dA))
        for th in EARLY_THR:
            r["area_pred_S%.3f" % th] = float(((Sg > th) & v).sum() * dA); r["area_ref_S%.3f" % th] = float(((Sr > th) & v).sum() * dA)
        rows.append(r)
    r0 = rows[0]; tt = np.array([r["t_s"] for r in rows]); Af = np.array([r["A_false_m2"] for r in rows])
    above = np.nonzero(Af > A_TOL)[0]
    tau = float(tt[above[-1]]) if above.size else 0.0
    span = tt[-1] - tt[0]
    Mf = np.array([r["M_false_m2"] for r in rows]); Ir = np.array([r["inv_ref_m2"] for r in rows])
    rel = np.where(Ir > 0, Mf / np.maximum(Ir, 1e-300), np.inf)          # excess inventory outside the reference plume

    def tau_rel(th):                       # earliest early time from which the relative excess stays below th
        bad = np.nonzero(rel >= th)[0]
        if bad.size == 0:
            return float(tt[0]), False
        return (float(tt[bad[-1] + 1]), False) if bad[-1] + 1 < len(tt) else (float(tt[-1]), True)
    (t10, c10), (t25, c25) = tau_rel(0.10), tau_rel(0.25)
    summ = dict(FP0_Smax=r0["Smax_pred"], FP0_inv_m2=r0["inv_pred_m2"], FP0_A_false_m2=r0["A_false_m2"],
                FP_tau_rel10_s=t10, FP_tau_rel10_censored=c10, FP_tau_rel25_s=t25, FP_tau_rel25_censored=c25,
                FP_rel_excess_first=float(rel[1]) if len(rel) > 1 else np.nan,
                FP0_teq_s=r0["inv_pred_m2"] / EP["q_ref_m2_s"] if EP["q_ref_m2_s"] > 0 else np.nan,
                FP0_req_m_S0175=math.sqrt(4.0 * r0["area_pred_S0.175"] / math.pi),
                FP_tau_s=tau, FP_tau_censored=bool(above.size and above[-1] == len(tt) - 1),
                FP_mean_A_false_m2=float(_trapz(Af, tt) / span) if span > 0 else np.nan,
                FP_early_window_s=float(tt[-1]))
    for th in EARLY_THR:
        summ["FP0_area_S%.3f" % th] = r0["area_pred_S%.3f" % th]
    return rows, summ


# ------------------------------------------------------------------------------------------------ breakthrough with censoring (G6)
def crossing(times, vals, thr):
    times = np.asarray(times, float); vals = np.asarray(vals, float)
    if vals[0] >= thr:
        return float(times[0]), "left_censored"
    for i in range(1, len(times)):
        if vals[i - 1] < thr <= vals[i]:
            f = (thr - vals[i - 1]) / (vals[i] - vals[i - 1]) if vals[i] != vals[i - 1] else 1.0
            return float(times[i - 1] + f * (times[i] - times[i - 1])), "observed"
    return float("nan"), "right_censored"


def prepare_bt21(R21):
    times = R21.ring_source("times"); ring = {}
    for t in times:
        nat = R21.ring_source(t); d = np.hypot(nat["x"] - V1.PROD[0], nat["y"] - V1.PROD[1]); mk = (d >= V1.RW) & (d <= 1.0)
        ring[t] = (nat["x"][mk], nat["y"][mk], float(nat["S"][mk].mean()))
    sr = np.array([ring[t][2] for t in times]); t_ref, st_ref = crossing(times, sr, V1.BT_THR)
    return dict(times=times, ring=ring, S_ref=sr, t_bt_ref=t_ref, state_ref=st_ref)


def eval_bt21(m, cfg, dev, BP):
    times = BP["times"]; sp = np.array([V1.predict(m, cfg, BP["ring"][t][0], BP["ring"][t][1], t, dev)[1].mean() for t in times])
    t_p, st_p = crossing(times, sp, V1.BT_THR); t_r, st_r = BP["t_bt_ref"], BP["state_ref"]; t_end = float(times[-1])
    if st_p == "observed" and st_r == "observed":
        e, kind = abs(t_p - t_r), "exact"
    elif st_p == "right_censored" and st_r == "observed":
        e, kind = t_end - t_r, "lower_bound"
    elif st_r == "right_censored" and st_p == "observed":
        e, kind = t_end - t_p, "lower_bound"
    elif st_p == st_r == "right_censored":
        e, kind = 0.0, "both_censored"
    else:
        e, kind = np.nan, "left_censored"
    return dict(bt21_window_s=[float(times[0]), t_end], t_bt21_ref=t_r, bt21_state_ref=st_r, t_bt21_pred=t_p, bt21_state_pred=st_p,
                E_bt21=float(e), E_bt21_kind=kind, ring_S_rmse=float(np.sqrt(np.mean((sp - BP["S_ref"]) ** 2))))


# ------------------------------------------------------------------------------------------------ velocity (G5)
def _pc_grid(S, pc):
    if not pc or pc.get("model", "none") != "brooks_corey_icferst":
        return None
    se = np.minimum((1.0 - S - V1.SW_IRR + float(pc.get("eps", 1e-3))) / (1.0 - V1.SW_IRR), 1.0)
    return float(pc["entry_pa"]) * se ** (-float(pc["a"])) - float(pc.get("imbibition_pa", 0.0))


def eval_velocity(m, cfg, dev, REF, kfun_ref, kfun_pred, pc, name):
    """Darcy velocities implied by (p, S) on the 256^2 grid with one operator (np.gradient) for prediction and
    reference: u_t = -K (lam_t grad p + lam_c grad Pc), u_c = -K lam_c (grad p + grad Pc)."""
    xs, X, Y, v = REF["G"][256]; dx = xs[1] - xs[0]; far = v & (np.hypot(X, Y) > 0.7) & (np.hypot(X - 5, Y - 5) > 0.7)
    Kr = kfun_ref(X.ravel(), Y.ravel()).reshape(X.shape); Kp = kfun_pred(X.ravel(), Y.ravel()).reshape(X.shape)
    from scipy.ndimage import gaussian_filter
    rows = []
    for t in REF["tsel"][1:]:
        Sr, pr = REF["RG"][(t, 256)]; pg, Sg = V1.predict(m, cfg, X, Y, t, dev); pg = pg.reshape(X.shape); Sg = Sg.reshape(X.shape)
        U = {}; G = {}
        for lab, S, p, K in (("ref", Sr, pr, Kr), ("pred", Sg, pg, Kp)):
            gx, gy = np.gradient(p, dx); lt, lc = V1.lam_t(S); pcg = _pc_grid(S, pc)
            cx, cy = (np.gradient(pcg, dx) if pcg is not None else (0.0, 0.0))
            U[lab] = (-K * (lt * gx + lc * cx), -K * (lt * gy + lc * cy), -K * lc * (gx + cx), -K * lc * (gy + cy))
            sx, sy = np.gradient(gaussian_filter(p, SMOOTH_CELLS, mode="nearest"), dx)        # smoothed: removes the reference's
            G[lab] = (sx, sy, -K * lt * sx, -K * lt * sy)                                      # element-scale gradient noise
        gref, gpred = G["ref"], G["pred"]
        (rx, ry, rcx, rcy), (px, py, pcx, pcy) = U["ref"], U["pred"]
        f = far; mr = np.hypot(rx, ry); mp = np.hypot(px, py)
        cosang = np.clip((rx * px + ry * py)[f] / np.maximum(mr[f] * mp[f], 1e-300), -1, 1)
        r = dict(ckpt=name, t_s=t,
                 ut_rel_l2=float(np.sqrt(np.sum((px - rx)[f] ** 2 + (py - ry)[f] ** 2) / max(np.sum(rx[f] ** 2 + ry[f] ** 2), 1e-300))),
                 uc_rel_l2=float(np.sqrt(np.sum((pcx - rcx)[f] ** 2 + (pcy - rcy)[f] ** 2) / max(np.sum(rcx[f] ** 2 + rcy[f] ** 2), 1e-300))),
                 ut_angle_deg=float(np.degrees(np.sum(np.arccos(cosang) * mr[f]) / max(np.sum(mr[f]), 1e-300))),
                 ut_mean_ref=float(mr[f].mean()), ut_mean_pred=float(mp[f].mean()),
                 gradp_rel_l2_s=float(np.sqrt(np.sum((gpred[0] - gref[0])[f] ** 2 + (gpred[1] - gref[1])[f] ** 2) / max(np.sum(gref[0][f] ** 2 + gref[1][f] ** 2), 1e-300))),
                 ut_rel_l2_s=float(np.sqrt(np.sum((gpred[2] - gref[2])[f] ** 2 + (gpred[3] - gref[3])[f] ** 2) / max(np.sum(gref[2][f] ** 2 + gref[3][f] ** 2), 1e-300))))
        for lab, mk in (("brine", f & (Sr < 0.05)), ("plume", f & (Sr > 0.3))):
            with np.errstate(divide="ignore", invalid="ignore"):
                r["ut_ratio_%s" % lab] = float(np.median(mp[mk]) / np.median(mr[mk])) if mk.sum() > 50 else np.nan
        rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ closure + well fluxes (G10, G5)
def reference_production(R21, u_in, s_inj, r_well=0.5):
    """Reference cumulative injected and produced CO2 mass [kg per m thickness] from the reference mass balance:
    I(t) = int rho(p_in) S_inj U_in (pi R / 2) dt,  P(t) = I(t) - [M(t) - M(0)],  M = phi int rho S dA."""
    s = R21.series; t = s["t"]; q = float(s_inj) * float(u_in) * 0.5 * math.pi * r_well
    rate = s["rho_in"] * q
    I = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    M = s["inv_rhoS"]; P = I - (M - M[0])
    return dict(t=t, I=I, M=M, P=P)


def eval_closure(m, conf, ph, dev, times_s, RPROD, name, t_bt_ref=np.nan, n_area=512, n_time=241, n_arc=256, n_edge=512):
    import r1_closure as C
    rep, a = C.closure(m, conf, ph, times_s, n_area, n_time, n_arc, n_edge, dev)
    pp = conf["physical_parameters"]; F = ph.rho_c_ref * ph.U_ref * ph.L * ph.T_ref     # nondim mass -> kg/m
    tg = a[:, 0] * pp["T_ref"]
    cum = lambda col: np.concatenate([[0.0], np.cumsum(0.5 * (a[1:, col] + a[:-1, col]) * np.diff(a[:, 0]))])  # noqa: E731
    Ic, Oc = cum(1), cum(3)
    rows = []
    arc_target = ph.vn_in_target * 0.5 * math.pi * ph.R / ph.L
    for r in rep:
        j = int(np.argmin(np.abs(tg - r["t_s"]))); tr = r["t_s"]
        Iref = float(np.interp(tr, RPROD["t"], RPROD["I"])); Pref = float(np.interp(tr, RPROD["t"], RPROD["P"]))
        out_tot = (a[j, 4] + a[j, 9]) if a.shape[1] > 9 else np.nan
        rows.append(dict(ckpt=name, **r, inj_c_kg_m=float(Ic[j] * F), prod_c_kg_m=float(Oc[j] * F), inj_c_ref_kg_m=Iref,
                         prod_c_ref_kg_m=Pref, E_inj_rel=float((Ic[j] * F - Iref) / Iref) if Iref > 0 else np.nan,
                         E_prod_rel_inj=float((Oc[j] * F - Pref) / Iref) if Iref > 0 else np.nan,
                         outflow_total_over_target=float(out_tot / arc_target), post_bt_ref=bool(tr >= t_bt_ref)))
    pre = [float(np.interp(tt, RPROD["t"], RPROD["P"]) / max(np.interp(tt, RPROD["t"], RPROD["I"]), 1e-300))
           for tt in RPROD["t"] if np.isfinite(t_bt_ref) and 0 < tt < t_bt_ref]
    summ = dict(closure_c_rel_last=rows[-1]["closure_c_rel_injected"] if rows else np.nan,
                closure_c_rel_maxabs=float(max(abs(r["closure_c_rel_injected"]) for r in rows)) if rows else np.nan,
                closure_w_rel_maxabs=float(max(abs(r["closure_w_rel_injected_c"]) for r in rows)) if rows else np.nan,
                leak_rel_inflow_mean=float(np.mean([r["leak_rel_inflow"] for r in rows])) if rows else np.nan,
                inflow_over_target_mean=float(np.mean([r["inflow_total_over_target"] for r in rows])) if rows else np.nan,
                outflow_over_target_mean=float(np.nanmean([r["outflow_total_over_target"] for r in rows])) if rows else np.nan,
                E_inj_rel_last=rows[-1]["E_inj_rel"] if rows else np.nan, E_prod_rel_inj_last=rows[-1]["E_prod_rel_inj"] if rows else np.nan,
                ref_prod_frac_pre_bt_maxabs=float(np.max(np.abs(pre))) if pre else np.nan)
    return rows, summ


# ------------------------------------------------------------------------------------------------ local balance (G4)
def cv_centres(ph, h, m=32):
    c = (np.arange(m) + 0.5) / m; X, Y = np.meshgrid(c, c, indexing="xy"); X, Y = X.ravel(), Y.ravel()
    ok = (X - h / 2 >= 0) & (X + h / 2 <= 1) & (Y - h / 2 >= 0) & (Y + h / 2 <= 1)
    r = ph.R / ph.L
    for wx, wy in ((ph.inj_c[0] / ph.L, ph.inj_c[1] / ph.L), (ph.out_c[0] / ph.L, ph.out_c[1] / ph.L)):
        dxn = np.maximum(np.abs(X - wx) - h / 2, 0); dyn = np.maximum(np.abs(Y - wy) - h / 2, 0)
        ok &= np.hypot(dxn, dyn) > 1.02 * r
    return np.column_stack([X[ok], Y[ok]])


def _fwd_batches(m, x, y, t, dev, fn, batch=16384):
    outs = []
    for i in range(0, x.size, batch):
        xt = torch.tensor(x[i:i + batch], device=dev).view(-1, 1); yt = torch.tensor(y[i:i + batch], device=dev).view(-1, 1)
        tt = torch.tensor(t[i:i + batch], device=dev).view(-1, 1)
        outs.append(fn(xt, yt, tt))
    return np.concatenate(outs) if outs else np.zeros(0)


def local_balance(m, ph, t0, dt, h, C, dev, nq=4, nt=2):
    """CV balance of both phases over [t0, t0 + dt] (nondimensional).  Returns R_c, D_c, R_w, D_w per CV, with
    R = Delta(storage) + int int (flux . n_out) ds dt [- source]; D = |Delta storage| + int int |flux . n| ds dt."""
    g, w = np.polynomial.legendre.leggauss(nq); o = 0.5 * h * g; wo = 0.5 * h * w
    gt, wt = np.polynomial.legendre.leggauss(nt); tq = t0 + 0.5 * dt * (gt + 1); wq = 0.5 * dt * wt
    n = C.shape[0]; cx, cy = C[:, 0], C[:, 1]
    OX, OY = np.meshgrid(o, o, indexing="xy"); WX, WY = np.meshgrid(wo, wo, indexing="xy")
    sx = (cx[:, None] + OX.ravel()[None]).ravel(); sy = (cy[:, None] + OY.ravel()[None]).ravel(); sw = np.tile((WX * WY).ravel(), n)

    def store(tv):
        def f(xt, yt, tt):
            with torch.no_grad():
                p, S = m(xt, yt, tt)
                return torch.cat([ph.rho_c_tilde(p) * S, 1.0 - S], 1).cpu().numpy()
        v = _fwd_batches(m, sx, sy, np.full(sx.size, tv), dev, f)
        return (v * sw[:, None]).reshape(n, nq * nq, 2).sum(1)
    st0, st1 = store(t0), store(t0 + dt)
    dM = ph.phi * ph.A_time * (st1 - st0)                        # (n, 2): CO2 mass, brine volume
    faces = []                                                   # E, W, N, S faces: nq Gauss points per CV, outward normal
    for sgn in (1.0, -1.0):
        faces.append((np.repeat(cx + sgn * 0.5 * h, nq), (cy[:, None] + o[None]).ravel(), sgn, 0.0))
    for sgn in (1.0, -1.0):
        faces.append(((cx[:, None] + o[None]).ravel(), np.repeat(cy + sgn * 0.5 * h, nq), 0.0, sgn))
    F = np.zeros((n, 2)); Fa = np.zeros((n, 2)); Src = np.zeros(n)
    for tv, wtv in zip(tq, wq):
        for fx, fy, nx, ny in faces:
            def f(xt, yt, tt):
                xt.requires_grad_(True); yt.requires_grad_(True)
                p, S = m(xt, yt, tt); vwx, vwy, vcx, vcy = ph.phase_velocities(xt, yt, p, S)
                fc = ph.rho_c_tilde(p) * (vcx * nx + vcy * ny); fw = vwx * nx + vwy * ny
                return torch.cat([fc, fw], 1).detach().cpu().numpy()
            v = _fwd_batches(m, fx, fy, np.full(fx.size, tv), dev, f) * np.tile(wo, n)[:, None]
            F += wtv * v.reshape(n, nq, 2).sum(1); Fa += wtv * np.abs(v).reshape(n, nq, 2).sum(1)
        if ph.source:
            def fs(xt, yt, tt):
                with torch.no_grad():
                    p, _ = m(xt, yt, tt); return (ph.rho_c_tilde(p) * ph.source_density(xt, yt)).cpu().numpy()
            sv = _fwd_batches(m, sx, sy, np.full(sx.size, tv), dev, fs).ravel() * sw
            Src += wtv * sv.reshape(n, nq * nq).sum(1)
    R = dM + F; R[:, 0] -= Src
    D = np.abs(dM) + Fa; D[:, 0] += np.abs(Src)
    return R[:, 0], D[:, 0], R[:, 1], D[:, 1]


def eval_localbal(m, conf, ph, dev, REF, name, settings=LB_SETTINGS):
    pp = conf["physical_parameters"]; T = pp["T_ref"]; d = float(pp.get("fv_dt_tilde", 0.0015850067138671875))
    rows = []
    for t in REF["tsel"][1:]:
        ip = REF["RT"][t]
        for h, k in settings:
            C = cv_centres(ph, h); dt = k * d; t1 = t / T; t0 = t1 - dt
            Rc, Dc, Rw, Dw = local_balance(m, ph, t0, dt, h, C, dev)
            Sref = ip("S", C[:, 0] * ph.L, C[:, 1] * ph.L)
            cls = np.where(Sref < V1.BAND[0], "brine", np.where(Sref <= V1.BAND[1], "front", "plume"))
            rc = Rc / np.maximum(Dc, 1e-300); rw = Rw / np.maximum(Dw, 1e-300)
            for lab in ("all", "brine", "front", "plume", "co2zone"):
                mk = np.ones(C.shape[0], bool) if lab == "all" else ((cls != "brine") if lab == "co2zone" else cls == lab)
                if not mk.any():
                    continue
                rows.append(dict(ckpt=name, t_s=t, h_tilde=h, dt_tilde=dt, dt_over_fv=k, cls=lab, n_cv=int(mk.sum()),
                                 med_abs_rc=float(np.median(np.abs(rc[mk]))), p90_abs_rc=float(np.quantile(np.abs(rc[mk]), 0.9)),
                                 mean_rc=float(np.mean(rc[mk])), med_abs_rw=float(np.median(np.abs(rw[mk]))),
                                 p90_abs_rw=float(np.quantile(np.abs(rw[mk]), 0.9)), mean_rw=float(np.mean(rw[mk]))))
    def pick(h, k, lab, key):
        v = [r[key] for r in rows if abs(r["h_tilde"] - h) < 1e-12 and r["dt_over_fv"] == k and r["cls"] == lab]
        return float(np.mean(v)) if v else np.nan
    # CO2 balance over CVs that hold CO2 in the reference (front + plume; brine-only CVs carry no CO2 flux and their
    # relative imbalance is noise); brine balance over all CVs
    summ = dict(LB_med_abs_rc_h64=pick(1 / 64, 1.0, "co2zone", "med_abs_rc"), LB_p90_abs_rc_h64=pick(1 / 64, 1.0, "co2zone", "p90_abs_rc"),
                LB_med_abs_rc_h64_front=pick(1 / 64, 1.0, "front", "med_abs_rc"), LB_med_abs_rc_h64_plume=pick(1 / 64, 1.0, "plume", "med_abs_rc"),
                LB_med_abs_rw_h64=pick(1 / 64, 1.0, "all", "med_abs_rw"), LB_p90_abs_rw_h64=pick(1 / 64, 1.0, "all", "p90_abs_rw"),
                LB_med_abs_rc_h128=pick(1 / 128, 1.0, "co2zone", "med_abs_rc"), LB_med_abs_rc_h32=pick(1 / 32, 1.0, "co2zone", "med_abs_rc"),
                LB_med_abs_rc_h16=pick(1 / 16, 1.0, "co2zone", "med_abs_rc"), LB_med_abs_rc_h64_dt4=pick(1 / 64, 4.0, "co2zone", "med_abs_rc"),
                LB_mean_rc_h64=pick(1 / 64, 1.0, "co2zone", "mean_rc"), LB_med_abs_rc_h64_allcv=pick(1 / 64, 1.0, "all", "med_abs_rc"))
    return rows, summ


# ------------------------------------------------------------------------------------------------ equivalent smearing (G8 -> endpoint)
SIG_GRID = (0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)
SIG_NS = (201, 801)


def _ray(a, n):
    th = math.radians(a); dx, dy = math.cos(th), math.sin(th); s = min(V1.L / dx, V1.L / dy); u = np.linspace(0, 1, n)
    return u * s * dx, u * s * dy, u * s


def _smear(arc, S, sigma):
    if sigma <= 0:
        return S
    ds = arc[1] - arc[0]; k = np.arange(-int(4 * sigma / ds) - 1, int(4 * sigma / ds) + 2) * ds
    w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    return np.convolve(np.pad(S, (len(k) // 2, len(k) // 2), mode="edge"), w, mode="valid")


def prepare_sigma(REF):
    """Reference inverse-slope widths on the 9 protocol rays and the curve 'inverse-slope ratio vs Gaussian smearing
    sigma' of the smeared reference, per target and ray sampling n (201 = protocol, 801)."""
    prep = {}
    for t in REF["tsel"][1:]:
        ip = REF["RT"][t]
        for a in np.linspace(15, 75, 9):
            lx, ly, arc = _ray(a, 4001); S = ip("S", lx, ly)
            for n in SIG_NS:
                an = np.linspace(0, arc[-1], n); d0 = V1.HSPL.front_thickness_from_profile(an, np.interp(an, arc, S))
                if not (d0["dS_jump"] >= 0.05 and np.isfinite(d0["thickness_grad"]) and d0["thickness_grad"] > 0):
                    continue
                curve = [V1.HSPL.front_thickness_from_profile(an, np.interp(an, arc, _smear(arc, S, sg)))["thickness_grad"] / d0["thickness_grad"] for sg in SIG_GRID]
                prep[(t, float(a), n)] = (d0["thickness_grad"], np.array(curve))
    return prep


def eval_sigma(m, cfg, dev, SP, name):
    """sigma_eq: smearing of the reference front that reproduces the model's inverse-slope width ratio (per ray, then
    averaged); unlike the raw ratio (manuscript 2.8-3.45x) it does not depend on the ray sampling."""
    out = {}
    for n in SIG_NS:
        sig, rat = [], []
        for (t, a, nn), (w_ref, curve) in SP.items():
            if nn != n:
                continue
            lx, ly, an = _ray(a, n); d = V1.HSPL.front_thickness_from_profile(an, V1.predict(m, cfg, lx, ly, t, dev)[1])
            if not np.isfinite(d["thickness_grad"]):
                continue
            r = d["thickness_grad"] / w_ref; rat.append(r)
            sig.append(float(np.interp(r, curve, SIG_GRID)) if curve[0] <= r <= curve[-1] else (0.0 if r < curve[0] else np.nan))
        out[f"sigma_eq_m_n{n}"] = float(np.nanmean(sig)) if sig else np.nan
        out[f"wis_ratio_n{n}"] = float(np.nanmean(rat)) if rat else np.nan
        out[f"sigma_eq_n{n}_frac_above_grid"] = float(np.mean(np.isnan(sig))) if sig else np.nan
    return out
