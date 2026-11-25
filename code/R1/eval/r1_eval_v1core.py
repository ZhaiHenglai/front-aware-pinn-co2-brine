"""Protocol-v1 metrics (Supplement D.2) of the GSE R1 evaluator, unchanged from gse_eval_v1/v2.

The functions below are copied from the protocol-v1 evaluator (gse_eval_v1.py, extended to R1 checkpoints as
gse_eval_v2.py); the per-checkpoint loop of their main() is split into ref_prepare() / eval_v1() without changing
any computation, so evaluator v2.1 reproduces every v1 column (checked by tests on the archived and G2 checkpoints).
Archived modules (model loader, held-out helpers) are imported from code/H/evaluation of this repository
(override with env R1_EVAL_ARCHIVED_DIR).
"""
import glob
import math
import os
import re
import sys
import time
from pathlib import Path

import matplotlib  # must precede torch: avoids system libstdc++ (GLIBCXX_3.4.29) clash
matplotlib.use('Agg')
import numpy as np  # noqa: E402
import torch  # noqa: E402

R1_DIR = Path(__file__).resolve().parents[1]
ARCH_EVAL = os.environ.get('R1_EVAL_ARCHIVED_DIR', str(R1_DIR.parent / 'H' / 'evaluation'))
sys.path.insert(0, ARCH_EVAL); sys.path.insert(0, str(R1_DIR))
import evaluate_global_accuracy_M0_M7_L6_dS_shortlabels as GA  # noqa: E402
import heldout_split as HSPL  # noqa: E402
import r1_models  # noqa: E402
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator  # noqa: E402
from scipy.spatial import Delaunay, cKDTree  # noqa: E402
from skimage import measure  # noqa: E402

L, RW, PROD = 5.0, 0.5, (5.0, 5.0)
LEVELS, BAND, BT_THR, GRIDS = (0.10, 0.175, 0.25), (0.05, 0.30), 0.05, (128, 256, 500, 512)
MU_W, MU_C, SW_IRR, U_IN, K_REF, NW, NC = 2.5e-4, 2.25e-5, 0.2, 5.4e-5, 1e-14, 2.0, 2.0
SUMMARY_KEYS = ('RelL2_S_n500', 'RMSE_S_band_n500', 'RMSE_p_MPa_n500', 'E_inv_n500', 'p_bias_MPa', 'p_rmse_MPa', 'p_rmse_debiased_MPa',
                'p_range_ratio', 'p_corr', 'p_slope', 'frac_p_below_range', 'frac_p_above_range', 'gradp_rel_l2', 'gradp_ratio_brine', 'gradp_ratio_plume',
                'w_invslope_ratio', 'w1090_ratio', 'pos_mid_err_m', 'inlet_ut_ratio', 'inlet_uc_ratio', 'ref_inlet_ut_ratio')


def load_ref(f):
    z = np.load(f); x, y = z['x'].astype(float), z['y'].astype(float)
    u, inv, cnt = np.unique(np.column_stack([x, y]), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1)
    return dict(x=u[:, 0], y=u[:, 1], p=np.bincount(inv, weights=z['p'].astype(float)) / cnt, S=np.bincount(inv, weights=z['Sco2'].astype(float)) / cnt,
                t=float(z['t'][0]), n_raw=len(x))


class Interp:
    def __init__(self, nat):
        self.pts = np.column_stack([nat['x'], nat['y']]); self.tri = Delaunay(self.pts); self.nat = nat; self.near = {}

    def __call__(self, key, X, Y):
        v = LinearNDInterpolator(self.tri, self.nat[key])(X, Y); bad = ~np.isfinite(v)
        if bad.any():
            if key not in self.near: self.near[key] = NearestNDInterpolator(self.pts, self.nat[key])
            v[bad] = self.near[key](X[bad], Y[bad])
        return np.clip(v, 0, 1) if key == 'S' else v


def grid(n):
    xs = np.linspace(0, L, n); X, Y = np.meshgrid(xs, xs, indexing='xy')
    return xs, X, Y, (np.hypot(X, Y) >= RW) & (np.hypot(X - PROD[0], Y - PROD[1]) >= RW)


def contour(Sg, valid, xs, lev):
    cs = measure.find_contours(Sg, lev, mask=valid); dx = xs[1] - xs[0]
    return np.vstack([np.column_stack([c[:, 1] * dx, c[:, 0] * dx]) for c in cs]) if cs else np.zeros((0, 2))


def chamfer(VA, VB):
    if len(VA) == 0 or len(VB) == 0:
        return dict(chamfer=np.nan, hausdorff=np.nan, state='none' if len(VA) == len(VB) == 0 else ('missing_pred' if len(VA) == 0 else 'missing_ref'))
    a = cKDTree(VB).query(VA)[0]; b = cKDTree(VA).query(VB)[0]
    return dict(chamfer=0.5 * (a.mean() + b.mean()), hausdorff=float(max(a.max(), b.max())), state='both')


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ck, dict) and (ck.get('config') or {}).get('schema') == 'gse-r1-checkpoint-v1':
        m, conf = r1_models.load_r1_checkpoint(path); m.to(device).eval(); ph = conf['physical_parameters']
        cfg = dict(r1=True, p0=ph['p0'], P_ref=ph['P_ref'], L_ref=ph['L_ref'], T_ref=ph['T_ref'], dtype=torch.float64,
                   vn_target=ph['vn_in_target'], U_ref=ph['U_ref'], role=conf['r1']['role']['name'], seed=conf['seed'])
        return m, cfg, {'eos_record': conf['records']['eos_record'], 'r1_conf': conf}
    del ck
    state, ckcfg = GA.load_checkpoint(path)
    exp = re.search(r'model_(M\d+)_', os.path.basename(path)).group(1)
    cfg = GA.default_cfg(); cfg['s_ic_co2'] = float(GA.DEFAULT_S_IC_CO2); cfg['Snr'] = float(GA.DEFAULT_SNR); cfg['Sw_irr'] = float(GA.DEFAULT_SW_IRR)
    GA.apply_exp_preset(cfg, exp); GA.cfg_update_from_ckpt(cfg, ckcfg)
    cfg['P_ref'] = float(cfg['P_ref_override']) if cfg.get('P_ref_override') is not None else float(cfg['mu_ref']) * float(cfg['U_ref']) * float(cfg['L_ref']) / float(cfg['k_ref'])
    m = GA.build_model(cfg); missing, unexpected = m.load_state_dict(state, strict=False)
    if missing: raise RuntimeError('missing keys %s' % missing)
    m.to(device).eval(); m.set_beta(float(cfg.get('beta_eval', 1.0)))
    return m, cfg, ckcfg


def predict(m, cfg, x, y, t, device):
    x = np.ascontiguousarray(x, float).ravel(); y = np.ascontiguousarray(y, float).ravel()
    tt = np.full(x.shape, float(t)) if np.isscalar(t) else np.ascontiguousarray(t, float).ravel()
    if cfg.get('r1'):
        out_p, out_s = [], []
        with torch.no_grad():
            for i in range(0, x.size, 131072):
                f = lambda v, s_: torch.tensor(v[i:i + 131072] / s_, dtype=torch.float64, device=device).view(-1, 1)  # noqa: E731
                a, b = m(f(x, cfg['L_ref']), f(y, cfg['L_ref']), f(tt, cfg['T_ref']))
                out_p.append(a.double().cpu().numpy().ravel()); out_s.append(b.double().cpu().numpy().ravel())
        pt, s = np.concatenate(out_p), np.concatenate(out_s)
    else:
        with torch.no_grad(): pt, s = GA.predict_model(m, x, y, tt, cfg, device, 131072)
    return float(cfg['p0']) + float(cfg['P_ref']) * pt, s


def grad_p(m, cfg, x, y, t, device):
    dt = cfg['dtype'] if cfg.get('r1') else GA.dtype_from_cfg(cfg); Lr, Tr = float(cfg['L_ref']), float(cfg['T_ref'])
    xt = torch.tensor(x / Lr, dtype=dt, device=device).view(-1, 1).requires_grad_(True)
    yt = torch.tensor(y / Lr, dtype=dt, device=device).view(-1, 1).requires_grad_(True)
    pt, s = m(xt, yt, torch.full_like(xt, float(t) / Tr))
    gx, gy = torch.autograd.grad(pt.sum(), (xt, yt)); f = float(cfg['P_ref']) / Lr
    return gx.detach().cpu().double().numpy().ravel() * f, gy.detach().cpu().double().numpy().ravel() * f, s.detach().cpu().double().numpy().ravel()


def lam_t(S):
    se_w = np.clip((1 - S - SW_IRR) / (1 - SW_IRR), 0, 1); se_c = np.clip(S / (1 - SW_IRR), 0, 1)
    return se_w ** NW / MU_W + se_c ** NC / MU_C, se_c ** NC / MU_C


def perm_fn_npz(p):
    if p is None: return lambda x, y: np.full(np.shape(x), K_REF)
    z = np.load(p); f = RegularGridInterpolator((z['y_grid'], z['x_grid']), z['permeability'], bounds_error=False, fill_value=None)
    return lambda x, y: f(np.column_stack([np.ravel(y), np.ravel(x)]))


def rays(Sfun):
    out = []
    for a in np.linspace(15, 75, 9):
        th = math.radians(a); dx, dy = math.cos(th), math.sin(th); s = min(L / dx, L / dy); u = np.linspace(0, 1, 201)
        lx, ly = u * s * dx, u * s * dy; d = HSPL.front_thickness_from_profile(np.hypot(lx, ly), Sfun(lx, ly)); d['angle'] = float(a); out.append(d)
    return out


def ref_inlet_fit(nat, kfun):
    """Effective reference total Darcy velocity at r=0.5 m from a radial fit p = a + b ln r on native points (0.5<=r<=0.7)."""
    r = np.hypot(nat['x'], nat['y']); m = (r >= RW) & (r <= 0.7)
    if m.sum() < 20: return np.nan, np.nan
    b = np.polyfit(np.log(r[m]), nat['p'][m], 1)[0]; lt, _ = lam_t(nat['S'][m & (r <= 0.55)].mean() * np.ones(1))
    k = float(np.mean(kfun(nat['x'][m], nat['y'][m])))
    return float(-k * lt[0] * b / RW), float(nat['S'][m & (r <= 0.55)].mean())


def ref_prepare(case, targets, snap_index, kfun, ring_source, bt_from_s, log=print):
    """Reference side of protocol v1 (the part of gse_eval_v1.main before the checkpoint loop).
    snap_index: {t: path of a full snapshot}; ring_source(t) -> native dict restricted to the producer ring area (or a full
    snapshot); bt_from_s: start of the breakthrough window (24000 s for H and K)."""
    tav = np.array(sorted(snap_index)); T0 = time.time()
    tsel = [float(tav[np.argmin(np.abs(tav - x))]) for x in targets]
    refs = {t: load_ref(snap_index[t]) for t in tsel}; G = {n: grid(n) for n in GRIDS}
    pall = np.concatenate([refs[t]['p'] for t in tsel]); pminmax = (float(pall.min()), float(pall.max()))
    RG, RV, RR, RT = {}, {}, {}, {}
    for t in tsel:
        ip = Interp(refs[t]); RT[t] = ip
        for n, (xs, X, Y, v) in G.items(): RG[(t, n)] = (ip('S', X, Y), ip('p', X, Y))
        for n in GRIDS: RV[(t, n)] = {lev: contour(RG[(t, n)][0], G[n][3], G[n][0], lev) for lev in LEVELS}
        RR[t] = rays(lambda lx, ly, ip=ip: ip('S', lx, ly))
    peak_inv = {n: max(float(RG[(t, n)][0][G[n][3]].sum()) * (G[n][0][1] - G[n][0][0]) ** 2 for t in tsel) for n in GRIDS}
    win_all = ring_source('times')
    win = [t for t in win_all if t >= bt_from_s]; ring = {}
    for t in win:
        nat = ring_source(t); d = np.hypot(nat['x'] - PROD[0], nat['y'] - PROD[1]); mk = (d >= RW) & (d <= 1.0)
        ring[t] = (nat['x'][mk], nat['y'][mk], float(nat['S'][mk].mean()))
    bt_ref = HSPL.first_crossing_time(np.array(win), np.array([ring[t][2] for t in win]), BT_THR)
    uref = {t: ref_inlet_fit(refs[t], kfun) for t in tsel[1:]}
    log('[%s] reference ready: %d targets, %d window times, t_bt_ref=%.1f, p range %.4f-%.4f MPa, %.0fs' % (case, len(tsel), len(win), bt_ref, pminmax[0] / 1e6, pminmax[1] / 1e6, time.time() - T0))
    for t in tsel[1:]: log('   ref inlet fit t=%.1f u_t=%.3e m/s (U_in %.2e; 0.8*U_in %.2e) S_inlet=%.3f' % (t, uref[t][0], U_IN, 0.8 * U_IN, uref[t][1]))
    return dict(case=case, tsel=tsel, refs=refs, G=G, RG=RG, RV=RV, RR=RR, RT=RT, peak_inv=peak_inv, win=win, ring=ring, bt_ref=bt_ref, uref=uref,
                pminmax=pminmax, kfun=kfun)


def eval_v1(m, cfg, ckcfg, path, REF, dev, name=None, run_dir=None):
    """Protocol-v1 rows (one per target) and summary for one model (body of the gse_eval_v1 checkpoint loop)."""
    case, tsel, refs, G, RG, RV, RR = REF['case'], REF['tsel'], REF['refs'], REF['G'], REF['RG'], REF['RV'], REF['RR']
    peak_inv, win, ring, bt_ref, uref, pminmax, kfun = (REF[k] for k in ('peak_inv', 'win', 'ring', 'bt_ref', 'uref', 'pminmax', 'kfun'))
    name = name or os.path.basename(path); run_dir = run_dir or os.path.basename(os.path.dirname(path))
    rows = []
    eos = ((ckcfg.get('eos_record') or {}).get('model') or {}) if isinstance(ckcfg, dict) else {}
    prange = (float(eos['pressure_min_pa']), float(eos['pressure_max_pa'])) if 'pressure_min_pa' in eos else pminmax
    for it, t in enumerate(tsel):
        r = dict(case=case, ckpt=name, run_dir=run_dir, target_i=it, t_s=t)
        nat = refs[t]; pp, sp = predict(m, cfg, nat['x'], nat['y'], t, dev); e = pp - nat['p']
        rp = nat['p'].max() - nat['p'].min()
        r.update(p_bias_MPa=float(e.mean()) / 1e6, p_rmse_MPa=float(np.sqrt(np.mean(e ** 2))) / 1e6, p_rmse_debiased_MPa=float(e.std()) / 1e6,
                 p_range_ratio=float((pp.max() - pp.min()) / rp) if rp > 0 else np.nan, p_corr=float(np.corrcoef(pp, nat['p'])[0, 1]) if rp > 0 else np.nan,
                 p_slope=float(np.polyfit(nat['p'], pp, 1)[0]) if rp > 0 else np.nan, p_pred_min_MPa=float(pp.min()) / 1e6, p_pred_max_MPa=float(pp.max()) / 1e6,
                 p_ref_min_MPa=float(nat['p'].min()) / 1e6, p_ref_max_MPa=float(nat['p'].max()) / 1e6,
                 frac_p_below_range=float(np.mean(pp < prange[0])), frac_p_above_range=float(np.mean(pp > prange[1])), eos_range_source='ckpt' if eos else 'ref',
                 S_rmse_native=float(np.sqrt(np.mean((sp - nat['S']) ** 2))), S_rel_l2_native=float(np.linalg.norm(sp - nat['S']) / max(np.linalg.norm(nat['S']), 1e-300)))
        for n, (xs, X, Y, v) in G.items():
            Sg_r, pg_r = RG[(t, n)]; pg, Sg = predict(m, cfg, X, Y, t, dev); Sg = Sg.reshape(X.shape); pg = pg.reshape(X.shape); dx = xs[1] - xs[0]
            d = Sg[v] - Sg_r[v]; band = v & (Sg_r >= BAND[0]) & (Sg_r <= BAND[1])
            r['RelL2_S_n%d' % n] = float(np.linalg.norm(d) / max(np.linalg.norm(Sg_r[v]), 1e-300))
            r['RMSE_S_band_n%d' % n] = float(np.sqrt(np.mean((Sg[band] - Sg_r[band]) ** 2))) if band.any() else np.nan
            r['RMSE_p_MPa_n%d' % n] = float(np.sqrt(np.mean((pg[v] - pg_r[v]) ** 2))) / 1e6
            r['E_inv_n%d' % n] = abs(float(Sg[v].sum() - Sg_r[v].sum())) * dx * dx / peak_inv[n]
            for lev in LEVELS:
                c = chamfer(contour(Sg, v, xs, lev), RV[(t, n)][lev])
                r['chamfer_L%.3f_n%d' % (lev, n)] = c['chamfer']; r['hausdorff_L%.3f_n%d' % (lev, n)] = c['hausdorff']; r['state_L%.3f_n%d' % (lev, n)] = c['state']
            if n == 256:
                gx_r, gy_r = np.gradient(pg_r, dx); gx, gy = np.gradient(pg, dx); far = v & (np.hypot(X, Y) > 0.7) & (np.hypot(X - 5, Y - 5) > 0.7)
                r['gradp_rel_l2'] = float(np.sqrt(np.sum((gx - gx_r)[far] ** 2 + (gy - gy_r)[far] ** 2) / max(np.sum(gx_r[far] ** 2 + gy_r[far] ** 2), 1e-300)))
                gm, gm_r = np.hypot(gx, gy), np.hypot(gx_r, gy_r)
                for lab, mk in (('brine', far & (Sg_r < 0.05)), ('plume', far & (Sg_r > 0.3))):
                    with np.errstate(divide='ignore', invalid='ignore'):
                        r['gradp_ratio_%s' % lab] = float(np.median(gm[mk]) / np.median(gm_r[mk])) if mk.sum() > 50 else np.nan
        if it > 0:
            pr = rays(lambda lx, ly: predict(m, cfg, lx, ly, t, dev)[1]); ok = [i for i in range(9) if RR[t][i]['dS_jump'] >= 0.05 and np.isfinite(RR[t][i]['thickness_1090']) and RR[t][i]['thickness_1090'] > 0 and np.isfinite(RR[t][i]['front_position_mid'])]
            rat = lambda k: [pr[i][k] / RR[t][i][k] for i in ok if np.isfinite(pr[i][k]) and RR[t][i][k] > 0]  # noqa: E731
            pos = [abs(pr[i]['front_position_mid'] - RR[t][i]['front_position_mid']) for i in ok if np.isfinite(pr[i]['front_position_mid'])]
            r.update(n_valid_rays=len(ok), w_invslope_ratio=float(np.mean(rat('thickness_grad'))) if ok else np.nan, w1090_ratio=float(np.mean(rat('thickness_1090'))) if ok else np.nan,
                     pos_mid_err_m=float(np.mean(pos)) if pos else np.nan, n_pos=len(pos))
            th = (np.arange(256) + 0.5) / 256 * np.pi / 2; rr = RW + 1e-3; ax_, ay_ = rr * np.cos(th), rr * np.sin(th)
            gx, gy, S_in = grad_p(m, cfg, ax_, ay_, t, dev); dpdn = gx * np.cos(th) + gy * np.sin(th); lt, lc = lam_t(S_in); kk = kfun(ax_, ay_)
            r.update(inlet_ut_ratio=float(np.mean(-kk * lt * dpdn)) / U_IN, inlet_uc_ratio=float(np.mean(-kk * lc * dpdn)) / U_IN, inlet_S_pred=float(S_in.mean()),
                     ref_inlet_ut_ratio=uref[t][0] / U_IN, ref_inlet_S=uref[t][1])
        rows.append(r)
    sc = [predict(m, cfg, ring[t][0], ring[t][1], t, dev)[1].mean() for t in win]
    bt = HSPL.first_crossing_time(np.array(win), np.array(sc), BT_THR)
    post = [x for x in rows if x['target_i'] > 0]
    cond = [x['chamfer_L0.175_n500'] for x in post if x['state_L0.175_n500'] == 'both']
    with np.errstate(all='ignore'):
        summ = dict(case=case, ckpt=name, run_dir=run_dir, t_bt_ref=bt_ref, t_bt_pred=bt, E_bt=abs(bt - bt_ref) if np.isfinite(bt) else np.nan,
                    chamfer_cond_v1=float(np.mean(cond)) if cond else np.nan, n_cond=len(cond),
                    **{k: float(np.nanmean([x[k] for x in post])) for k in SUMMARY_KEYS})
    return rows, summ
