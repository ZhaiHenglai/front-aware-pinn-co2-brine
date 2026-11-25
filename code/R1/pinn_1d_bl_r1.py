"""1D Buckley-Leverett testbed for the GSE R1 revision (audit C12; R4-8, R4-15, R6-3, R2-8).

Extends code/H/pinn_1d_buckley_leverett.py (archived; unchanged physics, network and schedules) with:
  * role switches: strong form, front/plume weights (F), pairgrad (weight, pairing), RAR, random-cell FV (archived),
    fixed-grid control-volume residual (h = 1/32 ... 1/256), entropy-inequality penalty (Patel-type cvPINN baseline),
    data-only models;  roles M4..M7 (archived), N1..N6 (2D N design), CV8 (conservative baseline), FVSOLVE (Godunov)
  * label designs: random (archived), grid (n_t slices x n_x points), front-window exclusion, time window
  * diagnostics: full profiles, shock position at several thresholds, Rankine-Hugoniot speed, global L1 and relL2,
    fixed windows on both sides of the shock, mass balance, integral entropy production, front width at several
    times, and the relL2 an exactly positioned but equally smeared front would have (smearing share of the error)
Config: env BL_CONFIG=<json> (keys below) and/or BL_* environment variables (BL_ROLE, BL_SEED, BL_ITERS, BL_OUTDIR).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

ROLES = {
    "FREE": dict(data=False, pde=True),
    "DIFF": dict(data=False, pde=True, diff_eps=1e-3),
    "M4": dict(front=True), "M5": dict(front=True, pairgrad=0.03),
    "M6_RAR": dict(front=True, pairgrad=0.03, rar=True), "M7_RAR_FV": dict(front=True, pairgrad=0.03, rar=True, fv_random=True),
    "N1": dict(front=True, pde=False), "N2": dict(front=True), "N3": dict(front=True, pde=False, fv_fixed=True),
    "N4": dict(front=True, fv_fixed=True), "N5": dict(front=False), "N6": dict(front=False, fv_fixed=True),
    "CV8": dict(front=True, pde=False, fv_fixed=True, entropy=1.0),
    "FVSOLVE": dict(network=False),
}
DEFAULTS = dict(role="N2", seed=0, iters=20000, n_labels=60, label_design="random", label_nt=6, label_t_window=[0.05, 1.0],
                label_exclude_front=0.0, fourier=True, width=64, depth=6, beta=8.0, lr=2e-4, n_coll=4000,
                data=True, pde=True, front=True, pairgrad=0.0, pair_mode="random", rar=False, fv_random=False,
                fv_fixed=False, fv_h=1.0 / 64, fv_cfl=0.5, fv_cells_per_iter=1024, fv_weight=2.0, fv_start=6000, fv_ramp=4000,
                entropy=0.0,
                diff_eps=0.0, rar_points=512, rar_candidates=4096, rar_start=6000, rar_every=1000, network=True,
                fvsolve_h=1.0 / 64, outdir="./BL_R1_results", device="cpu")

_user = json.load(open(os.environ["BL_CONFIG"])) if os.environ.get("BL_CONFIG") else {}
for k, env in (("role", "BL_ROLE"), ("seed", "BL_SEED"), ("iters", "BL_ITERS"), ("outdir", "BL_OUTDIR"), ("n_labels", "BL_N_LABELS")):
    if os.environ.get(env):
        _user[k] = os.environ[env] if isinstance(DEFAULTS[k], str) else type(DEFAULTS[k])(os.environ[env])
_role = _user.get("role", DEFAULTS["role"])
if _role not in ROLES:
    sys.exit(f"unknown role {_role}")
_unknown = set(_user) - set(DEFAULTS) - {"tag"}
if _unknown:
    sys.exit(f"unknown config keys {sorted(_unknown)}")
cfg = {**DEFAULTS, **ROLES[_role], **_user}          # defaults <- role switches <- explicit configuration
role = cfg["role"]
DEVICE = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
if DEVICE.startswith("cuda"):
    torch.cuda.manual_seed_all(cfg["seed"])

# ----------------------------------------------------------------------------- physics (as archived)
Sw_irr, Snr, nw, nc, krw0, krc0 = 0.20, 0.0, 2.0, 2.0, 1.0, 1.0
mu_w, mu_c, phi, u_t = 2.5e-4, 2.25e-5, 0.2, 1.0
A = u_t / phi; S_INJ = 1.0 - Sw_irr; S_EPS = 1.0e-6; L = 1.0


def frac_flow_np(S):
    sc = np.clip((S - Snr) / (1 - Sw_irr - Snr), 0, 1); sw = np.clip(((1 - S) - Sw_irr) / (1 - Sw_irr - Snr), 0, 1)
    lc, lw = krc0 * sc ** nc / mu_c, krw0 * sw ** nw / mu_w
    return np.divide(lc, lc + lw, out=np.zeros_like(S, dtype=float), where=(lc + lw) > 0)


_Sg = np.linspace(0, S_INJ, 200001); _fg = frac_flow_np(_Sg); _fpg = np.gradient(_fg, _Sg)
_ratio = np.where(_Sg > 1e-9, _fg / np.where(_Sg == 0, np.nan, _Sg), -np.inf)
_i = int(np.nanargmax(_ratio)); S_STAR, F_STAR = _Sg[_i], _fg[_i]
V_SHOCK = A * F_STAR / S_STAR; T_BT = L / V_SHOCK; T_END = 1.15 * T_BT; T_MID = 0.5 * T_BT
_rS = np.linspace(S_STAR, S_INJ, 4000); _rc = A * np.interp(_rS, _Sg, _fpg); _o = np.argsort(_rc)
_rc, _rS = _rc[_o], _rS[_o]; C_INJ = A * float(np.interp(S_INJ, _Sg, _fpg))
# entropy pair for eta(S) = S^2/2: q(S) = A * int_0^S s f'(s) ds (table, linear interpolation)
_qg = A * np.concatenate([[0.0], np.cumsum(0.5 * (_Sg[1:] * _fpg[1:] + _Sg[:-1] * _fpg[:-1]) * np.diff(_Sg))])


def analytic_S(x, t):
    x = np.atleast_1d(x).astype(float); t = np.atleast_1d(t).astype(float)
    xi = np.where(t > 0, x / np.maximum(t, 1e-30), np.inf); S = np.zeros_like(xi)
    rar = (xi < V_SHOCK) & (xi >= C_INJ)
    S[rar] = np.interp(xi[rar], _rc, _rS); S[xi < C_INJ] = S_INJ
    return S


def q_np(S):
    return np.interp(S, _Sg, _qg)


# ----------------------------------------------------------------------------- network (as archived)
class MSFourier(nn.Module):
    def __init__(self, m=16, scales=(1, 2, 4, 8, 16), base=3.0):
        super().__init__()
        self.register_buffer("B", torch.cat([torch.randn(2, m) * (base * s) for s in scales], dim=1)); self.out_dim = 2 * self.B.shape[1]

    def forward(self, z):
        p = z @ self.B
        return torch.cat([torch.sin(p), torch.cos(p)], dim=-1)


class BLNet(nn.Module):
    def __init__(self, width, depth, fourier, beta):
        super().__init__()
        self.ff = MSFourier() if fourier else None
        din = self.ff.out_dim if fourier else 2
        layers = [nn.Linear(din, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1)); self.beta = beta

    def forward(self, x, t):
        z = torch.cat([2 * x / L - 1, 2 * t / T_END - 1], dim=1)
        return S_EPS + (S_INJ - S_EPS) * torch.sigmoid(self.beta * self.net(self.ff(z) if self.ff is not None else z))


def grad(u, v):
    return torch.autograd.grad(u, v, torch.ones_like(u), create_graph=True)[0]


def f_t(S):
    sc = torch.clamp((S - Snr) / (1 - Sw_irr - Snr), 0, 1); sw = torch.clamp(((1 - S) - Sw_irr) / (1 - Sw_irr - Snr), 0, 1)
    lc, lw = krc0 * sc ** nc / mu_c, krw0 * sw ** nw / mu_w
    return lc / (lc + lw + 1e-30)


_Sg_t = torch.tensor(_Sg[::50]); _qg_t = torch.tensor(_qg[::50])


def q_t(S):
    """Piecewise-linear entropy flux (differentiable in S)."""
    s = S.clamp(0, S_INJ).reshape(-1)
    i = torch.clamp(torch.searchsorted(_Sg_t.to(s.device), s.detach()) - 1, 0, _Sg_t.numel() - 2)
    s0, s1 = _Sg_t.to(s.device)[i], _Sg_t.to(s.device)[i + 1]; q0, q1 = _qg_t.to(s.device)[i], _qg_t.to(s.device)[i + 1]
    return (q0 + (q1 - q0) * (s - s0) / (s1 - s0)).reshape(S.shape)


def pde_residual(model, x, t, eps):
    S = model(x, t); r = grad(S, t) + A * grad(f_t(S), x)
    return r - eps * grad(grad(S, x), x) if eps > 0 else r


def fv_random(model, n):                                # archived M7 term
    dx = torch.empty(n, 1, device=DEVICE).uniform_(0.005, 0.05); dt = torch.empty(n, 1, device=DEVICE).uniform_(0.002 * T_END, 0.04 * T_END)
    x0 = torch.rand(n, 1, device=DEVICE) * (L - dx); t0 = torch.rand(n, 1, device=DEVICE) * (T_END - dt); x1, t1 = x0 + dx, t0 + dt
    xc, tc = 0.5 * (x0 + x1), 0.5 * (t0 + t1)
    r = dx * (model(xc, t1) - model(xc, t0)) + A * dt * (f_t(model(x1, tc)) - f_t(model(x0, tc)))
    return r / (dx * S_INJ + A * dt + 1e-12), None


def fv_fixed(model, h, cfl, n_cells, with_entropy=False):
    """Cells of a fixed space-time control-volume mesh (width h, dt = cfl * h / max A f'), a random subset of n_cells
    per iteration; storage by 2-point Gauss in x, face fluxes at the time midpoint; optional cell entropy production
    for eta = S^2/2 (positive part penalised: entropy inequality)."""
    nx = int(round(L / h)); dt = cfl * h / float(A * _fpg.max()); nt = int(math.floor(T_END / dt))
    k = torch.randint(0, nx * nt, (int(n_cells),), device=DEVICE)
    X0 = (k // nt).double().view(-1, 1) * h; T0 = (k % nt).double().view(-1, 1) * dt; X1, T1 = X0 + h, T0 + dt
    xm, tm, g = 0.5 * (X0 + X1), 0.5 * (T0 + T1), 0.5 / math.sqrt(3.0)
    def avg(t):
        return 0.5 * (model(xm - g * h, t) + model(xm + g * h, t))
    St1, St0 = avg(T1), avg(T0)
    Sl, Sr = model(X0, tm), model(X1, tm)
    r = h * (St1 - St0) + A * dt * (f_t(Sr) - f_t(Sl))
    ent = None
    if with_entropy:
        e = h * 0.5 * (St1 ** 2 - St0 ** 2) + dt * (q_t(Sr) - q_t(Sl))
        ent = torch.relu(e) / (h * S_INJ ** 2 + 1e-12)
    return r / (h * S_INJ + A * dt), ent


# ----------------------------------------------------------------------------- labels
FRONT_LO, FRONT_HI, FRONT_C, FRONT_SIG = 0.05, 0.30, 0.175, 0.075


def make_labels(c):
    rng = np.random.default_rng(c["seed"]); n = int(c["n_labels"]); t0, t1 = (float(v) * T_END for v in c["label_t_window"])
    if c["label_design"] == "grid":
        nt = int(c["label_nt"]); nx = max(1, n // nt)
        ts = np.repeat(np.linspace(t0, t1, nt), nx); xs = np.tile((np.arange(nx) + 0.5) / nx * L, nt)
    else:
        xs = rng.uniform(0.02, L, n); ts = rng.uniform(t0, t1, n)
    if c["label_exclude_front"] > 0:
        keep = np.abs(xs - V_SHOCK * ts) > float(c["label_exclude_front"]); xs, ts = xs[keep], ts[keep]
    Ss = analytic_S(xs, ts)
    T = lambda a: torch.tensor(a, device=DEVICE).view(-1, 1)  # noqa: E731
    return T(xs), T(ts), T(Ss)


# ----------------------------------------------------------------------------- reference FV solver (Godunov, f' >= 0)
def godunov(h, cfl=0.5, t_out=None):
    nx = int(round(L / h)); dt = cfl * h / float(A * _fpg.max()); S = np.zeros(nx); t = 0.0; snaps = {}
    t_out = sorted(t_out or [])
    while t < T_END - 1e-15:
        step = min(dt, T_END - t)
        for to in t_out:
            if to not in snaps and t <= to < t + step:
                snaps[to] = S.copy()
        F = A * frac_flow_np(np.concatenate([[S_INJ], S]))
        S = S - step / h * (F[1:] - F[:-1]); t += step
    for to in t_out:
        snaps.setdefault(to, S.copy())
    return (np.arange(nx) + 0.5) * h, snaps


# ----------------------------------------------------------------------------- diagnostics
def front_x(xg, row, level):
    """Rightmost x where S >= level (linear interpolation); 0 if none."""
    idx = np.nonzero(row >= level)[0]
    if idx.size == 0:
        return 0.0
    i = idx[-1]
    if i + 1 >= xg.size:
        return xg[-1]
    a, b = row[i], row[i + 1]
    return float(xg[i] + (level - a) / (b - a) * (xg[i + 1] - xg[i])) if a != b else float(xg[i])


def width_1090(xg, row):
    return abs(front_x(xg, row, 0.1 * S_STAR) - front_x(xg, row, 0.9 * S_STAR))


def smeared_analytic(xg, t, w):
    """Exactly positioned analytic profile whose shock is replaced by a logistic of 10-90 % width w."""
    S = analytic_S(xg, np.full_like(xg, t)); xs = V_SHOCK * t
    if w <= 0:
        return S
    k = w / (2 * math.log(9.0))
    left = analytic_S(np.minimum(xg, xs - 1e-9), np.full_like(xg, t))
    return left * 0.5 * (1.0 - np.tanh(0.5 * (xg - xs) / k))


def diagnostics(Sfun):
    xg = np.linspace(0, L, 801); tg = np.linspace(0.05 * T_END, T_END, 92)
    P = np.vstack([Sfun(xg, t) for t in tg]); Aa = np.vstack([analytic_S(xg, np.full_like(xg, t)) for t in tg])
    d = P - Aa; dx = xg[1] - xg[0]
    out = {"relL2_S": float(np.linalg.norm(d) / np.linalg.norm(Aa)), "L1_S_spacetime": float(np.mean(np.abs(d)) * L * (tg[-1] - tg[0])),
           "L1_S_mean": float(np.mean(np.abs(d)))}
    fb = (Aa >= FRONT_LO) & (Aa <= FRONT_HI)
    out["front_band_RMSE"] = float(np.sqrt(np.mean(d[fb] ** 2))) if fb.any() else float("nan")
    inside = tg < 0.95 * T_BT
    for lev, name in ((0.5 * S_STAR, "half_Sstar"), (0.05, "0.05"), (0.10, "0.10"), (0.175, "0.175")):
        xf = np.array([front_x(xg, P[j], lev) for j in range(tg.size)])
        out[f"E_front_{name}"] = float(np.sqrt(np.mean((xf[inside] - V_SHOCK * tg[inside]) ** 2)))
        if name == "half_Sstar":
            sel = (tg > 0.1 * T_BT) & (tg < 0.9 * T_BT)
            v = np.polyfit(tg[sel], xf[sel], 1)[0] if sel.sum() > 3 else float("nan")
            out["RH_speed_pred"] = float(v); out["RH_speed_rel_err"] = float(v / V_SHOCK - 1)
    # fixed windows on both sides of the shock (delta = 0.05 L), inside the domain only
    for side, sgn in (("upstream", -1), ("downstream", 1)):
        m = np.zeros_like(P, bool)
        for j, t in enumerate(tg):
            if inside[j]:
                xs = V_SHOCK * t; m[j] = (sgn * (xg - xs) > 0) & (np.abs(xg - xs) <= 0.05 * L)
        out[f"L1_window_{side}"] = float(np.mean(np.abs(d[m]))) if m.any() else float("nan")
    far = np.zeros_like(P, bool)
    for j, t in enumerate(tg):
        far[j] = np.abs(xg - V_SHOCK * t) > 0.05 * L
    out["L1_far_from_shock"] = float(np.mean(np.abs(d[far])))
    out["share_err2_near_shock"] = float(np.sum(d[~far] ** 2) / max(np.sum(d ** 2), 1e-300))
    # front width at several times and the smearing-only relL2
    for fr in (0.25, 0.5, 0.75):
        j = int(np.argmin(np.abs(tg - fr * T_BT))); out[f"W1090_t{fr:.2f}"] = width_1090(xg, P[j])
    j = int(np.argmin(np.abs(tg - T_MID))); w_mid = width_1090(xg, P[j])
    Sm = np.vstack([smeared_analytic(xg, t, w_mid) for t in tg])
    out["relL2_smearing_only"] = float(np.linalg.norm(Sm - Aa) / np.linalg.norm(Aa))
    # mass balance: int S dx vs injected A * int (f(S(0)) - f(S(L))) dt from the exact solution
    M = P.sum(1) * dx; Me = Aa.sum(1) * dx
    out["mass_rel_err_max"] = float(np.max(np.abs(M - Me) / np.maximum(Me, 1e-12)))
    # integral entropy production Pi(t) = d/dt int eta dx + q(S(L)) - q(S(0)); exact solution: Pi <= 0
    E = (0.5 * P ** 2).sum(1) * dx; Pi = (np.gradient(E, tg) + q_np(P[:, -1]) - q_np(P[:, 0]))[inside]
    Ea = (0.5 * Aa ** 2).sum(1) * dx; Pia = (np.gradient(Ea, tg) + q_np(Aa[:, -1]) - q_np(Aa[:, 0]))[inside]
    out.update(entropy_prod_max=float(Pi.max()), entropy_prod_mean=float(Pi.mean()),
               entropy_prod_pos_frac=float(np.mean(Pi > 1e-3 * abs(Pia).max())), entropy_prod_ref_mean=float(Pia.mean()))
    xbt = int(np.argmin(np.abs(xg - 0.95 * L))); above = np.nonzero(P[:, xbt] > 0.05)[0]
    t_bt = float(tg[above[0]]) if above.size else float("nan"); out["E_bt"] = abs(t_bt - 0.95 * L / V_SHOCK) if above.size else float("nan")
    return out, xg, tg, P, Aa


# ----------------------------------------------------------------------------- training
def train(c):
    model = BLNet(c["width"], c["depth"], c["fourier"], c["beta"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    use_data = c["data"] and c["n_labels"] > 0
    if use_data:
        xd, td, Sd = make_labels(c)
        wf = torch.exp(-((Sd - FRONT_C) ** 2) / (2 * FRONT_SIG ** 2)); plume = (Sd > FRONT_LO).double()
    rar_x = rar_t = None; hist = []
    for it in range(1, int(c["iters"]) + 1):
        opt.zero_grad(set_to_none=True); loss = torch.zeros((), device=DEVICE)
        w_pde = 0.0 if it < 2000 else min(1.0, (it - 2000) / 4000.0)
        if c["pde"]:
            xc = (torch.rand(c["n_coll"], 1, device=DEVICE) * L).requires_grad_(True); tc = (torch.rand(c["n_coll"], 1, device=DEVICE) * T_END).requires_grad_(True)
            loss = loss + w_pde * (pde_residual(model, xc, tc, c["diff_eps"]) ** 2).mean()
            if c["rar"] and it >= c["rar_start"]:
                if rar_x is None or (it - c["rar_start"]) % max(c["rar_every"], 1) == 0:
                    xx = (torch.rand(c["rar_candidates"], 1, device=DEVICE) * L).requires_grad_(True); tt = (torch.rand(c["rar_candidates"], 1, device=DEVICE) * T_END).requires_grad_(True)
                    r = pde_residual(model, xx, tt, c["diff_eps"]).detach().abs().flatten()
                    idx = torch.topk(r, k=min(c["rar_points"], r.numel())).indices; rar_x, rar_t = xx.detach()[idx], tt.detach()[idx]
                loss = loss + w_pde * (pde_residual(model, rar_x.clone().requires_grad_(True), rar_t.clone().requires_grad_(True), c["diff_eps"]) ** 2).mean()
        xi = torch.rand(800, 1, device=DEVICE) * L; loss = loss + 5.0 * (model(xi, torch.zeros_like(xi)) ** 2).mean()
        tb = torch.rand(800, 1, device=DEVICE) * T_END; loss = loss + 5.0 * ((model(torch.zeros_like(tb), tb) - S_INJ) ** 2).mean()
        if use_data:
            e2 = (model(xd, td) - Sd) ** 2
            ld = e2.mean() + ((wf * e2).sum() / (wf.sum() + 1e-12) + (plume * e2).sum() / (plume.sum() + 1e-12) if c["front"] else 0.0)
            loss = loss + 10.0 * ld
            if c["pairgrad"] > 0 and it > 4000:
                if c["pair_mode"] == "nearest":     # nearest label in x at the same label time (grid designs)
                    key = torch.round(td * 1e9)
                    D = torch.where(key == key.T, (xd - xd.T).abs(), torch.full((xd.shape[0],) * 2, float("inf"), device=DEVICE))
                    D.fill_diagonal_(float("inf")); j = torch.argmin(D, dim=1); ok = torch.isfinite(D.min(1).values)
                else:
                    j = torch.randperm(xd.shape[0], device=DEVICE); ok = torch.ones(xd.shape[0], dtype=torch.bool, device=DEVICE)
                dd = xd - xd[j]; m = ok & (dd.abs() > 1e-3).squeeze()
                if m.any():
                    gp = (model(xd[m], td[m]) - model(xd[j][m], td[j][m])) / dd[m]; gt = (Sd[m] - Sd[j][m]) / dd[m]
                    loss = loss + 10.0 * min(1.0, (it - 4000) / 4000.0) * c["pairgrad"] * (((gp - gt) / 30.0) ** 2).mean()
        if (c["fv_random"] or c["fv_fixed"]) and it >= c["fv_start"]:
            wfv = min(1.0, max(0, it - c["fv_start"]) / max(c["fv_ramp"], 1)) * c["fv_weight"]
            if c["fv_random"]:
                r, _ = fv_random(model, 512)
            else:
                r, ent = fv_fixed(model, c["fv_h"], c["fv_cfl"], c["fv_cells_per_iter"], with_entropy=c["entropy"] > 0)
            loss = loss + wfv * (r ** 2).mean()
            if c["fv_fixed"] and c["entropy"] > 0:
                loss = loss + wfv * c["entropy"] * (ent ** 2).mean()
        loss.backward(); opt.step()
        if it % 2000 == 0 or it == c["iters"]:
            hist.append({"it": it, "loss": float(loss)}); print(f"[{c['role']}] it={it} loss={float(loss):.3e}", flush=True)
    model.eval()

    def Sfun(xg, t):
        with torch.no_grad():
            return model(torch.tensor(xg, device=DEVICE).view(-1, 1), torch.full((xg.size, 1), float(t), device=DEVICE)).cpu().numpy().ravel()
    return Sfun, hist, sum(p.numel() for p in model.parameters()), (int(xd.shape[0]) if use_data else 0)


def main():
    c = cfg; t0 = time.time()
    tag = c.get("tag") or f"{c['role']}_s{c['seed']}_N{c['n_labels']}"
    out = Path(c["outdir"]) / tag; out.mkdir(parents=True, exist_ok=True)
    if not c["network"]:
        tg_all = np.linspace(0.05 * T_END, T_END, 92)
        xc, snaps = godunov(c["fvsolve_h"], 0.5, list(tg_all))
        Sfun = lambda xg, t: np.interp(xg, xc, snaps[min(snaps, key=lambda s: abs(s - t))], left=S_INJ)  # noqa: E731
        hist, n_par, n_lab = [], 0, 0
    else:
        Sfun, hist, n_par, n_lab = train(c)
    m, xg, tg, P, Aa = diagnostics(Sfun)
    m.update(role=c["role"], seed=c["seed"], n_labels=c["n_labels"], n_labels_used=n_lab, params=n_par, S_star=S_STAR, v_shock=V_SHOCK, t_bt=T_BT,
             wall_s=time.time() - t0, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             config_sha256=hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest())
    (out / "config.json").write_text(json.dumps(c, indent=1, default=str)); (out / "metrics.json").write_text(json.dumps(m, indent=1))
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(m)); w.writeheader(); w.writerow(m)
    for fr in (0.25, 0.5, 0.75, 1.0):
        j = int(np.argmin(np.abs(tg - fr * T_BT)))
        np.savetxt(out / f"profile_t{fr:.2f}Tbt.csv", np.column_stack([xg, P[j], Aa[j]]), delimiter=",", header=f"x,S_pred,S_analytic (t={tg[j]:.5f})", comments="")
    (out / "history.json").write_text(json.dumps(hist))
    print(f"[DONE {tag}] relL2={m['relL2_S']:.4f} L1={m['L1_S_mean']:.4f} Efront={m['E_front_half_Sstar']:.4f} "
          f"RH={m['RH_speed_rel_err']:+.3f} W(0.5)={m['W1090_t0.50']:.4f} smear-only relL2={m['relL2_smearing_only']:.4f} "
          f"near-shock share={m['share_err2_near_shock']:.2f} entropy+={m['entropy_prod_max']:.2e} -> {out}", flush=True)


if __name__ == "__main__":
    main()
