"""Two-phase mass closure of a trained R1 PINN (evaluator part of C13; R2-5, R4-4, R6-8).

Nondimensional balance used by the trainer, per phase a (CO2 c, brine w):
    d/dt~ [ phi A_time  int_Omega rho~_a S_a dA~ ] = - oint rho~_a v~_a . n ds~          (n outward of Omega)
Omega = unit square minus the two well quarter-disks.  Diagnostics at each report time t:
    M_a(t)        inventory  phi A_time int rho~_a S_a dA~
    F_inj, F_out  phase flux through the injection arc (into Omega) and the production arc (out of Omega)
    F_wall        flux through the four no-flow edges (outward; leakage)
    R_a(t)        = M_a(t) - M_a(t0) - int_t0^t (F_inj - F_out - F_wall) dt~     (global closure residual)
The CO2 residual is reported relative to the injected CO2 int F_inj,c dt, and the inflow relative to its target
(vn_target x quarter arc); leakage relative to the inflow.  Area integrals use a midpoint grid with 4x4 supersampling
of cells cut by a well; all integrals are repeated on a refined grid/time step (refinement deltas are reported).
usage: python r1_closure.py --ckpt CKPT [--n-area 512] [--n-time 241] [--times t1 t2 ...] [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

R1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(R1_DIR))
import eos_r1  # noqa: E402
from r1_fields import file_sha256, load_permeability  # noqa: E402
from r1_models import load_r1_checkpoint  # noqa: E402
from r1_physics import R1Physics  # noqa: E402

torch.set_default_dtype(torch.float64)


def _resolve_perm_spec(spec, data_root):
    spec = dict(spec)
    if spec.get("path") and not Path(spec["path"]).exists():
        name = Path(spec["path"]).name
        for cand in (R1_DIR.parent / "K" / "permeability" / name, Path(data_root or ".") / "fields" / name):
            if cand.exists() and (not spec.get("sha256") or file_sha256(cand) == spec["sha256"]):
                spec["path"] = str(cand); break
        else:
            raise FileNotFoundError(f"permeability file {name} not found locally")
    return spec


def build(ckpt_path, device):
    model, conf = load_r1_checkpoint(ckpt_path, map_location="cpu")
    cfg = conf["r1"]; rec = conf["records"]["eos_record"]
    eos, rho_ref = eos_r1.torch_module(rec, torch.float64, device)
    perm, _ = load_permeability(_resolve_perm_spec(cfg["case"]["permeability"], os.environ.get("PINN_R1_DATA_ROOT")))
    ph = R1Physics(cfg["case"], cfg["physics"], eos=eos, rho_c_ref=rho_ref, perm=perm.to(device),
                   u_ref=conf["physical_parameters"]["U_ref"], t_ref=conf["physical_parameters"]["T_ref"])
    return model.to(device), conf, ph


def area_points(ph, n, sub=4):
    """Midpoint grid on the unit square; cells cut by a well hole are 4x4 supersampled; weights = area."""
    L, R = ph.L, ph.R; cs = [(c[0] / L, c[1] / L) for c in (ph.inj_c, ph.out_c)]; r = R / L
    if ph.source:
        cs = cs[1:]
    h = 1.0 / n; g = (np.arange(n) + 0.5) * h; X, Y = np.meshgrid(g, g, indexing="xy"); X, Y = X.ravel(), Y.ravel()
    dmin = np.min([np.hypot(X - cx, Y - cy) for cx, cy in cs], axis=0)
    cut = np.abs(dmin - r) < 0.75 * h; full = (dmin >= r) & ~cut
    xs, ys, ws = [X[full]], [Y[full]], [np.full(full.sum(), h * h)]
    if cut.any():
        o = (np.arange(sub) + 0.5) / sub - 0.5
        ox, oy = np.meshgrid(o * h, o * h); ox, oy = ox.ravel(), oy.ravel()
        Xs = (X[cut][:, None] + ox[None]).ravel(); Ys = (Y[cut][:, None] + oy[None]).ravel()
        ok = np.min([np.hypot(Xs - cx, Ys - cy) for cx, cy in cs], axis=0) >= r
        xs.append(Xs[ok]); ys.append(Ys[ok]); ws.append(np.full(ok.sum(), h * h / sub ** 2))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def boundary_points(ph, n_arc, n_edge):
    """Gauss-Legendre points (per segment) and weights on the arcs and the four edges, with outward normals of Omega."""
    L, R = ph.L, ph.R; r = R / L
    ga, wa = np.polynomial.legendre.leggauss(n_arc); th = 0.25 * math.pi * (ga + 1); wth = 0.25 * math.pi * wa * r
    segs = {}
    icx, icy = ph.inj_c[0] / L, ph.inj_c[1] / L; ocx, ocy = ph.out_c[0] / L, ph.out_c[1] / L
    if not ph.source:   # injection arc: outward normal of Omega points into the well (-radial)
        segs["inj"] = (icx + r * np.cos(th), icy + r * np.sin(th), -np.cos(th), -np.sin(th), wth)
    tho = math.pi + th
    segs["out"] = (ocx + r * np.cos(tho), ocy + r * np.sin(tho), -np.cos(tho), -np.sin(tho), wth)
    ge, we = np.polynomial.legendre.leggauss(n_edge)
    lo_inj = 0.0 if ph.source else r
    def edge(a, b):
        u = a + (b - a) * 0.5 * (ge + 1); return u, 0.5 * (b - a) * we
    u, w = edge(lo_inj, 1.0); segs["wall_x0"] = (np.zeros_like(u), u, -np.ones_like(u), np.zeros_like(u), w)
    u, w = edge(lo_inj, 1.0); segs["wall_y0"] = (u, np.zeros_like(u), np.zeros_like(u), -np.ones_like(u), w)
    u, w = edge(0.0, 1.0 - r); segs["wall_x1"] = (np.ones_like(u), u, np.ones_like(u), np.zeros_like(u), w)
    u, w = edge(0.0, 1.0 - r); segs["wall_y1"] = (u, np.ones_like(u), np.zeros_like(u), np.ones_like(u), w)
    return segs


def inventory(model, ph, pts, t, device, batch=131072):
    x, y, w = pts; Mc = Mw = 0.0
    with torch.no_grad():
        for i in range(0, x.size, batch):
            xt = torch.tensor(x[i:i + batch], device=device).view(-1, 1); yt = torch.tensor(y[i:i + batch], device=device).view(-1, 1)
            p, S = model(xt, yt, torch.full_like(xt, t)); ww = torch.tensor(w[i:i + batch], device=device).view(-1, 1)
            Mc += float((ph.rho_c_tilde(p) * S * ww).sum()); Mw += float(((1.0 - S) * ww).sum())
    return ph.phi * ph.A_time * Mc, ph.phi * ph.A_time * Mw


def fluxes(model, ph, segs, t, device):
    out = {}
    for name, (x, y, nx, ny, w) in segs.items():
        xt = torch.tensor(x, device=device).view(-1, 1).requires_grad_(True); yt = torch.tensor(y, device=device).view(-1, 1).requires_grad_(True)
        p, S = model(xt, yt, torch.full_like(xt, t))
        vwx, vwy, vcx, vcy = ph.phase_velocities(xt, yt, p, S); rc = ph.rho_c_tilde(p)
        nxt = torch.tensor(nx, device=device).view(-1, 1); nyt = torch.tensor(ny, device=device).view(-1, 1)
        wt = torch.tensor(w, device=device).view(-1, 1)
        vcn, vwn = vcx * nxt + vcy * nyt, vwx * nxt + vwy * nyt
        out[name] = (float((rc * vcn * wt).sum().detach()), float((vwn * wt).sum().detach()), float((vcn * wt).sum().detach()))   # CO2 mass, brine, CO2 volume
    return out


def source_rate(model, ph, pts, t, device):
    """CO2 volume source of the source-kernel variant integrated over Omega (mass units of the balance)."""
    x, y, w = pts; total = 0.0
    with torch.no_grad():
        xt = torch.tensor(x, device=device).view(-1, 1); yt = torch.tensor(y, device=device).view(-1, 1)
        p, _ = model(xt, yt, torch.full_like(xt, t))
        total = float((ph.rho_c_tilde(p) * ph.source_density(xt, yt) * torch.tensor(w, device=device).view(-1, 1)).sum())
    return total


def closure(model, conf, ph, times_s, n_area, n_time, n_arc, n_edge, device):
    T = conf["physical_parameters"]["T_ref"]; t_lo, t_hi = conf["physical_parameters"]["physics_t_window_tilde"]
    pts = area_points(ph, n_area); segs = boundary_points(ph, n_arc, n_edge)
    tg = np.linspace(t_lo, min(t_hi, max(times_s) / T), n_time)
    rows = []
    for t in tg:
        f = fluxes(model, ph, segs, float(t), device)
        inj_c = -f["inj"][0] if "inj" in f else source_rate(model, ph, pts, float(t), device)   # into Omega
        inj_w = -f["inj"][1] if "inj" in f else 0.0
        inj_cv = -f["inj"][2] if "inj" in f else float("nan")
        wall = [sum(f[k][i] for k in f if k.startswith("wall")) for i in (0, 1, 2)]
        rows.append((t, inj_c, inj_w, f["out"][0], f["out"][1], wall[0], wall[1], inj_cv, wall[2], f["out"][2]))   # last: CO2 volume out
    a = np.array(rows)
    def cum(col):   # trapezoid running integral from t_lo
        return np.concatenate([[0.0], np.cumsum(0.5 * (a[1:, col] + a[:-1, col]) * np.diff(a[:, 0]))])
    Ic, Iw, Oc, Ow, Wc, Ww = (cum(k) for k in range(1, 7))
    M0 = inventory(model, ph, pts, float(tg[0]), device)
    arc_target = ph.vn_in_target * 0.5 * math.pi * ph.R / ph.L
    rep = []
    for ts in times_s:
        t = ts / T
        if t < tg[0] or t > tg[-1] + 1e-12:
            continue
        j = int(np.argmin(np.abs(tg - t)))
        M = inventory(model, ph, pts, float(tg[j]), device)
        Rc = (M[0] - M0[0]) - (Ic[j] - Oc[j] - Wc[j]); Rw = (M[1] - M0[1]) - (Iw[j] - Ow[j] - Ww[j])
        tot_in = a[j, 7] + a[j, 2]                         # volumetric inflow (CO2 + brine)
        rep.append(dict(t_s=float(tg[j] * T), M_c=M[0], M_w=M[1], injected_c=float(Ic[j]), produced_c=float(Oc[j]),
                        produced_w=float(Ow[j]), leak_c=float(Wc[j]), leak_w=float(Ww[j]),
                        closure_c=float(Rc), closure_w=float(Rw),
                        closure_c_rel_injected=float(Rc / max(Ic[j], 1e-300)),
                        closure_w_rel_injected_c=float(Rw / max(Ic[j], 1e-300)),
                        inflow_total_over_target=float(tot_in / arc_target) if "inj" in segs else float("nan"),
                        inflow_brine_share=float(a[j, 2] / tot_in) if tot_in else float("nan"),
                        leak_rel_inflow=float((a[j, 8] + a[j, 6]) / tot_in) if tot_in else float("nan")))
    return rep, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--n-area", type=int, default=512)
    ap.add_argument("--n-time", type=int, default=241); ap.add_argument("--n-arc", type=int, default=256)
    ap.add_argument("--n-edge", type=int, default=512); ap.add_argument("--times", type=float, nargs="*")
    ap.add_argument("--no-refine", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, conf, ph = build(a.ckpt, dev)
    T = conf["physical_parameters"]["T_ref"]; hi = conf["physical_parameters"]["physics_t_window_tilde"][1] * T
    times = a.times or [hi * f for f in (0.25, 0.5, 0.75, 1.0)]
    rep, _ = closure(model, conf, ph, times, a.n_area, a.n_time, a.n_arc, a.n_edge, dev)
    res = {"ckpt": str(a.ckpt), "role": conf["r1"]["role"]["name"], "case": conf["r1"]["case"]["name"], "seed": conf["seed"],
           "grid": [a.n_area, a.n_time, a.n_arc, a.n_edge], "report": rep}
    if not a.no_refine:
        rep2, _ = closure(model, conf, ph, times, 2 * a.n_area, 2 * a.n_time - 1, 2 * a.n_arc, 2 * a.n_edge, dev)
        res["refined"] = rep2
        res["refinement_delta_closure_c_rel"] = [abs(r1["closure_c_rel_injected"] - r2["closure_c_rel_injected"]) for r1, r2 in zip(rep, rep2)]
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    for r in rep:
        print(f"t={r['t_s']:9.1f}s  closureC/inj={r['closure_c_rel_injected']:+.4f}  closureW/injC={r['closure_w_rel_injected_c']:+.4f}  "
              f"inflow/target={r['inflow_total_over_target']:.4f}  brine_in={r['inflow_brine_share']:.3f}  leak/in={r['leak_rel_inflow']:+.4f}")
    if "refinement_delta_closure_c_rel" in res:
        print("refinement delta (closure_c_rel):", ["%.1e" % v for v in res["refinement_delta_closure_c_rel"]])


if __name__ == "__main__":
    main()
