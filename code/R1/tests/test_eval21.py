"""Tests of evaluator v2.1 on the synthetic e2e outputs (CPU).
usage: python tests/test_eval21.py <e2e_work_dir>
  1. local balance (boundary form) == space-time integral of the strong-form residual (divergence theorem), both phases
  2. region masks reproduce the trainer's partition codes (block_time + budget, future_time)
  3. I0 reproduces its training labels (level and spacetime modes) and is differentiable
  4. breakthrough crossing states (observed / left / right censored)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R1)); sys.path.insert(0, str(R1 / "eval"))
import r1_closure as C  # noqa: E402
import r1_holdout as HO  # noqa: E402
import r1_metrics21 as M  # noqa: E402
from r1_i0 import build_i0  # noqa: E402

torch.set_default_dtype(torch.float64)
W = Path(sys.argv[1]); dev = torch.device("cpu"); fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
    if not ok:
        fails.append(name)


# 1 ---------------------------------------------------------------------------------------------------------------
for run in ("N4", "N4_Pc_grf", "N4_source"):
    ck = next((W / run).glob("model_*final.pt")); model, conf, ph = C.build(ck, dev)
    h = 1 / 64; Cc = np.array([[0.71, 0.23], [0.30, 0.80]]); t0, dt = 0.35, 0.02   # CVs clear of the K-grid kinks
    Rc, Dc, Rw, Dw = M.local_balance(model, ph, t0, dt, h, Cc, dev, nq=24, nt=24)
    g, w = np.polynomial.legendre.leggauss(24); gt, wt = np.polynomial.legendre.leggauss(24)
    vol_c, vol_w = [], []
    for cx, cy in Cc:
        X, Y, T = np.meshgrid(cx + 0.5 * h * g, cy + 0.5 * h * g, t0 + 0.5 * dt * (gt + 1), indexing="ij")
        WW = (np.einsum("i,j,k->ijk", 0.5 * h * w, 0.5 * h * w, 0.5 * dt * wt)).ravel()
        xt = torch.tensor(X.ravel()).view(-1, 1).requires_grad_(True); yt = torch.tensor(Y.ravel()).view(-1, 1).requires_grad_(True)
        tt = torch.tensor(T.ravel()).view(-1, 1).requires_grad_(True)
        p, S = model(xt, yt, tt); r_w, r_c, _, _ = ph.mass_residuals(xt, yt, tt, p, S)
        vol_c.append(float((r_c.detach().numpy().ravel() * WW).sum())); vol_w.append(float((r_w.detach().numpy().ravel() * WW).sum()))
    ec = np.max(np.abs(Rc - np.array(vol_c)) / Dc); ew = np.max(np.abs(Rw - np.array(vol_w)) / Dw)
    check(f"local balance == volume residual ({run})", ec < 1e-9 and ew < 1e-9, f"max rel diff CO2 {ec:.1e} brine {ew:.1e}; R^c={np.round(Rc / Dc, 4)}")

# 2 ---------------------------------------------------------------------------------------------------------------
pack = torch.load(W / "synthetic.pt", weights_only=False); A = pack["arrays"]
x = A["x"].double().numpy(); y = A["y"].double().numpy(); t = A["t"].double().numpy(); tu = np.unique(t)
for run in ("N4_block_budget", "N4_future_strict"):
    cfg = json.loads((W / run / "resolved_config.json").read_text()); hoc = cfg["holdout"]
    part = np.load(W / run / "partition_codes.npy"); ok = True
    for lv in tu:
        mk = t == lv; reg = M.region_masks(hoc, x[mk], y[mk], lv, tu[0], tu[-1]); pc = part[mk]
        ok &= np.array_equal(reg.get("test", np.zeros(mk.sum(), bool)), pc == HO.TEST)
        ok &= np.array_equal(reg.get("val", np.zeros(mk.sum(), bool)), pc == HO.VAL)
        ok &= np.array_equal(reg.get("train", np.zeros(mk.sum(), bool)), (pc == HO.TRAIN) | (pc == HO.UNUSED))
    check(f"region masks == partition codes ({hoc['mode']}, budget={hoc.get('label_budget')})", bool(ok))

# 3 ---------------------------------------------------------------------------------------------------------------
for mode in ("level", "spacetime"):
    m, cfg_e, conf, ph, info = build_i0(W / "N4_block_budget" / "run.json", dev, mode=mode, log=lambda s: None)
    part = np.load(W / "N4_block_budget" / "partition_codes.npy"); tr = np.nonzero(part == HO.TRAIN)[0]
    rng = np.random.default_rng(0); sel = rng.choice(tr, 300, replace=False)
    S_lab = np.clip(A["Sco2"].numpy()[sel], 0, 0.8).astype(np.float64); S_lab[t[sel] == 0] = 0.0
    xt = torch.tensor(x[sel] / 5.0).view(-1, 1).requires_grad_(True); yt = torch.tensor(y[sel] / 5.0).view(-1, 1).requires_grad_(True)
    tt = torch.tensor(t[sel] / cfg_e["T_ref"]).view(-1, 1)
    p, S = m(xt, yt, tt); gx = torch.autograd.grad(p.sum(), xt)[0]
    dup = np.zeros(sel.size, bool)       # labels sharing (x, y, t) with another row are averaged by the interpolant
    keys = HO.point_keys(x, y, t); u, cnt = np.unique(keys[tr], return_counts=True); dup = np.isin(keys[sel], u[cnt > 1])
    err = np.abs(S.detach().numpy().ravel() - S_lab)[~dup].max()
    check(f"I0 {mode} reproduces training labels", err < 1e-9 and bool(torch.isfinite(gx).all()), f"max |dS|={err:.1e} (n={int((~dup).sum())}) mode={info['mode']}")

# 4 ---------------------------------------------------------------------------------------------------------------
tt = np.arange(5.0)
check("crossing observed", M.crossing(tt, [0, 0.01, 0.04, 0.06, 0.2], 0.05) == (2.5, "observed"))
check("crossing left-censored", M.crossing(tt, [0.06, 0.1, 0.2, 0.2, 0.2], 0.05)[1] == "left_censored")
check("crossing right-censored", M.crossing(tt, [0, 0.01, 0.02, 0.03, 0.04], 0.05)[1] == "right_censored")
print("FAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
