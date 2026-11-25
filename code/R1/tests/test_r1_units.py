"""Component tests for the R1 code (CPU).  Run: python tests/test_r1_units.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

R1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R1))
import eos_r1  # noqa: E402
import r1_holdout as HO  # noqa: E402
from r1_config import DEFAULTS, ROLES, deep_merge  # noqa: E402
from r1_fields import load_permeability, project_log_k  # noqa: E402
from r1_models import build_model, count_params, resolve_width  # noqa: E402
from r1_physics import R1Physics  # noqa: E402

torch.set_default_dtype(torch.float64)
REC = json.load(open(R1.parents[1] / "configurations" / "R1" / "eos_r1_record.json"))
FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def physics(case_over=None, phys_over=None):
    cfg = deep_merge(DEFAULTS, {"case": case_over or {}, "physics": phys_over or {}})
    eos, rho_ref = eos_r1.torch_module(REC, torch.float64)
    perm, _ = load_permeability(cfg["case"]["permeability"])
    return cfg, R1Physics(cfg["case"], cfg["physics"], eos=eos, rho_c_ref=rho_ref, perm=perm,
                          u_ref=cfg["case"]["u_in_m_s"], t_ref=cfg["case"]["t_ref_s"])


# 1. EOS: values, derivative continuity, no gradient trap
eos, rho_ref = eos_r1.torch_module(REC, torch.float64)
p = torch.tensor([5.0e6, 6.0e6, 9.0e6, 10.0e6, 12.2e6, 18.0e6, 20.0e6], requires_grad=True)
rho = eos(p); d = torch.autograd.grad(rho.sum(), p)[0]
ref = eos_r1.coolprop_rho(p.detach().numpy()); dref = eos_r1.coolprop_drho_dp(p.detach().numpy())
inside = (p.detach() >= 6e6) & (p.detach() <= 18e6)
check("EOS matches CoolProp on 6-18 MPa (rel 1e-7)", bool(np.all(np.abs(rho.detach().numpy()[inside] / ref[inside] - 1) < 1e-7)))
check("EOS drho/dp > 0 everywhere incl. bounds/extension", bool((d > 1e-6).all()), str(d.detach().numpy()))
check("EOS drho/dp matches CoolProp inside (rel 1e-5)", bool(np.all(np.abs(d.numpy()[inside] / dref[inside] - 1) < 1e-5)))
check("EOS rho_ref = CoolProp(10 MPa)", abs(rho_ref - 161.527) < 1e-2, f"{rho_ref:.4f}")

# 2. Injection-flux conventions (C1) and HQ2 scaling
_, ph = physics()
check("vn target icferst = 0.8", abs(ph.vn_in_target - 0.8) < 1e-12)
_, ph_l = physics(phys_over={"inj_flux_convention": "legacy"})
check("vn target legacy = 1.0", abs(ph_l.vn_in_target - 1.0) < 1e-12)
_, ph_q = physics(case_over={"u_in_m_s": 1.08e-4, "t_ref_s": 16000.0})
check("HQ2: U_ref = U_in, target 0.8, P_ref doubled", abs(ph_q.vn_in_target - 0.8) < 1e-12 and abs(ph_q.P_ref / ph.P_ref - 2) < 1e-12)
check("P_ref = 6.75 MPa (H)", abs(ph.P_ref - 6.75e6) < 1e-3)

# 3. Corey and Brooks-Corey Pc exactly as IC-FERST
S = torch.linspace(0.0, 0.8, 81).view(-1, 1)
krw, krc = ph.relperm(S)
Sw = 1 - S
check("Corey krw = ((Sw-0.2)/0.8)^2", torch.allclose(krw, ((Sw - 0.2) / 0.8).clamp(0, 1) ** 2))
check("Corey krc = (Sc/0.8)^2", torch.allclose(krc, (S / 0.8) ** 2))
_, ph_pc = physics(case_over={"capillary": {"model": "brooks_corey_icferst", "entry_pa": 5e4, "a": 0.5, "eps": 1e-3}})
pc = ph_pc.pc_tilde(S) * ph_pc.P_ref
pc_ref = 5e4 * np.minimum((Sw.numpy() - 0.2 + 1e-3) / 0.8, 1.0) ** (-0.5)
check("Pc = C min((Sw-Swr+1e-3)/(1-Swr-Snr),1)^-a", np.allclose(pc.numpy(), pc_ref, rtol=1e-12))
check("Pc range [5e4, 1.414e6] Pa", abs(pc.min().item() - 5e4) < 1e-6 and abs(pc.max().item() - 5e4 * (1e-3 / 0.8) ** -0.5) < 1e-3)

# 4. Source kernel integrates to Q~ over the quarter-plane domain
_, ph_s = physics(phys_over={"injection_model": "source_kernel"})
n = 1201; g = (np.arange(n) + 0.5) / n
X, Y = np.meshgrid(g, g)
q = ph_s.source_density(torch.from_numpy(X.reshape(-1, 1)), torch.from_numpy(Y.reshape(-1, 1))).numpy()
integral = q.mean()
check("source kernel integral = Q~ (0.5 %)", abs(integral / ph_s.Q_tilde - 1) < 5e-3, f"{integral:.6f} vs {ph_s.Q_tilde:.6f}")
check("Q~ equals target flux x quarter arc", abs(ph_s.Q_tilde - 0.8 * 0.5 * math.pi * 0.5 / 5.0) < 1e-12)

# 5. Holdout partitions: geometry, determinism, order invariance, nested budgets
rng = np.random.default_rng(1)
tu = np.linspace(0, 1000, 101)
xx = rng.uniform(0, 5, 20000); yy = rng.uniform(0, 5, 20000); tt = rng.choice(tu, 20000)
spec = dict(DEFAULTS["holdout"], mode="block_time")
part = HO.partition(xx, yy, tt, tu, spec)
r = HO.region_masks(xx, yy, tt, tu, spec)
check("block_time: test = blocks U window", np.array_equal(part == HO.TEST, r["test_space"] | r["test_time"]))
check("block_time: val disjoint from test", not np.any((part == HO.VAL) & (r["test_space"] | r["test_time"])))
perm = rng.permutation(xx.size)
part_p = HO.partition(xx[perm], yy[perm], tt[perm], tu, spec)
check("block_time: row-order invariant", np.array_equal(part_p, part[perm]))
fut = HO.partition(xx, yy, tt, tu, dict(spec, mode="future_time"))
check("future_time 70/10/20", np.all(fut[tt <= 700] == 0) and np.all(fut[(tt > 700) & (tt <= 800)] == 1) and np.all(fut[tt > 800] == 2))
check("strict physics window ends at 80 %", abs(HO.physics_time_window(dict(spec, mode="future_time", physics_window="exclude_test"), 0, 1000)[1] - 800.0) < 1e-2)
b1 = HO.partition(xx, yy, tt, tu, dict(spec, label_budget=500)); b2 = HO.partition(xx, yy, tt, tu, dict(spec, label_budget=2000))
k = HO.point_keys(xx, yy, tt)
n1 = np.unique(k[b1 == 0]).size; n2 = np.unique(k[b2 == 0]).size
check("budget counts exact", n1 == 500 and n2 == 2000, f"{n1}, {n2}")
check("budgets nested", bool(np.all(np.isin(k[b1 == 0], k[b2 == 0]))))
check("budget subset of train partition", bool(np.all(part[b2 == 0] == 0)) and bool(np.all(b2[part != 0] == part[part != 0])))
check("budget excludes t0 level", not np.any((b2 == 0) & (tt == 0)))

# 6. Models: parameter matching, hard outlet, hard IC
a = deep_merge(DEFAULTS["arch"], ROLES["N7"]["arch"])
w, rep = resolve_width(a)
check("N7 width matched within 2 %", rep["matched"] and abs(rep["relative_difference"]) <= 0.02, f"w={w} {rep}")
cfg_cd = deep_merge(DEFAULTS, ROLES["N4"])
check("two_cd@160 params analytic = actual",
      count_params(cfg_cd["arch"]) == sum(p.numel() for p in build_model(cfg_cd, p_out_tilde=0.0, fv_dt_tilde=1e-3).parameters()))
cfg_h = deep_merge(cfg_cd, {"arch": {"p_out_hard": True, "s_hard_ic": True, "width": 32}})
m = build_model(cfg_h, p_out_tilde=-0.123, fv_dt_tilde=1.585e-3)
th = torch.linspace(math.pi + 0.01, 1.5 * math.pi - 0.01, 50).view(-1, 1)
xo = (5 + 0.5 * torch.cos(th)) / 5; yo = (5 + 0.5 * torch.sin(th)) / 5
po, _ = m(xo, yo, torch.rand(50, 1))
check("hard outlet: p = p_out on the arc", torch.allclose(po, torch.full_like(po, -0.123), atol=1e-12))
_, s0 = m(torch.rand(50, 1), torch.rand(50, 1), torch.zeros(50, 1))
check("hard IC: S(t=0) = S_ic", torch.allclose(s0, torch.zeros_like(s0), atol=1e-12))

# 7. Permeability: GRF binary, projection consistency
tmp = Path("/tmp/r1_test_lnk.bin")
lnk = np.random.default_rng(3).normal(0, 0.5, (65, 65)); lnk.astype("<f8").tofile(tmp)
pm, prep = load_permeability({"kind": "grid_lnk_bin", "path": str(tmp), "n": 65, "k_g_m2": 1e-14})
xs = torch.tensor([[0.0], [1.0], [0.5]]); ys = torch.tensor([[0.0], [1.0], [0.5]])
kv = pm(xs, ys).view(-1).numpy()
check("GRF bin node values = 1e-14 exp(lnK)", np.allclose(kv, 1e-14 * np.exp([lnk[0, 0], lnk[-1, -1], lnk[32, 32]])))
pj = project_log_k(lnk, 33, "rint_mean")
check("rint_mean projection shape/mean", pj.shape == (33, 33) and abs(pj.mean() - lnk.mean()) < 0.05)
_, prep2 = load_permeability({"kind": "grid_lnk_bin", "path": str(tmp), "n": 65, "project_to": 33})
check("projection report", prep2["project_to"] == 33 and prep2["projection_rms_dlnk"] > 0)

print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
