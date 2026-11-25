"""G9 (R2-7, R4-6): effect of the archived EOS clipping on the PDE residual of the manuscript models.

The archived models were trained with a Chebyshev rho_CO2(p) fitted on the reference data and clamped outside the
data pressure interval (constant density, drho/dp = 0).  The manuscript reports the clipping for H (up to 79.78 % of
evaluation points; predicted pressures down to 9.62 MPa < 10 MPa); K needs none.  For the same predicted fields the
CO2 mass residual  r_c = phi A d(rho S)/dt + div(rho v_c)  is evaluated with
  (a) the archived law: K - the Configuration-K record stored in the checkpoint; H - CoolProp clamped to the H data
      interval [p_min, p_max] (the archived H fit is not stored; inside the interval it matches CoolProp to < 1e-6),
  (b) the R1 CoolProp law with C1 continuation (never clamped),
at uniform space-time collocation points.  Reported: out-of-range fraction, RMS residuals and ||r_a - r_b|| / ||r_a||,
split by in-range / out-of-range points.
usage: python g9_eos_clip.py --case H|K <out.json> <ckpt> [<ckpt> ...] [--prange PMIN PMAX]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval")); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "K"))
import r1_eval_v1core as V1  # noqa: E402  (matplotlib/scipy before torch)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import eos_r1  # noqa: E402
from r1_config import DEFAULTS, deep_merge  # noqa: E402
from r1_fields import load_permeability  # noqa: E402
from r1_physics import R1Physics  # noqa: E402

REPO = HERE.parents[2]
T_REF = 31544.99609375


class Clamped(torch.nn.Module):
    def __init__(self, eos, lo, hi):
        super().__init__(); self.eos, self.lo, self.hi = eos, float(lo), float(hi)

    def forward(self, p):
        return self.eos(torch.clamp(p, self.lo, self.hi))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--case", required=True, choices=["H", "K"])
    ap.add_argument("--prange", nargs=2, type=float, default=None); ap.add_argument("out"); ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args(); case, prange, out, ckpts = a.case, a.prange, Path(a.out), a.ckpts
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_default_dtype(torch.float64)
    if case == "K":
        case_d = deep_merge(DEFAULTS["case"], {"permeability": {"kind": "grid_npz", "path": str(REPO / "code/K/permeability/K_field_unique_grid.npz")}})
        t_hi = 30986.943359375
    else:
        case_d = deep_merge(DEFAULTS["case"], {}); t_hi = 30982.812829
    phys = deep_merge(DEFAULTS["physics"], {"inj_flux_convention": "legacy"})
    perm, _ = load_permeability(case_d["permeability"])
    rec_r1 = json.loads((REPO / "configurations/R1/eos_r1_record.json").read_text())
    eos_b, rho_b = eos_r1.torch_module(rec_r1, torch.float64, dev)
    rng = np.random.default_rng(0); n = 20000
    x = rng.uniform(0, 1, 3 * n); y = rng.uniform(0, 1, 3 * n)
    ok = (np.hypot(x, y) >= 0.1) & (np.hypot(x - 1, y - 1) >= 0.1); x, y = x[ok][:n], y[ok][:n]
    t = rng.uniform(0.0, t_hi / T_REF, n)
    res = []
    for ck in ckpts:
        m, cfg, ckcfg = V1.load_model(ck, dev)
        if case == "K":
            sys.path.insert(0, str(REPO / "code" / "K")); import eos_k  # noqa: E401,E402
            rec = ckcfg["eos_record"]; lo, hi = rec["model"]["pressure_min_pa"], rec["model"]["pressure_max_pa"]
            eos_a, rho_a = eos_k.torch_eos_from_record(rec, dtype=torch.float64, device=dev, expected_dataset_sha256=rec.get("reference_dataset_sha256"))
        else:
            lo, hi = prange; eos_a = Clamped(eos_b, lo, hi); rho_a = float(eos_b(torch.tensor([0.5 * (lo + hi)], device=dev)))
        pha = R1Physics(case_d, phys, eos=eos_a, rho_c_ref=rho_a, perm=perm.to(dev), u_ref=5.4e-5, t_ref=T_REF)
        phb = R1Physics(case_d, phys, eos=eos_b, rho_c_ref=rho_a, perm=perm.to(dev), u_ref=5.4e-5, t_ref=T_REF)
        ra, rb, pp = [], [], []
        for i in range(0, n, 4000):
            sl = slice(i, i + 4000)
            xt = torch.tensor(x[sl], device=dev).view(-1, 1).requires_grad_(True); yt = torch.tensor(y[sl], device=dev).view(-1, 1).requires_grad_(True)
            tt = torch.tensor(t[sl], device=dev).view(-1, 1).requires_grad_(True)
            p, S = m(xt, yt, tt)
            _, rca, _, _ = pha.mass_residuals(xt, yt, tt, p, S); _, rcb, _, _ = phb.mass_residuals(xt, yt, tt, p, S)
            ra.append(rca.detach().cpu().numpy().ravel()); rb.append(rcb.detach().cpu().numpy().ravel())
            pp.append(pha.p_phys(p.detach()).cpu().numpy().ravel())
        ra, rb, pp = np.concatenate(ra), np.concatenate(rb), np.concatenate(pp); outr = (pp < lo) | (pp > hi)
        rel = lambda mk: float(np.linalg.norm((ra - rb)[mk]) / max(np.linalg.norm(ra[mk]), 1e-300)) if mk.any() else float("nan")  # noqa: E731
        r = dict(case=case, ckpt=Path(ck).name, eos_range_pa=[lo, hi], frac_out_of_range=float(outr.mean()), frac_below=float((pp < lo).mean()),
                 frac_above=float((pp > hi).mean()), p_pred_min_mpa=float(pp.min() / 1e6), p_pred_max_mpa=float(pp.max() / 1e6),
                 rms_rc_archived_eos=float(np.sqrt(np.mean(ra ** 2))), rms_rc_coolprop=float(np.sqrt(np.mean(rb ** 2))),
                 rel_change_all=rel(np.ones_like(outr)), rel_change_out_of_range=rel(outr), rel_change_in_range=rel(~outr),
                 rms_rc_archived_out=float(np.sqrt(np.mean(ra[outr] ** 2))) if outr.any() else float("nan"),
                 rms_rc_coolprop_out=float(np.sqrt(np.mean(rb[outr] ** 2))) if outr.any() else float("nan"))
        res.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        del m
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
