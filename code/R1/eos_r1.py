"""CO2 density for the GSE R1 revision (change C2).

Replaces the Configuration-K data-fitted Chebyshev EOS, which was fitted only on [10.00, 12.19] MPa and
clamped outside that interval (zero dp/drho outside, i.e. a gradient trap for the PDE residual).

Definition (same physics as the IC-FERST reference runs): rho_CO2(p) = CoolProp PropsSI('D', 'T', 400 K, 'P', p, 'CO2').
IC-FERST evaluates exactly this for p >= 10 MPa and uses the constant 161.53 kg/m3 below 10 MPa; CoolProp gives
161.527 kg/m3 at 10 MPa, so the two laws coincide wherever the reference pressure lives (p >= 10 MPa, outlet Dirichlet).
The PINN uses the physical CoolProp continuation below 10 MPa (smooth, non-zero derivative).

Representation: Chebyshev series on [P_LO, P_HI] (default 6-18 MPa, covering all reference cases including the
2x-rate case) and a C1 linear continuation outside the interval, so rho and drho/dp are continuous everywhere and
drho/dp never vanishes. The record (coefficients, range, errors) is sealed with a canonical-JSON SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

SCHEMA = "gse-r1-coolprop-chebyshev-c1-v1"
T_K = 400.0
P_LO, P_HI = 6.0e6, 18.0e6
ICFERST_LOW_P_CONSTANT = 161.53
ICFERST_SWITCH_PA = 10.0e6


def _canonical(record: Mapping[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def record_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in record.items() if k != "record_sha256"})).hexdigest()


def coolprop_rho(p_pa, t_k: float = T_K):
    import CoolProp.CoolProp as CP
    p = np.atleast_1d(np.asarray(p_pa, dtype=np.float64))
    return np.array([CP.PropsSI("D", "T", t_k, "P", float(v), "CO2") for v in p])


def coolprop_drho_dp(p_pa, t_k: float = T_K):
    import CoolProp.CoolProp as CP
    p = np.atleast_1d(np.asarray(p_pa, dtype=np.float64))
    return np.array([CP.PropsSI("d(D)/d(P)|T", "T", t_k, "P", float(v), "CO2") for v in p])


def icferst_rho(p_pa):
    """The IC-FERST reference law (mpml python density): CoolProp for p >= 10 MPa, 161.53 below."""
    p = np.atleast_1d(np.asarray(p_pa, dtype=np.float64))
    out = np.full(p.shape, ICFERST_LOW_P_CONSTANT)
    hi = p >= ICFERST_SWITCH_PA
    if hi.any():
        out[hi] = coolprop_rho(p[hi])
    return out


def build_record(p_lo: float = P_LO, p_hi: float = P_HI, t_k: float = T_K, rel_tol_rho: float = 1e-8,
                 rel_tol_drho: float = 1e-6, max_degree: int = 40, n_fit: int = 401, n_val: int = 4001) -> dict:
    import CoolProp
    pmid, prng = 0.5 * (p_lo + p_hi), 0.5 * (p_hi - p_lo)
    k = np.arange(n_fit)
    z_fit = np.cos(np.pi * (k + 0.5) / n_fit)                       # Chebyshev nodes
    rho_fit = coolprop_rho(pmid + prng * z_fit, t_k)
    z_val = np.linspace(-1.0, 1.0, n_val); p_val = pmid + prng * z_val
    rho_val, drho_val = coolprop_rho(p_val, t_k), coolprop_drho_dp(p_val, t_k)
    rho_ref = float(coolprop_rho(ICFERST_SWITCH_PA, t_k)[0])
    chosen = None
    for deg in range(2, max_degree + 1):
        c = np.polynomial.chebyshev.chebfit(z_fit, rho_fit / rho_ref, deg)
        r = rho_ref * np.polynomial.chebyshev.chebval(z_val, c)
        d = rho_ref * np.polynomial.chebyshev.chebval(z_val, np.polynomial.chebyshev.chebder(c)) / prng
        e_r = float(np.max(np.abs(r / rho_val - 1.0))); e_d = float(np.max(np.abs(d / drho_val - 1.0)))
        if e_r <= rel_tol_rho and e_d <= rel_tol_drho:
            chosen = (deg, c, e_r, e_d); break
    if chosen is None:
        raise RuntimeError("no Chebyshev degree <= %d meets the tolerances" % max_degree)
    deg, c, e_r, e_d = chosen
    cd = np.polynomial.chebyshev.chebder(c)
    ends = {}
    for name, z in (("lo", -1.0), ("hi", 1.0)):
        ends[name] = dict(rho=float(rho_ref * np.polynomial.chebyshev.chebval(z, c)),
                          drho_dp=float(rho_ref * np.polynomial.chebyshev.chebval(z, cd) / prng))
    p_cmp = np.linspace(9.0e6, 10.0e6, 11)
    record = dict(
        schema=SCHEMA, fluid="CO2", temperature_k=t_k, source="CoolProp PropsSI('D','T',T,'P',p,'CO2')", coolprop_version=CoolProp.__version__,
        model=dict(basis="chebyshev", pressure_min_pa=p_lo, pressure_max_pa=p_hi, rho_ref_kg_m3=rho_ref, degree=deg,
                   coefficients=[float(v) for v in c], extrapolation="linear_c1", endpoints=ends),
        diagnostics=dict(max_rel_err_rho=e_r, max_rel_err_drho_dp=e_d, validation_points=n_val, fit_nodes=n_fit,
                         icferst_constant_below_10mpa=ICFERST_LOW_P_CONSTANT, coolprop_at_10mpa=rho_ref,
                         max_abs_diff_vs_icferst_9_to_10mpa=float(np.max(np.abs(coolprop_rho(p_cmp, t_k) - ICFERST_LOW_P_CONSTANT)))),
    )
    record["record_sha256"] = record_sha256(record)
    return record


def validate_record(record: Mapping[str, Any]) -> None:
    if record.get("schema") != SCHEMA:
        raise ValueError("unexpected EOS schema %r" % record.get("schema"))
    if record_sha256(record) != record.get("record_sha256"):
        raise ValueError("EOS record SHA-256 mismatch")


def rho_numpy(record: Mapping[str, Any], p_pa) -> np.ndarray:
    m = record["model"]; p = np.asarray(p_pa, dtype=np.float64)
    pmid, prng = 0.5 * (m["pressure_min_pa"] + m["pressure_max_pa"]), 0.5 * (m["pressure_max_pa"] - m["pressure_min_pa"])
    z = (p - pmid) / prng
    inside = m["rho_ref_kg_m3"] * np.polynomial.chebyshev.chebval(np.clip(z, -1.0, 1.0), np.asarray(m["coefficients"]))
    lo, hi = m["endpoints"]["lo"], m["endpoints"]["hi"]
    out = np.where(p <= m["pressure_min_pa"], lo["rho"] + lo["drho_dp"] * (p - m["pressure_min_pa"]), inside)
    return np.where(p >= m["pressure_max_pa"], hi["rho"] + hi["drho_dp"] * (p - m["pressure_max_pa"]), out)


def torch_module(record: Mapping[str, Any], dtype, device="cpu"):
    """Differentiable rho(p) [kg/m3] with the same call signature as the Configuration-K EOS module."""
    import torch
    import torch.nn as nn
    validate_record(record)

    class RhoCO2R1(nn.Module):
        def __init__(self):
            super().__init__()
            m = record["model"]
            self.register_buffer("c", torch.tensor(m["coefficients"], dtype=dtype))
            self.rho_ref = float(m["rho_ref_kg_m3"]); self.pmin = float(m["pressure_min_pa"]); self.pmax = float(m["pressure_max_pa"])
            self.pmid = 0.5 * (self.pmin + self.pmax); self.prng = 0.5 * (self.pmax - self.pmin)
            self.lo, self.hi = m["endpoints"]["lo"], m["endpoints"]["hi"]

        def _chebval(self, z):
            b1 = torch.zeros_like(z); b2 = torch.zeros_like(z)
            for coefficient in torch.flip(self.c[1:], dims=[0]):
                b0 = 2.0 * z * b1 - b2 + coefficient; b2 = b1; b1 = b0
            return z * b1 - b2 + self.c[0]

        def forward(self, p_pa):
            p = p_pa.to(dtype=self.c.dtype)
            z = torch.clamp((p - self.pmid) / self.prng, -1.0, 1.0)
            inside = self.rho_ref * self._chebval(z)
            below = self.lo["rho"] + self.lo["drho_dp"] * (p - self.pmin)
            above = self.hi["rho"] + self.hi["drho_dp"] * (p - self.pmax)
            return torch.where(p <= self.pmin, below, torch.where(p >= self.pmax, above, inside))  # <=/>=: clamp has zero grad at the bound

    return RhoCO2R1().to(device), float(record["model"]["rho_ref_kg_m3"])
