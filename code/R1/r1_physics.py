"""Two-phase physics for the GSE R1 trainer and evaluator (C1, C2, C8, C9).

Conventions (checked against the IC-FERST source, commit 28ea1cb3):
  * relative permeability (multi_eos.F90 relperm_corey_epsilon): kr_a = kr0_a * ((S_a - S_ar) / (1 - sum S_r))^n_a
    (IC-FERST additionally floors kr at 1e-8; negligible).
  * capillary pressure (multi_eos.F90 Get_capPressure, Brooks-Corey option on phase1 = brine):
        Pc(S_w) = C * min((S_w - S_wr + 1e-3) / (1 - S_wr - S_nr), 1)^(-a)
    assigned to the CO2 phase, whose momentum equation receives -grad(Pc) (Introduce_Grad_RHS_field_term):
        p_CO2 = p_w + Pc.  The CO2 density is evaluated at the brine pressure (mpml python Density uses phase1 Pressure).
  * inflow: IC-FERST's inlet "velocity" is a saturation-normalised force density; the realised total inflow is
    S_inj * U_in per unit arc length, hence v_t.n target = S_inj * U_in / U_ref (convention "icferst").
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch


def grad(u, x):
    return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)[0]


class R1Physics:
    def __init__(self, case: Mapping[str, Any], physics: Mapping[str, Any], *, eos, rho_c_ref: float, perm,
                 u_ref: float, t_ref: float):
        fl, ge = case["fluid"], case["geometry"]
        self.phi = float(fl["phi"]); self.mu_w = float(fl["mu_w"]); self.mu_c = float(fl["mu_c"])
        self.rho_w = float(fl["rho_w"]); self.sw_irr = float(fl["sw_irr"]); self.snr = float(fl["snr"])
        self.nw = float(fl["nw"]); self.nc = float(fl["nc"]); self.krw0 = float(fl["krw0"]); self.krc0 = float(fl["krc0"])
        self.p0 = float(fl["p0_pa"]); self.p_out = float(fl["p_out_pa"]); self.s_inj = float(fl["s_inj"])
        self.L = float(ge["L_m"]); self.R = float(ge["r_well_m"])
        self.inj_c = tuple(float(v) for v in ge["inj_center_m"]); self.out_c = tuple(float(v) for v in ge["out_center_m"])
        self.k_ref = float(case["k_ref_m2"]); self.mu_ref = self.mu_w
        self.U_in = float(case["u_in_m_s"]); self.U_ref = float(u_ref); self.T_ref = float(t_ref)
        self.P_ref = self.mu_ref * self.U_ref * self.L / self.k_ref
        self.A_time = self.L / (self.U_ref * self.T_ref)
        self.p_out_tilde = (self.p_out - self.p0) / self.P_ref
        self.eos = eos; self.rho_c_ref = float(rho_c_ref); self.perm = perm
        conv = physics["inj_flux_convention"]
        self.vn_in_target = (self.s_inj if conv == "icferst" else 1.0) * self.U_in / self.U_ref
        pc = dict(case.get("capillary") or {"model": "none"})
        self.pc_on = pc.get("model", "none") == "brooks_corey_icferst"
        self.pc_c = float(pc.get("entry_pa", 0.0)); self.pc_a = float(pc.get("a", 0.0)); self.pc_eps = float(pc.get("eps", 1e-3))
        self.pc_b = float(pc.get("imbibition_pa", 0.0))
        self.source = physics["injection_model"] == "source_kernel"
        sig = float(physics["source_sigma_m"]) / self.L
        self.src_sigma_t = sig
        # total injected volume rate per unit thickness through the quarter arc, nondimensionalised by U_ref * L
        self.Q_tilde = self.vn_in_target * (0.5 * math.pi * self.R / self.L)
        self.w_peak = 4.0 / (2.0 * math.pi * sig * sig)   # quarter-plane Gaussian, integrates to 1 over the domain

    # ---------------------------------------------------------------- constitutive relations
    def relperm(self, Sco2):
        denom = 1.0 - self.sw_irr - self.snr
        se_w = torch.clamp((1.0 - Sco2 - self.sw_irr) / denom, 0.0, 1.0)
        se_c = torch.clamp((Sco2 - self.snr) / denom, 0.0, 1.0)
        return self.krw0 * se_w ** self.nw, self.krc0 * se_c ** self.nc

    def pc_tilde(self, Sco2):
        """Pc / P_ref (CO2 minus brine pressure) exactly as IC-FERST; zero tensor when Pc is off."""
        if not self.pc_on:
            return torch.zeros_like(Sco2)
        se = torch.clamp((1.0 - Sco2 - self.sw_irr + self.pc_eps) / (1.0 - self.sw_irr - self.snr), max=1.0)
        return (self.pc_c * se ** (-self.pc_a) - self.pc_b) / self.P_ref

    def p_phys(self, p_tilde):
        return self.p0 + self.P_ref * p_tilde

    def rho_c_tilde(self, p_tilde):
        return self.eos(self.p_phys(p_tilde)) / self.rho_c_ref

    def k_tilde(self, x_t, y_t):
        return self.perm(x_t, y_t) / self.k_ref

    def source_density(self, x_t, y_t):
        """Nondimensional CO2 volume source Q~ w~(x~) for the source-kernel well model (zero otherwise)."""
        if not self.source:
            return torch.zeros_like(x_t)
        cx, cy = self.inj_c[0] / self.L, self.inj_c[1] / self.L
        r2 = (x_t - cx) ** 2 + (y_t - cy) ** 2
        return self.Q_tilde * self.w_peak * torch.exp(-0.5 * r2 / (self.src_sigma_t ** 2))

    # ---------------------------------------------------------------- velocities (autograd w.r.t. x_t, y_t)
    def phase_velocities(self, x_t, y_t, p_tilde, Sco2):
        krw, krc = self.relperm(Sco2)
        dpdx, dpdy = grad(p_tilde, x_t), grad(p_tilde, y_t)
        kt = self.k_tilde(x_t, y_t)
        cw = -kt * (self.mu_ref / self.mu_w) * krw
        cc = -kt * (self.mu_ref / self.mu_c) * krc
        if self.pc_on:
            pc = self.pc_tilde(Sco2)
            dcx, dcy = dpdx + grad(pc, x_t), dpdy + grad(pc, y_t)
        else:
            dcx, dcy = dpdx, dpdy
        return cw * dpdx, cw * dpdy, cc * dcx, cc * dcy

    def mass_residuals(self, x_t, y_t, t_t, p_tilde, Sco2, eps: float = 0.0):
        vwx, vwy, vcx, vcy = self.phase_velocities(x_t, y_t, p_tilde, Sco2)
        rc = self.rho_c_tilde(p_tilde)
        Sw = 1.0 - Sco2
        div_w = grad(vwx, x_t) + grad(vwy, y_t)                     # rho_w~ = 1 (incompressible brine)
        div_c = grad(rc * vcx, x_t) + grad(rc * vcy, y_t)
        r_w = self.phi * self.A_time * grad(Sw, t_t) + div_w
        r_c = self.phi * self.A_time * grad(rc * Sco2, t_t) + div_c
        if self.source:
            r_c = r_c - rc * self.source_density(x_t, y_t)
        if eps and float(eps) > 0.0:
            lap = grad(grad(Sco2, x_t), x_t) + grad(grad(Sco2, y_t), y_t)
            r_c = r_c - float(eps) * lap; r_w = r_w + float(eps) * lap
        return r_w, r_c, (vwx, vwy, vcx, vcy), rc
