"""Networks for the GSE R1 code (C3, C4, C5).  Importable by the evaluator without side effects.

The three cores reproduce the archived classes (SingleNetPINN, TwoNetPINN, TwoNetPINNCoarseDetail) layer for layer;
depth/width/Fourier settings come from the `arch` section of the run configuration.  R1Net wraps a core and applies
the output conventions:
    p_tilde = p_out_tilde + D(x, y) * (p_scale * p_raw + p_shift)   if p_out_hard   (D = 0 on the outlet arc)
            = p_scale * p_raw + p_shift                              otherwise
    S       = s_eps + (s_max - s_eps) * sigmoid(beta * s_logit)
    S       = s_ic + (1 - exp(-t_tilde / tau)) * (S - s_ic)          if s_hard_ic
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn


class MultiScaleFourierFeatures(nn.Module):
    def __init__(self, in_dim, m_per_scale, scales, base_scale, dtype):
        super().__init__()
        self.scales = tuple(float(s) for s in scales)
        B = [torch.randn(in_dim, int(m_per_scale), dtype=dtype) * (float(base_scale) * s) for s in self.scales]
        self.register_buffer("B", torch.cat(B, dim=1))

    @property
    def out_dim(self):
        return 2 * self.B.shape[1]

    def forward(self, x):
        proj = x.to(device=self.B.device, dtype=self.B.dtype) @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, width, depth):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        p = next(self.parameters())
        return self.net(x.to(device=p.device, dtype=p.dtype))


def _ff(a, prefix, dtype):
    return MultiScaleFourierFeatures(3, a[f"{prefix}_m_per_scale"], a[f"{prefix}_scales"], a[f"{prefix}_base_scale"], dtype)


class SingleCore(nn.Module):
    def __init__(self, a, dtype):
        super().__init__()
        self.ff = _ff(a, "msff", dtype) if a["msff"] else None
        self.backbone = MLP(self.ff.out_dim if self.ff else 3, 2, a["width"], a["single_depth"])

    def forward(self, X, Xp=None):
        if Xp is not None:
            raise ValueError("SingleCore shares one input map for p and S; p_input_map must be affine")
        out = self.backbone(self.ff(X) if self.ff is not None else X)
        return out[:, 0:1], out[:, 1:2]

    def pressure(self, X):
        return self.forward(X)[0]


class TwoCore(nn.Module):
    def __init__(self, a, dtype):
        super().__init__()
        self.s_ff = _ff(a, "msff", dtype) if a["msff"] else None
        s_in = self.s_ff.out_dim if self.s_ff is not None else 3
        self.p_ff = None if a["decouple_ps_input"] else self.s_ff
        self.pnet = MLP(3 if a["decouple_ps_input"] else s_in, 1, a["width"], a["p_depth"])
        self.snet = MLP(s_in, 1, a["width"], a["s_depth"])

    def pressure(self, X):
        return self.pnet(self.p_ff(X) if self.p_ff is not None else X)

    def forward(self, X, Xp=None):
        return self.pressure(X if Xp is None else Xp), self.snet(self.s_ff(X) if self.s_ff is not None else X)


class CoarseDetailCore(nn.Module):
    def __init__(self, a, dtype):
        super().__init__()
        self.p_ff = None if a["decouple_ps_input"] else _ff(a, "msff", dtype)
        self.s_coarse_ff = _ff(a, "cd_coarse", dtype)
        self.s_detail_ff = _ff(a, "cd_detail", dtype)
        self.pnet = MLP(3 if self.p_ff is None else self.p_ff.out_dim, 1, a["width"], a["p_depth"])
        self.snet_coarse = MLP(self.s_coarse_ff.out_dim, 1, a["width"], a["cd_coarse_depth"])
        self.snet_detail = MLP(self.s_detail_ff.out_dim, 1, a["width"], a["cd_detail_depth"])
        self.detail_gain = float(a["cd_detail_gain"]); self.detail_tanh = bool(a["cd_detail_tanh"])

    def pressure(self, X):
        return self.pnet(self.p_ff(X) if self.p_ff is not None else X)

    def forward(self, X, Xp=None):
        d = self.snet_detail(self.s_detail_ff(X))
        d = torch.tanh(d) if self.detail_tanh else d
        return self.pressure(X if Xp is None else Xp), self.snet_coarse(self.s_coarse_ff(X)) + self.detail_gain * d


_CORES = {"single": SingleCore, "two": TwoCore, "two_cd": CoarseDetailCore}


def _mlp_params(i, o, w, d):
    return i * w + w + (d - 1) * (w * w + w) + w * o + o


def count_params(a: Mapping[str, Any]) -> int:
    """Analytic trainable-parameter count of a core (Fourier matrices are buffers, not parameters)."""
    w = int(a["width"]); ms = 2 * int(a["msff_m_per_scale"]) * len(a["msff_scales"])
    if a["type"] == "single":
        return _mlp_params(ms if a["msff"] else 3, 2, w, a["single_depth"])
    if a["type"] == "two":
        s_in = ms if a["msff"] else 3
        return _mlp_params(3 if a["decouple_ps_input"] else s_in, 1, w, a["p_depth"]) + _mlp_params(s_in, 1, w, a["s_depth"])
    c_in = 2 * int(a["cd_coarse_m_per_scale"]) * len(a["cd_coarse_scales"])
    d_in = 2 * int(a["cd_detail_m_per_scale"]) * len(a["cd_detail_scales"])
    return (_mlp_params(3 if a["decouple_ps_input"] else ms, 1, w, a["p_depth"])
            + _mlp_params(c_in, 1, w, a["cd_coarse_depth"]) + _mlp_params(d_in, 1, w, a["cd_detail_depth"]))


def resolve_width(a: Mapping[str, Any]) -> tuple[int, dict]:
    """Width of the core; with width_match, the integer width whose parameter count is closest to the target."""
    a = dict(a)
    if not a.get("width_match"):
        return int(a["width"]), {"matched": False, "params": count_params(a)}
    target_arch = dict(a, **a["width_match"]); target_arch["width_match"] = None
    if target_arch["type"] == "two_cd":
        target_arch.update(msff=True, decouple_ps_input=True)
    target = count_params(target_arch)
    best = min(range(8, 2049), key=lambda w: abs(count_params(dict(a, width=w)) - target))
    got = count_params(dict(a, width=best))
    rel = (got - target) / target
    if abs(rel) > 0.02:
        raise ValueError(f"width_match: best width {best} gives {got} params vs target {target} ({rel:+.2%})")
    return best, {"matched": True, "target_arch": a["width_match"], "target_params": target, "params": got,
                  "relative_difference": rel}


class R1Net(nn.Module):
    def __init__(self, arch: Mapping[str, Any], geometry: Mapping[str, Any], *, s_ic: float, s_max: float,
                 p_out_tilde: float, fv_dt_tilde: float, dtype=torch.float64):
        super().__init__()
        a = dict(arch); a["width"], self.width_report = resolve_width(a)
        self.arch = a
        self.core = _CORES[a["type"]](a, dtype)
        self.beta = 1.0
        self.s_eps = float(a["s_eps"]); self.s_max = float(s_max); self.s_ic = float(s_ic)
        self.s_hard_ic = bool(a["s_hard_ic"]); self.tau = float(a["s_hard_ic_tau_dt"]) * float(fv_dt_tilde)
        self.p_out_hard = bool(a["p_out_hard"]); self.p_out_tilde = float(p_out_tilde)
        self.p_out_form = str(a.get("p_out_hard_form", "linear")); self.p_out_ell = float(a.get("p_out_hard_ell", 0.05))
        self.p_map = str(a.get("p_input_map", "affine")); self.s_map = str(a.get("s_input_map", "affine"))
        if {self.p_map, self.s_map} - {"affine", "cos_noflow"} or self.p_out_form not in ("linear", "exp"):
            raise ValueError("arch.p_input_map/s_input_map must be affine|cos_noflow; p_out_hard_form linear|exp")
        L = float(geometry["L_m"]); R = float(geometry["r_well_m"]); xo, yo = (float(v) for v in geometry["out_center_m"])
        self._geom = (L, R, xo, yo, L * math.sqrt(2.0) - R)
        self.register_buffer("p_scale", torch.tensor(1.0, dtype=dtype))
        self.register_buffer("p_shift", torch.tensor(0.0, dtype=dtype))

    def set_beta(self, beta: float):
        self.beta = float(beta)

    def set_pressure_affine(self, scale: float, shift: float):
        self.p_scale.fill_(float(scale)); self.p_shift.fill_(float(shift))

    @staticmethod
    def _inputs(x_t, y_t, t_t):
        return torch.cat([2.0 * x_t - 1.0, 2.0 * y_t - 1.0, 2.0 * t_t - 1.0], dim=1)

    @staticmethod
    def _cos_inputs(x_t, y_t, t_t):
        """(cos pi x~, cos pi y~, t): every function of it has zero normal derivative on the four edges, i.e. zero
        normal Darcy flux on the no-flow walls (mirror lines of the five-spot pattern).  For S (Pc cases) it gives
        zero normal capillary-pressure gradient, hence zero normal flux of each phase."""
        return torch.cat([torch.cos(math.pi * x_t), torch.cos(math.pi * y_t), 2.0 * t_t - 1.0], dim=1)

    def _maps(self, x_t, y_t, t_t):
        Xa = self._inputs(x_t, y_t, t_t)
        Xc = self._cos_inputs(x_t, y_t, t_t) if "cos_noflow" in (self.p_map, self.s_map) else None
        Xs = Xc if self.s_map == "cos_noflow" else Xa
        Xp = Xc if self.p_map == "cos_noflow" else Xa
        return Xs, Xp

    def _pressure_out(self, p_raw, x_t, y_t):
        p = self.p_scale * p_raw + self.p_shift
        if not self.p_out_hard:
            return p
        L, R, xo, yo, dmax = self._geom
        r = torch.sqrt((x_t * L - xo) ** 2 + (y_t * L - yo) ** 2)
        if self.p_out_form == "exp":   # linear zero on the outlet arc; ~zero normal derivative on the far walls
            return self.p_out_tilde + (1.0 - torch.exp(-(r - R) / (self.p_out_ell * L))) * p
        return self.p_out_tilde + (r - R) / dmax * p

    def _saturation_out(self, s_logit, t_t):
        S = self.s_eps + (self.s_max - self.s_eps) * torch.sigmoid(self.beta * s_logit)
        if self.s_hard_ic:
            S = self.s_ic + (1.0 - torch.exp(-t_t / self.tau)) * (S - self.s_ic)
        return S

    def forward_pressure(self, x_t, y_t, t_t):
        _, Xp = self._maps(x_t, y_t, t_t)
        return self._pressure_out(self.core.pressure(Xp), x_t, y_t)

    def forward(self, x_t, y_t, t_t):
        Xs, Xp = self._maps(x_t, y_t, t_t)
        p_raw, s_logit = self.core(Xs, None if Xp is Xs else Xp)
        return self._pressure_out(p_raw, x_t, y_t), self._saturation_out(s_logit, t_t)


def build_model(cfg: Mapping[str, Any], *, p_out_tilde: float, fv_dt_tilde: float, dtype=torch.float64) -> R1Net:
    fl = cfg["case"]["fluid"]
    return R1Net(cfg["arch"], cfg["case"]["geometry"], s_ic=fl["s_ic"], s_max=1.0 - fl["sw_irr"],
                 p_out_tilde=p_out_tilde, fv_dt_tilde=fv_dt_tilde, dtype=dtype)


def load_r1_checkpoint(path, map_location="cpu"):
    """Rebuild an R1 model from a checkpoint written by pinn_gse_r1.py (for the evaluator)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    r1 = ck["config"]["r1"]; ph = ck["config"]["physical_parameters"]
    model = build_model(r1, p_out_tilde=ph["p_out_tilde"], fv_dt_tilde=ph["fv_dt_tilde"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["config"]
