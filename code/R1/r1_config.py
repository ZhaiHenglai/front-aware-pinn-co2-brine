"""Run configuration for the GSE R1 training code (changes C5, C10, C11).

A run is fully specified by one JSON file (env PINN_R1_CONFIG):

    {"case": "<name or path>", "role": "<role name>", "overrides": {...}, "seed": 0, "run_dir": "..."}

Resolution order: DEFAULTS <- case file (configurations/R1/cases/<name>.json) <- ROLES[role] <- overrides <- env
(PINN_SEED, PINN_RUN_DIR, PINN_MAX_ADAM_ITERS, PINN_DATA_PT).  The resolved dictionary is written to
<run_dir>/resolved_config.json and into every checkpoint together with its canonical SHA-256, so each role is
uniquely determined by a configuration record.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "gse-r1-run-config-v1"
R1_DIR = Path(__file__).resolve().parent
REPO_ROOT = R1_DIR.parent.parent
CONFIG_DIR = REPO_ROOT / "configurations" / "R1"

DEFAULTS: dict[str, Any] = {
    "schema": SCHEMA,
    "run": {"seed": 0, "run_dir": None, "run_kind": "formal", "float_dtype": "float64", "verify_data_sha": "cache",
            "log_every": 200, "finite_check_every": 10, "device": "auto"},
    "case": {
        "name": None, "data_pt": None, "data_sha256": None,
        "t_ref_s": 31544.99609375, "analysis_t_max_s": 31544.99609375,
        "fv_dt_tilde": 0.0015850067138671875,          # number, or "data_median"
        "u_in_m_s": 5.4e-5,                            # IC-FERST inlet parameter Vabs
        "k_ref_m2": 1.0e-14,
        "permeability": {"kind": "constant", "k_m2": 1.0e-14},
        "capillary": {"model": "none"},
        "geometry": {"L_m": 5.0, "r_well_m": 0.5, "inj_center_m": [0.0, 0.0], "out_center_m": [5.0, 5.0]},
        "fluid": {"phi": 0.2, "mu_w": 2.5e-4, "mu_c": 2.25e-5, "rho_w": 1027.61, "sw_irr": 0.2, "snr": 0.0,
                  "nw": 2.0, "nc": 2.0, "krw0": 1.0, "krc0": 1.0, "p0_pa": 10.0e6, "p_out_pa": 10.0e6,
                  "s_inj": 0.8, "s_ic": 0.0},
    },
    "physics": {
        "inj_flux_convention": "icferst",   # icferst: v_t.n = S_inj*U_in (realised IC-FERST inflow); legacy: U_in
        "eos": "r1",                         # r1 (CoolProp Chebyshev + C1 extension) | legacy_k_fit
        "eos_record": str(CONFIG_DIR / "eos_r1_record.json"),
        "injection_model": "boundary_flux",  # boundary_flux | source_kernel (C9)
        "source_sigma_m": 0.25,
    },
    "arch": {
        "type": "two_cd",                    # single | two | two_cd
        "width": 160, "single_depth": 8, "p_depth": 6, "s_depth": 8,
        "msff": True, "decouple_ps_input": True,
        "msff_m_per_scale": 24, "msff_scales": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0], "msff_base_scale": 3.0,
        "cd_coarse_m_per_scale": 24, "cd_coarse_scales": [1.0, 2.0, 4.0, 8.0], "cd_coarse_base_scale": 3.0,
        "cd_detail_m_per_scale": 24, "cd_detail_scales": [4.0, 8.0, 16.0, 32.0], "cd_detail_base_scale": 3.0,
        "cd_coarse_depth": 6, "cd_detail_depth": 6, "cd_detail_gain": 1.0, "cd_detail_tanh": True,
        "width_match": None,                 # {"type": "two_cd", "width": 160} -> width chosen to match params (+-2 %)
        "p_out_hard": False,                 # C3-P3: p = p_out on the outlet arc by construction
        "p_out_hard_form": "linear", "p_out_hard_ell": 0.05,   # linear distance | 1-exp(-(r-R)/(ell L)) (ell nondim)
        "p_input_map": "affine",             # affine | cos_noflow (P5: zero normal pressure gradient on the walls)
        "s_input_map": "affine",             # affine | cos_noflow (Pc cases: zero normal capillary flux on the walls)
        "p_scale": 1.0, "p_shift": 0.0,      # C3-P1: numbers, or "data_std" / "data_mean" (training rows only)
        "s_hard_ic": False, "s_hard_ic_tau_dt": 0.25,   # C4: S(x,0) = S_ic by construction
        "s_eps": 1.0e-6,
    },
    "loss": {
        "pde": True, "fv": True, "data_p": True, "data_s": True,
        "bc_flux": True,                     # injection flux, outlet backflow, no-flow (physics penalties)
        "bc_labels": True,                   # injection saturation, outlet pressure (analytic boundary labels)
        "ic_p": True, "ic_s": True,
        "front": True, "plume": True, "pairgrad": True,
        "noflow_mode": "total",              # total | phase
        "data_p_norm": "none",               # none | variance (C3-P1)
        "drop_t0_pressure_labels": False,    # C3-P3 companion: no pressure labels at the initial time level
        "w": {"data_p": 5.0, "data_s": 20.0, "inj_flux": 10.0, "inj_sat": 20.0, "out_p": 5.0, "out_backflow": 1.0,
              "noflow": 2.0, "ic_p": 5.0, "ic_s": 20.0},
        "pde_start": 2000, "pde_ramp": 4000,
        "front_rel": 1.0, "plume_rel": 1.0,
    },
    "front": {"s_min": 0.05, "s_max": 0.30, "sigma": 0.075},
    "pairgrad": {"w_rel": 0.03, "start": 4000, "ramp": 4000, "weight_floor": 0.01, "n_time_slices": 8,
                 "points_per_time": 256, "max_pairs": 2048, "min_dist_tilde": 1.0e-3, "max_dist_h_mult": 4.0,
                 "eps_dist": 1.0e-6, "grad_scale": 30.0},
    "fv": {"w_max": 0.30, "start": 8000, "ramp": 6000, "n_cells": 1024, "h_tilde": 1.0 / 64.0, "dt_mult": 1.0,
           "w_water": 0.05, "front_band": True, "front_floor": 0.05,
           "layout": "random",               # random | stratified
           "quadrature": "midpoint",         # face fluxes: midpoint | gauss2
           "storage_quadrature": "center",   # accumulation: center (archived) | gauss2x2
           "time_rule": "implicit"},         # implicit | midpoint | trapezoid
    "rar": {"enabled": True, "start": 3500, "every": 100, "n_cand": 30000, "n_sel": 22500},
    "sampling": {"n_base": 38000, "data_batch": 24576, "inj_arc_n": 2600, "outlet_arc_n": 2600, "outer_bc_n": 1100,
                 "init_n": 9000, "time_stratified_data": True,
                 "near_well_fraction": 0.0, "near_well_band_m": 0.5,           # C3-P4
                 "early_time_fraction": 0.0, "early_time_window_dt": 4.0,      # C4 initial-time densification
                 "inj_bc_delay_mult": 1.0},                                    # C4: x FV dt (0 / 0.5 / 1 / 2)
    "data": {"force_t0_s_to_s_ic": True},
    "holdout": {"mode": "none", "seed": 0, "fraction": 0.2, "hold_every": 5, "hold_start": 2,
                "test_blocks_m": [[2.098, 3.098, 1.000, 2.000], [1.000, 2.000, 2.098, 3.098]],
                "val_blocks_m": [[0.914, 1.914, 0.914, 1.914]],
                "test_window_frac": [0.50, 0.60], "val_window_frac": [0.30, 0.35],
                "future_fracs": [0.70, 0.80],
                "physics_window": "full",    # full | exclude_test (strict forecast: no collocation in the test window)
                "label_budget": None, "budget_seed": 0},
    "budget": {"max_adam_iters": 20000, "lr": 2.0e-4, "wall_clock_s": None, "save_at": [], "smoke_iters": 200},
    "strategy": {"beta_curriculum": False, "beta_max": 20.0, "beta_warm_steps": 5000.0,
                 "diffusion_decay": False, "diff_eps0": 3.0e-4, "diff_eps1": 1.0e-6, "diff_decay_steps": 8000.0},
    "role": {"name": None, "family": None, "description": None},
}

_ARCH_SINGLE = {"type": "single", "msff": False, "decouple_ps_input": False}
_ARCH_TWO = {"type": "two", "msff": False, "decouple_ps_input": False}
_ARCH_TWO_MSFF = {"type": "two", "msff": True, "decouple_ps_input": True}
_ARCH_CD = {"type": "two_cd", "msff": True, "decouple_ps_input": True}
_MATCH = {"width_match": {"type": "two_cd", "width": 160}}
_NO_F = {"front": False, "plume": False}
_ALL_OFF = {"pde": False, "fv": False, "front": False, "plume": False, "pairgrad": False}


def _role(family, desc, arch, loss, rar):
    return {"role": {"family": family, "description": desc}, "arch": arch, "loss": loss, "rar": {"enabled": rar}}


# Manuscript progression (exploratory evidence) and leave-one-out variants of M7, re-expressed in the R1 code.
ROLES: dict[str, dict] = {
    "M0": _role("M", "SingleNet baseline", _ARCH_SINGLE, dict(_ALL_OFF, pde=True), False),
    "M1": _role("M", "TwoNet", _ARCH_TWO, dict(_ALL_OFF, pde=True), False),
    "M2": _role("M", "TwoNet + MSFF + p/S input decoupling", _ARCH_TWO_MSFF, dict(_ALL_OFF, pde=True), False),
    "M3": _role("M", "M2 + coarse/detail saturation", _ARCH_CD, dict(_ALL_OFF, pde=True), False),
    "M4": _role("M", "M3 + front/plume loss", _ARCH_CD, dict(_ALL_OFF, pde=True, front=True, plume=True), False),
    "M5": _role("M", "M4 + pairgrad", _ARCH_CD, dict(_ALL_OFF, pde=True, front=True, plume=True, pairgrad=True), False),
    "M6": _role("M", "M5 + RAR", _ARCH_CD, dict(_ALL_OFF, pde=True, front=True, plume=True, pairgrad=True), True),
    "M7": _role("M", "M6 + local FV", _ARCH_CD, {"pde": True, "fv": True, "front": True, "plume": True, "pairgrad": True}, True),
}
ROLES["LOO_PLAIN_TWONET"] = _role("L", "M7 without MSFF and coarse/detail", _ARCH_TWO, ROLES["M7"]["loss"], True)
ROLES["LOO_FRONT_PLUME"] = _role("L", "M7 without front/plume loss", _ARCH_CD, dict(ROLES["M7"]["loss"], **_NO_F), True)
ROLES["LOO_PAIRGRAD"] = _role("L", "M7 without pairgrad", _ARCH_CD, dict(ROLES["M7"]["loss"], pairgrad=False), True)
ROLES["LOO_RAR"] = _role("L", "M7 without RAR", _ARCH_CD, ROLES["M7"]["loss"], False)
ROLES["LOO_FV"] = _role("L", "M7 without FV", _ARCH_CD, dict(ROLES["M7"]["loss"], fv=False), True)
ROLES["LOO_COARSE_DETAIL"] = _role("L", "M7 without coarse/detail", _ARCH_TWO_MSFF, ROLES["M7"]["loss"], True)

# Confirmatory N design (FINAL_REVISION_PLAN 5.5 / REVISION_MASTER_PLAN 7.1): pairgrad and RAR excluded from the core
# matrix; data-only models have no PDE, FV or flux penalties but keep the same analytic IC/BC labels.
_DATA_ONLY = {"pde": False, "fv": False, "bc_flux": False, "front": True, "plume": True, "pairgrad": False}
ROLES.update({
    "N0": _role("N", "plain MLP, data + F (params matched to N1)", dict(_ARCH_TWO, **_MATCH), _DATA_ONLY, False),
    "N1": _role("N", "Fourier, data + F", _ARCH_CD, _DATA_ONLY, False),
    "N2": _role("N", "Fourier, data + F + strong form", _ARCH_CD, {"pde": True, "fv": False, "pairgrad": False}, False),
    "N3": _role("N", "Fourier, data + F + FV only", _ARCH_CD, {"pde": False, "fv": True, "pairgrad": False}, False),
    "N4": _role("N", "Fourier, data + F + strong form + FV", _ARCH_CD, {"pde": True, "fv": True, "pairgrad": False}, False),
    "N5": _role("N", "Fourier, data + strong form (no F, no FV)", _ARCH_CD,
                {"pde": True, "fv": False, "pairgrad": False, **_NO_F}, False),
    "N6": _role("N", "Fourier, data + strong form + FV (no F)", _ARCH_CD,
                {"pde": True, "fv": True, "pairgrad": False, **_NO_F}, False),
    "N7": _role("N", "plain MLP, objective of N2 (params matched)", dict(_ARCH_TWO, **_MATCH),
                {"pde": True, "fv": False, "pairgrad": False}, False),
})
for _name, _spec in ROLES.items():
    _spec["role"]["name"] = _name

# G3 freeze (2026-11-04, author decision after the G2 screening, G2_SCREENING_RESULTS_20261104.md): every confirmatory
# R1 run applies remedy P135 on top of DEFAULTS + case + role.  P1 = pressure output affine from the training labels and
# variance-normalised pressure loss; P3 = hard outlet Dirichlet (exponential distance), no pressure IC, no t0 pressure
# labels; P5 = no-flow walls by construction (pressure input map cos_noflow; with Pc the case adds s_input_map).
# DEFAULTS stay the R1 baseline B0 (used by the K0 pressure-collapse diagnostic group and the archived bridges).
FROZEN_REMEDY_NAME = "P135"
FROZEN_REMEDY: dict[str, Any] = {
    "arch": {"p_scale": "data_std", "p_shift": "data_mean", "p_out_hard": True, "p_out_hard_form": "exp",
             "p_input_map": "cos_noflow"},
    "loss": {"data_p_norm": "variance", "ic_p": False, "drop_t0_pressure_labels": True},
}


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("ascii")


def config_sha256(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json({k: v for k, v in cfg.items()
                                          if k not in ("resolved_sha256", "science_sha256")})).hexdigest()


_MACHINE_KEYS = (("run", "run_dir"), ("run", "device"), ("case", "data_pt"), ("physics", "eos_record"))


def science_sha256(cfg: Mapping[str, Any]) -> str:
    """Hash of the scientific content only: machine paths removed (data/EOS/K files are pinned by their own SHA-256)."""
    c = copy.deepcopy({k: v for k, v in cfg.items() if k not in ("resolved_sha256", "science_sha256", "run_config_path")})
    for section, key in _MACHINE_KEYS:
        c.get(section, {}).pop(key, None)
    c.get("case", {}).get("permeability", {}).pop("path", None)
    return hashlib.sha256(canonical_json(c)).hexdigest()


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_case(case: Any, base_dir: Path) -> dict:
    if isinstance(case, Mapping):
        return dict(case)
    candidate = Path(str(case))
    for path in (candidate, base_dir / candidate, CONFIG_DIR / "cases" / f"{case}.json"):
        if path.is_file():
            return _load_json(path)
    raise FileNotFoundError(f"case {case!r} not found (looked in {base_dir} and {CONFIG_DIR / 'cases'})")


def _check_unknown(defaults: Mapping[str, Any], cfg: Mapping[str, Any], prefix: str = "") -> None:
    free = {"case.permeability", "case.capillary", "arch.width_match", "budget.save_at"}
    for key, value in cfg.items():
        path = f"{prefix}{key}"
        if key not in defaults:
            raise KeyError(f"unknown configuration key {path!r}")
        if path in free:
            continue
        if isinstance(value, Mapping) and isinstance(defaults[key], Mapping):
            _check_unknown(defaults[key], value, path + ".")


def validate(cfg: Mapping[str, Any]) -> None:
    _check_unknown(DEFAULTS, cfg)
    enum = {
        ("physics", "inj_flux_convention"): {"icferst", "legacy"},
        ("physics", "eos"): {"r1", "legacy_k_fit"},
        ("physics", "injection_model"): {"boundary_flux", "source_kernel"},
        ("arch", "type"): {"single", "two", "two_cd"},
        ("loss", "noflow_mode"): {"total", "phase"},
        ("loss", "data_p_norm"): {"none", "variance"},
        ("fv", "layout"): {"random", "stratified"},
        ("fv", "quadrature"): {"midpoint", "gauss2"},
        ("fv", "storage_quadrature"): {"center", "gauss2x2"},
        ("fv", "time_rule"): {"implicit", "midpoint", "trapezoid"},
        ("holdout", "mode"): {"none", "random_fraction", "time_interleaved", "block_time", "future_time"},
        ("holdout", "physics_window"): {"full", "exclude_test"},
    }
    for (section, key), allowed in enum.items():
        if cfg[section][key] not in allowed:
            raise ValueError(f"{section}.{key}={cfg[section][key]!r} not in {sorted(allowed)}")
    if cfg["case"]["permeability"].get("kind") not in {"constant", "grid_npz", "grid_lnk_bin"}:
        raise ValueError("case.permeability.kind must be constant, grid_npz or grid_lnk_bin")
    if cfg["case"]["capillary"].get("model", "none") not in {"none", "brooks_corey_icferst"}:
        raise ValueError("case.capillary.model must be none or brooks_corey_icferst")
    if cfg["arch"]["type"] == "two_cd" and not cfg["arch"]["decouple_ps_input"]:
        pass  # allowed (pressure then shares the global MSFF), as in the archived class
    if cfg["loss"]["fv"] and not (cfg["fv"]["h_tilde"] > 0 and cfg["fv"]["n_cells"] > 0):
        raise ValueError("FV loss requires positive h_tilde and n_cells")
    if cfg["physics"]["injection_model"] == "source_kernel" and cfg["case"]["capillary"].get("model", "none") != "none":
        raise ValueError("source_kernel injection is implemented for the Pc-free cases only")
    lb = cfg["holdout"]["label_budget"]
    if lb is not None and int(lb) <= 0:
        raise ValueError("holdout.label_budget must be a positive integer or null")


def load_run_config(path: str | os.PathLike | None = None, env: Mapping[str, str] | None = None) -> dict:
    env = os.environ if env is None else env
    path = Path(path or env.get("PINN_R1_CONFIG", ""))
    if not path.is_file():
        raise FileNotFoundError("PINN_R1_CONFIG must point to a run configuration JSON file")
    raw = _load_json(path)
    unknown = set(raw) - {"case", "role", "overrides", "seed", "run_dir", "comment"}
    if unknown:
        raise KeyError(f"unknown top-level run keys: {sorted(unknown)}")
    case = resolve_case(raw["case"], path.parent)
    case_overrides = {}
    if "case" in case and isinstance(case["case"], Mapping):     # {"case": {...}, "overrides": {...}} form
        case_overrides = dict(case.get("overrides", {})); case = dict(case["case"])
    cfg = deep_merge(DEFAULTS, {"case": case})
    role = str(raw.get("role", "N4"))
    if role not in ROLES:
        raise KeyError(f"unknown role {role!r}; choose from {sorted(ROLES)}")
    cfg = deep_merge(cfg, ROLES[role])
    cfg = deep_merge(cfg, case_overrides)      # case-specific numerics (e.g. per-phase no-flow with Pc)
    cfg = deep_merge(cfg, raw.get("overrides", {}))
    if "seed" in raw:
        cfg["run"]["seed"] = int(raw["seed"])
    if raw.get("run_dir"):
        cfg["run"]["run_dir"] = str(raw["run_dir"])
    if env.get("PINN_SEED"):
        cfg["run"]["seed"] = int(env["PINN_SEED"])
    if env.get("PINN_RUN_DIR"):
        cfg["run"]["run_dir"] = env["PINN_RUN_DIR"]
    if env.get("PINN_DATA_PT"):
        cfg["case"]["data_pt"] = env["PINN_DATA_PT"]
    if env.get("PINN_RUN_KIND"):
        cfg["run"]["run_kind"] = env["PINN_RUN_KIND"].strip().lower()
    if cfg["run"]["run_kind"] == "smoke":     # compress every schedule so that all terms are exercised
        f = float(cfg["budget"]["smoke_iters"]) / float(cfg["budget"]["max_adam_iters"])
        for sec, key in (("loss", "pde_start"), ("loss", "pde_ramp"), ("fv", "start"), ("fv", "ramp"),
                         ("pairgrad", "start"), ("pairgrad", "ramp"), ("rar", "start"), ("rar", "every")):
            cfg[sec][key] = max(1, int(round(float(cfg[sec][key]) * f)))
        cfg["budget"]["save_at"] = [max(1, int(round(v * f))) for v in cfg["budget"]["save_at"]]
        cfg["budget"]["max_adam_iters"] = int(cfg["budget"]["smoke_iters"])
        cfg["run"]["log_every"] = max(1, min(int(cfg["run"]["log_every"]), int(cfg["budget"]["smoke_iters"]) // 10))
    if env.get("PINN_MAX_ADAM_ITERS"):
        cfg["budget"]["max_adam_iters"] = int(env["PINN_MAX_ADAM_ITERS"])
    def _path(v):
        v = os.path.expandvars(str(v))
        return v if os.path.isabs(v) else str(REPO_ROOT / v)
    if cfg["case"]["data_pt"]:
        cfg["case"]["data_pt"] = _path(cfg["case"]["data_pt"])
    if cfg["case"]["permeability"].get("path"):
        cfg["case"]["permeability"]["path"] = _path(cfg["case"]["permeability"]["path"])
    cfg["physics"]["eos_record"] = _path(cfg["physics"]["eos_record"])
    if not cfg["run"]["run_dir"]:
        raise ValueError("run_dir is required (config run_dir or env PINN_RUN_DIR)")
    if not cfg["case"]["data_pt"]:
        raise ValueError("case.data_pt is required (case file or env PINN_DATA_PT)")
    cfg["role"]["name"] = role
    cfg["run_config_path"] = str(path.resolve())
    validate({k: v for k, v in cfg.items() if k != "run_config_path"})
    cfg["science_sha256"] = science_sha256(cfg)
    cfg["resolved_sha256"] = config_sha256(cfg)
    return cfg
