"""Exploratory K1 diagnostics (X1) and the A-group sensitivity runs of the GSE R1 revision (author decisions
2026-11-04: K1 diagnostics first, then the A groups before the third seed tier of B1/B2).

X1  K1, block_time, seeds 0 1 (exploratory, not pre-registered; reported as diagnostics of the K1 failure):
    N3 (FV integral form only)            -> is the integral form more robust than the strong form?   R3-d R3-e R4-9 R6-5
    N1 (data only)                        -> best saturation without physics                          R2-3 R4-9
    N4 with the R1 baseline B0            -> pressure-collapse mechanism on K1                         R6-2 R2-6
    N4 with PDE weight x0.1 (all other weights and w_fv x10, equivalent under Adam)  -> weighting?      R4-10
A   H unless noted, N4 + frozen remedy P135, block_time, seeds 0 1 (EXPERIMENT_MATRIX_G3 section 2):
    A6  bridge: role M7 with the archived inflow convention and data-fitted EOS, in-sample          R4-16
    A5  injection-BC delay x{0, 0.5, 2}; S hard IC; early-time collocation densification; beta curriculum   R2-10 R4-7
    A1  FV single factor: h 1/32, 1/128; cells 256, 4096; stratified; face Gauss-2; storage Gauss 2x2; dt x2;
        w_fv 0.1, 1.0; w_water 0, 1                                                              R2-4 R3-d R4-3
    A7  K0 permeability re-projected to 64^2 / 256^2 (K0p64, K0p256)                              R4-1
    A4  pairgrad 0.03; RAR at equal iterations; RAR at equal wall clock                           R2-8 R2-9
    A2  PDE switched on earlier/later (pde_start 1000/4000); saturation-data weight x2, x0.5     R4-10
    A3  convergence: N2, N4 with 40000 iterations (checkpoint also at 20000)                     R4-10
usage: python r1_xa_groups.py <runs_root>  -> run dirs + queue_X1.txt, queue_A.txt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r1_config import DEFAULTS, FROZEN_REMEDY, deep_merge  # noqa: E402

BT = {"holdout": {"mode": "block_time"}}
W10 = {"loss": {"w": {k: 10.0 * v for k, v in DEFAULTS["loss"]["w"].items()}}, "fv": {"w_max": 10.0 * DEFAULTS["fv"]["w_max"]}}


def runs():
    X, A = [], []
    def add(lst, name, case, role, seed, extra, remedy=True, holdout=True):
        ov = deep_merge(FROZEN_REMEDY if remedy else {}, deep_merge(BT if holdout else {}, extra))
        lst.append(dict(name=f"{name}_s{seed}", case=case, role=role, seed=seed, overrides=ov, remedy="P135" if remedy else "B0"))
    for s in (0, 1):
        add(X, "X1_K1_N3", "K1", "N3", s, {})
        add(X, "X1_K1_N1", "K1", "N1", s, {})
        add(X, "X1_K1_N4_B0", "K1", "N4", s, {}, remedy=False)
        add(X, "X1_K1_N4_pde01", "K1", "N4", s, W10)
    for s in (0, 1):
        add(A, "A6_H_M7_bridge", "H", "M7", s, {"physics": {"inj_flux_convention": "legacy", "eos": "legacy_k_fit"}}, remedy=False, holdout=False)
    for s in (0, 1):
        for tag, ex in (("delay0", {"sampling": {"inj_bc_delay_mult": 0.0}}), ("delay05", {"sampling": {"inj_bc_delay_mult": 0.5}}),
                        ("delay2", {"sampling": {"inj_bc_delay_mult": 2.0}}), ("hardIC", {"arch": {"s_hard_ic": True}}),
                        ("early01", {"sampling": {"early_time_fraction": 0.1}}), ("beta", {"strategy": {"beta_curriculum": True}})):
            add(A, f"A5_H_N4_{tag}", "H", "N4", s, ex)
        for tag, ex in (("h32", {"fv": {"h_tilde": 1 / 32}}), ("h128", {"fv": {"h_tilde": 1 / 128}}), ("c256", {"fv": {"n_cells": 256}}),
                        ("c4096", {"fv": {"n_cells": 4096}}), ("strat", {"fv": {"layout": "stratified"}}), ("gauss2", {"fv": {"quadrature": "gauss2"}}),
                        ("stor2x2", {"fv": {"storage_quadrature": "gauss2x2"}}), ("dt2", {"fv": {"dt_mult": 2.0}}),
                        ("wfv01", {"fv": {"w_max": 0.1}}), ("wfv1", {"fv": {"w_max": 1.0}}), ("ww0", {"fv": {"w_water": 0.0}}), ("ww1", {"fv": {"w_water": 1.0}})):
            add(A, f"A1_H_N4_{tag}", "H", "N4", s, ex)
        for case in ("K0p64", "K0p256"):
            add(A, f"A7_{case}_N4", case, "N4", s, {})
        add(A, "A4_H_N4_pairgrad", "H", "N4", s, {"loss": {"pairgrad": True}})
        add(A, "A4_H_N4_rar_iter", "H", "N4", s, {"rar": {"enabled": True}})
        add(A, "A4_H_N4_rar_wall", "H", "N4", s, {"rar": {"enabled": True}, "budget": {"max_adam_iters": 40000, "wall_clock_s": 10600.0}})
        for tag, ex in (("pde1k", {"loss": {"pde_start": 1000}}), ("pde4k", {"loss": {"pde_start": 4000}}),
                        ("wS2", {"loss": {"w": {"data_s": 2.0 * DEFAULTS["loss"]["w"]["data_s"]}}}),
                        ("wS05", {"loss": {"w": {"data_s": 0.5 * DEFAULTS["loss"]["w"]["data_s"]}}})):
            add(A, f"A2_H_N4_{tag}", "H", "N4", s, ex)
        for role in ("N2", "N4"):
            add(A, f"A3_H_{role}_40k", "H", role, s, {"budget": {"max_adam_iters": 40000, "save_at": [20000]}})
    return X, A


def write(root, lst, qname):
    lines = []
    for r in lst:
        d = root / r["name"]; d.mkdir(parents=True, exist_ok=True)
        cfg = {"case": r["case"], "role": r["role"], "seed": r["seed"], "run_dir": str(d), "overrides": r["overrides"],
               "comment": f"R1 {r['name'].split('_')[0]} (remedy {r['remedy']}; added 2026-11-04 after the G3 freeze)"}
        (d / "run.json").write_text(json.dumps(cfg, indent=1)); lines.append(str(d / "run.json"))
    (root / qname).write_text("\n".join(lines) + "\n")
    return len(lines)


def main():
    root = Path(sys.argv[1]).resolve(); X, A = runs()
    print("X1:", write(root, X, "queue_X1.txt"), " A:", write(root, A, "queue_A.txt"), "->", root)


if __name__ == "__main__":
    main()
