"""End-to-end CPU smoke of the trainer on synthetic data: every role family and every new option for a few
iterations; checks completion, checkpoint reload, records, and paired data streams.
Usage: python tests/run_e2e.py <work_dir> [--iters N]"""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

R1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R1)); sys.path.insert(0, str(R1 / "tests"))
from make_synthetic import make  # noqa: E402
from r1_models import load_r1_checkpoint  # noqa: E402

work = Path(sys.argv[1]).resolve(); work.mkdir(parents=True, exist_ok=True)
iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 12
data = work / "synthetic.pt"
if not data.exists():
    make(data)
tiny = {"arch": {"width": 24, "width_match": {"type": "two_cd", "width": 24}},
        "sampling": {"n_base": 256, "data_batch": 256, "inj_arc_n": 64, "outlet_arc_n": 64, "outer_bc_n": 32, "init_n": 128},
        "rar": {"start": 3, "every": 3, "n_cand": 512, "n_sel": 128},
        "loss": {"pde_start": 0, "pde_ramp": 2},
        "fv": {"start": 0, "ramp": 2, "n_cells": 64},
        "pairgrad": {"start": 0, "ramp": 2, "max_dist_h_mult": 40.0},
        "run": {"log_every": 4, "verify_data_sha": True}, "budget": {"max_adam_iters": iters}}
case = {"name": "SYN", "data_pt": str(data)}
lnk = work / "lnk65.bin"
if not lnk.exists():
    import numpy as np
    np.random.default_rng(5).normal(0, 0.5, (65, 65)).astype("<f8").tofile(lnk)

def dm(a, b):
    out = json.loads(json.dumps(a))
    for k, v in b.items():
        out[k] = dm(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

RUNS = {
    "M7": ("M7", {}), "M0": ("M0", {}), "LOO_FV": ("LOO_FV", {}),
    "N0": ("N0", {}), "N1": ("N1", {}), "N2": ("N2", {}), "N3": ("N3", {}), "N4": ("N4", {}), "N6": ("N6", {}),
    "N7": ("N7", {}),
    "N4_P1P3P4": ("N4", {"arch": {"p_scale": "data_std", "p_shift": "data_mean", "p_out_hard": True},
                        "loss": {"data_p_norm": "variance", "ic_p": False, "drop_t0_pressure_labels": True},
                        "sampling": {"near_well_fraction": 0.2, "early_time_fraction": 0.1, "inj_bc_delay_mult": 0.5}}),
    "N4_P135": ("N4", {"arch": {"p_scale": "data_std", "p_shift": "data_mean", "p_out_hard": True, "p_out_hard_form": "exp",
                                "p_input_map": "cos_noflow"}, "loss": {"data_p_norm": "variance", "ic_p": False}}),
    "N4_hardIC_beta": ("N4", {"arch": {"s_hard_ic": True}, "strategy": {"beta_curriculum": True}}),
    "N4_fv_opts": ("N4", {"fv": {"layout": "stratified", "quadrature": "gauss2", "storage_quadrature": "gauss2x2",
                                 "time_rule": "trapezoid", "dt_mult": 2.0,
                                 "h_tilde": 1 / 32, "w_water": 1.0, "front_band": False}}),
    "N4_fv_mid": ("N4", {"fv": {"time_rule": "midpoint"}}),
    "N4_legacyBC": ("N4", {"physics": {"inj_flux_convention": "legacy"}}),
    "N4_block_budget": ("N4", {"holdout": {"mode": "block_time", "label_budget": 3000}}),
    "N4_future_strict": ("N4", {"holdout": {"mode": "future_time", "physics_window": "exclude_test"}}),
    "N4_source": ("N4", {"physics": {"injection_model": "source_kernel"}}),
    "N4_Pc_grf": ("N4", {"case_over": {"capillary": {"model": "brooks_corey_icferst", "entry_pa": 5e4, "a": 0.5},
                                       "permeability": {"kind": "grid_lnk_bin", "path": str(lnk), "n": 65,
                                                        "project_to": 33}},
                         "loss": {"noflow_mode": "phase"}, "arch": {"p_input_map": "cos_noflow", "s_input_map": "cos_noflow"}}),
    "N4_wall": ("N4", {"budget": {"wall_clock_s": 1.0, "save_at": [2]}}),
    "N2_smoke_kind": ("N2", {"_env": {"PINN_RUN_KIND": "smoke"}, "budget": {"smoke_iters": 3}}),
}
results = {}
env0 = dict(os.environ, OMP_NUM_THREADS="4")
for name, (role, over) in RUNS.items():
    over = json.loads(json.dumps(over)); env_extra = over.pop("_env", {}); case_over = over.pop("case_over", {})
    rd = work / name
    cfg = {"case": dm(case, case_over), "role": role, "seed": 3, "run_dir": str(rd), "overrides": dm(tiny, over)}
    rd.mkdir(exist_ok=True)
    (rd / "run.json").write_text(json.dumps(cfg, indent=1))
    for f in ("training_curve.jsonl",):
        (rd / f).unlink(missing_ok=True)
    proc = subprocess.run([sys.executable, str(R1 / "pinn_gse_r1.py")], env=dict(env0, PINN_R1_CONFIG=str(rd / "run.json"), **env_extra),
                          capture_output=True, text=True, timeout=1800)
    (rd / "stdout.txt").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    ok = proc.returncode == 0
    summ = json.loads((rd / "training_summary.json").read_text()) if (rd / "training_summary.json").exists() else {}
    ck = summ.get("checkpoint")
    reload_ok = False
    if ok and ck:
        model, conf = load_r1_checkpoint(ck)
        x = torch.rand(16, 1, dtype=torch.float64); p, s = model(x, x.flip(0), x * 0.5)
        reload_ok = bool(torch.isfinite(p).all() and torch.isfinite(s).all() and (s >= 0).all())
    results[name] = dict(ok=ok, status=summ.get("status"), iterations=summ.get("iterations"), reload=reload_ok,
                         visited=(summ.get("labels") or {}).get("visited_rows"),
                         train_rows=(summ.get("labels") or {}).get("train_rows"),
                         err=None if ok else proc.stderr.strip().splitlines()[-1:])
    print(f"{name:18s} rc={proc.returncode} status={summ.get('status')} it={summ.get('iterations')} reload={reload_ok} "
          f"visited={results[name]['visited']}/{results[name]['train_rows']} {'' if ok else results[name]['err']}", flush=True)

# paired data streams: same seed and label pool -> identical visited sets for all N roles on the same partition
vis = {k: results[k]["visited"] for k in ("N0", "N1", "N2", "N3", "N4", "N6", "N7")}
same = len(set(vis.values())) == 1
print("paired data stream (visited counts identical across N roles):", same, vis)
bad = [k for k, v in results.items() if not (v["ok"] and v["reload"])]
print("FAILED:", bad if bad else "none")
sys.exit(1 if bad or not same else 0)
