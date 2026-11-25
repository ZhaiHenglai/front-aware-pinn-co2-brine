"""G2 pressure-remedy screening (audit C3; FINAL_REVISION_PLAN 5.3): role N4, seed 0, 20000 iterations, in-sample.

B0 = R1 baseline (C1 inflow + C2 EOS); P1 = pressure output affine from training labels + variance-normalised
pressure loss; P3 = hard outlet Dirichlet + no pressure IC + no t0 pressure labels; P13 = P1 + P3;
P4 = near-injector collocation (10 % within 0.5 m of the well) + 2x injection-arc points;
P5 = no-flow walls by construction (pressure input (cos pi x, cos pi y, t)); P135 = P1 + P3 (exponential outlet
distance, compatible with P5) + P5.  Closure diagnostics (r1_closure.py) are part of the G2 gate.
usage: python g2_screening.py <runs_root> [--cases H K0] [--variants B0 P1 P3 P13] -> writes run.json files, prints paths
"""
import json
import sys
from pathlib import Path

VARIANTS = {
    "B0": {},
    "P1": {"arch": {"p_scale": "data_std", "p_shift": "data_mean"}, "loss": {"data_p_norm": "variance"}},
    "P3": {"arch": {"p_out_hard": True}, "loss": {"ic_p": False, "drop_t0_pressure_labels": True}},
    "P13": {"arch": {"p_scale": "data_std", "p_shift": "data_mean", "p_out_hard": True},
            "loss": {"data_p_norm": "variance", "ic_p": False, "drop_t0_pressure_labels": True}},
    "P4": {"sampling": {"near_well_fraction": 0.1, "near_well_band_m": 0.5, "inj_arc_n": 5200}},
    "P5": {"arch": {"p_input_map": "cos_noflow"}},
    "P135": {"arch": {"p_scale": "data_std", "p_shift": "data_mean", "p_out_hard": True, "p_out_hard_form": "exp",
                      "p_input_map": "cos_noflow"},
             "loss": {"data_p_norm": "variance", "ic_p": False, "drop_t0_pressure_labels": True}},
}


def main():
    root = Path(sys.argv[1]).resolve()
    args = sys.argv[2:]
    def opt(name, default):
        if name in args:
            i = args.index(name); vals = []
            for v in args[i + 1:]:
                if v.startswith("--"):
                    break
                vals.append(v)
            return vals
        return default
    cases = opt("--cases", ["H", "K0"]); variants = opt("--variants", ["B0", "P1", "P3", "P13"])
    for case in cases:
        for v in variants:
            d = root / f"g2_{case}_N4_{v}_s0"; d.mkdir(parents=True, exist_ok=True)
            cfg = {"case": case, "role": "N4", "seed": 0, "run_dir": str(d), "overrides": VARIANTS[v],
                   "comment": f"G2 screening variant {v}"}
            (d / "run.json").write_text(json.dumps(cfg, indent=1))
            print(d / "run.json")


if __name__ == "__main__":
    main()
