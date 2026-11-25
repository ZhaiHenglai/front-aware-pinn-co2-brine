"""Exploratory K1 remedy runs (X2) of the GSE R1 revision, decided 2026-11-05 after the X1/C1 results (not pre-registered;
reported as diagnostics of the K1 failure; any remedy is judged on the validation region only).

Mechanism under test: K1 N4 fits the data normally before the PDE switches on (variance-normalised p loss 0.006, S loss
0.008); once the strong form ramps in, its residual starts at 32-34 (H 0.58, K0 P135 4.2) and the p loss rises above 1.
K1 is an exponential-covariance GRF: the bilinear lnK seen by the strong form has RMS |grad lnK| 12.9 1/m, dominated by
grid-scale roughness (~dx^-1/2).  X2 gives the physics terms (strong form and FV) the K1 field re-projected to a coarser
grid (rint_mean, the Configuration K procedure also used by A7); the data stay the unchanged IC-FERST fields.
  rint_mean projection of K1:  129^2  RMS|grad lnK| 4.86 1/m, rms d lnK 0.085, K max/min 21.1
                                 65^2  RMS|grad lnK| 3.29 1/m, rms d lnK 0.120, K max/min 15.5      (native 12.86, 27.6)
Reviewer links: R4-1 (effect of the K projection), R6-2 / R2-6 / R4-5 (why the pressure fails), R3-f / R4-13 / R6-7
(stronger, statistically plausible heterogeneity).
  X2  K1, N4 + frozen remedy P135, block_time, seeds 0 1: physics K projected to 129^2 and 65^2
usage: python r1_x2_groups.py <runs_root> [--seeds 0,1] [--set a|b|c|d|e|f|g]  -> run dirs + queue_X2.txt (set a, seed-major) or queue_X2<set>.txt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r1_config import FROZEN_REMEDY, deep_merge  # noqa: E402

BT = {"holdout": {"mode": "block_time"}}
PROJ = (129, 65)
# Set b (decided 2026-11-05 18:00 on the validation region of set a, seed 0): K1p129 val front band 0.088 (no gain over PDE x0.1,
# 0.091); K1p65 0.064 (N4 B0 0.075, N1 / I0 0.054) with p RMSE 0.039 MPa and local balance 0.021 -> replicate K1p65 (seed 1),
# follow the smoothing trend one step (33^2: RMS|grad lnK| 2.16 1/m, rms d lnK 0.17) and remove the remaining t = 0 false plume
# (0.89 m^2) with the hard saturation initial condition (arch.s_hard_ic, as in A5).
SET_B = ((65, 1, False), (33, 0, False), (65, 0, True))
# Set c (2026-11-06 13:50, validation region of sets a/b): K1p33 0.043 (test 0.044; I0 0.054, N1 0.054/0.081), K1p65 0.064/0.054,
# K1p65 + hard IC 0.075 (closure +0.44: dropped) -> replicate K1p33 (seed 1), bracket the trend at 17^2, and transfer the selected
# projection unchanged to K2 (seeds 0, 1; no tuning on K2), which tests the selection out of sample.
SET_C = (("K1", 33, 1), ("K1", 17, 0), ("K2", 33, 0), ("K2", 33, 1))
# Set d (2026-11-06 22:00): K1p33 seeds 0/1 val 0.043/0.043 (test 0.044/0.040), K1p17 0.037 (test 0.040): the validation error still
# falls with smoothing, so bracket it at 9^2 and at the homogeneous limit (K = geometric mean = 1e-14 m^2), which also tests
# whether the physics term needs the heterogeneity at all.  X2c K2p33 is withdrawn (not run): K2 receives the K1-selected
# projection once the bracket is closed.
SET_D = (("K1", 9, 0), ("K1", "hom", 0))
# Set e (2026-11-07 12:10): K1 validation front band over the projection scan (seed 0 unless noted): 129^2 0.088, 65^2 0.064/0.054,
# 33^2 0.043/0.043, 17^2 0.037, 9^2 0.043, homogeneous 0.045 -> 17^2 is the validation-best and is transferred unchanged to K2
# (seeds 0, 1; the out-of-sample test of the selection); K1p17 and K1 homogeneous get seed 1 (robustness of the choice and of the
# homogeneous-limit interpretation).
SET_E = (("K2", 17, 0), ("K2", 17, 1), ("K1", 17, 1), ("K1", "hom", 1))
# Set f (2026-11-07 12:20): K0 (archived field: white noise at 128^2, sigma_lnK 0.079, RMS|grad lnK| 3.9 1/m) shows the same strong-form
# failure (N2/N4 held-out band 0.084, t = 0 false plume 3.6-4.5 m^2; N0 0.051, I0 0.0625); the homogeneous limit is almost exact
# physics here (K_G = 9.99e-15 m^2, K max/min 1.8) and tests the K1 mechanism on the manuscript's own case.
SET_F = (("K0", "hom", 0), ("K0", "hom", 1))
# Set g (2026-11-15, author decision "add"): component ablation under the K remedy, which so far has only N4.  K0 with the
# homogeneous physics K (X2f: N4 held-out band 0.0445 / 0.0444, frozen N4 0.082 / 0.086): N2 and N6 with the core seeds 0, 1, 2, 42
# and N4 seeds 2, 42 -> N4-N2 (FV) and N4-N6 (front supervision) with 4 paired seeds on the manuscript's own K case; K1 with the
# selected 17^2 projection: N2 and N6, seeds 0, 1.  No tuning; same frozen remedy and hold-out as sets e / f.  Reviewer link: R6.4.
SET_G = (("K0", "hom", "N2", 0), ("K0", "hom", "N6", 0), ("K0", "hom", "N2", 1), ("K0", "hom", "N6", 1),
         ("K0", "hom", "N4", 2), ("K0", "hom", "N4", 42), ("K0", "hom", "N2", 2), ("K0", "hom", "N6", 2),
         ("K0", "hom", "N2", 42), ("K0", "hom", "N6", 42),
         ("K1", 17, "N2", 0), ("K1", 17, "N6", 0), ("K1", 17, "N2", 1), ("K1", 17, "N6", 1))
K_HOM = {"K1": 1.0e-14, "K2": 1.0e-14, "K0": 9.989875e-15}


def _ov(n, hard_ic=False, case="K1"):
    perm = {"kind": "constant", "k_m2": K_HOM[case]} if n == "hom" else {"project_to": n, "project_method": "rint_mean"}
    ov = deep_merge(FROZEN_REMEDY, deep_merge(BT, {"case": {"permeability": perm}}))
    return deep_merge(ov, {"arch": {"s_hard_ic": True}}) if hard_ic else ov


def runs(seeds, which="a"):
    if which == "b":
        return [dict(name=f"X2_K1p{n}{'hic' if h else ''}_N4_s{s}", case="K1", role="N4", seed=s, overrides=_ov(n, h)) for n, s, h in SET_B]
    if which == "c":
        return [dict(name=f"X2_{c}p{n}_N4_s{s}", case=c, role="N4", seed=s, overrides=_ov(n)) for c, n, s in SET_C]
    if which in ("d", "e", "f"):
        return [dict(name=f"X2_{c}{'hom' if n == 'hom' else 'p' + str(n)}_N4_s{s}", case=c, role="N4", seed=s, overrides=_ov(n, case=c))
                for c, n, s in {"d": SET_D, "e": SET_E, "f": SET_F}[which]]
    if which == "g":
        return [dict(name=f"X2_{c}{'hom' if n == 'hom' else 'p' + str(n)}_{r}_s{s}", case=c, role=r, seed=s, overrides=_ov(n, case=c))
                for c, n, r, s in SET_G]
    return [dict(name=f"X2_K1p{n}_N4_s{s}", case="K1", role="N4", seed=s, overrides=_ov(n)) for s in seeds for n in PROJ]


def main():
    root = Path(sys.argv[1]).resolve()
    seeds = [int(v) for v in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else [0, 1]
    which = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "a"
    lines = []
    for r in runs(seeds, which):
        d = root / r["name"]; d.mkdir(parents=True, exist_ok=True)
        cfg = {"case": r["case"], "role": r["role"], "seed": r["seed"], "run_dir": str(d), "overrides": r["overrides"],
               "comment": f"R1 X2{which} exploratory K1 remedy: physics K re-projected (rint_mean); data unchanged (added 2026-11-05)"}
        (d / "run.json").write_text(json.dumps(cfg, indent=1)); lines.append(str(d / "run.json"))
    q = root / ("queue_X2.txt" if which == "a" else f"queue_X2{which}.txt")
    q.write_text("\n".join(lines) + "\n")
    print(f"X2{which}:", len(lines), "->", q)


if __name__ == "__main__":
    main()
