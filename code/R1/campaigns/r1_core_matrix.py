"""Core confirmatory matrix of the GSE R1 revision (G3 freeze 2026-11-04; author decisions: remedy P135 for every case,
core groups first, A-group sensitivity runs later).  Writes one run directory with run.json per run and a queue file
(priority order) for the job-array submitter.

groups (block_time holdout unless noted; seeds 8 = 0 1 2 42 7 11 19 23, 4 = first four, 2 = 0 1)
  B1  H   N2 N4 N6 x8, N5 x4, N0 N1 N3 N7 x4                       FV / front ablation, capacity and data-only controls
  B2  K0  N2 N4 N6 x8, N0 N1 N7 x4
  D1  K0  N2 N4 x4 with the R1 baseline B0 (no remedy)              pressure-collapse diagnostic (R2-6, R4-5, R6-2)
  B3  H   future_time: N2 N4 x4; strict (no collocation in the test window): N2 N4 seed 0      (R6-1)
  B4  H   label budget 1e3 / 1e4 unique labels: N1 N2 N4 x2                                      (R4-11, R4-14)
  C4  H   source-kernel injector: N4 x2                                                          (R3-c)
  C1  K1 K2  N2 N4 N6 x4;  C2  HPC  N2 N4 N6 x4;  C3  HQ2  N2 N4 x4     (written with --with-new-cases once packaged)
usage: python r1_core_matrix.py <runs_root> [--with-new-cases] [--only GROUP ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r1_config import FROZEN_REMEDY, FROZEN_REMEDY_NAME, deep_merge  # noqa: E402

S8 = [0, 1, 2, 42, 7, 11, 19, 23]; S4 = S8[:4]; S2 = S8[:2]
BT = {"holdout": {"mode": "block_time"}}
ROLE_ORDER = ["N4", "N2", "N6", "N1", "N0", "N3", "N7", "N5"]


def runs(with_new):
    out = []
    def add(group, case, role, seeds, extra=None, remedy=True, tag=""):
        for s in seeds:
            ov = deep_merge(FROZEN_REMEDY if remedy else {}, deep_merge(BT, extra or {}))
            out.append(dict(group=group, case=case, role=role, seed=s, overrides=ov, remedy=FROZEN_REMEDY_NAME if remedy else "B0",
                            name=f"{group}_{case}_{role}{('_' + tag) if tag else ''}_s{s}"))
    for r in ("N2", "N4", "N6"):
        add("B1", "H", r, S8)
    for r in ("N5", "N0", "N1", "N3", "N7"):
        add("B1", "H", r, S4)
    for r in ("N2", "N4", "N6"):
        add("B2", "K0", r, S8)
    for r in ("N0", "N1", "N7"):
        add("B2", "K0", r, S4)
    for r in ("N2", "N4"):
        add("D1", "K0", r, S4, remedy=False, tag="B0")
    for r in ("N2", "N4"):
        add("B3", "H", r, S4, {"holdout": {"mode": "future_time"}}, tag="future")
        add("B3", "H", r, [0], {"holdout": {"mode": "future_time", "physics_window": "exclude_test"}}, tag="futstrict")
    for b in (1000, 10000):
        for r in ("N1", "N2", "N4"):
            add("B4", "H", r, S2, {"holdout": {"mode": "block_time", "label_budget": b}}, tag=f"L{b}")
    add("C4", "H", "N4", S2, {"physics": {"injection_model": "source_kernel"}}, tag="source")
    if with_new:
        for case in ("K1", "K2"):
            for r in ("N2", "N4", "N6"):
                add("C1", case, r, S4)
        for r in ("N2", "N4", "N6"):
            add("C2", "HPC", r, S4)
        for r in ("N2", "N4"):
            add("C3", "HQ2", r, S4)
    return out


def priority(r):
    """Queue order: the two seed-1 rechecks of the G2 K0 trade-off first; then seed tiers {0,1}, {2,42}, {7,11,19,23};
    inside a tier by group and role."""
    if r["name"] in ("B2_K0_N4_s1", "D1_K0_N4_B0_s1"):
        return (0, 0, 0, 0)
    tier = 1 if r["seed"] in (0, 1) else (2 if r["seed"] in (2, 42) else 3)
    gorder = ["C1", "C2", "C3", "B1", "B2", "D1", "B3", "B4", "C4"]
    return (tier, gorder.index(r["group"]), ROLE_ORDER.index(r["role"]), S8.index(r["seed"]))


def main():
    root = Path(sys.argv[1]).resolve(); args = sys.argv[2:]
    with_new = "--with-new-cases" in args
    only = args[args.index("--only") + 1:] if "--only" in args else None
    rr = [r for r in runs(with_new) if only is None or r["group"] in only]
    rr.sort(key=priority)
    lines = []
    for r in rr:
        d = root / r["name"]; d.mkdir(parents=True, exist_ok=True)
        cfg = {"case": r["case"], "role": r["role"], "seed": r["seed"], "run_dir": str(d), "overrides": r["overrides"],
               "comment": f"R1 core matrix {r['group']} (remedy {r['remedy']}; G3 freeze 2026-11-04)"}
        (d / "run.json").write_text(json.dumps(cfg, indent=1))
        lines.append(str(d / "run.json"))
    q = root / ("queue_core" + ("_new" if with_new and only else "") + ".txt")
    q.write_text("\n".join(lines) + "\n")
    groups = {}
    for r in rr:
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    print(f"{len(rr)} runs {groups} -> {q}")


if __name__ == "__main__":
    main()
