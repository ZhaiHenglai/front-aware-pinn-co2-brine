"""1D Buckley-Leverett matrix of the GSE R1 revision (EXPERIMENT_MATRIX_G3 section 3; R4-8, R4-15, R6-3, R2-8).

  L   label-count sweep: N1..N6, CV8, M4, M5, M6_RAR, M7_RAR_FV x n_labels {8, 15, 30, 60, 120} x seeds {0, 1, 2, 42}
  U   unsupervised references: FREE, DIFF x 4 seeds; Godunov FVSOLVE at h = 1/32, 1/64, 1/128, 1/256
  H   FV control-volume size: N4 and CV8 at h = 1/32, 1/128, 1/256 (60 labels, 4 seeds)
  P   pairgrad: N2 + pairgrad {0, 0.01, 0.03, 0.1} x pairing {random, nearest} on grid labels (6 x 10), 4 seeds
  X   front-window exclusion: N2, N4 with labels farther than {0.02, 0.05} L from the shock (60 labels, 4 seeds)
usage: python bl1d_matrix.py <out_root> [--cv8 '<json overrides for CV8>'] -> writes configs/*.json and queue.txt
       python bl1d_matrix.py --run <out_root> <n_parallel> [device]   (simple worker pool; skips finished runs)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2, 42]; NL = [8, 15, 30, 60, 120]
L_ROLES = ["N1", "N2", "N3", "N4", "N5", "N6", "CV8", "M4", "M5", "M6_RAR", "M7_RAR_FV"]


def runs(cv8):
    out = []
    def add(tag, role, seed, **kw):
        c = dict(role=role, seed=seed, tag=tag, **kw)
        if role == "CV8":
            c.update(cv8)
        out.append(c)
    for n in (60, 15, 120, 30, 8):                  # most informative label counts first
        for s in SEEDS:
            for r in L_ROLES:
                add(f"L_{r}_N{n}_s{s}", r, s, n_labels=n)
    for s in SEEDS:
        for r in ("FREE", "DIFF"):
            add(f"U_{r}_s{s}", r, s, n_labels=0)
    for h in (32, 64, 128, 256):
        add(f"U_FVSOLVE_h{h}", "FVSOLVE", 0, fvsolve_h=1.0 / h)
    for h in (32, 128, 256):
        for r in ("N4", "CV8"):
            for s in SEEDS:
                add(f"H_{r}_h{h}_s{s}", r, s, n_labels=60, fv_h=1.0 / h)
    for w in (0.0, 0.01, 0.03, 0.1):
        for pm in (("random", "nearest") if w > 0 else ("random",)):
            for s in SEEDS:
                add(f"P_N2_pg{w}_{pm}_s{s}", "N2", s, n_labels=60, label_design="grid", label_nt=6, pairgrad=w, pair_mode=pm)
    for d in (0.02, 0.05):
        for r in ("N2", "N4"):
            for s in SEEDS:
                add(f"X_{r}_ex{d}_s{s}", r, s, n_labels=60, label_exclude_front=d)
    return out


def write(root, cv8):
    root = Path(root); (root / "configs").mkdir(parents=True, exist_ok=True); q = []
    for c in runs(cv8):
        c = dict(c, outdir=str(root / "out"), device="auto")
        p = root / "configs" / f"{c['tag']}.json"; p.write_text(json.dumps(c)); q.append(str(p))
    (root / "queue.txt").write_text("\n".join(q) + "\n"); print(len(q), "runs ->", root / "queue.txt")


def run_pool(root, n_par, device):
    root = Path(root); q = [l for l in (root / "queue.txt").read_text().split() if l]
    py = sys.executable; script = HERE.parent / "pinn_1d_bl_r1.py"; procs = []
    for cfgp in q:
        tag = Path(cfgp).stem
        if (root / "out" / tag / "metrics.json").exists():
            continue
        while len([p for p in procs if p.poll() is None]) >= n_par:
            time.sleep(10)
        c = json.loads(Path(cfgp).read_text()); c["device"] = device; Path(cfgp).write_text(json.dumps(c))
        (root / "out").mkdir(exist_ok=True); log = open(root / "out" / f"{tag}.log", "w")
        procs.append(subprocess.Popen([py, "-u", str(script)], env=dict(os.environ, BL_CONFIG=cfgp, OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    print("POOL_DONE")


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        run_pool(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "cuda")
    else:
        cv8 = json.loads(sys.argv[sys.argv.index("--cv8") + 1]) if "--cv8" in sys.argv else {}
        write(sys.argv[1], cv8)
