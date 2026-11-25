"""Minimal example for GEOEN46919 (revision R1): recompute the principal H comparison of Table 7 from released checkpoints.

Evaluates the confirmatory roles N2 (strong form) and N4 (strong form + local FV penalty), eight seeds each, on the held-out
regions of case H with the released evaluator, and prints the seed-paired change of the held-out front-band RMSE.
Expected output (revised manuscript, Tables 6 and 7): N2 0.0343, N4 0.0361, N4 - N2 = +0.0018, higher in 8 of 8 seeds.

usage:
  python examples/reproduce_H_N2_vs_N4.py --ref21 <ref21_H directory> --ckpt-root <directory holding B1_H_N2_s*/ and B1_H_N4_s*/>
                                          --out <output directory> [--device cpu|cuda] [--full]
Run from the code root (the directory that contains code/R1 and code/H). Without --full, only the held-out region metrics
are computed (other diagnostics are skipped), which is enough for this comparison.
"""
import argparse, csv, glob, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.normpath(os.path.join(HERE, '..', 'code', 'R1', 'eval', 'r1_eval.py'))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref21', required=True); ap.add_argument('--ckpt-root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--full', action='store_true')
    a = ap.parse_args()
    ck = [os.path.join(a.ckpt_root, f'B1_H_{r}_s*', 'model_*final.pt') for r in ('N2', 'N4')]
    n = sum(len(glob.glob(g)) for g in ck)
    if n == 0:
        sys.exit(f'no checkpoints found under {a.ckpt_root}')
    cmd = [sys.executable, EVAL, '--device', a.device, '--case', 'H', '--ref21', a.ref21, '--out', a.out, '--tag', 'example', '--ckpts'] + ck
    if not a.full:
        cmd += ['--skip', 'early,bt21,velocity,closure,localbal']
    print('evaluating', n, 'checkpoints:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    rows = list(csv.DictReader(open(os.path.join(a.out, 'eval21_example_summary.csv'))))
    val = {}
    for r in rows:
        m = re.search(r'B1_H_(N[24])_s(\d+)', r.get('run_dir', ''))
        if m:
            val[(m.group(1), int(m.group(2)))] = float(r['reg_test_RMSE_S_band'])
    seeds = sorted({s for (_, s) in val if ('N2', s) in val and ('N4', s) in val})
    for role in ('N2', 'N4'):
        v = [val[(role, s)] for s in seeds]
        print(f'{role}: held-out front-band RMSE {sum(v) / len(v):.4f} (n={len(v)})')
    d = [val[('N4', s)] - val[('N2', s)] for s in seeds]; k = len(d); mu = sum(d) / k
    sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (k - 1)) if k > 1 else float('nan'); h = T975.get(k - 1, 1.96) * sd / math.sqrt(k)
    print(f'N4 - N2: {mu:+.4f}  95% CI [{mu - h:+.4f}, {mu + h:+.4f}]  N4 higher in {sum(x > 0 for x in d)}/{k} seeds  (seeds {seeds})')


if __name__ == '__main__':
    main()
