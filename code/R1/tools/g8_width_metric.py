"""G8 (R6-3, R2-10): is the reported 2.8-3.45x front width a property of the PINN or of the metric?

The manuscript ratio is the inverse-slope width  w_is = dS_jump / max|dS/ds|  (HSPL.front_thickness_from_profile,
thickness_grad); protocol v1 also reports the jump-relative 10-90 width w1090.  Three checks along the nine protocol
rays (15..75 deg) of the H reference:
  A. synthetic smearing: the reference ray profiles convolved with a Gaussian of known sigma (in arc length) ->
     both width measures vs the analytic 10-90 width of a smeared step (2.563 sigma, added in quadrature);
  B. sampling dependence of the reference itself: rays with 201 (protocol), 401, 801, 1601 points;
  C. predicted fields (optional checkpoints): ratios under the same samplings.
usage: python g8_width_metric.py <ref21_dir> <out.json> [--ckpts GLOB ...]
"""
import glob
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval")); sys.path.insert(0, str(HERE.parent))
import r1_eval_v1core as V1  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from r1_refs import Ref21  # noqa: E402

ANGLES = np.linspace(15, 75, 9); NS = (201, 401, 801, 1601); SIGMAS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)


def ray_xy(a, n):
    th = math.radians(a); dx, dy = math.cos(th), math.sin(th); s = min(V1.L / dx, V1.L / dy); u = np.linspace(0, 1, n)
    return u * s * dx, u * s * dy, u * s


def widths(arc, S):
    d = V1.HSPL.front_thickness_from_profile(arc, S)
    return d["thickness_1090"], d["thickness_grad"], d["dS_jump"]


def smear(arc, S, sigma):
    if sigma <= 0:
        return S
    ds = arc[1] - arc[0]; k = np.arange(-int(4 * sigma / ds) - 1, int(4 * sigma / ds) + 2) * ds
    w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    Sp = np.pad(S, (len(k) // 2, len(k) // 2), mode="edge")
    return np.convolve(Sp, w, mode="valid")


def main():
    R21 = Ref21(sys.argv[1]); out = Path(sys.argv[2]); ck = sys.argv[sys.argv.index("--ckpts") + 1:] if "--ckpts" in sys.argv else []
    targets = R21.man["targets"][1:]; res = {"A": [], "B": [], "C": []}
    ips = {t: V1.Interp(R21.snap(t)) for t in targets}
    for t in targets:                                               # A: smearing (fine ray, then sampled at n points)
        for a in ANGLES:
            lx, ly, arc = ray_xy(a, 4001); S = ips[t]("S", lx, ly)
            for n in NS:
                an = np.linspace(0, arc[-1], n); w0, g0, j0 = widths(an, np.interp(an, arc, S))
                if not (j0 >= 0.05 and np.isfinite(w0) and w0 > 0):
                    continue
                for sg in SIGMAS:
                    Ss = smear(arc, S, sg); w, g, _ = widths(an, np.interp(an, arc, Ss))
                    res["A"].append(dict(t=t, angle=a, n=n, sigma=sg, w1090_ref=w0, wis_ref=g0, w1090=w, wis=g,
                                         w1090_expected=math.sqrt(w0 ** 2 + (2.563 * sg) ** 2)))
        for a in ANGLES:                                            # B: sampling dependence of the reference
            for n in NS:
                lx, ly, arc = ray_xy(a, n); w, g, j = widths(arc, ips[t]("S", lx, ly))
                res["B"].append(dict(t=t, angle=a, n=n, w1090=w, wis=g, jump=j))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in [p for g in ck for p in sorted(glob.glob(g))]:      # C: predicted fields
        m, cfg, _ = V1.load_model(path, dev)
        for t in targets:
            for a in ANGLES:
                for n in NS:
                    lx, ly, arc = ray_xy(a, n); wr, gr, jr = widths(arc, ips[t]("S", lx, ly))
                    if not (jr >= 0.05 and np.isfinite(wr) and wr > 0):
                        continue
                    wp, gp, _ = widths(arc, V1.predict(m, cfg, lx, ly, t, dev)[1])
                    res["C"].append(dict(ckpt=Path(path).name, t=t, angle=a, n=n, w1090_ratio=wp / wr, wis_ratio=gp / gr if gr > 0 else np.nan))
        del m
    summ = {}; curve = {}
    for n in NS:
        for sg in SIGMAS:
            A = [r for r in res["A"] if r["sigma"] == sg and r["n"] == n]
            summ[f"A_n{n}_sigma{sg}"] = dict(w1090_ratio=float(np.mean([r["w1090"] / r["w1090_ref"] for r in A])),
                                             w1090_ratio_expected=float(np.mean([r["w1090_expected"] / r["w1090_ref"] for r in A])),
                                             wis_ratio=float(np.mean([r["wis"] / r["wis_ref"] for r in A])), n_rays=len(A))
        curve[n] = (np.array(SIGMAS), np.array([summ[f"A_n{n}_sigma{sg}"]["wis_ratio"] for sg in SIGMAS]))
    for n in NS:
        B = [r for r in res["B"] if r["n"] == n and r["jump"] >= 0.05]
        summ[f"B_n{n}"] = dict(ref_w1090_mean_m=float(np.nanmean([r["w1090"] for r in B])), ref_wis_mean_m=float(np.nanmean([r["wis"] for r in B])))
    for name in sorted({r["ckpt"] for r in res["C"]}):
        for n in NS:
            C = [r for r in res["C"] if r["ckpt"] == name and r["n"] == n]
            wr = float(np.nanmean([r["wis_ratio"] for r in C])); sg, rr = curve[n]
            # equivalent Gaussian smearing: sigma at which the smeared reference has the model's inverse-slope ratio
            s_eq = float(np.interp(wr, rr, sg)) if rr[0] <= wr <= rr[-1] else float("nan")
            summ[f"C_{name}_n{n}"] = dict(w1090_ratio=float(np.nanmean([r["w1090_ratio"] for r in C])), wis_ratio=wr, sigma_eq_m=s_eq)
    out.write_text(json.dumps({"summary": summ, "rows": res}, indent=1, default=float))
    for k, v in summ.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
