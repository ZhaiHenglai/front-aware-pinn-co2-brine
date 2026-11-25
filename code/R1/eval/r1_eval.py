#!/usr/bin/env python3
"""GSE R1 evaluator v2.1: protocol-v1 metrics (unchanged) + the v2.1 additions (r1_metrics21) for R1 checkpoints,
archived checkpoints and the I0 interpolation baseline.

usage: r1_eval.py --case H|K|<name> --ref21 DIR --out DIR --tag TAG [--ckpts GLOB [GLOB ...]] [--i0 RUN_JSON ...]
                  [--perm-ref PATH|none] [--targets-s a,b,...] [--bt-v1-from S] [--skip v1,regions,...] [--limit N]
Outputs <out>/eval21_<tag>_{rows,summary,regions,early,velocity,closure,localbal}.csv and _manifest.json.
H and K use the protocol-v1 targets, permeability (K: archived 128^2 field, linear in K) and breakthrough window
(t >= 24000 s); other cases take targets at 0/25/50/75/100 % of the reference time span from the reference manifest,
the reference ln K field (bilinear in ln K, as IC-FERST) and a window from 77.5 % of the span.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import r1_eval_v1core as V1  # noqa: E402  (imports matplotlib before torch)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import r1_metrics21 as M  # noqa: E402
from r1_refs import Ref21  # noqa: E402

REPO = HERE.parents[2]
CASE_TABLE = {
    "H": dict(targets=[0.0, 7727.477271, 15491.788695, 23241.788695, 30982.812829], perm=None, bt_v1_from=24000.0),
    "K": dict(targets=[0.0, 7746.94384765625, 15506.9443359375, 23226.943359375, 30986.943359375],
              perm=str(REPO / "code" / "K" / "permeability" / "K_field_unique_grid.npz"), bt_v1_from=24000.0, archived_k=True),
}
ALL = ("v1", "regions", "early", "bt21", "sigma", "velocity", "closure", "localbal")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def kfun_from_spec(spec_path, dev):
    """Reference permeability: archived npz (protocol v1: linear in K) or a ln K binary/npz via r1_fields."""
    if spec_path in (None, "", "none"):
        return V1.perm_fn_npz(None), "constant 1e-14"
    if spec_path.endswith(".npz"):
        return V1.perm_fn_npz(spec_path), spec_path
    from r1_fields import load_permeability
    n = int(round(math.sqrt(os.path.getsize(spec_path) / 8)))
    perm, _ = load_permeability({"kind": "grid_lnk_bin", "path": spec_path, "n": n})
    return (lambda x, y: perm(torch.tensor(np.ravel(x) / V1.L).view(-1, 1), torch.tensor(np.ravel(y) / V1.L).view(-1, 1)).numpy().ravel()), spec_path


def physics_for(conf, dev, archived_k_npz=None, ckcfg=None):
    """R1Physics matching the model: R1/I0 from their resolved configuration; archived K as closure_archived."""
    from r1_config import DEFAULTS, deep_merge
    from r1_physics import R1Physics
    from r1_fields import load_permeability
    if conf is not None and conf.get("r1"):
        import eos_r1
        import r1_closure as C
        cfg = conf["r1"]; rec = conf["records"]["eos_record"]
        if cfg["physics"].get("eos") == "legacy_k_fit":  # A6 legacy bridge: data-fitted Configuration-K EOS stored in the checkpoint (2026-11-21)
            sys.path.insert(0, str(REPO / "code" / "K"))
            from eos_k import torch_eos_from_record
            eos, rho_ref = torch_eos_from_record(rec, dtype=torch.float64, device=dev, expected_dataset_sha256=rec["reference_dataset_sha256"])
        else:
            eos, rho_ref = eos_r1.torch_module(rec, torch.float64, dev)
        perm, _ = load_permeability(C._resolve_perm_spec(cfg["case"]["permeability"], os.environ.get("PINN_R1_DATA_ROOT")))
        pp = conf["physical_parameters"]
        return R1Physics(cfg["case"], cfg["physics"], eos=eos, rho_c_ref=rho_ref, perm=perm.to(dev), u_ref=pp["U_ref"], t_ref=pp["T_ref"]), conf
    if archived_k_npz and ckcfg and ckcfg.get("eos_record"):
        sys.path.insert(0, str(REPO / "code" / "K"))
        import eos_k
        rec = ckcfg["eos_record"]
        eos, rho_ref = eos_k.torch_eos_from_record(rec, dtype=torch.float64, device=dev, expected_dataset_sha256=rec.get("reference_dataset_sha256"))
        case = deep_merge(DEFAULTS["case"], {"permeability": {"kind": "grid_npz", "path": archived_k_npz}})
        phys = deep_merge(DEFAULTS["physics"], {"inj_flux_convention": "legacy"})
        perm, _ = load_permeability(case["permeability"])
        T_REF, T_HI = 31544.99609375, 30986.943359375
        ph = R1Physics(case, phys, eos=eos, rho_c_ref=rho_ref, perm=perm.to(dev), u_ref=5.4e-5, t_ref=T_REF)
        return ph, {"physical_parameters": {"T_ref": T_REF, "physics_t_window_tilde": [0.0, T_HI / T_REF],
                                            "fv_dt_tilde": float(DEFAULTS["case"]["fv_dt_tilde"])}, "archived": True}
    return None, None


def write_csv(path, data):
    if not data:
        return
    keys = list(dict.fromkeys(k for d in data for k in d))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True); ap.add_argument("--ref21", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--i0", nargs="*", default=[])
    ap.add_argument("--perm-ref", default=None); ap.add_argument("--targets-s", default=""); ap.add_argument("--bt-v1-from", type=float, default=None)
    ap.add_argument("--skip", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="auto")
    ap.add_argument("--localbal-m", type=int, default=32)
    a = ap.parse_args()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    skip = {s for s in a.skip.split(",") if s}; on = lambda k: k not in skip  # noqa: E731
    os.makedirs(a.out, exist_ok=True); T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    R21 = Ref21(a.ref21); CT = CASE_TABLE.get(a.case, {})
    targets = [float(v) for v in a.targets_s.split(",")] if a.targets_s else CT.get("targets", R21.man["targets"])
    perm_spec = a.perm_ref if a.perm_ref is not None else CT.get("perm")
    kfun_ref, perm_desc = kfun_from_spec(perm_spec, dev)
    bt_from = a.bt_v1_from if a.bt_v1_from is not None else CT.get("bt_v1_from", R21.t_lo + 0.775 * (R21.t_hi - R21.t_lo))
    REF = V1.ref_prepare(a.case, targets, R21.snap_index(), kfun_ref, R21.ring_source, bt_from, log=log)
    hold_times = sorted({t for vs in R21.man["holdout"].values() for t in vs} | set(REF["tsel"]))
    RP = M.prepare_regions(R21, REF, hold_times) if on("regions") else None
    EP = M.prepare_early(R21) if on("early") else None
    BP = M.prepare_bt21(R21) if on("bt21") else None
    SP = M.prepare_sigma(REF) if on("sigma") else None
    log(f"[{a.case}] v2.1 reference ready: region times {len(hold_times)}, early {len(EP['times']) if EP else 0} (q_ref="
        f"{EP['q_ref_m2_s'] if EP else float('nan'):.3e} m2/s), bt21 window {len(BP['times']) if BP else 0} levels, "
        f"t_bt21_ref={BP['t_bt_ref'] if BP else float('nan'):.1f} ({BP['state_ref'] if BP else '-'}) {time.time() - T0:.0f}s")
    models = []
    for g in a.ckpts:
        models += [("ckpt", p) for p in sorted(glob.glob(g))]
    models += [("i0", p) for p in a.i0]
    if a.limit:
        models = models[:a.limit]
    OUT = {k: [] for k in ("rows", "summary", "regions", "early", "velocity", "closure", "localbal")}
    man = dict(schema="gse-r1-eval-v2.1", case=a.case, args=vars(a), ref21=str(Path(a.ref21).resolve()),
               ref21_manifest_sha256=sha(Path(a.ref21) / "manifest.json"), perm_ref=perm_desc, targets=REF["tsel"],
               bt_v1_from_s=bt_from, evaluator_sha256={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
               archived_eval_dir=V1.ARCH_EVAL, device=str(dev), models=[])
    for i, (kind, path) in enumerate(models):
        t1 = time.time()
        if kind == "ckpt":
            m, cfg, ckcfg = V1.load_model(path, dev); conf = ckcfg.get("r1_conf") if isinstance(ckcfg, dict) else None
            name, run_dir = os.path.basename(path), os.path.basename(os.path.dirname(path))
            ph, pconf = physics_for(conf, dev, perm_spec if CT.get("archived_k") and conf is None else None, ckcfg)
            minfo = dict(kind="ckpt", path=str(path), sha256=sha(path))
        else:
            from r1_i0 import build_i0
            m, cfg, conf, ph, info = build_i0(path, dev, log=log); ckcfg = {"eos_record": conf["records"]["eos_record"]}
            run_dir = os.path.basename(os.path.dirname(os.path.abspath(path))); name = f"I0_{run_dir}"; pconf = conf
            minfo = dict(kind="i0", run_config=str(path), **info)
        hoc = (conf or {}).get("r1", {}).get("holdout", {"mode": "none"}) if conf else {"mode": "none"}
        trange = ((conf or {}).get("records") or {}).get("time_range_s")
        if trange and (abs(trange[0] - R21.t_lo) > 1e-3 or abs(trange[1] - R21.t_hi) > 1e-3):
            log(f"WARNING {name}: training time range {trange} differs from the reference range [{R21.t_lo}, {R21.t_hi}]")
        minfo.update(name=name, run_dir=run_dir, holdout_mode=hoc.get("mode"), role=cfg.get("role"), seed=cfg.get("seed"))
        man["models"].append(minfo)
        if on("v1"):
            rows, summ = V1.eval_v1(m, cfg, ckcfg, path, REF, dev, name=name, run_dir=run_dir)
        else:
            rows, summ = [], dict(case=a.case, ckpt=name, run_dir=run_dir)
        summ.update(kind=kind, role=cfg.get("role"), seed=cfg.get("seed"), holdout_mode=hoc.get("mode"),
                    label_budget=hoc.get("label_budget"))
        if RP is not None:
            rr = M.eval_regions(m, cfg, dev, RP, hoc, R21.t_lo, R21.t_hi, name); OUT["regions"] += rr; summ.update(M.summarize_regions(rr))
        if EP is not None:
            re_, se = M.eval_early(m, cfg, dev, EP, name); OUT["early"] += re_; summ.update(se)
        if BP is not None:
            summ.update(M.eval_bt21(m, cfg, dev, BP))
        if SP is not None:
            summ.update(M.eval_sigma(m, cfg, dev, SP, name))
        if on("velocity"):
            if ph is not None:
                kp = (lambda x, y, ph=ph: ph.perm(torch.tensor(np.ravel(x) / ph.L, device=dev).view(-1, 1),
                                                  torch.tensor(np.ravel(y) / ph.L, device=dev).view(-1, 1)).detach().cpu().numpy().ravel())
            else:
                kp = kfun_ref
            pc = ((conf or {}).get("r1", {}).get("case", {}) or {}).get("capillary") if conf else None
            rv = M.eval_velocity(m, cfg, dev, REF, kfun_ref, kp, pc, name); OUT["velocity"] += rv
            for k in ("ut_rel_l2", "uc_rel_l2", "ut_angle_deg", "ut_ratio_brine", "ut_ratio_plume", "gradp_rel_l2_s", "ut_rel_l2_s"):
                summ["vel_" + k] = float(np.nanmean([r[k] for r in rv]))
        if ph is not None and on("closure"):
            case_cfg = (conf or {}).get("r1", {}).get("case", {}) if conf and conf.get("r1") else {}
            u_in = float(case_cfg.get("u_in_m_s", V1.U_IN)); s_inj = float((case_cfg.get("fluid") or {}).get("s_inj", 0.8))
            RPROD = M.reference_production(R21, u_in, s_inj)
            t_bt = BP["t_bt_ref"] if BP else REF["bt_ref"]
            rc, sc = M.eval_closure(m, pconf, ph, dev, REF["tsel"][1:], RPROD, name, t_bt_ref=t_bt); OUT["closure"] += rc; summ.update(sc)
        if ph is not None and on("localbal"):
            rl, sl = M.eval_localbal(m, pconf, ph, dev, REF, name); OUT["localbal"] += rl; summ.update(sl)
        summ["eval_s"] = time.time() - t1
        OUT["rows"] += rows; OUT["summary"].append(summ)
        for k, v in OUT.items():
            write_csv(os.path.join(a.out, f"eval21_{a.tag}_{k}.csv"), v)
        man["elapsed_s"] = time.time() - T0
        Path(a.out, f"eval21_{a.tag}_manifest.json").write_text(json.dumps(man, indent=1, default=str))
        log(f"[{a.case}] {i + 1}/{len(models)} {name[:60]:60s} chamfer={summ.get('chamfer_cond_v1', float('nan')):.4f} "
            f"FP0_A={summ.get('FP0_A_false_m2', float('nan')):.3f} E_bt21={summ.get('E_bt21', float('nan')):.0f}({summ.get('E_bt21_kind', '-')}) "
            f"closC={summ.get('closure_c_rel_last', float('nan')):+.3f} LB64={summ.get('LB_med_abs_rc_h64', float('nan')):.3f} "
            f"test_band={summ.get('reg_test_RMSE_S_band', float('nan')):.4f} {time.time() - t1:.0f}s")
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log(f"DONE {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
