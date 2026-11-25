"""Two-phase closure (r1_closure) for ARCHIVED Configuration-K checkpoints (manuscript models), for R2-5 / R4-4.

Loads the archived model through the protocol-v1 evaluator (gse_eval_v2.load_model -> archived GA module), rebuilds
the archived physics: data-fitted Configuration-K EOS record stored in the checkpoint, K field, U_ref = U_in, legacy
inflow target (v_t.n = U_in), T_ref = 31545 s, data window of the K reference.
usage: python closure_archived.py <evaluator_dir> <r1_code_dir> <out.json> <ckpt> [<ckpt> ...]
"""
import json
import sys
from pathlib import Path

ev_dir, r1_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
ckpts = sys.argv[4:]
sys.path.insert(0, ev_dir); sys.path.insert(0, r1_dir); sys.path.insert(0, str(Path(r1_dir).parent / "K"))
import gse_eval_v2 as EV  # noqa: E402
import torch  # noqa: E402
import r1_closure as C  # noqa: E402
from r1_config import DEFAULTS, deep_merge  # noqa: E402
from r1_fields import load_permeability  # noqa: E402
from r1_physics import R1Physics  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
case = deep_merge(DEFAULTS["case"], {"permeability": {"kind": "grid_npz", "path": EV.CASES["K"]["perm"]}})
phys = deep_merge(DEFAULTS["physics"], {"inj_flux_convention": "legacy"})
T_REF, T_HI = 31544.99609375, 30986.943359375
results = []
for ck in ckpts:
    m, cfg, ckcfg = EV.load_model(ck, dev)
    rec = ckcfg["eos_record"]
    import eos_k  # noqa: E402
    eos, rho_ref = eos_k.torch_eos_from_record(rec, dtype=torch.float64, device=dev,
                                               expected_dataset_sha256=rec.get("reference_dataset_sha256"))
    perm, _ = load_permeability(case["permeability"])
    ph = R1Physics(case, phys, eos=eos, rho_c_ref=rho_ref, perm=perm.to(dev), u_ref=5.4e-5, t_ref=T_REF)
    conf = {"physical_parameters": {"T_ref": T_REF, "physics_t_window_tilde": [0.0, T_HI / T_REF]}}
    rep, _ = C.closure(m, conf, ph, [7746.94, 15506.94, 23226.94, 30986.94], 512, 241, 256, 512, dev)
    results.append({"ckpt": ck, "report": rep})
    print(Path(ck).parent.name, Path(ck).name)
    for r in rep:
        print(f"  t={r['t_s']:9.1f}s  closureC/inj={r['closure_c_rel_injected']:+.4f}  inflow/target(legacy 1.0)={r['inflow_total_over_target']:.4f}"
              f"  leak/in={r['leak_rel_inflow']:+.4f}", flush=True)
Path(out).write_text(json.dumps(results, indent=1))
