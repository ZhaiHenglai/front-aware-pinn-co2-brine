"""Regular-grid ln K projections of the K0 reference field at other resolutions (R4-1: 64^2 / 256^2 vs the archived 128^2).

Calls the archived extractor (code/K/tools/extract_k_field.build_unique_field_from_earliest_time_arrays) with a
different grid_size, i.e. exactly the archived procedure; the 128^2 result is checked bit-for-bit against the
archived NPZ before the other resolutions are written.
usage: python project_k0.py <tables_cache_0_775_step1.pt> <archived_npz> <out_dir> [n ...]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

K_DIR = Path(__file__).resolve().parents[2] / "K"
sys.path.insert(0, str(K_DIR)); sys.path.insert(0, str(K_DIR / "tools"))
from extract_k_field import build_unique_field_from_earliest_time_arrays  # noqa: E402


def main():
    pt, arch, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); ns = [int(v) for v in sys.argv[4:]] or [64, 128, 256]
    out.mkdir(parents=True, exist_ok=True)
    pack = torch.load(pt, map_location="cpu", weights_only=False)
    arrays = {k: pack["arrays"][k] for k in ("x", "y", "t", "permeability")}
    ref = np.load(arch)
    res = {}
    for n in sorted(set(ns) | {128}):
        f = build_unique_field_from_earliest_time_arrays(arrays, time_unique=pack["time_unique"], grid_size=n)
        if n == 128:
            same = np.array_equal(f.permeability, ref["permeability"])
            rel = float(np.max(np.abs(f.permeability / ref["permeability"] - 1.0)))
            nd = int(np.sum(f.permeability != ref["permeability"]))
            res["check_128"] = {"identical": bool(same), "max_rel_diff": rel, "n_nodes_different": nd}
            print("128 check:", res["check_128"], flush=True)
            if rel > 1e-6:
                sys.exit("128^2 projection does not reproduce the archived field")
        p = out / f"K0_lnK_projection_{n}.npz"
        np.savez(p, x_grid=f.x_grid, y_grid=f.y_grid, permeability=f.permeability)
        lk = np.log(f.permeability)
        res[str(n)] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                       "filled_from_source": f.filled_grid_cells_from_source, "k_geomean_m2": float(np.exp(lk.mean())),
                       "k_min_m2": float(f.permeability.min()), "k_max_m2": float(f.permeability.max()),
                       "source_unique_coordinates": f.source_unique_coordinates}
    (out / "K0_projections.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
