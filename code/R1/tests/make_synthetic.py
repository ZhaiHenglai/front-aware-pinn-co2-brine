"""Small synthetic dataset in the trainer's .pt format (for CPU unit tests only; not physical data)."""
import sys
from pathlib import Path

import numpy as np
import torch


def make(path, n_xy=1500, n_t=41, t_max=31544.99609375, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_xy:
        x, y = rng.uniform(0, 5, 2)
        if x * x + y * y >= 0.25 and (x - 5) ** 2 + (y - 5) ** 2 >= 0.25:
            pts.append((x, y))
    xy = np.asarray(pts)
    xy = np.vstack([xy, xy[:50]])                     # exact duplicate coordinates, as in the DG exports
    times = np.linspace(0.0, t_max, n_t)
    rows = []
    for t in times:
        r = np.hypot(xy[:, 0], xy[:, 1]); rf = 0.5 + 4.0 * (t / t_max) ** 0.5
        S = 0.8 / (1.0 + np.exp((r - rf) / 0.08)) * (t > 0)
        p = 10.0e6 + 0.6e6 * np.log(np.hypot(xy[:, 0] - 5, xy[:, 1] - 5) / 0.5 + 1e-9) / np.log(7.07 / 0.5)
        rows.append(np.column_stack([xy, np.full(len(xy), t), p, S]))
    a = np.vstack(rows).astype(np.float32)
    arrays = {k: torch.from_numpy(a[:, i].copy()) for i, k in enumerate(["x", "y", "t", "p", "Sco2"])}
    n = a.shape[0]
    arrays.update(rho_c=torch.full((n,), 170.0), rho_w=torch.full((n,), 1027.61), mu_w=torch.full((n,), 2.5e-4),
                  mu_c=torch.full((n,), 2.25e-5))
    torch.save({"arrays": arrays, "N": n, "time_unique": times.astype(np.float32), "file_id_to_name": None}, path)
    return n


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    print(make(out))
