"""Permeability fields for the GSE R1 cases (change C8).

kinds
  constant      K(x, y) = k_m2
  grid_npz      regular endpoint grid (x_grid, y_grid, permeability) as in Configuration K
  grid_lnk_bin  GSE GRF fields: little-endian float64 ln(K/k_g), shape (n, n), index j*n+i at x_i = i*L/(n-1)
                (exactly what the IC-FERST mpml interpolates bilinearly)
Optional projection to a coarser n x n endpoint grid (R4-1): rint_mean (nearest coarse node, mean of ln K - the
Configuration K procedure) or bilinear_sample.  K(x, y) is always exp(bilinear(ln K)).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn


def file_sha256(path, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class ConstantPermeability(nn.Module):
    def __init__(self, k_m2: float):
        super().__init__()
        self.k = float(k_m2)

    def forward(self, x_t, y_t):
        return torch.full_like(x_t, self.k)


class GridPermeability(nn.Module):
    """exp(bilinear interpolation of ln K) on a regular endpoint grid over the nondimensional unit square."""

    def __init__(self, log_k: np.ndarray):
        super().__init__()
        log_k = np.asarray(log_k, np.float64)
        if log_k.ndim != 2 or not np.isfinite(log_k).all():
            raise ValueError("log K grid must be a finite 2-D array")
        self.ny, self.nx = log_k.shape
        self.register_buffer("log_k_flat", torch.from_numpy(log_k.reshape(-1).copy()))

    def forward(self, x_t, y_t):
        shape = x_t.shape
        xq = x_t.reshape(-1).clamp(0.0, 1.0) * (self.nx - 1)
        yq = y_t.reshape(-1).clamp(0.0, 1.0) * (self.ny - 1)
        i0 = xq.detach().floor().clamp(0, self.nx - 2).to(torch.long)
        j0 = yq.detach().floor().clamp(0, self.ny - 2).to(torch.long)
        tx = xq - i0.to(xq.dtype); ty = yq - j0.to(yq.dtype)
        v = self.log_k_flat.to(device=x_t.device, dtype=x_t.dtype)
        b0 = j0 * self.nx; b1 = (j0 + 1) * self.nx
        lk = (v[b0 + i0] * (1 - tx) * (1 - ty) + v[b0 + i0 + 1] * tx * (1 - ty)
              + v[b1 + i0] * (1 - tx) * ty + v[b1 + i0 + 1] * tx * ty)
        return torch.exp(lk).reshape(shape)


def bilinear_numpy(log_k: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    ny, nx = log_k.shape
    xq = np.clip(xs, 0, 1) * (nx - 1); yq = np.clip(ys, 0, 1) * (ny - 1)
    i0 = np.clip(np.floor(xq).astype(int), 0, nx - 2); j0 = np.clip(np.floor(yq).astype(int), 0, ny - 2)
    tx = xq - i0; ty = yq - j0
    return (log_k[j0, i0] * (1 - tx) * (1 - ty) + log_k[j0, i0 + 1] * tx * (1 - ty)
            + log_k[j0 + 1, i0] * (1 - tx) * ty + log_k[j0 + 1, i0 + 1] * tx * ty)


def project_log_k(log_k: np.ndarray, n: int, method: str) -> np.ndarray:
    ny0, nx0 = log_k.shape
    if method == "bilinear_sample":
        g = np.linspace(0.0, 1.0, n)
        X, Y = np.meshgrid(g, g)
        return bilinear_numpy(log_k, X.ravel(), Y.ravel()).reshape(n, n)
    if method == "rint_mean":
        ix = np.rint(np.linspace(0.0, 1.0, nx0) * (n - 1)).astype(int)
        iy = np.rint(np.linspace(0.0, 1.0, ny0) * (n - 1)).astype(int)
        IX, IY = np.meshgrid(ix, iy)
        flat = IY.ravel() * n + IX.ravel()
        s = np.bincount(flat, weights=log_k.ravel(), minlength=n * n); c = np.bincount(flat, minlength=n * n)
        if (c == 0).any():
            raise ValueError("rint_mean projection left empty coarse nodes (target finer than source?)")
        return (s / c).reshape(n, n)
    raise ValueError(f"unknown projection method {method!r}")


def load_permeability(spec: Mapping[str, Any], base_dir: Path | None = None):
    """Return (module, report).  The report carries the provenance recorded in every checkpoint."""
    kind = spec["kind"]
    if kind == "constant":
        k = float(spec["k_m2"])
        return ConstantPermeability(k), {"kind": kind, "k_m2": k, "k_min_m2": k, "k_max_m2": k, "k_geomean_m2": k}
    path = Path(spec["path"])
    if not path.is_absolute() and base_dir is not None and not path.exists():
        path = base_dir / path
    sha = file_sha256(path)
    if spec.get("sha256") and spec["sha256"] != sha:
        raise ValueError(f"permeability file SHA-256 mismatch for {path}: {sha} != {spec['sha256']}")
    if kind == "grid_npz":
        with np.load(path, allow_pickle=False) as pack:
            log_k = np.log(np.asarray(pack["permeability"], np.float64))
    elif kind == "grid_lnk_bin":
        n = int(spec["n"])
        raw = np.fromfile(path, dtype="<f8")
        if raw.size != n * n:
            raise ValueError(f"{path}: expected {n * n} float64 values, found {raw.size}")
        log_k = raw.reshape(n, n) + np.log(float(spec.get("k_g_m2", 1.0e-14)))
    else:
        raise ValueError(f"unknown permeability kind {kind!r}")
    report = {"kind": kind, "path": str(path), "sha256": sha, "native_shape": list(log_k.shape)}
    native = log_k
    if spec.get("project_to"):
        n_c = int(spec["project_to"]); method = spec.get("project_method", "rint_mean")
        log_k = project_log_k(native, n_c, method)
        g0 = np.linspace(0.0, 1.0, native.shape[1]); X0, Y0 = np.meshgrid(g0, np.linspace(0.0, 1.0, native.shape[0]))
        diff = bilinear_numpy(log_k, X0.ravel(), Y0.ravel()) - native.ravel()
        report.update(project_to=n_c, project_method=method, projection_rms_dlnk=float(np.sqrt(np.mean(diff ** 2))),
                      projection_max_abs_dlnk=float(np.max(np.abs(diff))))
    k = np.exp(log_k)
    report.update(shape=list(log_k.shape), k_min_m2=float(k.min()), k_max_m2=float(k.max()),
                  k_geomean_m2=float(np.exp(log_k.mean())), grid_sha256=hashlib.sha256(log_k.tobytes()).hexdigest())
    return GridPermeability(log_k), report
