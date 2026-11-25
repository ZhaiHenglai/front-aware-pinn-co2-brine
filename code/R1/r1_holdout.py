"""Label partitions for the GSE R1 runs (change C7); shared by the trainer and the evaluator.

Every partition is a deterministic function of the physical coordinates (x, y in m, t in s) and the spec, so the
evaluator can rebuild it on any point set.  Codes: 0 = train, 1 = validation, 2 = test, 3 = unused (outside a label
budget).  Modes:
  none             all rows train
  random_fraction  legacy row-wise random test fraction (row-order dependent; kept only for legacy comparisons)
  time_interleaved legacy "time_holdout": every hold_every-th time level from hold_start is test
  block_time       test = fixed spatial blocks (all times) U an internal contiguous time window (all space);
                   validation = disjoint blocks/window; train = complement            (main confirmatory design)
  future_time      first 70 % of the time span train, next 10 % validation, last 20 % test   (R6-1)
A label budget (unique space-time labels, nested across budgets for the same budget_seed, stratified over time
levels) can be applied on top of the train partition.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

TRAIN, VAL, TEST, UNUSED = 0, 1, 2, 3
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _mix64(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        a ^= a >> np.uint64(30); a *= _M1
        a ^= a >> np.uint64(27); a *= _M2
        a ^= a >> np.uint64(31)
    return a


def point_keys(x_m, y_m, t_s) -> np.ndarray:
    """Integer keys of (x, y, t) quantised to 1 um and 1 ms (exact duplicates share a key)."""
    q = [np.round(np.asarray(v, np.float64) * s).astype(np.int64).view(np.uint64)
         for v, s in ((x_m, 1e6), (y_m, 1e6), (t_s, 1e3))]
    with np.errstate(over="ignore"):
        return _mix64(q[0] ^ _mix64(q[1] + np.uint64(0x9E3779B97F4A7C15)) ^ _mix64(q[2] + np.uint64(0x632BE59BD9B4E019)))


def time_level_ids(t_s, time_unique_s) -> np.ndarray:
    t = np.asarray(t_s, np.float64).reshape(-1)
    tu = np.unique(np.asarray(time_unique_s, np.float64).reshape(-1))
    pos = np.clip(np.searchsorted(tu, t), 0, tu.size - 1)
    prev = np.clip(pos - 1, 0, tu.size - 1)
    return np.where(np.abs(t - tu[prev]) < np.abs(t - tu[pos]), prev, pos).astype(np.int64)


def _in_blocks(x, y, blocks) -> np.ndarray:
    m = np.zeros(x.shape, bool)
    for x0, x1, y0, y1 in (blocks or []):
        m |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    return m


FRAC_TOL = 1.0e-6   # absorbs float32 rounding of the time levels; levels are >= 1e-3 apart in fraction


def _frac(t, t_lo, span):
    return (np.asarray(t, np.float64) - t_lo) / span


def _in_window(t, t_lo, span, frac) -> np.ndarray:
    if not frac:
        return np.zeros(np.shape(t), bool)
    f = _frac(t, t_lo, span)
    return (f >= float(frac[0]) - FRAC_TOL) & (f <= float(frac[1]) + FRAC_TOL)


def region_masks(x_m, y_m, t_s, time_unique_s, spec: Mapping[str, Any]) -> dict:
    """Geometric membership used by both the partition and the evaluator's region-wise reporting."""
    x = np.asarray(x_m, np.float64).reshape(-1); y = np.asarray(y_m, np.float64).reshape(-1)
    t = np.asarray(t_s, np.float64).reshape(-1)
    tu = np.asarray(time_unique_s, np.float64)
    t_lo, t_hi = float(tu.min()), float(tu.max()); span = t_hi - t_lo
    return dict(test_space=_in_blocks(x, y, spec.get("test_blocks_m")), val_space=_in_blocks(x, y, spec.get("val_blocks_m")),
                test_time=_in_window(t, t_lo, span, spec.get("test_window_frac")),
                val_time=_in_window(t, t_lo, span, spec.get("val_window_frac")), t_lo=t_lo, t_hi=t_hi, span=span)


def physics_time_window(spec: Mapping[str, Any], t_lo: float, t_hi: float) -> tuple[float, float]:
    """Time window for collocation (PDE/FV/BC/IC/RAR).  Only the strict forecast removes the test window."""
    if spec.get("mode") == "future_time" and spec.get("physics_window") == "exclude_test":
        return t_lo, t_lo + (float(spec["future_fracs"][1]) + FRAC_TOL) * (t_hi - t_lo)
    if spec.get("physics_window") == "exclude_test":
        raise ValueError("physics_window=exclude_test is defined for future_time only")
    return t_lo, t_hi


def partition(x_m, y_m, t_s, time_unique_s, spec: Mapping[str, Any]) -> np.ndarray:
    x = np.asarray(x_m, np.float64).reshape(-1); n = x.size
    t = np.asarray(t_s, np.float64).reshape(-1)
    mode = str(spec.get("mode", "none")).lower()
    part = np.full(n, TRAIN, np.int8)
    if mode == "none":
        pass
    elif mode == "random_fraction":
        part[np.random.default_rng(int(spec.get("seed", 0))).random(n) < float(spec.get("fraction", 0.2))] = TEST
    elif mode == "time_interleaved":
        tid = time_level_ids(t, time_unique_s); nt = int(np.unique(np.asarray(time_unique_s)).size)
        held = np.arange(int(spec.get("hold_start", 2)), nt, max(1, int(spec.get("hold_every", 5))))
        part[np.isin(tid, held)] = TEST
    elif mode == "block_time":
        r = region_masks(x, y_m, t, time_unique_s, spec)
        test = r["test_space"] | r["test_time"]
        part[test] = TEST
        part[~test & (r["val_space"] | r["val_time"])] = VAL
    elif mode == "future_time":
        tu = np.asarray(time_unique_s, np.float64); t_lo = float(tu.min()); span = float(tu.max()) - t_lo
        f_tr, f_va = (float(v) for v in spec["future_fracs"])
        f = _frac(t, t_lo, span)
        part[f > f_tr + FRAC_TOL] = VAL
        part[f > f_va + FRAC_TOL] = TEST
    else:
        raise ValueError(f"unknown holdout mode {mode!r}")
    budget = spec.get("label_budget")
    if budget is not None:
        part = apply_label_budget(part, x, y_m, t, time_unique_s, int(budget), int(spec.get("budget_seed", 0)))
    return part


def apply_label_budget(part, x_m, y_m, t_s, time_unique_s, budget: int, seed: int, exclude_t0: bool = True) -> np.ndarray:
    """Keep `budget` unique (x, y, t) labels of the train partition, stratified over time levels, nested in budget."""
    part = part.copy()
    keys = point_keys(x_m, y_m, t_s)
    tid = time_level_ids(t_s, time_unique_s)
    train = part == TRAIN
    if exclude_t0:
        train &= tid != tid.min()
    rank = _mix64(keys ^ np.uint64((seed * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFFFFFFFFFF))
    levels = np.unique(tid[train])
    if levels.size == 0:
        raise ValueError("label budget: empty train partition")
    lev_order = levels[np.argsort(_mix64(levels.astype(np.uint64) + np.uint64(seed + 1)), kind="stable")]
    base, extra = divmod(int(budget), int(levels.size))
    quota = {int(l): base + (1 if i < extra else 0) for i, l in enumerate(lev_order)}
    keep_keys = []
    idx_train = np.nonzero(train)[0]
    order = np.lexsort((rank[idx_train], tid[idx_train]))
    idx_sorted = idx_train[order]
    tid_sorted = tid[idx_sorted]
    starts = np.searchsorted(tid_sorted, levels, side="left"); ends = np.searchsorted(tid_sorted, levels, side="right")
    for lev, a, b in zip(levels, starts, ends):
        q = quota[int(lev)]
        if q <= 0:
            continue
        uk, first = np.unique(keys[idx_sorted[a:b]], return_index=True)   # unique keys of this level, by rank order
        chosen = uk[np.argsort(first, kind="stable")][:q]
        keep_keys.append(chosen)
    keep = np.isin(keys, np.concatenate(keep_keys)) & (part == TRAIN)
    part[(part == TRAIN) & ~keep] = UNUSED
    return part


def partition_sha256(part: np.ndarray) -> str:
    h = hashlib.sha256(); h.update(np.asarray(part, np.int8).tobytes()); h.update(str(part.size).encode())
    return h.hexdigest()


def partition_report(part, x_m, y_m, t_s, time_unique_s) -> dict:
    keys = point_keys(x_m, y_m, t_s); tid = time_level_ids(t_s, time_unique_s)
    xy = point_keys(x_m, y_m, np.zeros_like(np.asarray(t_s, np.float64)))
    out = {"rows_total": int(part.size), "unique_space_time_total": int(np.unique(keys).size)}
    for code, name in ((TRAIN, "train"), (VAL, "val"), (TEST, "test"), (UNUSED, "unused")):
        m = part == code
        out[name] = {"rows": int(m.sum()), "unique_space_time": int(np.unique(keys[m]).size),
                     "unique_xy": int(np.unique(xy[m]).size), "time_levels": int(np.unique(tid[m]).size)}
    return out
