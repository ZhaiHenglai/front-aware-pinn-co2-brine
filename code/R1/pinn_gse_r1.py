"""GSE R1 trainer: front-aware PINN for CO2-brine displacement (revision code, derived from code/K).

One run = one JSON configuration (env PINN_R1_CONFIG; see r1_config.py).  Changes relative to the archived
Configuration H/K trainer, each switchable for attribution experiments:
  C1  injection flux target v_t.n = S_inj U_in / U_ref (IC-FERST realised inflow; legacy: U_in / U_ref)
  C2  CO2 EOS = CoolProp at 400 K (sealed Chebyshev record on 6-18 MPa, C1 linear extension; no clamp)
  C3  pressure remedies: output affine from training labels (P1), variance-normalised pressure loss (P1),
      hard outlet Dirichlet (P3), optional relaxed pressure IC / t0 pressure labels (P3), near-well sampling (P4)
  C4  injection-BC delay multiplier, hard saturation IC, early-time collocation densification
  C5  role switches (strong form, FV, data, BC flux, BC/IC labels, front/plume, pairgrad, RAR, architectures,
      parameter-matched plain MLP)
  C6  FV options: h, number of cells, layout, face quadrature, time rule, dt multiplier, weights, brine weight
  C7  label partitions (block/time, future-time, budgets) applied before any data-derived quantity
  C8  case data: permeability fields (constant, grid, GRF + projection), IC-FERST Brooks-Corey Pc, injection rate,
      per-case T_ref
  C9  source-kernel injection variant
  C10 provenance: resolved config + SHA-256 of config, code, data, EOS, K field, partition; curves; wall time
  C11 budget: iterations, wall-clock limit, intermediate checkpoints
Per-stream random generators (data, collocation, boundary, initial, FV, pairs) keep the sampling sequences of a
stream identical across roles with the same seed (paired comparisons).
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

R1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(R1_DIR))

import eos_r1  # noqa: E402
import r1_holdout as HO  # noqa: E402
from r1_config import canonical_json, config_sha256, load_run_config  # noqa: E402
from r1_fields import file_sha256, load_permeability  # noqa: E402
from r1_models import build_model  # noqa: E402
from r1_physics import R1Physics  # noqa: E402

CFG = load_run_config()
RUN, CASE, PHY, ARCH, LOSS = CFG["run"], CFG["case"], CFG["physics"], CFG["arch"], CFG["loss"]
FVC, RARC, SMP, HOC, BUD, STR, PGC, FRC = (CFG[k] for k in ("fv", "rar", "sampling", "holdout", "budget", "strategy",
                                                             "pairgrad", "front"))
W = LOSS["w"]
SEED = int(RUN["seed"])
RUN_DIR = Path(RUN["run_dir"]).resolve()
RUN_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()


def log(msg: str):
    print(msg, flush=True)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DTYPE = {"float64": torch.float64, "float32": torch.float32}[RUN["float_dtype"]]
if RUN["device"] == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(RUN["device"])
torch.set_default_dtype(DTYPE)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
log(f"[R1] case={CASE['name']} role={CFG['role']['name']} seed={SEED} device={DEVICE} ({GPU_NAME}) dtype={DTYPE} "
    f"config_sha={CFG['resolved_sha256'][:16]} science_sha={CFG['science_sha256'][:16]}")

# --------------------------------------------------------------------------------------------- data
DATA_LINK = Path(CASE["data_pt"])
DATA_PATH = DATA_LINK.resolve()
CACHE_DIR = Path(os.environ.get("PINN_R1_CACHE", str(DATA_LINK.parent / "r1_cache")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def cached_sha256(path: Path):
    """SHA-256 of the dataset, cached per (path, size, mtime); verify_data_sha=full forces a recomputation."""
    st = path.stat(); rec = CACHE_DIR / f"sha256_{path.name}.json"
    if RUN["verify_data_sha"] != "full" and rec.is_file():
        c = json.loads(rec.read_text())
        if c["path"] == str(path) and c["size"] == st.st_size and c["mtime_ns"] == st.st_mtime_ns:
            return c["sha256"], "cache"
    sha = file_sha256(path)
    rec.write_text(json.dumps({"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha,
                               "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    return sha, "computed"


DATA_SHA, DATA_SHA_SOURCE = cached_sha256(DATA_PATH) if RUN["verify_data_sha"] else (None, "off")
if CASE.get("data_sha256") and DATA_SHA and DATA_SHA != CASE["data_sha256"]:
    raise ValueError(f"dataset SHA-256 mismatch: {DATA_SHA} != {CASE['data_sha256']}")
pack = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
arrays = pack["arrays"]


def _np64(v):
    return v.detach().cpu().reshape(-1).to(torch.float64).numpy() if isinstance(v, torch.Tensor) else np.asarray(v, np.float64).reshape(-1)


def _np32(v):
    return v.detach().cpu().reshape(-1).to(torch.float32).numpy() if isinstance(v, torch.Tensor) else np.asarray(v, np.float32).reshape(-1)


t_s_all = _np64(arrays["t"])
keep_rows = np.isfinite(t_s_all) & (t_s_all <= float(CASE["analysis_t_max_s"]) * (1.0 + 1e-12) + 1e-6)
ROWS_BEFORE_CROP = int(t_s_all.size)
t_s_all = t_s_all[keep_rows]
x_m_all = _np64(arrays["x"])[keep_rows]; y_m_all = _np64(arrays["y"])[keep_rows]
p_pa_all = _np32(arrays["p"])[keep_rows]; s_all = _np32(arrays["Sco2"])[keep_rows]
rho_c_all = _np32(arrays["rho_c"])[keep_rows] if PHY["eos"] == "legacy_k_fit" else None
del pack, arrays
TIME_UNIQUE_S = np.unique(t_s_all)
N_ROWS = int(t_s_all.size)
_ids_file = CACHE_DIR / f"ids_{str(DATA_SHA)[:16]}_{N_ROWS}.npz"
if DATA_SHA and _ids_file.is_file():
    with np.load(_ids_file) as _z:
        KEY_ID, XY_ID, N_KEYS, N_XY = _z["key_id"], _z["xy_id"], int(_z["n_keys"]), int(_z["n_xy"])
else:     # dense ids of exact (x, y, t) and (x, y) values: unique counts then cost one bincount
    _u, KEY_ID = np.unique(HO.point_keys(x_m_all, y_m_all, t_s_all), return_inverse=True); N_KEYS = int(_u.size)
    _u, XY_ID = np.unique(HO.point_keys(x_m_all, y_m_all, np.zeros_like(t_s_all)), return_inverse=True); N_XY = int(_u.size)
    KEY_ID = KEY_ID.astype(np.int32 if N_KEYS < 2**31 else np.int64); XY_ID = XY_ID.astype(np.int32 if N_XY < 2**31 else np.int64)
    del _u
    if DATA_SHA:
        np.savez(_ids_file, key_id=KEY_ID, xy_id=XY_ID, n_keys=N_KEYS, n_xy=N_XY)
TID_ALL = HO.time_level_ids(t_s_all, TIME_UNIQUE_S)
log(f"[Data] {DATA_PATH.name} sha={str(DATA_SHA)[:16]} rows={N_ROWS}/{ROWS_BEFORE_CROP} time_levels={TIME_UNIQUE_S.size} "
    f"t=[{TIME_UNIQUE_S[0]:.3f},{TIME_UNIQUE_S[-1]:.3f}] s")

# --------------------------------------------------------------------------------------------- scales
T_REF = float(CASE["t_ref_s"]); L_REF = float(CASE["geometry"]["L_m"])
U_REF = float(CASE["u_in_m_s"])
if CASE["fv_dt_tilde"] == "data_median":
    FV_DT_TILDE = float(np.median(np.diff(TIME_UNIQUE_S))) / T_REF
else:
    FV_DT_TILDE = float(CASE["fv_dt_tilde"])

# --------------------------------------------------------------------------------------------- EOS (C2)
if PHY["eos"] == "r1":
    with open(PHY["eos_record"], "r", encoding="utf-8") as fh:
        EOS_RECORD = json.load(fh)
    eos_r1.validate_record(EOS_RECORD)
    EOS_MODULE, RHO_C_REF = eos_r1.torch_module(EOS_RECORD, DTYPE, DEVICE)
    EOS_RANGE = (EOS_RECORD["model"]["pressure_min_pa"], EOS_RECORD["model"]["pressure_max_pa"])
else:  # legacy bridge: the archived Configuration K procedure (data-fitted, clamped outside the data pressure range)
    sys.path.insert(0, str(R1_DIR.parent / "K"))
    from eos_k import fit_eos_record, torch_eos_from_record  # noqa: E402
    EOS_RECORD = fit_eos_record(p_pa_all, rho_c_all, reference_dataset_sha256=str(DATA_SHA))
    EOS_MODULE, RHO_C_REF = torch_eos_from_record(EOS_RECORD, dtype=DTYPE, device=DEVICE,
                                                  expected_dataset_sha256=str(DATA_SHA))
    EOS_RANGE = (EOS_RECORD["model"]["pressure_min_pa"], EOS_RECORD["model"]["pressure_max_pa"])
    del rho_c_all
log(f"[EOS] {PHY['eos']} sha={EOS_RECORD['record_sha256'][:16]} rho_ref={RHO_C_REF:.4f} range={EOS_RANGE}")

# --------------------------------------------------------------------------------------------- permeability (C8)
PERM, PERM_REPORT = load_permeability(CASE["permeability"], base_dir=Path(CFG["run_config_path"]).parent)
PERM = PERM.to(DEVICE)
log(f"[Perm] {json.dumps({k: v for k, v in PERM_REPORT.items() if k != 'path'})}")

PH = R1Physics(CASE, PHY, eos=EOS_MODULE, rho_c_ref=RHO_C_REF, perm=PERM, u_ref=U_REF, t_ref=T_REF)
FL = CASE["fluid"]; S_IC = float(FL["s_ic"]); S_INJ = float(FL["s_inj"]); S_MAX = 1.0 - float(FL["sw_irr"])
log(f"[Scales] U_ref={U_REF:.4e} P_ref={PH.P_ref:.4e} T_ref={T_REF:.4f} A_time={PH.A_time:.6e} fv_dt~={FV_DT_TILDE:.6e} "
    f"vn_in_target={PH.vn_in_target:.4f} ({PHY['inj_flux_convention']}) Pc={PH.pc_on} source={PH.source}")

# --------------------------------------------------------------------------------------------- data IC forcing
DATA_IC_FORCED_ROWS = 0
T_MIN_S = float(TIME_UNIQUE_S[0])
if CFG["data"]["force_t0_s_to_s_ic"] and abs(T_MIN_S) <= 1e-10:
    m0 = t_s_all == T_MIN_S
    DATA_IC_FORCED_ROWS = int(m0.sum()); s_all = s_all.copy(); s_all[m0] = S_IC
S_CLIP_REPORT = {"below0": int((s_all < 0).sum()), "above_smax": int((s_all > S_MAX).sum())}
s_train_target_all = np.clip(s_all, 0.0, S_MAX).astype(np.float32)

# --------------------------------------------------------------------------------------------- partitions (C7)
_spec_sha = __import__("hashlib").sha256(canonical_json({"holdout": HOC, "rows": N_ROWS,
                                                         "t_max": CASE["analysis_t_max_s"]})).hexdigest()[:16]
_part_file = CACHE_DIR / f"part_{str(DATA_SHA)[:16]}_{_spec_sha}.npy"
if DATA_SHA and _part_file.is_file():
    PART = np.load(_part_file)
else:
    PART = HO.partition(x_m_all, y_m_all, t_s_all, TIME_UNIQUE_S, HOC)
    if DATA_SHA:
        np.save(_part_file, PART)
PART_SHA = HO.partition_sha256(PART)


def _n_unique(ids, n, mask):
    return int(np.count_nonzero(np.bincount(ids[mask], minlength=n))) if mask.any() else 0


PART_REPORT = {"rows_total": N_ROWS, "unique_space_time_total": N_KEYS, "unique_xy_total": N_XY}
for _code, _name in ((HO.TRAIN, "train"), (HO.VAL, "val"), (HO.TEST, "test"), (HO.UNUSED, "unused")):
    _m = PART == _code
    PART_REPORT[_name] = {"rows": int(_m.sum()), "unique_space_time": _n_unique(KEY_ID, N_KEYS, _m),
                          "unique_xy": _n_unique(XY_ID, N_XY, _m), "time_levels": _n_unique(TID_ALL, TIME_UNIQUE_S.size, _m)}
np.save(RUN_DIR / "partition_codes.npy", PART)
log(f"[Holdout] mode={HOC['mode']} budget={HOC['label_budget']} sha={PART_SHA[:16]} "
    f"train={PART_REPORT['train']} val={PART_REPORT['val']['rows']} test={PART_REPORT['test']['rows']}")
TRAIN_IDX = np.nonzero(PART == HO.TRAIN)[0]
if TRAIN_IDX.size == 0 and (LOSS["data_p"] or LOSS["data_s"]):
    raise ValueError("empty training partition")
TP_MIN_S, TP_MAX_S = HO.physics_time_window(HOC, float(TIME_UNIQUE_S[0]), float(TIME_UNIQUE_S[-1]))
TP_MIN, TP_MAX = TP_MIN_S / T_REF, TP_MAX_S / T_REF
INJ_T_START = max(TP_MIN, float(SMP["inj_bc_delay_mult"]) * FV_DT_TILDE)

x_tr = torch.from_numpy((x_m_all[TRAIN_IDX] / L_REF).astype(np.float32)).view(-1, 1)
y_tr = torch.from_numpy((y_m_all[TRAIN_IDX] / L_REF).astype(np.float32)).view(-1, 1)
t_tr = torch.from_numpy((t_s_all[TRAIN_IDX] / T_REF).astype(np.float32)).view(-1, 1)
p_tr = torch.from_numpy(((p_pa_all[TRAIN_IDX].astype(np.float64) - PH.p0) / PH.P_ref).astype(np.float32)).view(-1, 1)
s_tr = torch.from_numpy(s_train_target_all[TRAIN_IDX]).view(-1, 1)
wp_tr = torch.ones_like(p_tr)
if LOSS["drop_t0_pressure_labels"]:
    wp_tr[torch.from_numpy(t_s_all[TRAIN_IDX] == T_MIN_S)] = 0.0
N_TRAIN = int(TRAIN_IDX.size)
_wsum = float(wp_tr.sum())
P_LABEL_MEAN = float((p_tr * wp_tr).sum() / max(_wsum, 1.0))
P_LABEL_VAR = float((((p_tr - P_LABEL_MEAN) ** 2) * wp_tr).sum() / max(_wsum, 1.0))
P_LABEL_STD = math.sqrt(max(P_LABEL_VAR, 1e-30))
log(f"[Labels] N_train_rows={N_TRAIN} p~ mean={P_LABEL_MEAN:.4e} std={P_LABEL_STD:.4e} (training rows only; "
    f"t0 pressure labels {'dropped' if LOSS['drop_t0_pressure_labels'] else 'kept'})")

_tid_tr = TID_ALL[TRAIN_IDX].astype(np.int16 if TIME_UNIQUE_S.size < 32767 else np.int32)
_cnt = np.bincount(_tid_tr, minlength=TIME_UNIQUE_S.size)
if np.all(np.diff(_tid_tr) >= 0):          # rows stored dump by dump: buckets are contiguous ranges
    _order = np.arange(_tid_tr.size, dtype=np.int64)
else:                                      # stable radix sort on small integers, ascending row index inside a level
    _order = np.argsort(_tid_tr, kind="stable").astype(np.int64)
TIME_BUCKETS = [torch.from_numpy(b) for b, c in zip(np.split(_order, np.cumsum(_cnt)[:-1]), _cnt) if c > 0]
del _order, _cnt
N_BUCKETS = len(TIME_BUCKETS)
VISITED = torch.zeros(N_TRAIN, dtype=torch.bool)
PAIR_ENDPOINTS = torch.zeros(N_TRAIN, dtype=torch.bool)

# --------------------------------------------------------------------------------------------- RNG streams
set_seed(SEED)


def _gen(device, offset):
    g = torch.Generator(device=device); g.manual_seed(SEED * 1000003 + offset); return g


G_DATA, G_PAIR_CPU = _gen("cpu", 11), _gen("cpu", 13)
G_PAIR, G_COLL, G_INJ, G_OUT, G_WALL, G_IC, G_FV = (_gen(DEVICE, o) for o in (17, 19, 23, 37, 41, 29, 31))


def _rand(n, g, lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(n, 1, device=DEVICE, dtype=DTYPE, generator=g)


# --------------------------------------------------------------------------------------------- geometry & samplers
_L, _R = L_REF, PH.R
_ICX, _ICY = PH.inj_c; _OCX, _OCY = PH.out_c
_EPS_G = 1.0e-6


def _outside_holes(x, y):
    out_ok = (x - _OCX) ** 2 + (y - _OCY) ** 2 >= _R * _R
    if PH.source:
        return out_ok.squeeze(1)
    return (out_ok & ((x - _ICX) ** 2 + (y - _ICY) ** 2 >= _R * _R)).squeeze(1)


def _rejection_xy(n, g):
    xs, ys, got = [], [], 0
    while got < n:
        m = int((n - got) * 1.2) + 128
        x = _rand(m, g, 0.0, _L); y = _rand(m, g, 0.0, _L)
        ok = _outside_holes(x, y)
        xs.append(x[ok]); ys.append(y[ok]); got += int(ok.sum())
    return torch.cat(xs)[:n].view(-1, 1), torch.cat(ys)[:n].view(-1, 1)


def _near_injector_xy(n, g):
    band = float(SMP["near_well_band_m"]); r_lo = 0.0 if PH.source else _R
    u = _rand(n, g); th = _rand(n, g, _EPS_G, 0.5 * math.pi - _EPS_G)
    r = torch.sqrt(r_lo ** 2 + u * ((r_lo + band) ** 2 - r_lo ** 2))
    return _ICX + r * torch.cos(th), _ICY + r * torch.sin(th)


def _time(n, g, lo=None, hi=None):
    lo = TP_MIN if lo is None else max(TP_MIN, lo); hi = TP_MAX if hi is None else min(TP_MAX, hi)
    if hi <= lo:
        return torch.full((n, 1), lo, device=DEVICE, dtype=DTYPE)
    return _rand(n, g, lo, hi)


def sample_interior(n, g=None):
    g = G_COLL if g is None else g
    n_near = int(round(float(SMP["near_well_fraction"]) * n)); n_reg = n - n_near
    x, y = _rejection_xy(n_reg, g)
    if n_near > 0:
        xn, yn = _near_injector_xy(n_near, g)
        x, y = torch.cat([x, xn]), torch.cat([y, yn])
    t = _time(n, g)
    n_early = int(round(float(SMP["early_time_fraction"]) * n))
    if n_early > 0:
        t[:n_early] = _time(n_early, g, TP_MIN, TP_MIN + float(SMP["early_time_window_dt"]) * FV_DT_TILDE)
    return (x / _L).requires_grad_(True), (y / _L).requires_grad_(True), t.requires_grad_(True)


def sample_initial(n):
    x, y = _rejection_xy(n, G_IC)
    return x / _L, y / _L, torch.zeros_like(x)


def sample_injection_arc(n):
    th = _rand(n, G_INJ, _EPS_G, 0.5 * math.pi - _EPS_G)
    x = _ICX + _R * torch.cos(th); y = _ICY + _R * torch.sin(th)
    t = _time(n, G_INJ, INJ_T_START)
    return (x / _L).requires_grad_(True), (y / _L).requires_grad_(True), t.requires_grad_(True), torch.cos(th), torch.sin(th)


def sample_outlet_arc(n):
    th = math.pi + _rand(n, G_OUT, _EPS_G, 0.5 * math.pi - _EPS_G)
    x = _OCX + _R * torch.cos(th); y = _OCY + _R * torch.sin(th)
    t = _time(n, G_OUT)
    return (x / _L).requires_grad_(True), (y / _L).requires_grad_(True), t.requires_grad_(True), -torch.cos(th), -torch.sin(th)


def sample_outer_boundary(n_each):
    lo_inj = 0.0 if PH.source else _R + _EPS_G
    span_inj = (_L - _EPS_G - lo_inj)
    y1 = _rand(n_each, G_WALL, lo_inj, lo_inj + span_inj); x1 = torch.zeros_like(y1)
    x2 = _rand(n_each, G_WALL, lo_inj, lo_inj + span_inj); y2 = torch.zeros_like(x2)
    y3 = _rand(n_each, G_WALL, 0.0, _L - _R - _EPS_G); x3 = torch.full_like(y3, _L)
    x4 = _rand(n_each, G_WALL, 0.0, _L - _R - _EPS_G); y4 = torch.full_like(x4, _L)
    o, z = torch.ones_like(y1), torch.zeros_like(y1)
    x = torch.cat([x1, x2, x3, x4]); y = torch.cat([y1, y2, y3, y4])
    nx = torch.cat([-o, z, o, z]); ny = torch.cat([z, -o, z, o])
    t = _time(x.shape[0], G_WALL)
    return (x / _L).requires_grad_(True), (y / _L).requires_grad_(True), t.requires_grad_(True), nx, ny


# --------------------------------------------------------------------------------------------- model
FRONT_CENTER = 0.5 * (float(FRC["s_min"]) + float(FRC["s_max"])); FRONT_SIGMA = float(FRC["sigma"])
set_seed(SEED)                     # model initialisation (and Fourier matrices) depend on the seed only
MODEL = build_model(CFG, p_out_tilde=PH.p_out_tilde, fv_dt_tilde=FV_DT_TILDE, dtype=DTYPE).to(DEVICE)
P_SCALE = P_LABEL_STD if ARCH["p_scale"] == "data_std" else float(ARCH["p_scale"])
P_SHIFT = P_LABEL_MEAN if ARCH["p_shift"] == "data_mean" else float(ARCH["p_shift"])
MODEL.set_pressure_affine(P_SCALE, P_SHIFT)
N_PARAMS = sum(p.numel() for p in MODEL.parameters())
log(f"[Model] arch={ARCH['type']} width={MODEL.arch['width']} params={N_PARAMS} match={MODEL.width_report} "
    f"p_affine=({P_SCALE:.4e},{P_SHIFT:.4e}) p_out_hard={ARCH['p_out_hard']} s_hard_ic={ARCH['s_hard_ic']}")


def total_and_phase_velocity(x, y, t):
    p, S = MODEL(x, y, t)
    vwx, vwy, vcx, vcy = PH.phase_velocities(x, y, p, S)
    return p, S, vwx, vwy, vcx, vcy


# --------------------------------------------------------------------------------------------- data losses
def sample_data_batch(n):
    if SMP["time_stratified_data"]:
        bins = torch.randint(0, N_BUCKETS, (n,), generator=G_DATA)
        counts = torch.bincount(bins, minlength=N_BUCKETS).tolist()
        parts = [TIME_BUCKETS[k].index_select(0, torch.randint(0, TIME_BUCKETS[k].numel(), (c,), generator=G_DATA))
                 for k, c in enumerate(counts) if c > 0]
        idx = torch.cat(parts); idx = idx.index_select(0, torch.randperm(idx.numel(), generator=G_DATA))
    else:
        idx = torch.randint(0, N_TRAIN, (n,), generator=G_DATA)
    VISITED[idx] = True
    f = lambda a: a.index_select(0, idx).to(DEVICE, dtype=DTYPE)  # noqa: E731
    return f(x_tr), f(y_tr), f(t_tr), f(p_tr), f(s_tr), f(wp_tr)


def saturation_loss(S_pred, S_true):
    err2 = (S_pred - S_true) ** 2
    lg = err2.mean(); z = torch.zeros((), device=DEVICE, dtype=DTYPE)
    lf = lp = z
    if LOSS["front"]:
        wf = torch.exp(-((S_true - FRONT_CENTER) ** 2) / (2.0 * FRONT_SIGMA ** 2))
        lf = (wf * err2).sum() / (wf.sum() + 1e-12)
    if LOSS["plume"]:
        wpl = (S_true > float(FRC["s_min"])).to(DTYPE)
        lp = (wpl * err2).sum() / (wpl.sum() + 1e-12)
    return lg + float(LOSS["front_rel"]) * lf + float(LOSS["plume_rel"]) * lp, lg, lf, lp


_S_CPU = s_tr.view(-1)
PAIR_NODE_W = torch.exp(-((_S_CPU - FRONT_CENTER) ** 2) / (2.0 * FRONT_SIGMA ** 2)) + float(PGC["weight_floor"])
PAIR_CAND = (_S_CPU >= float(FRC["s_min"])) & (_S_CPU <= float(FRC["s_max"]))
PAIR_MAX_DIST = float(PGC["max_dist_h_mult"]) * float(FVC["h_tilde"])


def _pair_bucket(bucket, n):
    cand = torch.nonzero(PAIR_CAND.index_select(0, bucket), as_tuple=False).view(-1)
    pool = bucket.index_select(0, cand) if cand.numel() >= 2 else bucket
    n_eff = min(int(n), int(pool.numel()))
    w = PAIR_NODE_W.index_select(0, pool)
    pos = torch.multinomial(w, n_eff, replacement=False, generator=G_PAIR_CPU)
    return pool.index_select(0, pos)


def pairgrad_loss():
    z = torch.zeros((), device=DEVICE, dtype=DTYPE)
    if N_BUCKETS == 0:
        return z, z, z
    n_slices = int(PGC["n_time_slices"]); max_pairs = int(PGC["max_pairs"]); per_t = max(1, math.ceil(max_pairs / n_slices))
    parts, total = [], 0
    for k in torch.randint(0, N_BUCKETS, (n_slices,), generator=G_PAIR_CPU).tolist():
        bucket = TIME_BUCKETS[k]
        if bucket.numel() < 2:
            continue
        idx = _pair_bucket(bucket, int(PGC["points_per_time"]))
        if idx.numel() < 2:
            continue
        x = x_tr.index_select(0, idx).to(DEVICE, DTYPE); y = y_tr.index_select(0, idx).to(DEVICE, DTYPE)
        dist = torch.cdist(torch.cat([x, y], 1), torch.cat([x, y], 1))
        dist.fill_diagonal_(float("inf"))
        dist = torch.where((dist >= float(PGC["min_dist_tilde"])) & (dist <= PAIR_MAX_DIST), dist,
                           torch.full_like(dist, float("inf")))
        nn_d, j = torch.min(dist, dim=1); ok = torch.isfinite(nn_d)
        if not bool(ok.any()):
            continue
        i = torch.arange(idx.numel(), device=DEVICE)[ok]; j = j[ok]; d = nn_d[ok].view(-1, 1)
        s = s_tr.index_select(0, idx).to(DEVICE, DTYPE)
        wpair = torch.exp(-((0.5 * (s[i] + s[j]) - FRONT_CENTER) ** 2) / (2 * FRONT_SIGMA ** 2)) + float(PGC["weight_floor"])
        if i.numel() > per_t:
            keep = torch.multinomial(wpair.view(-1), per_t, replacement=False, generator=G_PAIR)
            i, j, d, wpair = i[keep], j[keep], d[keep], wpair[keep]
        ii, jj = idx[i.cpu()], idx[j.cpu()]
        PAIR_ENDPOINTS[ii] = True; PAIR_ENDPOINTS[jj] = True
        parts.append((ii, jj, d, wpair)); total += int(i.numel())
        if total >= max_pairs:
            break
    if total == 0:
        return z, z, z
    ii = torch.cat([p[0] for p in parts])[:max_pairs]; jj = torch.cat([p[1] for p in parts])[:max_pairs]
    d = torch.cat([p[2] for p in parts])[:max_pairs]; wpair = torch.cat([p[3] for p in parts])[:max_pairs]
    g = lambda a, ix: a.index_select(0, ix).to(DEVICE, DTYPE)  # noqa: E731
    _, s_pair = MODEL(torch.cat([g(x_tr, ii), g(x_tr, jj)]), torch.cat([g(y_tr, ii), g(y_tr, jj)]),
                      torch.cat([g(t_tr, ii), g(t_tr, jj)]))
    n = ii.numel(); den = d + float(PGC["eps_dist"])
    gp = (s_pair[:n] - s_pair[n:]) / den; gt = (g(s_tr, ii) - g(s_tr, jj)) / den
    err2 = ((gp - gt) / float(PGC["grad_scale"])) ** 2
    loss = (wpair * err2).sum() / (wpair.sum() + 1e-12)
    return loss, torch.tensor(float(n), device=DEVICE), (wpair * d).sum() / (wpair.sum() + 1e-12)


# --------------------------------------------------------------------------------------------- FV (C6)
_FV_GAUSS = [(-0.5 / math.sqrt(3.0), 0.5), (0.5 / math.sqrt(3.0), 0.5)]


def _fv_ok(x, y, h):
    half = 0.5 * h; margin = 0.5 * math.sqrt(2.0) * h
    ok = (x > half) & (x < _L - half) & (y > half) & (y < _L - half)
    ok &= (x - _OCX) ** 2 + (y - _OCY) ** 2 > (_R + margin) ** 2
    if not PH.source:
        ok &= (x - _ICX) ** 2 + (y - _ICY) ** 2 > (_R + margin) ** 2
    return ok.squeeze(1)


def _fv_centres(n, h):
    if FVC["layout"] == "random":
        xs, ys, got = [], [], 0
        while got < n:
            m = int((n - got) * 1.5) + 128
            x = _rand(m, G_FV, 0.0, _L); y = _rand(m, G_FV, 0.0, _L); ok = _fv_ok(x, y, h)
            xs.append(x[ok]); ys.append(y[ok]); got += int(ok.sum())
        return torch.cat(xs)[:n].view(-1, 1), torch.cat(ys)[:n].view(-1, 1)
    m = max(2, math.ceil(math.sqrt(n / 0.85)))
    while True:                                   # jittered strata over the admissible box, then a random subset
        g = torch.arange(m, device=DEVICE, dtype=DTYPE).view(-1, 1)
        ii, jj = g.repeat(m, 1), g.repeat_interleave(m, 0)
        cell = (_L - h) / m
        x = 0.5 * h + (ii + _rand(m * m, G_FV)) * cell; y = 0.5 * h + (jj + _rand(m * m, G_FV)) * cell
        ok = _fv_ok(x, y, h)
        if int(ok.sum()) >= n:
            x, y = x[ok].view(-1, 1), y[ok].view(-1, 1)
            sel = torch.randperm(x.shape[0], device=DEVICE, generator=G_FV)[:n]
            return x[sel], y[sel]
        m += 1


def fv_mass_loss(eps):
    h_t = float(FVC["h_tilde"]); h = h_t * _L; dt = float(FVC["dt_mult"]) * FV_DT_TILDE; n = int(FVC["n_cells"])
    if TP_MAX - TP_MIN <= dt:
        raise ValueError("FV dt larger than the physics time window")
    xc, yc = _fv_centres(n, h); xc, yc = xc / _L, yc / _L
    t1 = _rand(n, G_FV, TP_MIN + dt, TP_MAX); t0 = t1 - dt
    area = h_t * h_t
    if FVC["storage_quadrature"] == "gauss2x2":   # cell averages of rho S and S by 2x2 Gauss points (R4-3)
        g = 0.5 / math.sqrt(3.0) * h_t
        Xq = torch.cat([xc - g, xc + g, xc - g, xc + g]); Yq = torch.cat([yc - g, yc - g, yc + g, yc + g])
        p0q, S0q = MODEL(Xq, Yq, torch.cat([t0] * 4)); p1q, S1q = MODEL(Xq, Yq, torch.cat([t1] * 4))
        m0 = (PH.rho_c_tilde(p0q) * S0q).view(4, n, 1).mean(0); m1 = (PH.rho_c_tilde(p1q) * S1q).view(4, n, 1).mean(0)
        S0 = S0q.view(4, n, 1).mean(0); S1 = S1q.view(4, n, 1).mean(0)
    else:                                           # cell-centre values (archived)
        p0c, S0 = MODEL(xc, yc, t0); p1c, S1 = MODEL(xc, yc, t1)
        m0, m1 = PH.rho_c_tilde(p0c) * S0, PH.rho_c_tilde(p1c) * S1
    acc_c = PH.phi * PH.A_time * area * (m1 - m0) / dt
    acc_w = PH.phi * PH.A_time * area * ((1.0 - S1) - (1.0 - S0)) / dt
    rule = FVC["time_rule"]
    times = [(t1, 1.0)] if rule == "implicit" else ([(0.5 * (t0 + t1), 1.0)] if rule == "midpoint" else [(t0, 0.5), (t1, 0.5)])
    quad = [(0.0, 1.0)] if FVC["quadrature"] == "midpoint" else _FV_GAUSS
    flux_c = torch.zeros_like(acc_c); flux_w = torch.zeros_like(acc_w); src = torch.zeros_like(acc_c)
    for tf, wt in times:
        for off, wq in quad:
            o = off * h_t
            X = torch.cat([xc + 0.5 * h_t, xc - 0.5 * h_t, xc + o, xc + o]).detach().requires_grad_(True)
            Y = torch.cat([yc + o, yc + o, yc + 0.5 * h_t, yc - 0.5 * h_t]).detach().requires_grad_(True)
            T = torch.cat([tf, tf, tf, tf]).detach()
            p, S = MODEL(X, Y, T)
            vwx, vwy, vcx, vcy = PH.phase_velocities(X, Y, p, S)
            rc = PH.rho_c_tilde(p)
            Fcx, Fcy, Fwx, Fwy = rc * vcx, rc * vcy, vwx, vwy
            e, w_, nn_, s_ = (slice(k * n, (k + 1) * n) for k in range(4))
            flux_c = flux_c + wt * wq * h_t * (Fcx[e] - Fcx[w_] + Fcy[nn_] - Fcy[s_])
            flux_w = flux_w + wt * wq * h_t * (Fwx[e] - Fwx[w_] + Fwy[nn_] - Fwy[s_])
        if PH.source:
            pc_, _ = MODEL(xc, yc, tf)
            src = src + wt * area * PH.rho_c_tilde(pc_) * PH.source_density(xc, yc)
    r_c = (acc_c + flux_c - src) / (area + 1e-12); r_w = (acc_w + flux_w) / (area + 1e-12)
    if FVC["front_band"]:
        fw = torch.exp(-((S1.detach() - FRONT_CENTER) ** 2) / (2.0 * FRONT_SIGMA ** 2))
        fl = float(FVC["front_floor"]); fw = fl + (1.0 - fl) * fw if fl > 0 else fw
        den = fw.sum() + 1e-12
        lc, lw = (fw * r_c ** 2).sum() / den, (fw * r_w ** 2).sum() / den
    else:
        lc, lw = (r_c ** 2).mean(), (r_w ** 2).mean()
    return lc + float(FVC["w_water"]) * lw, lc, lw


# --------------------------------------------------------------------------------------------- RAR
def select_rar_points(eps):
    x, y = _rejection_xy(int(RARC["n_cand"]), G_COLL)
    xt = (x / _L).detach().requires_grad_(True); yt = (y / _L).detach().requires_grad_(True)
    tt = _time(int(RARC["n_cand"]), G_COLL).detach().requires_grad_(True)
    p, S = MODEL(xt, yt, tt)
    r_w, r_c, _, _ = PH.mass_residuals(xt, yt, tt, p, S, eps)
    score = (r_w.abs() + r_c.abs()).detach().view(-1)
    idx = torch.topk(score, k=min(int(RARC["n_sel"]), score.numel())).indices
    out = tuple(v[idx].detach().clone().requires_grad_(True) for v in (xt, yt, tt))
    del xt, yt, tt, p, S, r_w, r_c, score
    return out


# --------------------------------------------------------------------------------------------- schedules & records
def w_pde_at(it):
    a, r = int(LOSS["pde_start"]), int(LOSS["pde_ramp"])
    return 0.0 if it <= a else (float(it - a) / r if it <= a + r else 1.0)


def w_fv_at(it):
    a, r, w = int(FVC["start"]), int(FVC["ramp"]), float(FVC["w_max"])
    return 0.0 if it <= a else (w * (it - a) / r if it <= a + r else w)


def w_pair_at(it):
    a, r, w = int(PGC["start"]), int(PGC["ramp"]), float(PGC["w_rel"])
    return 0.0 if it <= a else (w * (it - a) / r if it <= a + r else w)


def eps_at(it):
    if not STR["diffusion_decay"]:
        return 0.0
    e0, e1, n = float(STR["diff_eps0"]), float(STR["diff_eps1"]), float(STR["diff_decay_steps"])
    return e0 * (e1 / e0) ** (it / n) if it < n else e1


def beta_at(it):
    if not STR["beta_curriculum"]:
        return 1.0
    return min(float(STR["beta_max"]), 1.0 + (it / float(STR["beta_warm_steps"])) * (float(STR["beta_max"]) - 1.0))


def code_hashes():
    return {p.name: file_sha256(p) for p in sorted(R1_DIR.glob("*.py"))}


EOS_STATS = {"n": 0, "below_eos_min": 0, "above_eos_max": 0, "below_10mpa": 0, "p_min_pa": float("inf"), "p_max_pa": -float("inf")}


def eos_track(p_tilde):
    p = PH.p_phys(p_tilde.detach()).view(-1)
    EOS_STATS["n"] += int(p.numel())
    EOS_STATS["below_eos_min"] += int((p < EOS_RANGE[0]).sum()); EOS_STATS["above_eos_max"] += int((p > EOS_RANGE[1]).sum())
    EOS_STATS["below_10mpa"] += int((p < 10.0e6).sum())
    EOS_STATS["p_min_pa"] = min(EOS_STATS["p_min_pa"], float(p.min())); EOS_STATS["p_max_pa"] = max(EOS_STATS["p_max_pa"], float(p.max()))


def label_report():
    kid = KEY_ID[TRAIN_IDX]; vis = VISITED.numpy(); pe = PAIR_ENDPOINTS.numpy()
    return {"train_rows": N_TRAIN, "train_unique_space_time": PART_REPORT["train"]["unique_space_time"],
            "visited_rows": int(vis.sum()), "visited_unique_space_time": _n_unique(kid, N_KEYS, vis),
            "pair_endpoint_rows": int(pe.sum()), "pair_endpoint_unique": _n_unique(kid, N_KEYS, pe),
            "data_batch": int(SMP["data_batch"]), "time_levels_train": N_BUCKETS,
            "train_t_range_s": [float(t_s_all[TRAIN_IDX].min()), float(t_s_all[TRAIN_IDX].max())] if N_TRAIN else None,
            "train_xy_bbox_m": ([float(x_m_all[TRAIN_IDX].min()), float(x_m_all[TRAIN_IDX].max()),
                                 float(y_m_all[TRAIN_IDX].min()), float(y_m_all[TRAIN_IDX].max())] if N_TRAIN else None)}


def build_ckpt_config(iteration, elapsed, history_tail):
    return {
        "schema": "gse-r1-checkpoint-v1", "r1": CFG, "r1_sha256": CFG["resolved_sha256"],
        "r1_science_sha256": CFG["science_sha256"],
        "model_type": ARCH["type"], "width": int(MODEL.arch["width"]), "n_params": int(N_PARAMS),
        "seed": SEED, "iteration": int(iteration), "elapsed_s": float(elapsed),
        "physical_parameters": {"L_ref": L_REF, "T_ref": T_REF, "U_ref": U_REF, "U_in": PH.U_in, "P_ref": PH.P_ref,
                                "p0": PH.p0, "p_out": PH.p_out, "p_out_tilde": PH.p_out_tilde, "A_time": PH.A_time,
                                "k_ref": PH.k_ref, "phi": PH.phi, "mu_w": PH.mu_w, "mu_c": PH.mu_c, "rho_w_const": PH.rho_w,
                                "Sw_irr": PH.sw_irr, "Snr": PH.snr, "S_CO2_MAX": S_MAX, "S_inj_co2": S_INJ,
                                "S_ic_co2": S_IC, "nw": PH.nw, "nc": PH.nc, "krw0": PH.krw0, "krc0": PH.krc0,
                                "vn_in_target": PH.vn_in_target, "fv_dt_tilde": FV_DT_TILDE, "rho_c_ref": RHO_C_REF,
                                "r_well": PH.R, "inj_center": list(PH.inj_c), "out_center": list(PH.out_c),
                                "pc_on": PH.pc_on, "pc_c": PH.pc_c, "pc_a": PH.pc_a, "pc_eps": PH.pc_eps,
                                "injection_model": PHY["injection_model"], "inj_bc_t_start_tilde": INJ_T_START,
                                "physics_t_window_tilde": [TP_MIN, TP_MAX]},
        "records": {"data_path": str(DATA_PATH), "data_sha256": DATA_SHA, "data_sha256_source": DATA_SHA_SOURCE,
                    "rows_before_crop": ROWS_BEFORE_CROP,
                    "rows": N_ROWS, "time_levels": int(TIME_UNIQUE_S.size), "data_ic_forced_rows": DATA_IC_FORCED_ROWS,
                    "time_range_s": [float(TIME_UNIQUE_S[0]), float(TIME_UNIQUE_S[-1])],
                    "saturation_clip": S_CLIP_REPORT, "eos_record_sha256": EOS_RECORD["record_sha256"],
                    "eos_record": EOS_RECORD, "eos_out_of_range": dict(EOS_STATS), "permeability": PERM_REPORT,
                    "partition_sha256": PART_SHA, "partition_report": PART_REPORT, "labels": label_report(),
                    "pressure_affine": [P_SCALE, P_SHIFT], "pressure_label_mean_std": [P_LABEL_MEAN, P_LABEL_STD],
                    "code_sha256": code_hashes(), "python": platform.python_version(), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "device": GPU_NAME, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "history_tail": history_tail},
    }


def save_checkpoint(tag, iteration, elapsed, history):
    path = RUN_DIR / f"model_{RUN_DIR.name}_{CASE['name']}_{CFG['role']['name']}_seed{SEED}_{tag}.pt"
    torch.save({"state_dict": MODEL.state_dict(), "config": build_ckpt_config(iteration, elapsed, history[-5:])}, path)
    log(f"[checkpoint] {path}")
    return path


def _finite_or_raise(what, it, tensors):
    for name, v in tensors:
        if v is not None and not bool(torch.isfinite(v.detach()).all()):
            raise FloatingPointError(f"non-finite {what} at iteration {it}: {name}")


# --------------------------------------------------------------------------------------------- training
def train():
    opt = torch.optim.Adam(MODEL.parameters(), lr=float(BUD["lr"]))
    max_it = int(BUD["max_adam_iters"]); wall = BUD["wall_clock_s"]; save_at = {int(v) for v in BUD["save_at"]}
    log_every = int(RUN["log_every"]); chk = int(RUN["finite_check_every"])
    history, z = [], torch.zeros((), device=DEVICE, dtype=DTYPE)
    t0 = time.monotonic(); it_done = 0
    for it in range(1, max_it + 1):
        opt.zero_grad(set_to_none=True)
        MODEL.set_beta(beta_at(it)); eps = eps_at(it)
        w_pde = w_pde_at(it) if LOSS["pde"] else 0.0
        w_fv = w_fv_at(it) if LOSS["fv"] else 0.0
        w_pg = w_pair_at(it) if LOSS["pairgrad"] else 0.0
        T = {}
        if w_pde > 0.0:
            use_rar = RARC["enabled"] and it >= int(RARC["start"]) and it % int(RARC["every"]) == 0
            xf, yf, tf = select_rar_points(eps) if use_rar else sample_interior(int(SMP["n_base"]))
            p_f, S_f = MODEL(xf, yf, tf)
            r_w, r_c, _, _ = PH.mass_residuals(xf, yf, tf, p_f, S_f, eps)
            T["pde"] = (r_w ** 2).mean() + (r_c ** 2).mean()
            if it % log_every == 0:
                eos_track(p_f)
        else:
            T["pde"] = z
        T["fv"], T["fvC"], T["fvW"] = fv_mass_loss(eps) if w_fv > 0.0 else (z, z, z)
        if LOSS["data_p"] or LOSS["data_s"]:
            xd, yd, td, pd, sd, wpd = sample_data_batch(int(SMP["data_batch"]))
            p_pred, s_pred = MODEL(xd, yd, td)
            lp = (((p_pred - pd) ** 2) * wpd).sum() / (wpd.sum() + 1e-12)
            T["dataP"] = lp / max(P_LABEL_VAR, 1e-30) if LOSS["data_p_norm"] == "variance" else lp
            T["dataS"], T["Sg"], T["Sf"], T["Sp"] = saturation_loss(s_pred, sd)
        else:
            T["dataP"] = T["dataS"] = T["Sg"] = T["Sf"] = T["Sp"] = z
        T["Sfg"], _npairs, _dpairs = pairgrad_loss() if w_pg > 0.0 else (z, z, z)
        bf, bl = LOSS["bc_flux"], LOSS["bc_labels"]
        T["injF"] = T["injS"] = T["outP"] = T["outBF"] = T["noflow"] = z
        if not PH.source and (bf or bl):
            xi, yi, ti, nxi, nyi = sample_injection_arc(int(SMP["inj_arc_n"]))
            if bf:
                _, S_i, vwx, vwy, vcx, vcy = total_and_phase_velocity(xi, yi, ti)
                T["injF"] = ((((vwx + vcx) * nxi + (vwy + vcy) * nyi) - PH.vn_in_target) ** 2).mean()
            else:
                _, S_i = MODEL(xi, yi, ti)
            if bl:
                T["injS"] = ((S_i - S_INJ) ** 2).mean()
        if bf or bl:
            xo, yo, to, nxo, nyo = sample_outlet_arc(int(SMP["outlet_arc_n"]))
            if bf:
                p_o, _, vwx, vwy, vcx, vcy = total_and_phase_velocity(xo, yo, to)
                T["outBF"] = torch.relu(-((vwx + vcx) * nxo + (vwy + vcy) * nyo)).pow(2).mean()
            else:
                p_o = MODEL.forward_pressure(xo, yo, to)
            if bl:
                T["outP"] = ((p_o - PH.p_out_tilde) ** 2).mean()
        if bf:
            xb, yb, tb, nxb, nyb = sample_outer_boundary(int(SMP["outer_bc_n"]))
            _, _, vwx, vwy, vcx, vcy = total_and_phase_velocity(xb, yb, tb)
            if LOSS["noflow_mode"] == "phase":
                T["noflow"] = ((vwx * nxb + vwy * nyb) ** 2).mean() + ((vcx * nxb + vcy * nyb) ** 2).mean()
            else:
                T["noflow"] = (((vwx + vcx) * nxb + (vwy + vcy) * nyb) ** 2).mean()
        T["icP"] = T["icS"] = z
        if LOSS["ic_p"] or LOSS["ic_s"]:
            x0, y0, t0_ = sample_initial(int(SMP["init_n"]))
            if LOSS["ic_s"]:
                p_0, S_0 = MODEL(x0, y0, t0_)
                T["icS"] = ((S_0 - S_IC) ** 2).mean()
            else:
                p_0 = MODEL.forward_pressure(x0, y0, t0_)
            if LOSS["ic_p"]:
                T["icP"] = (p_0 ** 2).mean()
        weighted = {
            "pde": w_pde * T["pde"], "fv": w_fv * T["fv"],
            "dataP": (W["data_p"] if LOSS["data_p"] else 0.0) * T["dataP"],
            "dataS": (W["data_s"] if LOSS["data_s"] else 0.0) * T["dataS"],
            "Sfg": W["data_s"] * w_pg * T["Sfg"],
            "injF": W["inj_flux"] * T["injF"], "injS": W["inj_sat"] * T["injS"], "outP": W["out_p"] * T["outP"],
            "outBF": W["out_backflow"] * T["outBF"], "noflow": W["noflow"] * T["noflow"],
            "icP": W["ic_p"] * T["icP"], "icS": W["ic_s"] * T["icS"],
        }
        loss = sum(weighted.values())
        check = it == 1 or it == max_it or it % chk == 0
        if check:
            _finite_or_raise("loss", it, [("loss", loss)])
        loss.backward()
        if check:
            _finite_or_raise("gradient", it, [(n, p.grad) for n, p in MODEL.named_parameters()])
        opt.step()
        if check:
            _finite_or_raise("parameter", it, list(MODEL.named_parameters()))
        it_done = it
        if it % log_every == 0 or it == max_it:
            rec = {"it": it, "elapsed_s": time.monotonic() - t0, "loss": float(loss), "w_pde": w_pde, "w_fv": w_fv,
                   "w_pg": w_pg, **{k: float(v) for k, v in T.items()}, **{"W_" + k: float(v) for k, v in weighted.items()}}
            history.append(rec)
            with open(RUN_DIR / "training_curve.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            mem = (f" mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GB" if DEVICE.type == "cuda" else "")
            log(f"[{CFG['role']['name']}] it={it:6d} loss={float(loss):.3e} pde={float(T['pde']):.2e} fv={float(T['fv']):.2e} "
                f"dP={float(T['dataP']):.2e} dS={float(T['dataS']):.2e} fg={float(T['Sfg']):.2e} injF={float(T['injF']):.2e} "
                f"injS={float(T['injS']):.2e} outP={float(T['outP']):.2e} bf={float(T['outBF']):.2e} nf={float(T['noflow']):.2e} "
                f"icP={float(T['icP']):.2e} icS={float(T['icS']):.2e} t={rec['elapsed_s']:.0f}s{mem}")
        if it in save_at:
            save_checkpoint(f"it{it}", it, time.monotonic() - t0, history)
        if wall is not None and time.monotonic() - t0 >= float(wall):
            log(f"[budget] wall-clock limit {wall} s reached at iteration {it}")
            break
        if DEVICE.type == "cuda" and it % 5000 == 0:
            torch.cuda.empty_cache()
    elapsed = time.monotonic() - t0
    return save_checkpoint("final", it_done, elapsed, history), it_done, elapsed


def _summary(status, **kw):
    out = {"status": status, "config_sha256": CFG["resolved_sha256"], "science_sha256": CFG["science_sha256"],
           "case": CASE["name"], "role": CFG["role"]["name"],
           "seed": SEED, "total_wall_s": time.monotonic() - T_START,
           "peak_gpu_alloc_bytes": int(torch.cuda.max_memory_allocated()) if DEVICE.type == "cuda" else 0, **kw}
    with open(RUN_DIR / "training_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)


if __name__ == "__main__":
    with open(RUN_DIR / "resolved_config.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(CFG, indent=2, sort_keys=True))
    assert config_sha256(json.loads(canonical_json(CFG))) == CFG["resolved_sha256"]
    if os.environ.get("PINN_R1_DRYRUN", "0") == "1":    # setup only: config, data, partition and label records
        with open(RUN_DIR / "dryrun_records.json", "w", encoding="utf-8") as fh:
            json.dump(build_ckpt_config(0, 0.0, [])["records"] | {"physical_parameters":
                      build_ckpt_config(0, 0.0, [])["physical_parameters"]}, fh, indent=2, default=str)
        _summary("dryrun", labels=label_report())
        log("[dryrun] setup complete; no training")
        sys.exit(0)
    try:
        ck, its, el = train()
    except BaseException as exc:  # record the failure, then re-raise
        _summary("failed", error="".join(traceback.format_exception_only(type(exc), exc)).strip())
        raise
    _summary("completed", checkpoint=str(ck), iterations=its, train_wall_s=el, labels=label_report(),
             eos_out_of_range=dict(EOS_STATS))
    log(f"[done] {ck} iterations={its} train_wall={el:.0f}s")
