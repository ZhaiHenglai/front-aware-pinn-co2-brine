"""Build a trainer data package (.pt) directly from IC-FERST pvtu/vtu output (new R1 reference cases).

Per dump: all pieces are read; points referenced only by ghost cells (vtkGhostType != 0) are dropped, so each
owned point appears once per piece that owns a cell around it (interface points can repeat, as in the archived
exports).  Arrays (float32): x, y, t, p (phase1::Pressure), Sco2 (phase2::PhaseVolumeFraction), rho_c, rho_w,
mu_w, mu_c (xx component of the viscosity tensors), file_id (dump index).  A JSON manifest records every dump.

usage: python build_icferst_package.py --run-dir DIR [--base Visc_fingering] --t-max SECONDS --out FILE.pt
                                       [--workers N] [--every K]
       python build_icferst_package.py --segment DIR,BASE,T_LO,T_HI [--segment ...] --t-max SECONDS --out FILE.pt ...
A run continued from a checkpoint (2026-11-05: K2, HPC after the cluster-wide cancellation) is packaged from segments:
each segment keeps its numbered dumps with T_LO < t <= T_HI ('-' = open bound), e.g. the original formal dumps up to the
checkpoint time and the restart dumps (base Visc_fingering_checkpoint) after it.  Dump names in the package carry the
segment index when there is more than one segment.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_TYPES = {"Float64": np.float64, "Float32": np.float32, "Int64": np.int64, "Int32": np.int32, "UInt8": np.uint8,
          "UInt32": np.uint32, "UInt64": np.uint64, "Int8": np.int8}
FIELDS = {"p": "phase1::Pressure", "Sco2": "phase2::PhaseVolumeFraction", "rho_c": "phase2::Density",
          "rho_w": "phase1::Density", "mu_w": "phase1::Viscosity", "mu_c": "phase2::Viscosity", "t": "phase1::Time"}


def _decode(da: ET.Element, header_type, compressed: bool) -> np.ndarray:
    dtype = _TYPES[da.get("type")]
    fmt = da.get("format", "ascii")
    text = (da.text or "").strip()
    if fmt == "ascii":
        return np.array(text.split(), dtype=dtype)
    if fmt != "binary":
        raise ValueError(f"unsupported DataArray format {fmt!r}")
    hsize = np.dtype(header_type).itemsize
    if not compressed:
        raw = base64.b64decode(text)
        n = int(np.frombuffer(raw[:hsize], header_type)[0])
        return np.frombuffer(raw[hsize:hsize + n], dtype)
    first = base64.b64decode(text[:8 if hsize == 4 else 12])
    nblocks = int(np.frombuffer(first[:hsize], header_type)[0])
    hbytes = (3 + nblocks) * hsize
    hchars = 4 * ((hbytes + 2) // 3)
    header = np.frombuffer(base64.b64decode(text[:hchars])[:hbytes], header_type)
    csizes = header[3:].astype(np.int64)
    data = base64.b64decode(text[hchars:])
    out, pos = [], 0
    for c in csizes:
        out.append(zlib.decompress(data[pos:pos + int(c)])); pos += int(c)
    return np.frombuffer(b"".join(out), dtype)


def read_piece(path: str) -> dict:
    root = ET.parse(path).getroot()
    header_type = _TYPES[root.get("header_type", "UInt32")]
    compressed = root.get("compressor") is not None
    piece = root.find("UnstructuredGrid/Piece")
    npts = int(piece.get("NumberOfPoints"))
    get = lambda parent, name: next(d for d in piece.find(parent).findall("DataArray") if d.get("Name") == name)  # noqa: E731
    pts = _decode(piece.find("Points/DataArray"), header_type, compressed).reshape(npts, -1)
    conn = _decode(get("Cells", "connectivity"), header_type, compressed).astype(np.int64)
    offs = _decode(get("Cells", "offsets"), header_type, compressed).astype(np.int64)
    ghost = None
    cd = piece.find("CellData")
    if cd is not None:
        for d in cd.findall("DataArray"):
            if d.get("Name") == "vtkGhostType":
                ghost = _decode(d, header_type, compressed)
    used = np.zeros(npts, bool)
    if ghost is None:
        used[:] = True
    else:
        starts = np.concatenate([[0], offs[:-1]])
        owned = ghost == 0
        lens = (offs - starts)[owned]
        idx = np.concatenate([conn[s:e] for s, e in zip(starts[owned], offs[owned])]) if lens.size else np.empty(0, np.int64)
        used[idx] = True
    out = {"x": pts[used, 0], "y": pts[used, 1]}
    names = {d.get("Name"): d for d in piece.find("PointData").findall("DataArray")}
    for key, name in FIELDS.items():
        if name not in names:
            raise KeyError(f"{path}: missing point field {name}")
        arr = _decode(names[name], header_type, compressed)
        ncomp = int(names[name].get("NumberOfComponents", "1"))
        arr = arr.reshape(npts, ncomp)[:, 0]
        out[key] = arr[used]
    out["n_points"] = npts; out["n_kept"] = int(used.sum())
    return out


def read_dump(pvtu: str) -> dict:
    root = ET.parse(pvtu).getroot()
    base = os.path.dirname(pvtu)
    pieces = [os.path.join(base, p.get("Source")) for p in root.find("PUnstructuredGrid").findall("Piece")]
    parts = [read_piece(p) for p in pieces]
    res = {k: np.concatenate([q[k] for q in parts]) for k in ("x", "y", "p", "Sco2", "rho_c", "rho_w", "mu_w", "mu_c", "t")}
    tt = np.unique(res["t"])
    if tt.size != 1:
        raise ValueError(f"{pvtu}: phase1::Time not constant ({tt[:5]})")
    res["time"] = float(tt[0]); res["pieces"] = len(pieces)
    res["n_points_total"] = int(sum(q["n_points"] for q in parts)); res["n_kept"] = int(sum(q["n_kept"] for q in parts))
    st = os.stat(pvtu); res["pvtu"] = os.path.basename(pvtu); res["pvtu_size"] = st.st_size
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir"); ap.add_argument("--base", default="Visc_fingering")
    ap.add_argument("--segment", action="append", default=[], help="DIR,BASE,T_LO,T_HI (repeatable; '-' = open bound)")
    ap.add_argument("--t-max", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    if bool(a.run_dir) == bool(a.segment):
        sys.exit("give either --run-dir or one or more --segment")
    segs = []
    for s in a.segment:
        d, b, lo, hi = s.split(",")
        segs.append((d, b, -np.inf if lo == "-" else float(lo), np.inf if hi == "-" else float(hi)))
    if not segs:
        segs = [(a.run_dir, a.base, -np.inf, np.inf)]
    files, seg_of = [], {}
    for k, (d, b, _, _) in enumerate(segs):
        pat = re.compile(rf"^{re.escape(b)}_(\d+)\.pvtu$")       # numbered dumps only (not *_checkpoint.pvtu etc.)
        allf = glob.glob(os.path.join(d, f"{b}_*.pvtu"))
        fk = [f for f in allf if pat.match(os.path.basename(f))]
        if len(fk) < len(allf):
            print(f"[files] segment {k}: {len(allf) - len(fk)} non-dump pvtu ignored, e.g. {sorted(set(map(os.path.basename, allf)) - set(map(os.path.basename, fk)))[:3]}", flush=True)
        fk = sorted(fk, key=lambda f, pat=pat: int(pat.match(os.path.basename(f)).group(1)))[::a.every]
        if not fk:
            sys.exit(f"no {b}_*.pvtu in {d}")
        files += fk; seg_of.update({f: k for f in fk})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        dumps = list(ex.map(read_dump, files, chunksize=1))
    kept = []
    for f, dmp in zip(files, dumps):
        k = seg_of[f]; lo, hi = segs[k][2], segs[k][3]
        if lo < dmp["time"] <= hi:
            dmp["segment"] = k
            if len(segs) > 1:
                dmp["pvtu"] = f"seg{k}/{dmp['pvtu']}"
            kept.append(dmp)
    print(f"[segments] " + "; ".join(f"{k}: {sum(1 for x in kept if x['segment'] == k)} of {sum(1 for f in files if seg_of[f] == k)} dumps"
                                      for k in range(len(segs))), flush=True)
    dumps = sorted(kept, key=lambda d: d["time"])
    times = np.array([d["time"] for d in dumps])
    if np.any(np.diff(times) <= 0):
        dup = times[np.nonzero(np.diff(times) <= 0)[0]]
        print(f"[warn] non-increasing dump times {dup[:5]}; keeping the first occurrence", flush=True)
        _, first = np.unique(times, return_index=True); dumps = [dumps[i] for i in sorted(first)]
    dumps = [d for d in dumps if d["time"] <= a.t_max * (1 + 1e-12) + 1e-6]
    import torch
    keys = ("x", "y", "t", "p", "Sco2", "rho_c", "rho_w", "mu_w", "mu_c")
    arrays = {k: torch.from_numpy(np.concatenate([d[k] for d in dumps]).astype(np.float32)) for k in keys}
    arrays["file_id"] = torch.from_numpy(np.concatenate([np.full(d["x"].size, i, np.int32) for i, d in enumerate(dumps)]))
    n = int(arrays["x"].numel())
    tu = np.array([d["time"] for d in dumps], np.float32)
    torch.save({"arrays": arrays, "N": n, "time_unique": tu, "file_id_to_name": [d["pvtu"] for d in dumps]}, a.out)
    h = hashlib.sha256()
    with open(a.out, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    man = {"out": os.path.abspath(a.out), "sha256": h.hexdigest(), "rows": n, "dumps": len(dumps), "t_max_s": a.t_max,
           "run_dir": os.path.abspath(segs[0][0]),
           "segments": [{"run_dir": os.path.abspath(d), "base": b, "t_lo": None if np.isinf(lo) else lo, "t_hi": None if np.isinf(hi) else hi}
                        for d, b, lo, hi in segs],
           "elapsed_s": time.time() - t0,
           "per_dump": [{k: d[k] for k in ("pvtu", "pvtu_size", "time", "pieces", "n_points_total", "n_kept", "segment")} for d in dumps],
           "rule": "points referenced by non-ghost cells of every piece; xx viscosity component; float32 arrays"}
    with open(a.out + ".manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    print(f"[package] {a.out} rows={n} dumps={len(dumps)} t=[{tu[0]:.3f},{tu[-1]:.3f}] sha={man['sha256'][:16]} "
          f"elapsed={man['elapsed_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
