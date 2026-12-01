#!/usr/bin/env python
"""alaric-stat-poses: translation-space occupancy of organized Alaric pose pools.

For every organized pose file (poses-N.arc / poses-N.arc.zst, one per index, chosen with
alaric.poses.discover_organized) of each pose directory given on the command line, collect

    name, index, bucket_size, bucket M (3 x i16), nO, nP, offsets O (nO x 3 i16),
    per-offset counts C (nO x u32)

and write them as one compact .npz per directory plus a human-readable .summary.txt.
Only the header, O and C are read (alaric.poses.read_arc_header / read_arc_offsets read
a bounded prefix, 21 + 10*nO bytes, of the decompressed stream); the poses P never are.
Absolute translation of offset row i is O[i] + bucket_size * M (lattice units, spacing
sqrt(3)/3 Angstrom).  Needs the `alaric` conda env (numpy, zstandard, alaric package).

    alaric-stat-poses POSE_DIR [POSE_DIR ...] [--out-dir DIR] [--jobs N] [--force]

Load a result with load_stat(path).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time

try:
    import numpy as np
    from alaric.poses import discover_organized, read_arc_offsets
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"alaric-stat-poses: cannot import numpy/alaric ({exc}).\n"
        "Activate the `alaric` conda env (conda activate alaric) with the alaric "
        "package installed, or set PYTHONPATH to the alaric repository."
    )

FORMAT_VERSION = 1


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _scan_one(path):
    """Read one file's header plus O/C. Never touches the pose block P.

    read_arc_offsets() re-reads the header itself and raises unless sum(C) == nP,
    so calling read_arc_header() here as well would only add a third open() per
    file -- pure latency on a shared filesystem.
    """
    M, O, C, nP, bs = read_arc_offsets(path)
    m = re.match(r"^poses-(\d+)\.arc", path.name)
    return (path, int(m.group(1)), bs, M, len(O), nP, O, C)


def scan_dir(pool: str, progress: bool = True, jobs: int = 16) -> dict:
    files = discover_organized(pool)
    if not files:
        raise SystemExit(f"alaric-stat-poses: no poses-*.arc / poses-*.arc.zst in {pool}")
    allnames = {p.name for p in os.scandir(pool) if re.match(r"^poses-\d+\.arc(\.zst)?$", p.name)}
    shadowed = sorted(allnames - {p.name for p in files})
    t0, last = time.time(), 0.0
    # Each file costs an open() plus a short read; on a shared filesystem that is
    # latency, not bandwidth (~37 kB per file). Threads hide it: the blocking read
    # and the zstd frame decode both happen outside the interpreter lock. asyncio
    # would not help -- it has no async path for regular files, so aiofiles and
    # asyncio.to_thread both fall back to a thread pool anyway.
    recs: list = [None] * len(files)
    jobs = max(1, min(int(jobs), len(files)))
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool_exec:
        futures = {pool_exec.submit(_scan_one, path): i for i, path in enumerate(files)}
        done = 0
        for future in cf.as_completed(futures):
            i = futures[future]
            try:
                recs[i] = future.result()
            except Exception as exc:
                for other in futures:
                    other.cancel()
                raise SystemExit(
                    f"alaric-stat-poses: malformed or unreadable pose file {files[i]}: {exc}"
                )
            done += 1
            now = time.time()
            if progress and (now - last > 2 or done == len(files)):
                last = now
                log(f"  [{done}/{len(files)}] {files[i].name} ({now - t0:.0f}s)")
    n = len(recs)
    nO_arr = np.array([r[4] for r in recs], dtype=np.uint32)
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(nO_arr, dtype=np.int64)
    meta = {"pool_dir": os.path.abspath(pool), "shadowed": shadowed,
            "format_version": FORMAT_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return {
        "names": np.array([r[0].name for r in recs], dtype="U"),
        "index": np.array([r[1] for r in recs], dtype=np.int64),
        "compressed": np.array([r[0].name.endswith(".zst") for r in recs], dtype=bool),
        "bucket_size": np.array([r[2] for r in recs], dtype=np.uint16),
        "M": np.array([r[3] for r in recs], dtype=np.int16).reshape(n, 3),
        "nO": nO_arr,
        "nP": np.array([r[5] for r in recs], dtype=np.uint64),
        "ptr": ptr,
        "O": np.concatenate([r[6] for r in recs]).astype("<i2"),
        "C": np.concatenate([r[7] for r in recs]).astype("<u4"),
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
    }


def load_stat(path: str) -> dict:
    """Arrays of an alaric-stat-poses .npz.  Per-file slice i: O[ptr[i]:ptr[i+1]], C[...];
    absolute translation = O + bucket_size[i] * M[i]."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d.pop("meta_json")))
    return d


def voxel_pose_counts(d: dict):
    """(distinct absolute voxels (k,3) int64, poses per voxel (k,) int64) over all files."""
    ptr, n = d["ptr"], len(d["names"])
    fid = np.repeat(np.arange(n), np.diff(ptr))
    base = d["M"].astype(np.int64)[fid] * d["bucket_size"].astype(np.int64)[fid][:, None]
    xyz = d["O"].astype(np.int64) + base
    C = d["C"].astype(np.int64)
    keep = C > 0
    xyz, C = xyz[keep], C[keep]
    if len(C) == 0:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    lo = xyz.min(axis=0)
    span = [int(v) for v in (xyz.max(axis=0) - lo + 1)]
    if span[0] * span[1] * span[2] < 2**62:
        s = xyz - lo
        key = (s[:, 0] * span[1] + s[:, 1]) * span[2] + s[:, 2]
        order = np.argsort(key, kind="stable")
        sk = key[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        return xyz[order][starts], np.add.reduceat(C[order], starts)
    vox, inv = np.unique(xyz, axis=0, return_inverse=True)  # pathological ranges
    cnt = np.zeros(len(vox), np.int64)
    np.add.at(cnt, inv.ravel(), C)
    return vox, cnt


def summarize(d: dict, label: str) -> str:
    meta, n = d["meta"], len(d["names"])
    vox, cnt = voxel_pose_counts(d)
    fpb: dict = {}
    for b, m in zip(d["bucket_size"], d["M"]):
        k = (int(b), *map(int, m))
        fpb[k] = fpb.get(k, 0) + 1
    tot = int(d["nP"].sum(dtype=np.uint64))
    o = [f"pool: {label}",
         f"  files: {n} ({int(d['compressed'].sum())} .arc.zst, {int((~d['compressed']).sum())} "
         f".arc); same-index duplicates ignored: {len(meta.get('shadowed', []))}",
         f"  total poses: {tot:,} ({tot:.4g})",
         f"  bucket_size values: {sorted({int(b) for b in d['bucket_size']})}",
         f"  distinct buckets: {len(fpb):,} (max files per bucket {max(fpb.values())})",
         f"  offset rows (sum nO): {int(d['nO'].sum(dtype=np.int64)):,}; "
         f"zero-count rows: {int((d['C'] == 0).sum()):,}",
         f"  occupied translation voxels (distinct absolute O+bs*M, C>0): {len(cnt):,}"]
    if len(cnt):
        q = np.percentile(cnt, [1, 10, 50, 90, 99])
        o.append(f"  poses per occupied voxel: min {int(cnt.min()):,}  median "
                 f"{float(np.median(cnt)):,.1f}  max {int(cnt.max()):,}  mean {cnt.mean():,.1f}")
        o.append("    percentiles 1/10/50/90/99: " + " / ".join(f"{v:,.1f}" for v in q))
        o.append("    histogram (poses per voxel -> voxels, poses):")
        for e in range(int(np.floor(np.log10(cnt.max()))) + 1):
            lo_, hi_ = 10**e, 10 ** (e + 1)
            m = (cnt >= lo_) & (cnt < hi_)
            if m.any():
                o.append(f"      [{lo_:>13,}, {hi_:>14,}) voxels {int(m.sum()):>10,}  "
                         f"poses {int(cnt[m].sum()):>16,}")
        a, b = vox.min(axis=0), vox.max(axis=0)
        o.append(f"    voxel bbox (lattice units): x[{a[0]},{b[0]}] y[{a[1]},{b[1]}] z[{a[2]},{b[2]}]")
    return "\n".join(o)


def out_name(pool: str) -> str:
    absp = os.path.abspath(pool)
    parts = [p for p in absp.split("/") if p][-2:]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(parts)) or "pool"
    return f"stat-poses_{slug}_{hashlib.sha1(absp.encode()).hexdigest()[:8]}.npz"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pool_dirs", nargs="+", metavar="POSE_DIR")
    ap.add_argument("--out-dir", default=".", help="directory for the .npz/.summary.txt")
    ap.add_argument("--out", help="explicit .npz path (single POSE_DIR only)")
    ap.add_argument("--force", action="store_true", help="rescan even if the output exists")
    ap.add_argument("--jobs", type=int, default=16,
                    help="concurrent file readers (default 16); 1 = serial")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.out and len(a.pool_dirs) != 1:
        ap.error("--out needs exactly one POSE_DIR")
    os.makedirs(a.out_dir, exist_ok=True)
    for pool in a.pool_dirs:
        out = a.out or os.path.join(a.out_dir, out_name(pool))
        log(f"== {pool}")
        if os.path.exists(out) and not a.force:
            log(f"  exists, not rescanning (use --force): {out}")
        else:
            arrays = scan_dir(pool, not a.quiet, a.jobs)
            tmp = f"{out}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, out)
        d = load_stat(out)
        text = summarize(d, pool)
        with open(out[:-4] + ".summary.txt", "w") as fh:
            fh.write(text + "\n")
        print(text)
        print(f"  wrote {out} ({os.path.getsize(out):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
