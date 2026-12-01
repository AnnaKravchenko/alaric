"""Rigorous lower-bound prefilter of the energy-filter action.

Before any pose is converted or scored, every pose of the input pool gets a lower bound of
its ATTRACT nonbon8 energy: the sum, over its ligand beads, of a precomputed per-cell bound
``G[type](cell)`` (``lowerbound/lowerbound.c`` has the derivation). A pose whose bound
exceeds ``threshold + MARGIN`` cannot pass the energy filter and is dropped; only the
survivors (typically well under 1% of an anchor pool) go through minfor. The bound sums
over all receptor beads with no cutoff, and the energy-filter scores have no
electrostatics (no charges are passed to minfor), so a dropped pose always has an energy
above the threshold.

The cell lattice is the translation lattice divided by ``CELL_DIVISOR``, so a bead's cell
is ``round(R x / cell) + CELL_DIVISOR * k`` for a pose translated by ``GRID_SPACING * k``.
The grid covers every cell a bead can reach from the occupied translations of the input.
Beads are looked up one at a time and a pose is dropped as soon as the partial sum plus
the per-type floors of the remaining beads exceeds the limit (early abort). The survivor
set does not depend on the bead order, the thread count or the grid split.

See documents/best-energy-grid.md for the measurements behind these choices.
"""
from __future__ import annotations

import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_KERNEL_DIR = _HERE / "lowerbound"
_LIBRARY = _KERNEL_DIR / "liblowerbound.so"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

GRID_SPACING = math.sqrt(3.0) / 3.0
CELL_DIVISOR = 3          # cell = GRID_SPACING / 3 = 0.19 A
SUBBOXES = 2              # sub-boxes per cell edge for atoms within NEAR_RADIUS
NEAR_RADIUS = 6.0
FAR_RADIUS = 16.0         # atoms this far from a block of BLOCK_CELLS^3 cells: bounded per block
BLOCK_CELLS = 4
MARGIN = 0.05             # covers grid-scorer and float32 differences against the exact energy
MAX_GRID_BYTES = 2 << 30  # one grid per group of pose files that fits in this
ORDER_SAMPLE = 1 << 16    # poses used to choose the bead lookup order
PREFILTER_BATCH_SIZE = 64_000_000  # bound the work between progress checks
PREFILTER_REPORT_INTERVAL = 10.0  # seconds between updates within a pose file
DUMMY_TYPE = 99
_MAX_TYPES = 16
_MAX_BEADS = 32
_NPAR = 5

_p, _i64, _i32, _f64 = C.c_void_p, C.c_int64, C.c_int32, C.c_double
_lib_handle = None


def _lib():
    global _lib_handle
    if _lib_handle is None:
        # make is a no-op when the library is current; it links atomically.
        subprocess.run(["make", "-s", "-C", str(_KERNEL_DIR), _LIBRARY.name], check=True,
                       stdout=subprocess.DEVNULL)
        lib = C.CDLL(str(_LIBRARY))
        lib.lb_grid_new.restype = _p
        lib.lb_grid_new.argtypes = [_p, _p, _f64, C.c_int]
        lib.lb_grid_free.argtypes = [_p]
        lib.lb_grid_floor.argtypes = [_p, _p]
        lib.lb_grid_copy.argtypes = [_p, _p]
        lib.lb_grid_build.restype = C.c_int
        lib.lb_grid_build.argtypes = [_p, _p, _i64, _p, _p, C.c_int, _f64, _f64, C.c_int, C.c_int]
        lib.lb_filter_new.restype = _p
        lib.lb_filter_new.argtypes = [_p, _p, _i64, C.c_int, _p, C.c_int, _p, _i64, _p, _p, _f64, _f64]
        lib.lb_filter_free.argtypes = [_p]
        lib.lb_filter_run.restype = C.c_int
        lib.lb_filter_run.argtypes = [_p, _i64, _p, _p, _i64, _p, _i32, C.c_int, _p, _p, _p]
        lib.lb_filter_hits.restype = C.c_int
        lib.lb_filter_hits.argtypes = [_p, _i64, _p, _p, _i64, _p, _i32, C.c_int, _p]
        _lib_handle = lib
    return _lib_handle


def _ptr(array: np.ndarray) -> int:
    return array.ctypes.data


# ---------------------------------------------------------------- force field

def pair_parameters(receptor_types: np.ndarray, grid_types: np.ndarray, attract_par_npz) -> np.ndarray:
    """(n_receptor, n_grid_types, 5) float64: rc, ac, ivor, emin, rmin2 per pair.

    The same parameters, and the same formulas, as minfor's nonbon8 kernel. Pairs with
    rc == ac == 0 (e.g. the dummy type 99) contribute nothing.
    """
    par = np.load(attract_par_npz)
    rc = np.asarray(par["rc"], dtype=np.float64)
    ac = np.asarray(par["ac"], dtype=np.float64)
    ivor = np.asarray(par["ivor"], dtype=np.float64)
    rt = np.asarray(receptor_types, dtype=np.int64).ravel() - 1
    lt = np.asarray(grid_types, dtype=np.int64).ravel() - 1
    if rt.min(initial=0) < 0 or lt.min(initial=0) < 0 or rt.max(initial=0) >= rc.shape[0] \
            or lt.max(initial=0) >= rc.shape[1]:
        raise ValueError("atom type outside the force-field table")
    prc, pac, piv = rc[np.ix_(rt, lt)], ac[np.ix_(rt, lt)], ivor[np.ix_(rt, lt)]
    zero = (prc == 0.0) & (pac == 0.0)
    if np.any(~zero & ~((prc > 0.0) & (pac > 0.0))) or not np.all(np.isfinite(piv)):
        raise ValueError("lower bound needs rc, ac > 0 (or both 0) for every pair")
    with np.errstate(divide="ignore", invalid="ignore"):
        emin = np.where(zero, 0.0, -27.0 * pac**4 / (256.0 * prc**3))
        rmin2 = np.where(zero, 0.0, 4.0 * prc / (3.0 * pac))
    return np.ascontiguousarray(np.stack([prc, pac, piv, emin, rmin2], axis=-1))


# ---------------------------------------------------------------- grid

class Grid:
    """Per-cell lower bounds for the cells reachable from a set of translation voxels."""

    def __init__(self, voxels: np.ndarray, rmax: float, receptor_xyz: np.ndarray, params: np.ndarray, *,
                 nthreads: int, divisor: int = CELL_DIVISOR, subboxes: int = SUBBOXES):
        from scipy.ndimage import distance_transform_edt

        voxels = np.asarray(voxels, dtype=np.int64).reshape(-1, 3)
        if not len(voxels):
            raise ValueError("no occupied translations")
        self.ntypes = params.shape[1]
        if not 1 <= self.ntypes <= _MAX_TYPES:
            raise ValueError(f"lower bound supports 1..{_MAX_TYPES} ligand bead types")
        self.cell = GRID_SPACING / divisor
        # A bead is within rmax of its translation point, so its cell centre is within
        # rmax + half a cell diagonal of it.
        reach = rmax + self.cell * math.sqrt(3.0) / 2.0
        pad = int(math.ceil(reach / self.cell)) + 1
        seeds = divisor * voxels
        self.origin = seeds.min(axis=0) - pad
        self.shape = seeds.max(axis=0) + pad - self.origin + 1
        occupied = np.ones(tuple(self.shape), dtype=bool)
        occupied[tuple((seeds - self.origin).T)] = False
        distance = distance_transform_edt(occupied, sampling=self.cell)
        self.mask = np.ascontiguousarray(distance <= reach * (1.0 + 1e-12), dtype=np.uint8)
        del occupied, distance
        self.cells = int(self.mask.sum())
        lib = _lib()
        shape = np.ascontiguousarray(self.shape, dtype=np.int64)
        origin = np.ascontiguousarray(self.origin, dtype=np.int64)
        self._handle = lib.lb_grid_new(_ptr(shape), _ptr(origin), self.cell, self.ntypes)
        if not self._handle:
            raise MemoryError("could not allocate the lower-bound grid")
        xyz = np.ascontiguousarray(receptor_xyz, dtype=np.float64).reshape(-1, 3)
        params = np.ascontiguousarray(params, dtype=np.float64)
        if params.shape != (len(xyz), self.ntypes, _NPAR):
            raise ValueError("pair parameters do not match the receptor")
        status = lib.lb_grid_build(self._handle, _ptr(self.mask), len(xyz), _ptr(xyz), _ptr(params),
                                   int(subboxes), NEAR_RADIUS, FAR_RADIUS, BLOCK_CELLS, int(nthreads))
        if status:
            raise RuntimeError(f"lower-bound grid build failed ({status})")
        self.floor = np.empty(self.ntypes, dtype=np.float64)
        lib.lb_grid_floor(self._handle, _ptr(self.floor))
        if not np.all(np.isfinite(self.floor)):
            raise RuntimeError("lower-bound grid has no cells")

    def values(self) -> np.ndarray:
        """A copy of G, (ntypes, *shape) float32, NaN outside the mask (for tests)."""
        out = np.empty((self.ntypes, *self.shape), dtype=np.float32)
        _lib().lb_grid_copy(self._handle, _ptr(out))
        return out

    def close(self):
        if getattr(self, "_handle", None):
            _lib().lb_grid_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


def grid_bytes(voxels: np.ndarray, rmax: float, ntypes: int, divisor: int = CELL_DIVISOR) -> int:
    cell = GRID_SPACING / divisor
    pad = int(math.ceil((rmax + cell * math.sqrt(3.0) / 2.0) / cell)) + 1
    seeds = divisor * np.asarray(voxels, dtype=np.int64).reshape(-1, 3)
    extent = seeds.max(axis=0) - seeds.min(axis=0) + 2 * pad + 1
    return int(np.prod(extent)) * ntypes * 4


# ---------------------------------------------------------------- filter

class Filter:
    """Early-abort lookups of whole poses (.arc rows) in a Grid."""

    def __init__(self, grid: Grid, ligand_xyz: np.ndarray, bead_slots: np.ndarray, library, *,
                 limit: float, order: np.ndarray | None = None):
        lib = _lib()
        self.grid = grid
        self.ligand = np.ascontiguousarray(ligand_xyz, dtype=np.float64)
        nconf, nbeads, _ = self.ligand.shape
        if not 1 <= nbeads <= _MAX_BEADS:
            raise ValueError(f"lower bound supports 1..{_MAX_BEADS} ligand beads")
        self.nbeads = nbeads
        self.slots = np.ascontiguousarray(bead_slots, dtype=np.int32)
        rot = np.asarray(library.rotaconformers)
        if rot.ndim == 2 and rot.shape[1] == 3:
            rot_matrix = 0
        elif rot.ndim == 3 and rot.shape[1:] == (3, 3):
            rot_matrix = 1
        else:
            raise ValueError(f"unsupported rotamer shape {rot.shape}")
        self.rot = np.ascontiguousarray(rot, dtype=np.float32)
        self.rot_end = np.ascontiguousarray(library.rotaconformers_index, dtype=np.int64)
        if len(self.rot_end) != nconf:
            raise ValueError("library and ligand ensemble have different conformer counts")
        self.order = np.ascontiguousarray(np.arange(nbeads) if order is None else order, dtype=np.int32)
        if sorted(self.order.tolist()) != list(range(nbeads)):
            raise ValueError("bead order must be a permutation")
        self.limit = float(limit)
        self._handle = lib.lb_filter_new(grid._handle, _ptr(self.ligand), nconf, nbeads, _ptr(self.rot),
                                         rot_matrix, _ptr(self.rot_end), len(self.rot), _ptr(self.order),
                                         _ptr(self.slots), self.limit, GRID_SPACING)
        if not self._handle:
            raise ValueError("invalid lower-bound filter setup")

    @staticmethod
    def _arrays(M, O, P):
        return (np.ascontiguousarray(P, dtype=np.uint16), np.ascontiguousarray(O, dtype=np.int16),
                np.ascontiguousarray(M, dtype=np.int32))

    def run(self, M, O, bucket, P, *, nthreads: int):
        """Returns (mask, sum of lookups, error count, first error row); mask 1 = survivor."""
        P, O, M = self._arrays(M, O, P)
        mask = np.empty(len(P), dtype=np.uint8)
        out = np.zeros(3, dtype=np.int64)
        _lib().lb_filter_run(self._handle, len(P), _ptr(P), _ptr(O), len(O), _ptr(M), int(bucket),
                             int(nthreads), _ptr(mask), None, _ptr(out))
        return mask, int(out[0]), int(out[1]), int(out[2])

    def hits(self, M, O, bucket, P, *, nthreads: int) -> np.ndarray:
        """(n, nbeads) float32 bead values in ligand bead order; NaN for invalid poses."""
        P, O, M = self._arrays(M, O, P)
        hits = np.empty((len(P), self.nbeads), dtype=np.float32)
        _lib().lb_filter_hits(self._handle, len(P), _ptr(P), _ptr(O), len(O), _ptr(M), int(bucket),
                              int(nthreads), _ptr(hits))
        return hits

    def close(self):
        if getattr(self, "_handle", None):
            _lib().lb_filter_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


def bead_order(hits: np.ndarray, floors: np.ndarray, limit: float) -> np.ndarray:
    """Beads most likely to end a pose on their own first.

    Bead b ends a pose as the first lookup when its value exceeds the limit minus the
    floors of all other beads. The order only changes speed, never the survivors.
    """
    hits = np.asarray(hits, dtype=np.float64)
    floors = np.asarray(floors, dtype=np.float64)
    trigger = limit - (floors.sum() - floors)
    valid = np.all(np.isfinite(hits), axis=1)
    if not valid.any():
        return np.arange(hits.shape[1], dtype=np.int32)
    h = hits[valid]
    alone = (h > trigger[None, :]).mean(axis=0)
    typical = np.median(h, axis=0)
    return np.lexsort((np.arange(h.shape[1]), -typical, -alone)).astype(np.int32)


# ---------------------------------------------------------------- pose pool

def _pose_files(pose_dir: Path, pose_range: tuple[int, int] | None):
    """[(path, global start, first row, stop row)] of the files overlapping the range."""
    from poses import discover_organized, read_arc_header

    paths = discover_organized(pose_dir)
    if not paths:
        raise FileNotFoundError(f"No organized poses-*.arc files found in {pose_dir}")
    start = 0
    lo, hi = (0, None) if pose_range is None else (pose_range[0] - 1, pose_range[1])
    selected = []
    for path in paths:
        n = int(read_arc_header(path)[2])
        a, b = max(lo, start), n + start if hi is None else min(hi, start + n)
        if a < b:
            selected.append((path, start, a - start, b - start))
        start += n
    return selected, start


def _occupied(path: Path) -> np.ndarray:
    from poses import read_arc_offsets

    M, O, Cn, _, bucket = read_arc_offsets(path)
    return O[Cn > 0].astype(np.int64) + int(bucket) * M.astype(np.int64)


def _groups(files, rmax: float, ntypes: int, max_bytes: int):
    """Consecutive pose files grouped so that each group's grid fits in max_bytes."""
    groups, current, voxels = [], [], None
    for item in files:
        occ = _occupied(item[0])
        merged = occ if voxels is None else np.concatenate([voxels, occ])
        if current and grid_bytes(merged, rmax, ntypes) > max_bytes:
            groups.append((current, np.unique(voxels, axis=0)))
            current, merged = [], occ
        current.append(item)
        voxels = merged
    if current:
        groups.append((current, np.unique(voxels, axis=0)))
    return groups


def prefilter(pose_dir, work, *, sequence: str, exclude: list[str], threshold: float,
              pose_range: tuple[int, int] | None = None, nthreads: int = 1,
              attract_par_npz=None, max_grid_bytes: int = MAX_GRID_BYTES,
              minfor_output_prefix: Path | None = None):
    """Return (survivor ids, stats) for the poses of ``pose_dir`` (optionally a 1-based range).

    ``work`` must hold receptor-coor.npy, receptor-atomtypes.npy, ligand-ensemble.npy and
    ligand-atomtypes.npy, as prepared for minfor. Survivor ids are 0-based global pose ids,
    ascending, as uint64. Poses outside ``pose_range`` are not returned.
    If ``minfor_output_prefix`` is given and any poses survive, write their converted
    arrays in the same order using the rows already read by the scan.
    """
    from convert_poses import _load_library, convert_pose_chunks, save_converted_poses
    from poses import decode_pose_rows, read_arc_file

    pose_dir, work = Path(pose_dir), Path(work)
    if attract_par_npz is None:
        attract_par_npz = _HERE.parent / "attract-jax" / "attract-original" / "attract-par.npz"
    t0 = time.perf_counter()
    rxyz = np.load(work / "receptor-coor.npy").astype(np.float64).reshape(-1, 3)
    rtypes = np.load(work / "receptor-atomtypes.npy").astype(np.int64).ravel()
    ligand = np.load(work / "ligand-ensemble.npy").astype(np.float64)
    ltypes = np.load(work / "ligand-atomtypes.npy").astype(np.int64).ravel()
    if ligand.ndim != 3 or ligand.shape[1:] != (len(ltypes), 3) or len(rxyz) != len(rtypes):
        raise ValueError("unexpected receptor or ligand arrays")
    # Type 99 is ATTRACT's dummy bead; minfor drops it on both sides.
    rxyz, rtypes = rxyz[rtypes != DUMMY_TYPE], rtypes[rtypes != DUMMY_TYPE]
    ligand, ltypes = ligand[:, ltypes != DUMMY_TYPE], ltypes[ltypes != DUMMY_TYPE]
    grid_types, slots = np.unique(ltypes, return_inverse=True)
    params = pair_parameters(rtypes, grid_types, attract_par_npz)
    live = ~np.all((params[..., 0] == 0.0) & (params[..., 1] == 0.0), axis=1)
    rxyz, params = rxyz[live], params[live]
    rmax = float(np.linalg.norm(ligand, axis=2).max())
    limit = float(threshold) + MARGIN

    files, total = _pose_files(pose_dir, pose_range)
    count = sum(stop - first for _, _, first, stop in files)
    stats: dict[str, Any] = {"method": "lower-bound", "version": 1, "cell_divisor": CELL_DIVISOR,
                             "subboxes": SUBBOXES, "margin": MARGIN, "input_count": int(count)}
    if not count:
        stats.update(survivor_count=0, lookups=0, grids=0, grid_cells=0)
        return np.empty(0, dtype=np.uint64), stats

    library = _load_library(sequence, exclude)
    survivors, lookups, cells, order = [], 0, 0, None
    survivor_chunks = []
    print(f"Energy filter: preparing lower-bound grids for {count:,} poses",
          file=sys.stderr, flush=True)
    groups = _groups(files, rmax, len(grid_types), max_grid_bytes)
    t_build = t_filter = 0.0
    processed = 0
    for group_index, (group_files, voxels) in enumerate(groups, 1):
        label = f"lower-bound grid {group_index}/{len(groups)}"
        print(f"Energy filter: building {label}", file=sys.stderr, flush=True)
        tb = time.perf_counter()
        grid = Grid(voxels, rmax, rxyz, params, nthreads=nthreads)
        t_build += time.perf_counter() - tb
        cells += grid.cells
        tf = time.perf_counter()
        print(f"Energy filter: built {label} ({grid.cells:,} cells), scanning poses",
              file=sys.stderr, flush=True)
        last_report = tf
        with ThreadPoolExecutor(1) as reader:
            pending = reader.submit(read_arc_file, group_files[0][0])
            filt = None
            for index, (path, start, first, stop) in enumerate(group_files):
                M, O, _, P, bucket = pending.result()
                if index + 1 < len(group_files):
                    pending = reader.submit(read_arc_file, group_files[index + 1][0])
                P = P[first:stop]
                if filt is None:
                    if order is None:
                        step = max(1, len(P) // ORDER_SAMPLE)
                        probe = Filter(grid, ligand, slots, library, limit=limit)
                        hits = probe.hits(M, O, bucket, P[::step][:ORDER_SAMPLE], nthreads=nthreads)
                        probe.close()
                        order = bead_order(hits, grid.floor[slots], limit)
                    filt = Filter(grid, ligand, slots, library, limit=limit, order=order)
                for batch_start in range(0, len(P), PREFILTER_BATCH_SIZE):
                    batch = P[batch_start:batch_start + PREFILTER_BATCH_SIZE]
                    mask, nlook, nerr, first_err = filt.run(M, O, bucket, batch, nthreads=nthreads)
                    if nerr:
                        raise RuntimeError(f"lower bound: {nerr} invalid pose(s) in a batch of {path.name}, "
                                           f"first at row {first + batch_start + first_err}")
                    lookups += nlook
                    rows = np.flatnonzero(mask)
                    survivors.append(rows.astype(np.uint64) + np.uint64(start + first + batch_start))
                    if minfor_output_prefix is not None and rows.size:
                        survivor_chunks.append(decode_pose_rows(M, O, batch[rows], bucket))
                    processed += len(batch)
                    now = time.perf_counter()
                    if batch_start + len(batch) == len(P) or now - last_report >= PREFILTER_REPORT_INTERVAL:
                        print(f"Energy filter: lower bound processed {processed:,}/{count:,} poses "
                              f"({processed / count:.1%}) in {path.name}", file=sys.stderr, flush=True)
                        last_report = now
            filt.close()
        grid.close()
        t_filter += time.perf_counter() - tf
    kept = np.concatenate(survivors)
    stats.update(survivor_count=int(len(kept)), lookups=int(lookups), grids=len(groups), grid_cells=int(cells))
    print(f"Energy filter: lower bound kept {len(kept)} of {count} poses "
          f"({lookups / count:.2f} lookups per pose, bead order {order.tolist()}; grids {t_build:.1f} s, "
          f"filter {t_filter:.1f} s, total {time.perf_counter() - t0:.1f} s)", file=sys.stderr, flush=True)
    if minfor_output_prefix is not None and len(kept):
        start_conversion = time.perf_counter()
        arrays = convert_pose_chunks(survivor_chunks, len(kept), library)
        save_converted_poses(minfor_output_prefix, *arrays)
        print(f"Energy filter: converted {len(kept):,} survivors in "
              f"{time.perf_counter() - start_conversion:.2f} s", file=sys.stderr, flush=True)
    return kept, stats
