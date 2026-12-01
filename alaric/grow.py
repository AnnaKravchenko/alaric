from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import sqrt
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Callable, Iterable, Iterator, Sequence

# Grow's matrix products have an inner dimension of k=9, so multi-threaded BLAS adds
# more scheduling overhead than useful parallelism. Grow parallelizes over target
# conformers with a fork pool instead (--nprocs, which defaults to the CPU allocation),
# so keep BLAS single-threaded unless the caller explicitly overrides these.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from library import config, load_crmsds
from nprocs import default_nprocs
from poses import PoseReader, PoseWriter, discover_organized
from anchor_constants import BOUNDARY_RECOMPUTE_TOLERANCE, validate_ovrmsd


GRID_SPACING = sqrt(3.0) / 3.0
MAX_OVERLAP_RMSD = 1.3
ROTAMER_BATCH_SIZE = 4096
RMSD_BOUNDARY_TOLERANCE = 2e-6
# Grow decides most poses from a float32 trace SD and recomputes only those near a
# threshold, with order-fixed arithmetic (_rotate_fixed_order). The trace SD's error
# reaches ~1e-5 A RMSD (measured on the 1cvj pools, 2026-12-01), and its last bits
# depend on the BLAS kernel and the block shape. Inside A11's 1e-5 A recompute zone,
# that would let the block size and the CPU decide which poses survive. Grow therefore
# recomputes a 10x wider zone, which contains A11's.
TRACE_RMSD_BOUNDARY_TOLERANCE = 1e-4
assert TRACE_RMSD_BOUNDARY_TOLERANCE >= BOUNDARY_RECOMPUTE_TOLERANCE
# Upper bound, in MiB, on the block of float32 trace scores (source rotamers x target
# rotamers) that the kernel computes and thresholds at once. Non-load-bearing: it never
# changes the result, only the memory per worker and how well the passes over the
# block stay in cache. Chosen from the cluster node benchmark (2026-12-01, full
# frag7-anchor-grown run, all cores): on the EPYC 9135 node 2 MiB was fastest (30.4x on
# 32 cores; 32 MiB only 17.8x). On the E5-2680 v4 node, 1 MiB was 5% faster than 2.
DEFAULT_TRACE_BLOCK_MB = 2.0


@dataclass(frozen=True)
class TranslationSets:
    thresholds: np.ndarray
    offsets: tuple[np.ndarray, ...]
    max_grid_discretization_sd_per_atom: float


@dataclass(frozen=True)
class SourcePool:
    conformers: np.ndarray
    rotamers: np.ndarray
    translations: np.ndarray
    source_ids: np.ndarray
    unique_conformers: np.ndarray
    conformer_starts: np.ndarray
    conformer_counts: np.ndarray


@dataclass(frozen=True)
class SourceConformerCache:
    conformer: int
    coords: np.ndarray
    centered: np.ndarray
    mean0: np.ndarray
    pose_trace: float
    rotamer_indices: np.ndarray
    rotamer_matrices: np.ndarray
    rotamer_flat: np.ndarray
    mean_rotated: np.ndarray
    instance_translations: np.ndarray
    instance_source_ids: np.ndarray
    instance_starts: np.ndarray
    instance_counts: np.ndarray


@dataclass(frozen=True)
class GrowthLayout:
    source_mask: tuple[bool, bool]
    target_mask: tuple[bool, bool]
    crmsd_ab: str
    crmsd_bc: str
    source_on_rows: bool


RestrictIndex = dict[int, dict[int, np.ndarray]]
# Poses per read step when scanning a restrict pose dir. Only sizes the transient
# per-chunk arrays; the filesystem request size is poses.ARC_STREAM_READ_SIZE.
RESTRICT_CHUNK_POSES = 2_000_000


def _existing_dir(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    if not p.is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {path}")
    return path


def _dinucleotide_sequence(seq: str) -> str:
    seq = seq.strip().upper()
    if len(seq) != 2:
        raise argparse.ArgumentTypeError("dinucleotide sequence must have length 2")
    allowed = set("ACGU")
    if any(ch not in allowed for ch in seq):
        raise argparse.ArgumentTypeError(
            "dinucleotide sequence must contain only A/C/G/U"
        )
    return seq


def _pdb_code(code: str) -> str:
    code = code.strip()
    if len(code) != 4 or not code[0].isdigit() or not code[1:].isalnum():
        raise argparse.ArgumentTypeError(
            "PDB codes must be 4 chars: one digit + 3 alphanumeric characters"
        )
    return code.upper()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grow",
        description="Grow a source pose pool into a target pose pool using pooled trace-SD matching.",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show a full traceback on errors."
    )
    parser.add_argument(
        "--source-poses",
        required=True,
        type=_existing_dir,
        help="Source pose directory (organized or unorganized alaric .arc files).",
    )
    parser.add_argument(
        "--source-sequence",
        required=True,
        type=_dinucleotide_sequence,
        help="Source dinucleotide sequence.",
    )
    parser.add_argument(
        "--target-sequence",
        required=True,
        type=_dinucleotide_sequence,
        help="Target dinucleotide sequence.",
    )
    parser.add_argument(
        "--direction",
        required=True,
        choices=("forward", "backward"),
        help="Growth direction relative to the source fragment.",
    )
    parser.add_argument(
        "--crmsd",
        required=True,
        type=float,
        help="cRMSD threshold for conformer pre-filtering.",
    )
    parser.add_argument(
        "--ov-rmsd",
        required=True,
        type=float,
        help="Whole-pose RMSD threshold.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory where unorganized .arc.zst pose shards are written.",
    )
    parser.add_argument(
        "--restrict-poses",
        type=_existing_dir,
        default=None,
        help="Optional organized target pose directory restricting generated output poses.",
    )
    parser.add_argument(
        "--conformer",
        type=int,
        default=None,
        metavar="N",
        help="Restrict generated target poses to a single 1-based target conformer index.",
    )
    parser.add_argument(
        "--pose-range",
        nargs=2,
        type=int,
        default=None,
        metavar=("FIRST", "LAST"),
        help=(
            "Restrict to source poses with 1-based indices FIRST..LAST inclusive. "
            "Multiple grow instances can write to the same output directory using "
            "non-overlapping ranges."
        ),
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=50_000_000,
        metavar="N",
        help=(
            "Approximate weighted pose cache before flushing to disk, in total over "
            "all worker processes (each gets an equal share); unsorted poses count "
            "as 7 and sorted as 1 (default: 50000000)."
        ),
    )
    parser.add_argument(
        "--bucket-size",
        type=int,
        default=16,
        metavar="N",
        help="Grid bucket edge length written into each .arc header (default: 16).",
    )
    parser.add_argument(
        "--unorganized-subdirs",
        action="store_true",
        help=(
            "Write unorganized shards as unorganized-PID/RANDOM.arc.zst "
            "instead of flat unorganized-PID-RANDOM.arc.zst."
        ),
    )
    parser.add_argument(
        "--test-seed",
        type=int,
        default=0,
        help="Random seed for test options (default: 0).",
    )
    parser.add_argument(
        "--test-conformers",
        type=int,
        default=None,
        metavar="N",
        help="If set, reduce the target conformer library to N elements selected at random.",
    )
    parser.add_argument(
        "--test-rotamers",
        type=int,
        default=None,
        metavar="M",
        help="If set, reduce target conformer rotamer lists to M shared positions.",
    )
    parser.add_argument(
        "--nprocs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of parallel worker processes. They share the fragment library "
            "and claim target conformers one at a time, largest first, writing to "
            "the same output directory (default: the CPU allocation, e.g. "
            "SLURM_CPUS_PER_TASK; see nprocs.py)."
        ),
    )
    parser.add_argument(
        "--target-chunk",
        nargs=2,
        type=int,
        default=None,
        metavar=("IDX", "N"),
        help=(
            "Process only chunk IDX (1-based) of N contiguous target-conformer "
            "ranges, balanced by estimated work. The N chunks of one job (same "
            "inputs and options) partition its target conformers and may write to "
            "the same output directory."
        ),
    )
    parser.add_argument(
        "--trace-block-mb",
        type=float,
        default=DEFAULT_TRACE_BLOCK_MB,
        metavar="MB",
        help=(
            "Upper bound on the block of float32 trace scores computed at once per "
            "worker, in MiB. Never changes the result "
            f"(default: {DEFAULT_TRACE_BLOCK_MB:g})."
        ),
    )
    parser.add_argument(
        "--pdb-exclude",
        nargs="+",
        default=[],
        type=_pdb_code,
        metavar="PDB",
        help="One or more PDB codes to exclude from the target fragment library and cRMSD matrix.",
    )
    return parser


def _rotamers_to_matrices(rotamers: np.ndarray) -> np.ndarray:
    if rotamers.ndim == 3 and rotamers.shape[1:] == (3, 3):
        return rotamers.astype(np.float32, copy=False)
    if rotamers.ndim == 2 and rotamers.shape[1] == 3:
        return Rotation.from_rotvec(rotamers).as_matrix().astype(np.float32, copy=False)
    raise ValueError(
        "Unsupported rotamer representation; expected shape [N,3] rotvec or [N,3,3] matrix"
    )


def _precompute_translation_sets() -> TranslationSets:
    thresholds = []
    offsets = []
    threshold = 0.0
    while threshold <= MAX_OVERLAP_RMSD:
        thresholds.append(threshold)
        threshold += GRID_SPACING
    thresholds.append(threshold)

    extrusion = np.stack(
        np.meshgrid(
            np.arange(-1, 2, dtype=np.int16),
            np.arange(-1, 2, dtype=np.int16),
            np.arange(-1, 2, dtype=np.int16),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    for threshold in thresholds:
        n = int(np.ceil(threshold / GRID_SPACING))
        axis = np.arange(-n, n + 1, dtype=np.int16)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
            -1, 3
        )
        if threshold == 0.0:
            base = grid[np.zeros(len(grid), dtype=bool)]
        else:
            distances = np.linalg.norm(grid.astype(np.float32) * GRID_SPACING, axis=1)
            base = grid[distances < threshold]
        if len(base) == 0:
            extruded = np.empty((0, 3), dtype=np.int16)
        else:
            candidates = (base[:, None, :] + extrusion[None, :, :]).reshape(-1, 3)
            extruded = np.unique(candidates, axis=0).astype(np.int16, copy=False)
        offsets.append(extruded)

    max_grid_discretization_sd_per_atom = 3 * (0.5 * GRID_SPACING) ** 2
    return TranslationSets(
        thresholds=np.asarray(thresholds, dtype=np.float32),
        offsets=tuple(offsets),
        max_grid_discretization_sd_per_atom=max_grid_discretization_sd_per_atom,
    )


def _select_translation_set_index(
    translation_sets: TranslationSets,
    remaining_sd: np.ndarray,
    natoms: int,
) -> np.ndarray:
    radii = np.sqrt(np.maximum(remaining_sd, 0.0) / natoms)
    indices = np.searchsorted(translation_sets.thresholds, radii, side="right")
    return np.minimum(indices, len(translation_sets.offsets) - 1)


def _rmsd_tolerance_to_sd_tolerance(
    natoms: int,
    rmsd: np.ndarray | float,
    tolerance: float,
) -> np.ndarray | float:
    return natoms * (2.0 * np.asarray(rmsd) * tolerance + tolerance * tolerance)


def _sort_source_rows(
    conformers: np.ndarray,
    rotamers: np.ndarray,
    translations: np.ndarray,
    source_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(rotamers, kind="stable")
    order = order[np.argsort(conformers[order], kind="stable")]
    return conformers[order], rotamers[order], translations[order], source_ids[order]


def _load_source_pool(
    source_poses: str | Path,
    pose_range: tuple[int, int] | None,
) -> SourcePool:
    kwargs: dict = {}
    if pose_range is not None:
        kwargs["pose_range"] = pose_range
    reader = PoseReader(source_poses, **kwargs)

    all_conformers: list[np.ndarray] = []
    all_rotamers: list[np.ndarray] = []
    all_translations: list[np.ndarray] = []
    all_source_ids: list[np.ndarray] = []
    cursor = reader.start0
    for chunk in reader.iter_chunks():
        all_conformers.append(chunk.conformers.copy())
        all_rotamers.append(chunk.rotamers.copy())
        all_translations.append(chunk.translations_grid.copy())
        stop = cursor + len(chunk)
        if stop > np.iinfo(np.uint32).max + 1:
            raise ValueError("source pose index exceeds uint32 provenance range")
        all_source_ids.append(np.arange(cursor, stop, dtype=np.uint32))
        cursor = stop

    if not all_conformers:
        raise ValueError("No poses found in source directory")

    conformers = np.concatenate(all_conformers)
    rotamers = np.concatenate(all_rotamers)
    translations = np.concatenate(all_translations)
    source_ids = np.concatenate(all_source_ids)

    conformers, rotamers, translations, source_ids = _sort_source_rows(
        conformers, rotamers, translations, source_ids
    )
    unique_conformers, conformer_starts, conformer_counts = np.unique(
        conformers,
        return_index=True,
        return_counts=True,
    )
    return SourcePool(
        conformers=conformers,
        rotamers=rotamers,
        translations=translations,
        source_ids=source_ids,
        unique_conformers=unique_conformers.astype(np.int64, copy=False),
        conformer_starts=conformer_starts.astype(np.int64, copy=False),
        conformer_counts=conformer_counts.astype(np.int64, copy=False),
    )


def _resolve_growth_layout(
    source_sequence: str,
    target_sequence: str,
    direction: str,
) -> GrowthLayout:
    if direction == "forward":
        return GrowthLayout(
            source_mask=(False, True),
            target_mask=(True, False),
            crmsd_ab=source_sequence,
            crmsd_bc=target_sequence,
            source_on_rows=True,
        )
    return GrowthLayout(
        source_mask=(True, False),
        target_mask=(False, True),
        crmsd_ab=target_sequence,
        crmsd_bc=source_sequence,
        source_on_rows=False,
    )


def _stable_pose_order(rotamers: np.ndarray, translations: np.ndarray) -> np.ndarray:
    if len(rotamers) != len(translations):
        raise ValueError("rotamers and translations must have the same length")
    if len(rotamers) == 0:
        return np.empty((0,), dtype=np.int64)
    return np.lexsort(
        (
            translations[:, 2],
            translations[:, 1],
            translations[:, 0],
            rotamers,
        )
    ).astype(np.int64, copy=False)


def _pack_translations(translations: np.ndarray) -> np.ndarray:
    grid = np.asarray(translations, dtype=np.int16)
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("translations must have shape [N,3]")
    shifted = grid.astype(np.uint16, copy=False).astype(np.uint64, copy=False)
    return (shifted[:, 0] << np.uint64(32)) | (
        shifted[:, 1] << np.uint64(16)
    ) | shifted[:, 2]


def _restrict_stage(message: str, *, progress: bool) -> None:
    """Name a phase that has no granularity to report, so a long pause is explainable."""
    if progress:
        print(f"      restrict: {message}", file=sys.stderr, flush=True)


def _load_restrict_index(
    restrict_poses: str | Path,
    *,
    chunk_poses: int = RESTRICT_CHUNK_POSES,
    progress: bool = True,
) -> RestrictIndex:
    """Map every (conformer, rotamer) in a pose dir to its sorted, unique translations.

    Grouped once, globally, rather than per read chunk. Grouping per chunk costs one
    Python iteration (plus a small allocation) per *distinct pair per chunk*, which for
    a pool with many distinct pairs is one per pose -- 174M of them for a 177-megapose
    restrict pool, dwarfing the time spent actually reading it. Here the pass over poses
    is pure NumPy and the Python loop runs once per distinct pair.

    Peak memory is ~28 bytes/pose: the two key columns, the sort permutation, and the
    reordering copy. The per-group arrays are views into the sorted translations, so the
    index itself adds no per-pose cost.
    """
    reader = PoseReader(restrict_poses, rows_per_chunk=int(chunk_poses))
    total = reader.selected_poses
    if total == 0:
        raise ValueError("restrict pose directory is empty")

    # (conformer, rotamer) as one sortable key; translations packed into one uint64.
    keys = np.empty(total, dtype=np.uint32)
    packed = np.empty(total, dtype=np.uint64)
    cursor = 0
    with tqdm(
        total=total,
        desc="      restrict: reading",
        unit="pose",
        unit_scale=True,
        mininterval=2.0,
        disable=not progress,
    ) as bar:
        for chunk in reader.iter_chunks():
            n = len(chunk)
            if n == 0:
                continue
            stop = cursor + n
            keys[cursor:stop] = (
                chunk.conformers.astype(np.uint32) << np.uint32(16)
            ) | chunk.rotamers.astype(np.uint32)
            packed[cursor:stop] = _pack_translations(chunk.translations_grid)
            cursor = stop
            bar.update(n)
    if cursor != total:
        raise ValueError(
            f"restrict pose dir yielded {cursor} poses, expected {total}"
        )

    # From here on it is a handful of whole-array NumPy passes. The sort is one call and
    # is the longest of them, so it gets its own line rather than a bar it cannot fill.
    _restrict_stage(f"sorting {total:,} poses", progress=progress)
    order = np.lexsort((packed, keys))
    keys = keys[order]
    packed = packed[order]
    del order

    # Sorting by (key, translation) puts duplicates adjacent, so the per-group
    # np.unique of the old grouping becomes one vectorized pass.
    if total > 1:
        keep = np.empty(total, dtype=bool)
        keep[0] = True
        np.logical_or(keys[1:] != keys[:-1], packed[1:] != packed[:-1], out=keep[1:])
        if not keep.all():
            keys = keys[keep]
            packed = packed[keep]
        del keep

    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    stops = np.r_[starts[1:], len(keys)]

    index: RestrictIndex = {}
    with tqdm(
        total=len(starts),
        desc="      restrict: grouping",
        unit="pair",
        unit_scale=True,
        mininterval=2.0,
        disable=not progress,
    ) as bar:
        for key, start, stop in zip(
            keys[starts].tolist(), starts.tolist(), stops.tolist()
        ):
            index.setdefault(key >> 16, {})[key & 0xFFFF] = packed[start:stop]
            bar.update(1)
    return index


def _build_target_to_sources(
    source_conformers: np.ndarray,
    crmsds: np.ndarray,
    threshold: float,
    *,
    source_on_rows: bool,
    block_size: int = 1024,
) -> dict[int, np.ndarray]:
    sources = source_conformers.astype(np.int64)
    target_to_sources: dict[int, list[int]] = {}
    # In blocks of source conformers: fancy-indexing all of them at once would copy
    # most of the float64 matrix. Blocks are visited in source order, so each target's
    # sources come out in the same order as from one np.nonzero over the whole matrix.
    for start in range(0, len(sources), block_size):
        block = sources[start : start + block_size]
        if source_on_rows:
            candidate_matrix = crmsds[block] < threshold
        else:
            candidate_matrix = crmsds[:, block].T < threshold
        source_rows, target_cols = np.nonzero(candidate_matrix)
        for source_row, target_col in zip(source_rows.tolist(), target_cols.tolist()):
            target_to_sources.setdefault(int(target_col), []).append(
                int(block[source_row])
            )
    return {
        target: np.asarray(members, dtype=np.int64)
        for target, members in target_to_sources.items()
    }


def _apply_restrict_conformers(
    target_to_sources: dict[int, np.ndarray],
    restrict_index: RestrictIndex | None,
) -> dict[int, np.ndarray]:
    if restrict_index is None:
        return target_to_sources
    allowed = set(restrict_index)
    return {
        target: sources
        for target, sources in target_to_sources.items()
        if target in allowed
    }


def _select_target_conformers(
    target_conformers: np.ndarray,
    count: int | None,
    seed: int,
) -> np.ndarray:
    if count is None or count >= len(target_conformers):
        return target_conformers.copy()
    if count <= 0:
        raise ValueError("--test-conformers must be positive")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(target_conformers, size=count, replace=False)
    return np.sort(chosen.astype(target_conformers.dtype, copy=False))


def _select_single_target_conformer(
    target_conformers: np.ndarray,
    target_to_sources: dict[int, np.ndarray],
    specific_index: int | None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    if specific_index is None:
        raise ValueError("specific_index is required")
    if specific_index <= 0:
        raise ValueError("--conformer must be positive")
    conformer = specific_index - 1
    if conformer not in target_to_sources or not np.any(
        target_conformers == conformer
    ):
        raise ValueError(
            f"--conformer index {specific_index} is not available after cRMSD/restrict/exclusions"
        )
    selected = np.array([conformer], dtype=target_conformers.dtype)
    return selected, {conformer: target_to_sources[conformer]}


def _select_target_rotamer_positions(
    target_library,
    target_conformers: np.ndarray,
    count: int | None,
    seed: int,
) -> np.ndarray | None:
    if count is None:
        return None
    if count <= 0:
        raise ValueError("--test-rotamers must be positive")
    if len(target_conformers) == 0:
        return np.empty((0,), dtype=np.int64)
    smallest = None
    for conformer in target_conformers.tolist():
        nrot = len(target_library.get_rotamers(int(conformer)))
        smallest = nrot if smallest is None else min(smallest, nrot)
    assert smallest is not None
    if count > smallest:
        raise ValueError(
            f"--test-rotamers={count} is larger than the smallest selected rotamer list ({smallest})"
        )
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(smallest, size=count, replace=False).astype(np.int64))


def _target_rotamer_indices(
    target_library,
    target_conformer: int,
    target_rotamer_positions: np.ndarray | None,
    restrict_index: RestrictIndex | None,
) -> np.ndarray:
    nrot = len(target_library.get_rotamers(target_conformer))
    if target_rotamer_positions is None:
        indices = np.arange(nrot, dtype=np.int64)
    else:
        indices = target_rotamer_positions.astype(np.int64, copy=False)
    if restrict_index is None:
        return indices
    allowed_by_rotamer = restrict_index.get(int(target_conformer), {})
    if not allowed_by_rotamer or len(indices) == 0:
        return np.empty((0,), dtype=np.int64)
    allowed = np.fromiter(allowed_by_rotamer, dtype=np.int64)
    return indices[np.isin(indices, allowed)]


def _restrict_output_mask(
    allowed_by_rotamer: dict[int, np.ndarray] | None,
    rotamers: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    if allowed_by_rotamer is None:
        return np.ones(len(rotamers), dtype=bool)
    if len(rotamers) == 0:
        return np.empty((0,), dtype=bool)
    packed = _pack_translations(translations)
    keep = np.zeros(len(rotamers), dtype=bool)
    for rotamer in np.unique(rotamers).tolist():
        allowed = allowed_by_rotamer.get(int(rotamer))
        if allowed is None or len(allowed) == 0:
            continue
        rows = np.nonzero(rotamers == rotamer)[0]
        values = packed[rows]
        positions = np.searchsorted(allowed, values)
        valid = positions < len(allowed)
        matched = np.zeros(len(rows), dtype=bool)
        matched[valid] = allowed[positions[valid]] == values[valid]
        keep[rows] = matched
    return keep


def _build_source_caches(
    source_pool: SourcePool,
    source_library,
) -> dict[int, SourceConformerCache]:
    caches: dict[int, SourceConformerCache] = {}
    for conformer, start, count in zip(
        source_pool.unique_conformers.tolist(),
        source_pool.conformer_starts.tolist(),
        source_pool.conformer_counts.tolist(),
    ):
        stop = start + count
        if conformer >= len(source_library.coordinates):
            raise ValueError(
                f"Source conformer {conformer} out of range for source library of size {len(source_library.coordinates)}"
            )
        coords = source_library.coordinates[conformer].astype(np.float32, copy=False)
        mean0 = coords.mean(axis=0).astype(np.float32, copy=False)
        centered = (coords - mean0).astype(np.float32, copy=False)
        pose_trace = float(np.einsum("ij,ij->", centered, centered))
        rotamer_slice = source_pool.rotamers[start:stop]
        unique_rotamers, instance_starts, instance_counts = np.unique(
            rotamer_slice,
            return_index=True,
            return_counts=True,
        )
        # Convert only the rotamers the pool uses: a conformer has ~20k rotamers, of
        # which a pool typically uses a few dozen. The conversion is row-wise, so
        # subsetting first gives the same matrices.
        all_rotamers = source_library.get_rotamers(conformer)
        if len(unique_rotamers) and int(unique_rotamers.max()) >= len(all_rotamers):
            raise ValueError(
                f"Source rotamer index out of range for conformer {conformer}"
            )
        rotamer_matrices = _rotamers_to_matrices(
            np.asarray(all_rotamers[unique_rotamers.astype(np.int64)])
        )
        rotamer_flat = np.ascontiguousarray(
            rotamer_matrices.reshape(len(rotamer_matrices), 9)
        )
        mean_rotated = np.einsum("j,njk->nk", mean0, rotamer_matrices).astype(
            np.float32,
            copy=False,
        )
        caches[int(conformer)] = SourceConformerCache(
            conformer=int(conformer),
            coords=coords,
            centered=centered,
            mean0=mean0,
            pose_trace=pose_trace,
            rotamer_indices=unique_rotamers.astype(np.int64, copy=False),
            rotamer_matrices=rotamer_matrices,
            rotamer_flat=rotamer_flat,
            mean_rotated=mean_rotated,
            instance_translations=source_pool.translations[start:stop],
            instance_source_ids=source_pool.source_ids[start:stop],
            instance_starts=instance_starts.astype(np.int64, copy=False),
            instance_counts=instance_counts.astype(np.int64, copy=False),
        )
    return caches


def _expand_source_instances(
    cache: SourceConformerCache,
    pp_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = cache.instance_counts[pp_rows]
    total = int(counts.sum())
    if total == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int16),
            np.empty((0,), dtype=np.uint32),
        )
    repeat_idx = np.repeat(np.arange(len(pp_rows), dtype=np.int64), counts)
    repeated_starts = cache.instance_starts[pp_rows][repeat_idx]
    group_offsets = np.cumsum(counts, dtype=np.int64) - counts
    within = np.arange(total, dtype=np.int64) - np.repeat(group_offsets, counts)
    translation_indices = repeated_starts + within
    return (
        repeat_idx,
        cache.instance_translations[translation_indices],
        cache.instance_source_ids[translation_indices],
    )


def _target_trace_work(
    source_caches: dict[int, SourceConformerCache],
    target_library,
    target_to_sources: dict[int, np.ndarray],
    target_conformers: np.ndarray,
    target_rotamer_positions: np.ndarray | None,
    restrict_index: RestrictIndex | None,
) -> np.ndarray:
    """Trace-kernel work per target conformer: source rotamer rows x target rotamers.

    This is the size of the trace-score matrix the kernel evaluates for that target,
    which dominates its cost. Only the rotamer index is read, never the rotamers.
    """
    work = np.zeros(len(target_conformers), dtype=np.int64)
    for position, target_conformer in enumerate(target_conformers.tolist()):
        sources = target_to_sources.get(int(target_conformer))
        if sources is None:
            continue
        target_rotamer_count = len(
            _target_rotamer_indices(
                target_library,
                int(target_conformer),
                target_rotamer_positions,
                restrict_index,
            )
        )
        if target_rotamer_count == 0:
            continue
        source_rows = 0
        for source_conformer in sources.tolist():
            cache = source_caches.get(int(source_conformer))
            if cache is not None:
                source_rows += len(cache.rotamer_flat)
        work[position] = source_rows * target_rotamer_count
    return work


def _target_chunk_ids(work: np.ndarray, nchunks: int) -> np.ndarray:
    """Assign each target (in order) to one of nchunks contiguous, work-balanced chunks.

    A target goes to the chunk that contains the midpoint of its work on the
    cumulative-work axis, so chunk totals differ from total/nchunks by at most one
    target's work. Integer arithmetic keeps the split identical in every chunk job.
    Falls back to equal target counts when there is no work at all.
    """
    if nchunks < 1:
        raise ValueError("number of chunks must be positive")
    count = len(work)
    if count == 0:
        return np.empty((0,), dtype=np.int64)
    work = np.asarray(work, dtype=np.int64)
    total = int(work.sum())
    if total <= 0:
        return (np.arange(count, dtype=np.int64) * nchunks) // count
    before = np.cumsum(work, dtype=np.int64) - work
    midpoints2 = 2 * before + work
    ids = (midpoints2 * nchunks) // (2 * total)
    return np.minimum(ids, nchunks - 1)


@dataclass(frozen=True)
class _GrowWorkerConfig:
    source_caches: dict
    target_library: object
    target_to_sources: dict
    # Claim order: target conformers sorted by decreasing estimated work.
    targets: np.ndarray
    # Shared mp.Values: next position in `targets` to claim, and progress counters.
    next_target: object
    work_done: object
    poses_done: object
    ov_rmsd: float
    output_dir: Path
    cache_size: int
    bucket_size: int
    trace_block_bytes: int
    translation_sets: TranslationSets
    target_rotamer_positions: object
    restrict_index: object
    emit_provenance: bool = True


_GROW_WORKER_CONFIG: _GrowWorkerConfig | None = None


def _init_grow_worker(cfg: _GrowWorkerConfig) -> None:
    global _GROW_WORKER_CONFIG
    _GROW_WORKER_CONFIG = cfg


def _claim_targets(cfg: _GrowWorkerConfig) -> Iterator[int]:
    """Yield target conformers claimed from the shared queue until it is empty."""
    ntargets = len(cfg.targets)
    while True:
        with cfg.next_target.get_lock():
            position = cfg.next_target.value
            if position >= ntargets:
                return
            cfg.next_target.value = position + 1
        yield int(cfg.targets[position])


def _grow_worker(_worker_index: int) -> int:
    assert _GROW_WORKER_CONFIG is not None
    cfg = _GROW_WORKER_CONFIG

    def report(work: int, poses: int) -> None:
        with cfg.work_done.get_lock():
            cfg.work_done.value += work
        with cfg.poses_done.get_lock():
            cfg.poses_done.value += poses

    try:
        return _pooled_trace_grow(
            cfg.source_caches,
            cfg.target_library,
            cfg.target_to_sources,
            _claim_targets(cfg),
            ov_rmsd=cfg.ov_rmsd,
            output_dir=cfg.output_dir,
            cache_size=cfg.cache_size,
            bucket_size=cfg.bucket_size,
            trace_block_bytes=cfg.trace_block_bytes,
            translation_sets=cfg.translation_sets,
            target_rotamer_positions=cfg.target_rotamer_positions,
            restrict_index=cfg.restrict_index,
            emit_provenance=cfg.emit_provenance,
            on_progress=report,
        )
    except BaseException:
        # The run has failed: stop the other workers from claiming further targets.
        with cfg.next_target.get_lock():
            cfg.next_target.value = len(cfg.targets)
        raise


def _trace_block_bytes(trace_block_mb: float) -> int:
    trace_block_mb = float(trace_block_mb)
    if not np.isfinite(trace_block_mb) or trace_block_mb <= 0.0:
        raise ValueError("--trace-block-mb must be finite and positive")
    return max(4, int(trace_block_mb * 2**20))


def run_pooled_trace_grow(
    source_caches: dict[int, SourceConformerCache],
    target_library,
    target_to_sources: dict[int, np.ndarray],
    target_conformers: np.ndarray,
    *,
    ov_rmsd: float,
    output_dir: Path,
    cache_size: int,
    bucket_size: int,
    translation_sets: TranslationSets,
    target_rotamer_positions: np.ndarray | None = None,
    restrict_index: RestrictIndex | None = None,
    nprocs: int = 1,
    trace_block_mb: float = DEFAULT_TRACE_BLOCK_MB,
    emit_provenance: bool = True,
    progress_desc: str = "Trace grow",
) -> int:
    """Run the pooled trace kernel, over a fork pool of target conformers if asked.

    Shared by grow (source = a pose pool) and anchor-refe (source = a single
    reference nucleobase).

    Workers inherit everything loaded before the fork (the memory-mapped fragment
    library, the source caches) and each get an equal share of cache_size. They claim
    target conformers one at a time from a shared queue ordered by decreasing
    estimated work, so the load stays balanced until the end.
    """
    ov_rmsd = validate_ovrmsd(ov_rmsd)
    trace_block_bytes = _trace_block_bytes(trace_block_mb)
    target_conformers = np.asarray(target_conformers, dtype=np.int64)
    work = _target_trace_work(
        source_caches,
        target_library,
        target_to_sources,
        target_conformers,
        target_rotamer_positions,
        restrict_index,
    )
    total_work = int(work.sum())
    print(
        f"      trace work: {total_work} rotamer pairs over "
        f"{len(target_conformers)} target conformers",
        file=sys.stderr,
    )
    progress_options = dict(
        total=total_work,
        desc=progress_desc,
        unit="rotpair",
        unit_scale=True,
        mininterval=2.0,
    )
    nprocs = min(int(nprocs), max(1, len(target_conformers)))
    if nprocs <= 1:
        with tqdm(**progress_options) as progress:
            poses_shown = [0]

            def report(work_delta: int, poses_delta: int) -> None:
                poses_shown[0] += poses_delta
                progress.update(work_delta)
                progress.set_postfix(poses=poses_shown[0], refresh=False)

            return _pooled_trace_grow(
                source_caches,
                target_library,
                target_to_sources,
                target_conformers.tolist(),
                ov_rmsd=ov_rmsd,
                output_dir=output_dir,
                cache_size=cache_size,
                bucket_size=bucket_size,
                trace_block_bytes=trace_block_bytes,
                translation_sets=translation_sets,
                target_rotamer_positions=target_rotamer_positions,
                restrict_index=restrict_index,
                emit_provenance=emit_provenance,
                on_progress=report,
            )

    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError(
            "--nprocs > 1 requires the 'fork' start method (Linux/macOS). "
            "Use --nprocs 1 on this platform."
        )
    ctx = mp.get_context("fork")
    worker_cfg = _GrowWorkerConfig(
        source_caches=source_caches,
        target_library=target_library,
        target_to_sources=target_to_sources,
        targets=target_conformers[np.argsort(-work, kind="stable")],
        next_target=ctx.Value("q", 0),
        work_done=ctx.Value("q", 0),
        poses_done=ctx.Value("q", 0),
        ov_rmsd=ov_rmsd,
        output_dir=output_dir,
        cache_size=max(1, int(cache_size) // nprocs),
        bucket_size=bucket_size,
        trace_block_bytes=trace_block_bytes,
        translation_sets=translation_sets,
        target_rotamer_positions=target_rotamer_positions,
        restrict_index=restrict_index,
        emit_provenance=emit_provenance,
    )
    with ctx.Pool(
        processes=nprocs,
        initializer=_init_grow_worker,
        initargs=(worker_cfg,),
    ) as pool:
        pending = pool.map_async(_grow_worker, range(nprocs), chunksize=1)
        # The progress bar is created only now, after the fork: tqdm starts a
        # monitor thread, and forking a multi-threaded process is unsafe.
        with tqdm(**progress_options) as progress:
            work_shown = 0
            while True:
                finished = pending.ready()
                work_now = worker_cfg.work_done.value
                progress.update(work_now - work_shown)
                work_shown = work_now
                progress.set_postfix(
                    poses=worker_cfg.poses_done.value, refresh=False
                )
                if finished:
                    break
                pending.wait(2.0)
        return sum(pending.get())


class _TraceBuffers:
    """Per-worker scratch for one block of trace scores and its threshold mask.

    The buffers are reused across blocks and targets. A fresh multi-MiB array per
    block would be served by mmap and zero-filled by the kernel page by page.
    """

    def __init__(self, block_bytes: int) -> None:
        self.block_bytes = int(block_bytes)
        self._scores = np.empty((0,), dtype=np.float32)
        self._below = np.empty((0,), dtype=bool)

    def block_rows(self, ncols: int) -> int:
        # At least 4 rows: with block lengths balanced as in _trace_row_blocks, no
        # block of a multi-row matrix then has a single row. numpy would compute such
        # a block with a matrix-vector product instead of the matrix-matrix product,
        # which may round differently.
        return max(4, self.block_bytes // (4 * max(1, ncols)))

    def views(self, nrows: int, ncols: int) -> tuple[np.ndarray, np.ndarray]:
        size = nrows * ncols
        if len(self._scores) < size:
            self._scores = np.empty((size,), dtype=np.float32)
            self._below = np.empty((size,), dtype=bool)
        return (
            self._scores[:size].reshape(nrows, ncols),
            self._below[:size].reshape(nrows, ncols),
        )


def _trace_matmul(left: np.ndarray, right: np.ndarray, out: np.ndarray) -> None:
    """The trace-score product (BLAS). Its last bits depend on shapes and the CPU;
    decisions near thresholds therefore never rely on it (TRACE_RMSD_BOUNDARY_TOLERANCE).
    """
    np.matmul(left, right, out=out)


def _trace_row_blocks(nrows: int, block_rows: int) -> np.ndarray:
    """Boundaries of near-equal row blocks of at most block_rows rows each."""
    nblocks = max(1, -(-nrows // block_rows))
    return (np.arange(nblocks + 1, dtype=np.int64) * nrows) // nblocks


def _thresholded_trace_hits(
    source_trace_matrix: np.ndarray,
    rot_qq_flat_t: np.ndarray,
    batches: list[tuple[SourceConformerCache, int, int]],
    row_offsets: np.ndarray,
    threshold: float,
    buffers: _TraceBuffers,
) -> Iterator[tuple[SourceConformerCache, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield, per source batch and in batch order, the trace-SD hits below threshold.

    The trace SD of source row r and target column c is
    row_offsets[r] - 2 * (source_trace_matrix @ rot_qq_flat_t)[r, c]. It is evaluated
    in row blocks that fit the buffers, so memory stays bounded however many source
    rotamers a target pools. For each batch (cache, row_start, row_stop) this yields
    the cache, the batch-local rows and the columns of the hits (row-major, as
    np.nonzero orders them) and their SD, clamped at 0.
    """
    nrows = len(source_trace_matrix)
    ncols = rot_qq_flat_t.shape[1]
    bounds = _trace_row_blocks(nrows, buffers.block_rows(ncols))
    batch_index = 0
    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def flush(cache):
        if len(pending) == 1:
            rows, cols, sd = pending[0]
        elif pending:
            rows = np.concatenate([part[0] for part in pending])
            cols = np.concatenate([part[1] for part in pending])
            sd = np.concatenate([part[2] for part in pending])
        else:
            rows = cols = np.empty((0,), dtype=np.intp)
            sd = np.empty((0,), dtype=np.float32)
        pending.clear()
        return cache, rows, cols, sd

    for block_start, block_stop in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        scores, below = buffers.views(block_stop - block_start, ncols)
        _trace_matmul(source_trace_matrix[block_start:block_stop], rot_qq_flat_t, scores)
        # In place, and bit-identical to row_offset - 2.0 * score.
        np.multiply(scores, -2.0, out=scores)
        np.add(scores, row_offsets[block_start:block_stop, None], out=scores)
        np.less(scores, threshold, out=below)
        rows, cols = np.nonzero(below)
        sd = np.maximum(scores[rows, cols], 0.0)
        rows += block_start
        while batch_index < len(batches):
            cache, row_start, row_stop = batches[batch_index]
            if row_start >= block_stop:
                break
            low = np.searchsorted(rows, row_start, side="left")
            high = np.searchsorted(rows, row_stop, side="left")
            if high > low:
                pending.append((rows[low:high] - row_start, cols[low:high], sd[low:high]))
            if row_stop > block_stop:
                break
            yield flush(cache)
            batch_index += 1
    for cache, _row_start, _row_stop in batches[batch_index:]:
        yield flush(cache)


@dataclass(frozen=True)
class _TargetFrame:
    """Per-target-conformer state shared by the emission of all its source batches."""

    target_conformer: int
    coords_t: np.ndarray
    natoms: int
    total_overlap_sd: float
    rot_qq: np.ndarray
    means_q: np.ndarray
    rotamer_indices: np.ndarray
    allowed_by_rotamer: dict | None


def _rotate_fixed_order(coords: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """coords @ matrices[n] for every n, as (n, natoms, 3), in a fixed operation order.

    The exact boundary check uses this instead of einsum(optimize=True), which goes
    through BLAS. BLAS results differ in the last bits with the matrix shapes and the
    CPU. The check decides poses whose RMSD lies within float32 noise of the
    threshold, so with BLAS, which of those poses survive would depend on how rows
    happen to be batched (trace block size, which other rows are on the boundary) and
    on the node. Elementwise float32 operations in a fixed order give the same bits
    for a row however it is batched, on any CPU.
    """
    coords = coords.astype(np.float32, copy=False)
    matrices = matrices.astype(np.float32, copy=False)
    out = coords[None, :, 0, None] * matrices[:, None, 0, :]
    out += coords[None, :, 1, None] * matrices[:, None, 1, :]
    out += coords[None, :, 2, None] * matrices[:, None, 2, :]
    return out


def _sum_of_squares_fixed_order(values: np.ndarray) -> np.ndarray:
    """Per-row sum of squares of an (n, natoms, 3) array, in a fixed operation order."""
    squares = values * values
    per_atom = squares[:, :, 0] + squares[:, :, 1]
    per_atom += squares[:, :, 2]
    total = per_atom[:, 0].copy()
    for atom in range(1, per_atom.shape[1]):
        total += per_atom[:, atom]
    return total


def _emit_source_hits(
    writer: PoseWriter,
    frame: _TargetFrame,
    cache: SourceConformerCache,
    pp_rows: np.ndarray,
    qq_cols: np.ndarray,
    rc_kept: np.ndarray,
    *,
    translation_sets: TranslationSets,
    ov_rmsd: float,
    emit_provenance: bool,
) -> None:
    """Turn one source batch's trace-SD hits into exact, translated target poses.

    pp_rows/qq_cols index the batch's source rotamers and the target's rotamers;
    rc_kept is their rotational SD. Accepted poses go to the writer.
    """
    target_conformer = frame.target_conformer
    coords_t = frame.coords_t
    natoms = frame.natoms
    total_overlap_sd = frame.total_overlap_sd
    rot_qq = frame.rot_qq
    means_q = frame.means_q
    rotamer_indices = frame.rotamer_indices
    allowed_by_rotamer = frame.allowed_by_rotamer
    (
        repeat_idx,
        instance_translations,
        instance_source_ids,
    ) = _expand_source_instances(cache, pp_rows)
    if instance_translations.size == 0:
        return
    pp_rows_exp = pp_rows[repeat_idx]
    qq_cols_exp = qq_cols[repeat_idx]
    rc_exp = rc_kept[repeat_idx]

    source_means = (
        cache.mean_rotated[pp_rows_exp]
        + instance_translations.astype(np.float32) * GRID_SPACING
    )
    continuous_translation = source_means - means_q[qq_cols_exp]
    best_grid = np.rint(continuous_translation / GRID_SPACING).astype(
        np.int32
    )
    best_world = best_grid.astype(np.float32) * GRID_SPACING
    delta = best_world - continuous_translation
    grid_discretization_sd = (
        natoms * np.einsum("ij,ij->i", delta, delta)
    ).astype(np.float32, copy=False)
    remaining2 = total_overlap_sd - grid_discretization_sd

    # Drop a rotamer pair only when even its best grid translation clearly fails.
    # Pairs within the trace tolerance of failing are kept: the translation stage
    # then decides each of their poses, by the exact boundary check where it is
    # close (see _rotate_fixed_order for why that check must be order-fixed).
    rot_boundary_rmsd = np.sqrt(np.maximum(remaining2, 0.0) / natoms)
    rot_boundary_tolerance = _rmsd_tolerance_to_sd_tolerance(
        natoms,
        rot_boundary_rmsd,
        TRACE_RMSD_BOUNDARY_TOLERANCE,
    )
    keep_rot = np.nonzero(rc_exp < remaining2 + rot_boundary_tolerance)[0]
    if keep_rot.size == 0:
        return

    kept_pp_rows = pp_rows_exp[keep_rot]
    kept_qq_cols = qq_cols_exp[keep_rot]
    kept_rc = rc_exp[keep_rot]
    kept_best_grid = best_grid[keep_rot]
    kept_delta = delta[keep_rot]
    kept_instance_translations = instance_translations[keep_rot]
    kept_instance_source_ids = instance_source_ids[keep_rot]
    remaining3 = (
        total_overlap_sd - grid_discretization_sd[keep_rot] - kept_rc
    )
    remaining4 = total_overlap_sd - kept_rc

    set_indices = _select_translation_set_index(
        translation_sets,
        remaining3,
        natoms,
    )
    set_order = np.argsort(set_indices, kind="stable")
    ordered_set_indices = set_indices[set_order]
    set_starts = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.flatnonzero(
                ordered_set_indices[1:] != ordered_set_indices[:-1]
            )
            + 1,
        )
    )
    set_stops = np.concatenate(
        (set_starts[1:], np.array([len(set_order)], dtype=np.int64))
    )

    for set_start, set_stop in zip(set_starts, set_stops):
        set_index = int(ordered_set_indices[set_start])
        translation_offsets = translation_sets.offsets[set_index]
        if len(translation_offsets) == 0:
            continue
        local_rows = set_order[set_start:set_stop]
        translation_offsets32 = translation_offsets.astype(
            np.float32, copy=False
        )
        shifted_delta = (
            kept_delta[local_rows, None, :]
            + translation_offsets32[None, :, :] * GRID_SPACING
        )
        translation_sd = natoms * np.einsum(
            "rgj,rgj->rg",
            shifted_delta,
            shifted_delta,
        )
        keep = translation_sd < remaining4[local_rows, None]
        combined_sd = translation_sd + kept_rc[local_rows, None]
        boundary = (
            np.abs(np.sqrt(combined_sd / natoms) - ov_rmsd)
            <= max(
                RMSD_BOUNDARY_TOLERANCE,
                TRACE_RMSD_BOUNDARY_TOLERANCE,
            )
        )
        if np.any(boundary):
            boundary_rows, boundary_offsets = np.nonzero(boundary)
            exact_rows = local_rows[boundary_rows]
            source_pose = _rotate_fixed_order(
                cache.coords,
                cache.rotamer_matrices[kept_pp_rows[exact_rows]],
            )
            target_pose = _rotate_fixed_order(
                coords_t,
                rot_qq[kept_qq_cols[exact_rows]],
            )
            # Subtract the two grid translations as integers first. In world
            # coordinates (up to ~130 A) float32 would lose ~1e-5 A to cancellation,
            # as much as the width of the boundary zone itself.
            grid_shift = (
                kept_best_grid[exact_rows]
                + translation_offsets[boundary_offsets].astype(np.int32)
                - kept_instance_translations[exact_rows].astype(np.int32)
            )
            shift = grid_shift.astype(np.float32) * np.float32(GRID_SPACING)
            dif = (target_pose - source_pose) + shift[:, None, :]
            boundary_rmsd = np.sqrt(_sum_of_squares_fixed_order(dif) / natoms)
            keep[boundary] = False
            keep[boundary_rows, boundary_offsets] = (
                boundary_rmsd < ov_rmsd
            )
        kept_rows, kept_offsets = np.nonzero(keep)
        if kept_rows.size == 0:
            continue

        out_translations = kept_best_grid[
            local_rows[kept_rows]
        ] + translation_offsets[kept_offsets].astype(np.int32)
        if out_translations.size and (
            out_translations.min() < np.iinfo(np.int16).min
            or out_translations.max() > np.iinfo(np.int16).max
        ):
            raise ValueError("translation exceeds int16 range")
        if target_conformer > np.iinfo(np.uint16).max:
            raise ValueError("target conformer exceeds uint16 range")
        out_conformers = np.full(
            len(out_translations),
            target_conformer,
            dtype=np.uint16,
        )
        out_rotamers = rotamer_indices[
            kept_qq_cols[local_rows[kept_rows]]
        ]
        out_provenance = kept_instance_source_ids[local_rows[kept_rows]]
        restrict_keep = _restrict_output_mask(
            allowed_by_rotamer,
            out_rotamers,
            out_translations,
        )
        if not np.any(restrict_keep):
            continue
        out_translations = out_translations[restrict_keep]
        out_rotamers = out_rotamers[restrict_keep]
        out_provenance = out_provenance[restrict_keep]
        if (
            len(out_rotamers)
            and int(out_rotamers.max()) > np.iinfo(np.uint16).max
        ):
            raise ValueError("target rotamer exceeds uint16 range")
        emit_order = _stable_pose_order(out_rotamers, out_translations)
        writer.add_chunk(
            out_conformers[emit_order],
            out_rotamers[emit_order].astype(np.uint16, copy=False),
            out_translations[emit_order].astype(np.int16, copy=False),
            provenance=(
                out_provenance[emit_order] if emit_provenance else None
            ),
        )


def _pooled_trace_grow(
    source_caches: dict[int, SourceConformerCache],
    target_library,
    target_to_sources: dict[int, np.ndarray],
    target_conformers: Iterable[int],
    *,
    ov_rmsd: float,
    output_dir: Path,
    cache_size: int,
    bucket_size: int,
    trace_block_bytes: int,
    translation_sets: TranslationSets,
    target_rotamer_positions: np.ndarray | None,
    restrict_index: RestrictIndex | None,
    emit_provenance: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Grow into each target conformer in turn; return the number of poses written.

    For one target conformer, the rotamers of every cRMSD-compatible source conformer
    are stacked and matched against all of the target's rotamers at once. After each
    target, on_progress(work, poses) reports its trace work and the poses it added.
    """
    writer = PoseWriter(
        output_dir,
        cache_poses=cache_size,
        bucket_size=bucket_size,
        unorganized_subdirs=True,
    )
    buffers = _TraceBuffers(trace_block_bytes)
    total_overlap_sd = None
    prefilter_sd = None
    poses_reported = 0
    try:
        for target_conformer in target_conformers:
            target_conformer = int(target_conformer)
            if target_conformer not in target_to_sources:
                continue
            coords_t = target_library.coordinates[target_conformer].astype(
                np.float32, copy=False
            )
            natoms = coords_t.shape[0]
            if total_overlap_sd is None:
                total_overlap_sd = natoms * ov_rmsd * ov_rmsd
                # The trace SD is float32 with BLAS rounding that varies with the
                # block shape and the CPU. Pairs within its tolerance of the threshold
                # go on to the exact (order-fixed) boundary check instead of being
                # decided here.
                prefilter_sd = total_overlap_sd + float(
                    _rmsd_tolerance_to_sd_tolerance(
                        natoms, ov_rmsd, TRACE_RMSD_BOUNDARY_TOLERANCE
                    )
                )
            mean_t0 = coords_t.mean(axis=0).astype(np.float32, copy=False)
            centered_t = (coords_t - mean_t0).astype(np.float32, copy=False)
            target_trace = float(np.einsum("ij,ij->", centered_t, centered_t))
            rotamer_indices = _target_rotamer_indices(
                target_library,
                target_conformer,
                target_rotamer_positions,
                restrict_index,
            )
            if len(rotamer_indices) == 0:
                continue
            # Converts only the selected rotamers; the conversion is row-wise.
            rot_qq = _rotamers_to_matrices(
                np.asarray(target_library.get_rotamers(target_conformer)[rotamer_indices])
            )
            allowed_by_rotamer = (
                None
                if restrict_index is None
                else restrict_index.get(target_conformer, {})
            )
            rot_qq_flat_t = np.ascontiguousarray(
                rot_qq.reshape(len(rot_qq), 9).T
            )
            means_q = np.einsum("j,njk->nk", mean_t0, rot_qq).astype(
                np.float32, copy=False
            )

            batches: list[tuple[SourceConformerCache, int, int]] = []
            trace_vectors = []
            row_offsets = []
            row_start = 0
            for source_conformer in target_to_sources[target_conformer].tolist():
                cache = source_caches.get(int(source_conformer))
                if cache is None:
                    continue
                cross_second_moment = cache.centered.T.dot(centered_t).astype(
                    np.float32,
                    copy=False,
                )
                source_trace_vectors = np.einsum(
                    "ij,nik->njk",
                    cross_second_moment,
                    cache.rotamer_matrices,
                    optimize=True,
                ).reshape(len(cache.rotamer_matrices), 9)
                row_stop = row_start + len(source_trace_vectors)
                batches.append((cache, row_start, row_stop))
                trace_vectors.append(np.ascontiguousarray(source_trace_vectors))
                # Rounded to float32 exactly as numpy rounds the Python scalar in
                # (pose_trace + target_trace) - 2.0 * float32 scores.
                row_offsets.append(
                    np.full(
                        len(source_trace_vectors),
                        cache.pose_trace + target_trace,
                        dtype=np.float32,
                    )
                )
                row_start = row_stop

            if not batches:
                continue

            frame = _TargetFrame(
                target_conformer=target_conformer,
                coords_t=coords_t,
                natoms=natoms,
                total_overlap_sd=total_overlap_sd,
                rot_qq=rot_qq,
                means_q=means_q,
                rotamer_indices=rotamer_indices,
                allowed_by_rotamer=allowed_by_rotamer,
            )
            for cache, pp_rows, qq_cols, rc_kept in _thresholded_trace_hits(
                np.concatenate(trace_vectors, axis=0),
                rot_qq_flat_t,
                batches,
                np.concatenate(row_offsets),
                prefilter_sd,
                buffers,
            ):
                if pp_rows.size == 0:
                    continue
                _emit_source_hits(
                    writer,
                    frame,
                    cache,
                    pp_rows,
                    qq_cols,
                    rc_kept,
                    translation_sets=translation_sets,
                    ov_rmsd=ov_rmsd,
                    emit_provenance=emit_provenance,
                )
            if on_progress is not None:
                on_progress(row_start * len(rot_qq), writer.total_poses - poses_reported)
                poses_reported = writer.total_poses

        writer.finish()
        return writer.total_poses
    finally:
        writer.cleanup()


def _run(args: argparse.Namespace) -> int:
    if args.crmsd < 0.0:
        raise ValueError("--crmsd must be non-negative")
    args.ov_rmsd = validate_ovrmsd(args.ov_rmsd)
    if args.cache_size <= 0:
        raise ValueError("--cache-size must be positive")
    if args.bucket_size < 1 or args.bucket_size > 65535:
        raise ValueError("--bucket-size must be in 1..65535")
    if args.conformer is not None and args.test_conformers is not None:
        raise ValueError("--conformer cannot be combined with --test-conformers")
    nprocs = default_nprocs() if args.nprocs is None else int(args.nprocs)
    if nprocs <= 0:
        raise ValueError("--nprocs must be positive")
    _trace_block_bytes(args.trace_block_mb)
    if args.target_chunk is not None:
        chunk_index, nchunks = args.target_chunk
        if nchunks < 1:
            raise ValueError("--target-chunk N must be positive")
        if not 1 <= chunk_index <= nchunks:
            raise ValueError("--target-chunk IDX must be in 1..N")

    pose_range: tuple[int, int] | None = None
    if args.pose_range is not None:
        first, last = args.pose_range
        if first <= 0:
            raise ValueError("--pose-range FIRST must be positive")
        if last < first:
            raise ValueError("--pose-range LAST must be >= FIRST")
        pose_range = (first, last)

    output_dir = Path(args.output)
    if discover_organized(output_dir):
        raise ValueError(
            f"--output directory already contains organized poses-*.arc: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    layout = _resolve_growth_layout(
        args.source_sequence,
        args.target_sequence,
        args.direction,
    )
    if layout.crmsd_ab[1] != layout.crmsd_bc[0]:
        raise ValueError(
            f"Source and target sequences do not overlap for {args.direction} growth: "
            f"{args.source_sequence}/{args.target_sequence}"
        )

    t0 = time.perf_counter()
    phase_times: dict[str, float] = {}
    phase_start = t0

    def end_phase(name: str) -> None:
        nonlocal phase_start
        now = time.perf_counter()
        phase_times[name] = now - phase_start
        phase_start = now

    print("[1/6] Loading source pose pool...", file=sys.stderr)
    source_pool = _load_source_pool(args.source_poses, pose_range)
    print(
        f"      {len(source_pool.conformers)} poses, "
        f"{len(source_pool.unique_conformers)} unique conformers",
        file=sys.stderr,
    )
    restrict_index = None
    if args.restrict_poses is not None:
        print("      Loading restrict pose index...", file=sys.stderr)
        restrict_index = _load_restrict_index(args.restrict_poses)
        restrict_poses = sum(
            len(translations)
            for by_rotamer in restrict_index.values()
            for translations in by_rotamer.values()
        )
        restrict_rotamers = sum(
            len(by_rotamer) for by_rotamer in restrict_index.values()
        )
        print(
            f"      restrict: {restrict_poses} poses, "
            f"{len(restrict_index)} conformers, {restrict_rotamers} rotamers",
            file=sys.stderr,
        )

    end_phase("pool")
    print(
        "[2/6] Loading source library and precomputing source caches...",
        file=sys.stderr,
    )
    factories, _templates = config(verify_checksums=False)
    source_factory = factories[args.source_sequence]
    # Memory-mapped: only the pages holding the pool's rotamers are read.
    source_factory.load_rotaconformers(mmap=True)
    excluded_pdb_codes = sorted(args.pdb_exclude) or None
    source_library = source_factory.create(
        pdb_code=excluded_pdb_codes,
        nucleotide_mask=np.array(layout.source_mask, dtype=bool),
        with_rotaconformers=True,
    )
    source_caches = _build_source_caches(source_pool, source_library)
    del source_library
    source_factory.unload_rotaconformers()
    end_phase("source")

    print("[3/6] Building cRMSD pivot...", file=sys.stderr)
    crmsds = load_crmsds(
        layout.crmsd_ab,
        layout.crmsd_bc,
        pdb_code=excluded_pdb_codes,
    )
    target_to_sources = _build_target_to_sources(
        source_pool.unique_conformers,
        crmsds,
        args.crmsd,
        source_on_rows=layout.source_on_rows,
    )
    # The (float64) matrix is only needed for the pivot; free it before the kernel.
    del crmsds
    target_to_sources = _apply_restrict_conformers(target_to_sources, restrict_index)
    target_conformers = np.array(sorted(target_to_sources.keys()), dtype=np.int64)
    end_phase("pivot")

    print("[4/6] Loading target library...", file=sys.stderr)
    target_factory = factories[args.target_sequence]
    # Memory-mapped: each process reads only the rotamers of the target conformers
    # it processes, and processes on one node share those pages.
    target_factory.load_rotaconformers(mmap=True)
    target_library = target_factory.create(
        pdb_code=excluded_pdb_codes,
        nucleotide_mask=np.array(layout.target_mask, dtype=bool),
        with_rotaconformers=True,
    )
    if target_library.conformer_mask is not None:
        valid = target_library.conformer_mask.astype(bool)
        target_conformers = target_conformers[valid[target_conformers]]
        target_to_sources = {
            int(target): sources
            for target, sources in target_to_sources.items()
            if target < len(valid) and bool(valid[target])
        }
    if args.conformer is not None:
        target_conformers, target_to_sources = _select_single_target_conformer(
            target_conformers,
            target_to_sources,
            args.conformer,
        )
    else:
        target_conformers = _select_target_conformers(
            target_conformers,
            args.test_conformers,
            args.test_seed,
        )
    target_rotamer_positions = _select_target_rotamer_positions(
        target_library,
        target_conformers,
        args.test_rotamers,
        args.test_seed,
    )
    if args.target_chunk is not None:
        chunk_index, nchunks = args.target_chunk
        all_targets = len(target_conformers)
        chunk_ids = _target_chunk_ids(
            _target_trace_work(
                source_caches,
                target_library,
                target_to_sources,
                target_conformers,
                target_rotamer_positions,
                restrict_index,
            ),
            nchunks,
        )
        target_conformers = target_conformers[chunk_ids == chunk_index - 1]
        print(
            f"      target chunk {chunk_index}/{nchunks}: "
            f"{len(target_conformers)} of {all_targets} target conformers",
            file=sys.stderr,
        )
    end_phase("target")

    print(
        f"[5/6] Running pooled trace grow ({nprocs} process"
        f"{'' if nprocs == 1 else 'es'})...",
        file=sys.stderr,
    )
    translation_sets = _precompute_translation_sets()
    total_poses = run_pooled_trace_grow(
        source_caches,
        target_library,
        target_to_sources,
        target_conformers,
        ov_rmsd=args.ov_rmsd,
        output_dir=output_dir,
        cache_size=args.cache_size,
        bucket_size=args.bucket_size,
        translation_sets=translation_sets,
        target_rotamer_positions=target_rotamer_positions,
        restrict_index=restrict_index,
        nprocs=nprocs,
        trace_block_mb=args.trace_block_mb,
    )
    end_phase("kernel")

    print("[6/6] Finalizing...", file=sys.stderr)
    elapsed = time.perf_counter() - t0
    print(
        (
            f"source_poses={len(source_pool.conformers)} "
            f"source_conformers={len(source_pool.unique_conformers)} "
            f"target_conformers={len(target_conformers)} "
            f"accepted_poses={total_poses} elapsed={elapsed:.2f}s"
        ),
        file=sys.stderr,
    )
    print(
        "timings: "
        + " ".join(f"{name}={seconds:.2f}s" for name, seconds in phase_times.items())
        + f" nprocs={nprocs}",
        file=sys.stderr,
    )
    target_factory.unload_rotaconformers()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return int(_run(args))
    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
    ) as exc:
        if getattr(args, "debug", False):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
