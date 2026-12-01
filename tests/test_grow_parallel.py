"""Grow's memory-mapped library, work-balanced chunks, blocked trace kernel and fork pool.

All of these are non-load-bearing: they may change memory use and speed, never the
poses (and their provenance) that grow writes. That is what these tests pin down.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "alaric"))

import alaric.grow as grow_module  # noqa: E402
from alaric.grow import (  # noqa: E402
    GRID_SPACING,
    SourcePool,
    _build_source_caches,
    _build_target_to_sources,
    _precompute_translation_sets,
    _rotate_fixed_order,
    _sort_source_rows,
    _target_chunk_ids,
    _target_trace_work,
    _trace_row_blocks,
    run_pooled_trace_grow,
)
from library import LibraryFactory, SegmentedRotamers  # noqa: E402
from npy_io import find_npy, load_npy  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from poses import (  # noqa: E402
    PROVENANCE_SUFFIX,
    discover_unorganized,
    iter_arc_pose_chunks,
)


# --- SegmentedRotamers / load_rotaconformers(mmap=True) ---------------------------


def _segments():
    rng = np.random.default_rng(1)
    return [rng.standard_normal((n, 3)).astype(np.float32) for n in (7, 1, 5)]


def test_segmented_rotamers_index_like_the_concatenation() -> None:
    segments = _segments()
    whole = np.concatenate(segments)
    view = SegmentedRotamers(segments)
    assert len(view) == len(whole) and view.shape == whole.shape
    assert view.dtype == whole.dtype and view.ndim == 2
    for start in range(len(whole) + 1):
        for stop in range(len(whole) + 1):
            np.testing.assert_array_equal(view[start:stop], whole[start:stop])
    for index in range(-len(whole), len(whole)):
        np.testing.assert_array_equal(view[index], whole[index])
    picks = np.array([12, 0, 7, 7, -1, 3, 8])
    np.testing.assert_array_equal(view[picks], whole[picks])
    mask = np.arange(len(whole)) % 3 == 0
    np.testing.assert_array_equal(view[mask], whole[mask])
    np.testing.assert_array_equal(view[::2], whole[::2])
    np.testing.assert_array_equal(view[2:10, 1], whole[2:10, 1])
    np.testing.assert_array_equal(view[9, 2], whole[9, 2])
    np.testing.assert_array_equal(np.asarray(view), whole)
    with pytest.raises(IndexError):
        view[len(whole)]
    with pytest.raises(IndexError):
        view[np.array([len(whole)])]


def test_segmented_rotamers_slices_within_a_segment_are_views() -> None:
    segments = _segments()
    view = SegmentedRotamers(segments)
    part = view[8:12]
    assert np.shares_memory(part, segments[2])


def _factory(tmp_path: Path) -> LibraryFactory:
    rng = np.random.default_rng(2)
    nprimary, nextension = 4, 3
    primary_counts = np.array([3, 1, 5, 2])
    extension_counts = np.array([4, 2, 3])
    files = {}
    for name, counts in (("primary", primary_counts), ("extension", extension_counts)):
        rotamers = rng.standard_normal((int(counts.sum()), 3)).astype(np.float32)
        np.save(tmp_path / f"{name}.npy", rotamers)
        np.save(tmp_path / f"{name}.index.npy", np.cumsum(counts).astype(np.uint64))
        files[name] = tmp_path / f"{name}.npy"
    template = np.zeros(2, dtype=[("name", "U4")])
    return LibraryFactory(
        "AA",
        rng.standard_normal((nprimary, 2, 3)),
        template=template,
        rna=True,
        extension_coordinates=rng.standard_normal((nextension, 2, 3)),
        rotaconformers_file=str(files["primary"]),
        rotaconformers_index_file=str(tmp_path / "primary.index.npy"),
        rotaconformers_extension_file=str(files["extension"]),
        rotaconformers_extension_index_file=str(tmp_path / "extension.index.npy"),
    )


def test_mmap_rotaconformers_match_the_in_memory_library(tmp_path: Path) -> None:
    in_memory = _factory(tmp_path)
    in_memory.load_rotaconformers()
    reference = in_memory.create(None, with_rotaconformers=True)
    mapped = _factory(tmp_path)
    mapped.load_rotaconformers(mmap=True)
    library = mapped.create(None, with_rotaconformers=True)
    assert isinstance(library.rotaconformers, SegmentedRotamers)
    assert isinstance(reference.rotaconformers, np.ndarray)
    np.testing.assert_array_equal(
        library.rotaconformers_index, reference.rotaconformers_index
    )
    np.testing.assert_array_equal(np.asarray(library.rotaconformers), reference.rotaconformers)
    for conformer in range(len(reference.coordinates)):
        expected = reference.get_rotamers(conformer)
        got = library.get_rotamers(conformer)
        np.testing.assert_array_equal(got, expected)
        assert isinstance(got, np.memmap)  # zero-copy view of the mapped file


# --- work-balanced target chunks -------------------------------------------------------


@pytest.mark.parametrize("nchunks", [1, 2, 3, 7, 50])
def test_target_chunks_are_contiguous_complete_and_balanced(nchunks: int) -> None:
    rng = np.random.default_rng(nchunks)
    work = rng.integers(0, 10_000, size=40) * (rng.random(40) < 0.8)
    work[5] = 300_000  # one dominant target
    ids = _target_chunk_ids(work, nchunks)
    assert len(ids) == len(work)
    assert ids.min() >= 0 and ids.max() < nchunks
    assert np.all(np.diff(ids) >= 0)  # contiguous ranges, in target order
    totals = np.bincount(ids, weights=work, minlength=nchunks)
    assert totals.sum() == work.sum()
    assert np.all(np.abs(totals - work.sum() / nchunks) <= work.max())


def test_target_chunks_without_work_split_by_count() -> None:
    ids = _target_chunk_ids(np.zeros(10, dtype=np.int64), 3)
    np.testing.assert_array_equal(np.bincount(ids), [4, 3, 3])
    assert len(_target_chunk_ids(np.zeros(0, dtype=np.int64), 3)) == 0


def test_trace_row_blocks_never_leave_a_single_row() -> None:
    for nrows in range(1, 60):
        for block_rows in range(4, 12):
            bounds = _trace_row_blocks(nrows, block_rows)
            sizes = np.diff(bounds)
            assert bounds[0] == 0 and bounds[-1] == nrows
            assert sizes.max() <= block_rows
            assert nrows == 1 or sizes.min() >= 2


@pytest.mark.parametrize("source_on_rows", [True, False])
def test_target_to_sources_does_not_depend_on_the_block_size(source_on_rows: bool) -> None:
    rng = np.random.default_rng(3)
    crmsds = rng.random((30, 25))
    if not source_on_rows:
        crmsds = crmsds.T.copy()
    sources = np.array([0, 3, 4, 9, 17, 22, 29, 1])[: 8 if source_on_rows else 7]
    whole = _build_target_to_sources(
        sources, crmsds, 0.4, source_on_rows=source_on_rows, block_size=1000
    )
    blocked = _build_target_to_sources(
        sources, crmsds, 0.4, source_on_rows=source_on_rows, block_size=3
    )
    assert list(whole) == list(blocked)
    for target in whole:
        np.testing.assert_array_equal(whole[target], blocked[target])


# --- the kernel ------------------------------------------------------------------------


def _random_rotvecs(rng, n: int, scale: float) -> np.ndarray:
    return (rng.standard_normal((n, 3)) * scale).astype(np.float32)


def _synthetic_problem():
    """Source/target conformers that overlap well enough to produce many poses."""
    rng = np.random.default_rng(11)
    natoms, nsource, ntarget, nrot = 8, 5, 6, 200
    base = rng.standard_normal((natoms, 3)) * 2.0
    source_coords = np.stack(
        [base + rng.standard_normal(base.shape) * 0.05 for _ in range(nsource)]
    ).astype(np.float32)
    target_coords = np.stack(
        [base + rng.standard_normal(base.shape) * 0.05 for _ in range(ntarget)]
    ).astype(np.float32)
    shared = _random_rotvecs(rng, nrot, 0.6)
    source_rotamers = [
        shared + _random_rotvecs(rng, nrot, 0.01) for _ in range(nsource)
    ]
    target_rotamers = [
        np.concatenate([shared + _random_rotvecs(rng, nrot, 0.01), _random_rotvecs(rng, 50, 1.0)])
        for _ in range(ntarget)
    ]
    source_library = SimpleNamespace(
        coordinates=source_coords, get_rotamers=lambda c: source_rotamers[c]
    )
    target_library = SimpleNamespace(
        coordinates=target_coords, get_rotamers=lambda c: target_rotamers[c]
    )

    npool = 400
    conformers = rng.integers(0, nsource, size=npool).astype(np.uint16)
    rotamers = rng.integers(0, nrot, size=npool).astype(np.uint16)
    translations = rng.integers(-2, 3, size=(npool, 3)).astype(np.int16)
    source_ids = np.arange(npool, dtype=np.uint32)
    conformers, rotamers, translations, source_ids = _sort_source_rows(
        conformers, rotamers, translations, source_ids
    )
    unique, starts, counts = np.unique(conformers, return_index=True, return_counts=True)
    pool = SourcePool(
        conformers=conformers,
        rotamers=rotamers,
        translations=translations,
        source_ids=source_ids,
        unique_conformers=unique.astype(np.int64),
        conformer_starts=starts.astype(np.int64),
        conformer_counts=counts.astype(np.int64),
    )
    caches = _build_source_caches(pool, source_library)
    target_to_sources = {
        target: np.array(
            [s for s in range(nsource) if (s + target) % 4 != 0], dtype=np.int64
        )
        for target in range(ntarget)
    }
    return SimpleNamespace(
        caches=caches,
        target_library=target_library,
        target_to_sources=target_to_sources,
        targets=np.arange(ntarget, dtype=np.int64),
        pool=pool,
        source_library=source_library,
    )


def _exact_rmsd(problem, pose: np.ndarray) -> float:
    """float64 RMSD between a written target pose and the source pose it grew from."""
    conformer, rotamer, tx, ty, tz, source_id = (int(v) for v in pose)
    row = int(np.flatnonzero(problem.pool.source_ids == source_id)[0])
    source_conformer = int(problem.pool.conformers[row])
    source_rotamer = int(problem.pool.rotamers[row])

    def placed(library, conformer, rotamer, grid):
        matrix = Rotation.from_rotvec(
            np.asarray(library.get_rotamers(conformer)[rotamer], dtype=np.float64)
        ).as_matrix()
        coords = library.coordinates[conformer].astype(np.float64)
        return coords @ matrix + np.asarray(grid, dtype=np.float64) * GRID_SPACING

    dif = placed(problem.target_library, conformer, rotamer, (tx, ty, tz)) - placed(
        problem.source_library,
        source_conformer,
        source_rotamer,
        problem.pool.translations[row],
    )
    return float(np.sqrt((dif * dif).sum() / len(dif)))


def _read_output(out_dir: Path) -> np.ndarray:
    rows = []
    for shard in discover_unorganized(out_dir):
        for M, O, _C, P, bucket_size in iter_arc_pose_chunks(shard):
            grid = O.astype(np.int64) + bucket_size * M.astype(np.int64)
            translations = grid[P[:, 2].astype(np.int64)]
            provenance = load_npy(
                find_npy(shard.with_name(shard.name + PROVENANCE_SUFFIX))
            ).astype(np.int64)
            rows.append(
                np.column_stack(
                    [P[:, 0].astype(np.int64), P[:, 1].astype(np.int64), translations, provenance]
                )
            )
    poses = np.concatenate(rows) if rows else np.empty((0, 6), dtype=np.int64)
    return poses[np.lexsort(poses.T[::-1])]


def _grow(tmp_path: Path, name: str, problem, targets=None, **options) -> np.ndarray:
    out_dir = tmp_path / name
    total = run_pooled_trace_grow(
        problem.caches,
        problem.target_library,
        problem.target_to_sources,
        problem.targets if targets is None else targets,
        ov_rmsd=options.pop("ov_rmsd", 1.0),
        output_dir=out_dir,
        cache_size=options.pop("cache_size", 50_000_000),
        bucket_size=16,
        translation_sets=_precompute_translation_sets(),
        **options,
    )
    poses = _read_output(out_dir)
    assert len(poses) == total
    return poses


def test_blocked_kernel_and_fork_pool_write_the_same_poses(tmp_path: Path) -> None:
    problem = _synthetic_problem()
    reference = _grow(tmp_path, "one-block", problem, nprocs=1, trace_block_mb=1024)
    assert len(reference) > 1000
    # 1e-4 MiB: every block is the 4-row minimum, so blocks straddle source batches.
    tiny = _grow(tmp_path, "tiny-blocks", problem, nprocs=1, trace_block_mb=1e-4)
    np.testing.assert_array_equal(tiny, reference)
    pooled = _grow(
        tmp_path, "pool", problem, nprocs=3, trace_block_mb=1e-4, cache_size=300
    )
    np.testing.assert_array_equal(pooled, reference)


def test_target_chunks_partition_the_output(tmp_path: Path) -> None:
    problem = _synthetic_problem()
    targets = problem.targets
    reference = _grow(tmp_path, "whole", problem, nprocs=1)
    work = _target_trace_work(
        problem.caches, problem.target_library, problem.target_to_sources, targets, None, None
    )
    ids = _target_chunk_ids(work, 3)
    parts = [
        _grow(tmp_path, f"chunk{index}", problem, targets=targets[ids == index], nprocs=1)
        for index in range(3)
    ]
    combined = np.concatenate(parts)
    np.testing.assert_array_equal(combined[np.lexsort(combined.T[::-1])], reference)


def test_rotate_fixed_order_does_not_depend_on_batching() -> None:
    rng = np.random.default_rng(4)
    coords = (rng.standard_normal((9, 3)) * 5).astype(np.float32)
    matrices = Rotation.random(64, random_state=5).as_matrix().astype(np.float32)
    whole = _rotate_fixed_order(coords, matrices)
    np.testing.assert_allclose(
        whole, np.einsum("aj,njk->nak", coords, matrices), rtol=0, atol=1e-5
    )
    for picks in (np.array([3]), np.array([63, 0, 7]), np.arange(1, 64, 2)):
        part = _rotate_fixed_order(coords, matrices[picks])
        assert np.array_equal(part.view(np.int32), whole[picks].view(np.int32))


def test_boundary_decisions_do_not_depend_on_trace_rounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLAS rounding of the trace scores differs with block shape and CPU. Perturbing
    the scores well inside the recompute band must not change a single pose, also for
    a pose that sits just below the threshold."""
    problem = _synthetic_problem()
    reference = _grow(tmp_path, "reference", problem, nprocs=1)
    rmsds = np.array([_exact_rmsd(problem, pose) for pose in reference])
    near = int(np.argmin(np.abs(rmsds - 0.9)))
    ov_rmsd = float(rmsds[near]) + 3e-6  # that pose is 3e-6 A below the threshold

    clean = _grow(tmp_path, "clean", problem, nprocs=1, ov_rmsd=ov_rmsd)
    assert any(np.array_equal(pose, reference[near]) for pose in clean)

    rng = np.random.default_rng(6)
    original = grow_module._trace_matmul

    def noisy(left, right, out):
        original(left, right, out)
        # up to 4e-4 A^2 on the trace SD: 10x the old 1e-5 A band at this ovRMSD,
        # a quarter of the current one
        out += (rng.uniform(-1.0, 1.0, out.shape) * 2e-4).astype(np.float32)

    monkeypatch.setattr(grow_module, "_trace_matmul", noisy)
    for block_mb in (1e-4, 1024):
        perturbed = _grow(
            tmp_path, f"noisy-{block_mb}", problem, nprocs=1, ov_rmsd=ov_rmsd,
            trace_block_mb=block_mb,
        )
        np.testing.assert_array_equal(perturbed, clean)
