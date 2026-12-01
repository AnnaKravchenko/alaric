"""The lower-bound prefilter of energy-filter: rigour of the grid, and the filter kernel."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "alaric")]

import lower_bound as lb  # noqa: E402

PAR = ROOT / "attract-jax" / "attract-original" / "attract-par.npz"
pytestmark = pytest.mark.skipif(not PAR.exists(), reason="attract-par.npz not generated")

LIGAND_TYPES = np.array([32, 33, 32, 34, 35, 99])   # one dummy bead
BUCKET = 16


def _energy(params, xyz, points):
    """Exact nonbon8 energy per point and grid type, all receptor beads (numpy, float64)."""
    rc, ac, ivor, emin, rmin2 = (params[..., k][None] for k in range(5))
    r2 = np.maximum(((points[:, None, :] - xyz[None]) ** 2).sum(-1), 1e-6)[..., None]
    v = (rc / r2 - ac) / r2**3
    e = np.where(r2 < rmin2, v + (ivor - 1.0) * emin, ivor * v)
    return e.sum(1)


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(3)
    rxyz = rng.uniform(-7.0, 7.0, (40, 3))
    rtypes = rng.integers(1, 32, 40)
    rtypes[:3] = 99
    nconf, rot_per_conf = 4, 50
    ligand = rng.uniform(-2.5, 2.5, (nconf, len(LIGAND_TYPES), 3))
    rotv = rng.normal(0.0, 1.5, (nconf * rot_per_conf, 3)).astype(np.float32)
    library = SimpleNamespace(rotaconformers=rotv,
                              rotaconformers_index=np.arange(1, nconf + 1) * rot_per_conf)
    keep_r, keep_l = rtypes != 99, LIGAND_TYPES != 99
    grid_types, slots = np.unique(LIGAND_TYPES[keep_l], return_inverse=True)
    params = lb.pair_parameters(rtypes[keep_r], grid_types, PAR)
    return SimpleNamespace(rng=rng, rxyz=rxyz, rtypes=rtypes, ligand=ligand, library=library,
                           xyz=rxyz[keep_r], lig=ligand[:, keep_l], slots=slots, params=params,
                           rmax=float(np.linalg.norm(ligand[:, keep_l], axis=2).max()))


def _poses(rng, n, nconf=4, rot_per_conf=50, noff=30):
    O = np.unique(rng.integers(-8, 8, (noff, 3)), axis=0).astype(np.int16)
    P = np.stack([rng.integers(0, nconf, n), rng.integers(0, rot_per_conf, n),
                  rng.integers(0, len(O), n)], 1).astype(np.uint16)
    P = P[np.argsort(P[:, 2], kind="stable")]
    C = np.bincount(P[:, 2], minlength=len(O)).astype(np.uint32)
    return O, C, P


def _reference(grid, G, lig, slots, rotv, rot_end, M, O, P, order, floors, limit):
    """Survivor mask and lookup count of the early-abort rule, in numpy."""
    from scipy.spatial.transform import Rotation

    start = np.concatenate([[0], rot_end[:-1]])
    R = Rotation.from_rotvec(-rotv[start[P[:, 0]] + P[:, 1]].astype(np.float64)).as_matrix()
    t = lb.GRID_SPACING * (O[P[:, 2]].astype(np.float64) + BUCKET * np.asarray(M, dtype=np.float64))
    pos = np.einsum("nij,nbj->nbi", R, lig[P[:, 0]]) + t[:, None, :]
    cells = np.rint(pos / grid.cell).astype(np.int64) - grid.origin
    hits = G[slots[None, :], cells[..., 0], cells[..., 1], cells[..., 2]].astype(np.float64)
    suffix = np.concatenate([np.cumsum(floors[slots[order]][::-1])[::-1][1:], [0.0]])
    partial = np.cumsum(hits[:, order], axis=1)
    over = partial + suffix[None, :] > limit
    stop = np.where(over.any(1), over.argmax(1) + 1, len(order))
    return ~over.any(1), int(stop.sum()), hits


def test_pair_parameters_match_minfor_formula():
    sys.path.insert(0, str(ROOT / "attract-jax"))
    from nb_kernel.forcefields.nonbon8.params import load_params

    with np.errstate(divide="ignore", invalid="ignore"):
        ff = load_params(PAR)
    rt, lt = np.array([1, 5, 17, 31]), np.array([32, 36, 38])
    p = lb.pair_parameters(rt, lt, PAR)
    for i, a in enumerate(rt):
        for j, b in enumerate(lt):
            np.testing.assert_allclose(p[i, j], [ff.rc[a - 1, b - 1], ff.ac[a - 1, b - 1], ff.ivor[a - 1, b - 1],
                                                 ff.emin[a - 1, b - 1], ff.rmin2[a - 1, b - 1]], rtol=1e-15)
    with pytest.raises(ValueError, match="outside the force-field table"):
        lb.pair_parameters(np.array([99]), lt, PAR)


@pytest.mark.parametrize("subboxes", [1, 2])
def test_grid_is_a_lower_bound_of_the_energy_in_every_cell(system, subboxes):
    voxels = np.array([[0, 0, 0], [3, -2, 1], [-4, 4, 4]])
    grid = lb.Grid(voxels, system.rmax, system.xyz, system.params, nthreads=4, subboxes=subboxes)
    G = grid.values()
    assert np.array_equal(np.isfinite(G[0]), grid.mask.astype(bool))
    np.testing.assert_array_equal(grid.floor, np.nanmin(G.reshape(len(G), -1), axis=1))
    rng = np.random.default_rng(11)
    cells = np.argwhere(grid.mask)
    corners = np.stack(np.meshgrid(*[np.array([-0.5, 0.0, 0.5])] * 3, indexing="ij"), -1).reshape(-1, 3)
    worst = -np.inf
    for u in cells[rng.choice(len(cells), 150, replace=False)]:
        frac = np.concatenate([rng.uniform(-0.5, 0.5, (400, 3)), corners])
        points = grid.cell * (u + grid.origin + frac)
        exact = _energy(system.params, system.xyz, points).min(0)
        bound = G[(slice(None), *u)].astype(np.float64)
        worst = max(worst, float(np.max((bound - exact) / np.maximum(1.0, np.abs(exact)))))
    assert worst <= 1e-9
    grid.close()


def test_every_reachable_cell_is_in_the_grid(system):
    voxels = np.array([[2, 2, 2]])
    grid = lb.Grid(voxels, system.rmax, system.xyz, system.params, nthreads=2)
    rng = np.random.default_rng(5)
    direction = rng.normal(size=(20000, 3))
    points = lb.GRID_SPACING * voxels[0] + system.rmax * direction / np.linalg.norm(direction, axis=1)[:, None]
    cells = np.rint(points / grid.cell).astype(np.int64) - grid.origin
    assert grid.mask[tuple(cells.T)].all()


@pytest.mark.parametrize("form", ["rotvec", "matrix"])
def test_filter_matches_numpy_reference(system, form):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(17)
    M = np.array([1, -1, 0], dtype=np.int16)
    O, _, P = _poses(rng, 3000)
    voxels = np.unique(O.astype(np.int64) + BUCKET * M, axis=0)
    grid = lb.Grid(voxels, system.rmax, system.xyz, system.params, nthreads=4)
    G = grid.values()
    library = system.library
    if form == "matrix":
        R = Rotation.from_rotvec(-library.rotaconformers.astype(np.float64)).as_matrix()
        library = SimpleNamespace(rotaconformers=np.swapaxes(R, 1, 2).astype(np.float32),
                                  rotaconformers_index=library.rotaconformers_index)
    floors = grid.floor
    _, _, hits = _reference(grid, G, system.lig, system.slots, system.library.rotaconformers,
                            system.library.rotaconformers_index, M, O, P, np.arange(5), floors, 0.0)
    limit = float(np.median(hits.sum(1)))          # about half the poses survive
    for order in (np.arange(5), np.array([3, 0, 4, 1, 2])):
        expected, lookups, _ = _reference(grid, G, system.lig, system.slots, system.library.rotaconformers,
                                          system.library.rotaconformers_index, M, O, P, order, floors, limit)
        filt = lb.Filter(grid, system.lig, system.slots, library, limit=limit, order=order)
        for threads in (1, 4):
            mask, nlook, nerr, _ = filt.run(M, O, BUCKET, P, nthreads=threads)
            assert nerr == 0
            assert np.array_equal(mask.astype(bool), expected)
            if form == "rotvec":
                assert nlook == lookups
        got = filt.hits(M, O, BUCKET, P, nthreads=2)
        np.testing.assert_array_equal(got.astype(np.float64), hits)
        filt.close()
    grid.close()


def test_filter_flags_invalid_rows(system):
    rng = np.random.default_rng(2)
    M = np.zeros(3, dtype=np.int16)
    O, _, P = _poses(rng, 50)
    grid = lb.Grid(O.astype(np.int64), system.rmax, system.xyz, system.params, nthreads=1)
    filt = lb.Filter(grid, system.lig, system.slots, system.library, limit=0.0)
    for column, value in ((0, 4), (1, 50), (2, len(O))):
        bad = P.copy()
        bad[7, column] = value
        mask, _, nerr, first = filt.run(M, O, BUCKET, bad, nthreads=2)
        assert (nerr, first, mask[7]) == (1, 7, 2)
    far = O.copy()
    far[P[0, 2]] += np.int16(7) if far[P[0, 2], 0] < 0 else np.int16(-7)
    mask, _, nerr, _ = filt.run(M + np.int16(5), far, BUCKET, P, nthreads=2)
    assert nerr > 0, "beads outside the grid must be reported, not looked up"


def test_bead_order_prefers_beads_that_end_poses_alone():
    hits = np.array([[0.0, 50.0, 1.0], [0.0, 60.0, 30.0], [np.nan, 0.0, 0.0], [0.0, 0.0, 40.0]])
    floors = np.array([-1.0, -1.0, -1.0])
    order = lb.bead_order(hits, floors, limit=25.0)
    assert order.tolist() == [1, 2, 0]


def _write_pool(tmp_path, rng):
    from poses import write_arc_file

    pool = tmp_path / "pool"
    sizes = []
    for i, M in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, -1)], start=1):
        O, C, P = _poses(rng, 1500 + 400 * i)
        write_arc_file(pool / f"poses-{i}.arc{'.zst' if i == 2 else ''}", np.array(M, dtype=np.int16), O, C, P,
                       bucket_size=BUCKET)
        sizes.append(len(P))
    return pool, sizes


def test_prefilter_over_a_pose_dir(system, tmp_path, monkeypatch, capsys):
    import convert_poses
    import poses
    from poses import PoseReader

    rng = np.random.default_rng(23)
    pool, sizes = _write_pool(tmp_path, rng)
    work = tmp_path / "work"
    work.mkdir()
    np.save(work / "receptor-coor.npy", system.rxyz)
    np.save(work / "receptor-atomtypes.npy", system.rtypes)
    np.save(work / "ligand-ensemble.npy", system.ligand)
    np.save(work / "ligand-atomtypes.npy", LIGAND_TYPES)
    monkeypatch.setattr(convert_poses, "_load_library", lambda sequence, exclude: system.library)

    # Exact energies of every pose, to check that no dropped pose could have passed.
    chunk = next(PoseReader(pool, rows_per_chunk=10**6).iter_chunks())
    from scipy.spatial.transform import Rotation

    rot_end = system.library.rotaconformers_index
    start = np.concatenate([[0], rot_end[:-1]])
    R = Rotation.from_rotvec(-system.library.rotaconformers[start[chunk.conformers] + chunk.rotamers]
                             .astype(np.float64)).as_matrix()
    pos = np.einsum("nij,nbj->nbi", R, system.lig[chunk.conformers]) \
        + lb.GRID_SPACING * chunk.translations_grid.astype(np.float64)[:, None, :]
    exact = np.zeros(len(pos))
    for b in range(pos.shape[1]):
        exact += _energy(system.params, system.xyz, pos[:, b])[:, system.slots[b]]
    threshold = float(np.percentile(exact, 2))

    total = sum(sizes)
    full, stats = lb.prefilter(pool, work, sequence="AA", exclude=[], threshold=threshold, nthreads=4,
                               attract_par_npz=PAR)
    assert stats["input_count"] == total and stats["survivor_count"] == len(full) and stats["grids"] == 1
    assert full.dtype == np.uint64 and np.all(np.diff(full.astype(np.int64)) > 0)
    dropped = np.setdiff1d(np.arange(total), full.astype(np.int64))
    assert np.all(exact[dropped] > threshold + lb.MARGIN)
    assert np.all(np.isin(np.flatnonzero(exact <= threshold), full.astype(np.int64)))
    assert len(full) < total

    monkeypatch.setattr(lb, "PREFILTER_BATCH_SIZE", 1_000)
    monkeypatch.setattr(lb, "PREFILTER_REPORT_INTERVAL", 0)
    batched, stats_batched = lb.prefilter(pool, work, sequence="AA", exclude=[], threshold=threshold,
                                         nthreads=4, attract_par_npz=PAR)
    np.testing.assert_array_equal(batched, full)
    assert stats_batched == stats
    progress = capsys.readouterr().err
    assert f"lower bound processed 1,000/{total:,} poses" in progress
    assert f"lower bound processed {total:,}/{total:,} poses (100.0%)" in progress

    split, stats_split = lb.prefilter(pool, work, sequence="AA", exclude=[], threshold=threshold, nthreads=1,
                                      attract_par_npz=PAR, max_grid_bytes=1)
    assert stats_split["grids"] == 3
    np.testing.assert_array_equal(split, full)

    first, last = sizes[0] - 100, sizes[0] + sizes[1] + 50
    prefix = work / "poses"
    archives_read = []
    read_arc_file = poses.read_arc_file

    def track_archive_read(path):
        archives_read.append(path)
        return read_arc_file(path)

    with monkeypatch.context() as patch:
        patch.setattr(poses, "read_arc_file", track_archive_read)
        part, stats_part = lb.prefilter(pool, work, sequence="AA", exclude=[], threshold=threshold, nthreads=2,
                                        pose_range=(first, last), attract_par_npz=PAR,
                                        minfor_output_prefix=prefix)
    assert archives_read == sorted(pool.glob("poses-*.arc*"))
    assert stats_part["input_count"] == last - first + 1
    np.testing.assert_array_equal(part, full[(full >= first - 1) & (full < last)])
    expected = convert_poses.convert_arc_dir(pool, None, "AA", pose_indices=part)
    for kind, array in zip(("rotvec", "conformers"), expected):
        np.testing.assert_array_equal(np.load(work / f"poses.{kind}.npy"), array)
