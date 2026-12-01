"""Tests for alaric-sample-poses (alaric/sample_poses.py)."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

zstandard = pytest.importorskip("zstandard")

_CODE_DIR = Path(__file__).resolve().parents[1] / "alaric"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from poses import (  # noqa: E402
    PoseReader,
    discover_organized,
    read_arc_file,
    write_arc_file,
)

import sample_poses as sp  # noqa: E402

BUCKET = 16
ID_BASE = 1000  # row id = conformer * ID_BASE + rotamer; unique within a file


def make_file(
    path: Path,
    n: int,
    *,
    M=(1, -2, 3),
    n_offsets: int = 7,
    seed: int = 1,
    bucket_size: int = BUCKET,
) -> None:
    """An organized file of ``n`` poses: rows grouped by offset, ids unique per file."""
    rng = np.random.default_rng(seed)
    half = bucket_size // 2
    all_offsets = np.array(
        [(x, y, z) for x in range(-half, half) for y in (0, 3, -4) for z in (1, -2)],
        dtype=np.int16,
    )
    O = all_offsets[rng.permutation(len(all_offsets))[:n_offsets]]
    # Skewed counts so that some offsets only hold a pose or two.
    weights = np.array([1.0] + [10.0 ** (i % 3) for i in range(1, n_offsets)])
    counts = np.floor(weights / weights.sum() * (n - n_offsets)).astype(np.int64) + 1
    counts[0] += n - counts.sum()
    assert counts.sum() == n and counts.min() >= 1
    ids = rng.permutation(n)
    P = np.empty((n, 3), dtype=np.uint16)
    P[:, 0] = ids // ID_BASE
    P[:, 1] = ids % ID_BASE
    P[:, 2] = np.repeat(np.arange(n_offsets), counts)
    write_arc_file(
        path,
        np.array(M, dtype=np.int16),
        O,
        counts.astype(np.uint32),
        P,
        bucket_size=bucket_size,
    )


def make_pool(root: Path, sizes: dict[int, int], *, zst: set[int] = frozenset()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for index, n in sizes.items():
        suffix = ".arc.zst" if index in zst else ".arc"
        make_file(
            root / f"poses-{index}{suffix}",
            n,
            M=(index, -index, 2 * index + 1),
            n_offsets=min(7 + index, max(1, n)),
            seed=100 + index,
        )
    return root


def decode(path: Path) -> np.ndarray:
    """Rows of (id, absolute x, y, z) -- independent of the offset table layout."""
    M, O, _C, P, bucket_size = read_arc_file(path)
    grid = O.astype(np.int64) + bucket_size * M.astype(np.int64)
    ids = P[:, 0].astype(np.int64) * ID_BASE + P[:, 1]
    return np.column_stack([ids, grid[P[:, 2].astype(np.int64)]])


def run(in_dir, out_dir, percentage, *extra) -> int:
    return sp.main([str(in_dir), str(out_dir), "-p", str(percentage), *map(str, extra)])


def expected_count(p: str, n: int) -> int:
    return sp.scaled_round(Fraction(p) / 100, n)


def tree_bytes(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


@pytest.fixture()
def pool(tmp_path):
    sizes = {0: 5000, 1: 3333, 2: 1200, 4: 777}
    return make_pool(tmp_path / "in", sizes, zst={1, 4}), sizes


def test_counts_are_exact_per_file_and_total(pool, tmp_path, capsys):
    in_dir, sizes = pool
    out_dir = tmp_path / "out"
    assert run(in_dir, out_dir, "37.5", "--nprocs", 1) == 0
    total = 0
    for index, n in sizes.items():
        want = expected_count("37.5", n)
        _M, _O, _C, P, _b = read_arc_file(out_dir / f"poses-{index}.arc.zst")
        assert len(P) == want
        total += want
    assert PoseReader.get_nposes(out_dir) == total
    printed = capsys.readouterr().out
    assert f"{total:,} pose(s)" in printed
    assert f"{sum(sizes.values()):,} pose(s)" in printed


@pytest.mark.parametrize("block", [1000, 777, 1])
def test_block_counts_telescope(block):
    fraction = Fraction("33.3") / 100
    for n in (1, 5, 2500, 2501):
        total = sum(
            sp.block_keep_count(fraction, a, min(a + block, n))
            for a in range(0, n, block)
        )
        assert total == sp.scaled_round(fraction, n)


def test_rounding_is_exact_at_two_billion_poses():
    n = 2_000_000_001
    assert sp.scaled_round(Fraction("0.1") / 100, n) == 2_000_000  # 2000000.001
    # An exact tie (2000000.5) rounds half up; the decimal text 0.1 is exactly 1/1000.
    assert sp.scaled_round(Fraction("0.1") / 100, 2_000_000_500) == 2_000_001
    assert sp.scaled_round(Fraction("0.00000005") / 100, 10_000_000_000) == 5
    fraction = Fraction("12.5") / 100
    assert sp.scaled_round(fraction, 2_000_000_000) == 250_000_000
    total = sum(
        sp.block_keep_count(fraction, a, min(a + sp.BLOCK, n))
        for a in range(0, n, sp.BLOCK)
    )
    assert total == sp.scaled_round(fraction, n)


def test_percentage_parsing():
    assert sp.parse_percentage("0.1") == Fraction(1, 1000)
    assert sp.parse_percentage("100") == 1
    for bad in ("0", "-5", "100.0001", "nan", "inf", "abc"):
        with pytest.raises(Exception):
            sp.parse_percentage(bad)


def test_output_is_ordered_subsequence_of_input(pool, tmp_path):
    in_dir, sizes = pool
    out_dir = tmp_path / "out"
    assert run(in_dir, out_dir, 20, "--nprocs", 1, "--seed", 5) == 0
    for index, path in zip(sizes, discover_organized(in_dir)):
        src = decode(path)
        out = decode(out_dir / f"poses-{index}.arc.zst")
        pos_of = {int(row[0]): i for i, row in enumerate(src)}
        positions = [pos_of[int(row[0])] for row in out]
        assert positions == sorted(positions)
        assert len(set(positions)) == len(positions)
        # Translations travel with their pose, though the offset table is rebuilt.
        np.testing.assert_array_equal(out, src[positions])


def test_zero_count_offsets_are_dropped_and_remapped(tmp_path):
    in_dir = make_pool(tmp_path / "in", {0: 400})
    out_dir = tmp_path / "out"
    assert run(in_dir, out_dir, 5, "--nprocs", 1) == 0
    M0, O0, C0, P0, _ = read_arc_file(in_dir / "poses-0.arc")
    M1, O1, C1, P1, _ = read_arc_file(out_dir / "poses-0.arc.zst")
    np.testing.assert_array_equal(M0, M1)
    assert len(O1) < len(O0), "the test must actually drop an offset"
    assert (C1 > 0).all()
    assert C1.sum() == len(P1)
    np.testing.assert_array_equal(np.bincount(P1[:, 2], minlength=len(O1)), C1)
    assert P1[:, 2].max() == len(O1) - 1
    # The survivors are an in-order subset of the input offsets.
    in_rows = [tuple(o) for o in O0]
    positions = [in_rows.index(tuple(o)) for o in O1]
    assert positions == sorted(positions)
    # Still organized: offset indices are non-decreasing.
    assert (np.diff(P1[:, 2].astype(np.int64)) >= 0).all()


def test_same_seed_is_byte_identical_and_other_seed_differs(pool, tmp_path):
    in_dir, _sizes = pool
    run(in_dir, tmp_path / "a", 30, "--seed", 3, "--nprocs", 1)
    run(in_dir, tmp_path / "b", 30, "--seed", 3, "--nprocs", 1)
    run(in_dir, tmp_path / "c", 30, "--seed", 4, "--nprocs", 1)
    assert tree_bytes(tmp_path / "a") == tree_bytes(tmp_path / "b")
    assert tree_bytes(tmp_path / "a") != tree_bytes(tmp_path / "c")
    a = decode(tmp_path / "a" / "poses-0.arc.zst")
    c = decode(tmp_path / "c" / "poses-0.arc.zst")
    assert len(a) == len(c) and not np.array_equal(a[:, 0], c[:, 0])


def test_nprocs_does_not_change_the_output(pool, tmp_path):
    in_dir, _sizes = pool
    run(in_dir, tmp_path / "one", 45, "--seed", 9, "--nprocs", 1)
    run(in_dir, tmp_path / "three", 45, "--seed", 9, "--nprocs", 3)
    assert tree_bytes(tmp_path / "one") == tree_bytes(tmp_path / "three")


def test_selection_depends_on_the_file_index(tmp_path):
    # Two identical files under different numbers must not be sampled identically.
    make_file(tmp_path / "in" / "poses-0.arc", 3000)
    make_file(tmp_path / "in" / "poses-1.arc", 3000)
    out_dir = tmp_path / "out"
    run(tmp_path / "in", out_dir, 20, "--nprocs", 1)
    a = decode(out_dir / "poses-0.arc.zst")
    b = decode(out_dir / "poses-1.arc.zst")
    assert len(a) == len(b) and not np.array_equal(a, b)


def test_percentage_100_gives_identical_poses(pool, tmp_path):
    in_dir, sizes = pool
    out_dir = tmp_path / "out"
    assert run(in_dir, out_dir, 100, "--nprocs", 2) == 0
    for index, path in zip(sizes, discover_organized(in_dir)):
        for a, b in zip(
            read_arc_file(path), read_arc_file(out_dir / f"poses-{index}.arc.zst")
        ):
            np.testing.assert_array_equal(a, b)


def test_checksums_and_bytes_match_write_arc_file(pool, tmp_path):
    in_dir, sizes = pool
    out_dir = tmp_path / "out"
    run(in_dir, out_dir, 60, "--nprocs", 2)
    for index in sizes:
        dest = out_dir / f"poses-{index}.arc.zst"
        raw = zstandard.ZstdDecompressor().stream_reader(dest.open("rb")).read()
        sidecar = (out_dir / f"poses-{index}.arc.CHECKSUM").read_text()
        assert sidecar == hashlib.sha256(raw).hexdigest() + "\n"
        # The streamed writer is byte-for-byte what write_arc_file would write.
        M, O, C, P, bucket_size = read_arc_file(dest)
        again = tmp_path / f"again-{index}.arc.zst"
        write_arc_file(again, M, O, C, P, bucket_size=bucket_size)
        assert again.read_bytes() == dest.read_bytes()
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        [f"poses-{i}.arc.zst" for i in sizes] + [f"poses-{i}.arc.CHECKSUM" for i in sizes]
    )


def test_pose_reader_reads_the_output(pool, tmp_path):
    in_dir, sizes = pool
    out_dir = tmp_path / "out"
    run(in_dir, out_dir, 25, "--nprocs", 1)
    total = sum(expected_count("25", n) for n in sizes.values())
    reader = PoseReader(out_dir, rows_per_chunk=500)
    assert reader.total_poses == total
    chunk = reader.read(-1)
    assert len(chunk) == total
    # The reader's decoded rows are the concatenated per-file decodes.
    expected = np.concatenate(
        [decode(out_dir / f"poses-{i}.arc.zst") for i in sorted(sizes)]
    )
    np.testing.assert_array_equal(
        np.column_stack(
            [
                chunk.conformers.astype(np.int64) * ID_BASE + chunk.rotamers,
                chunk.translations_grid.astype(np.int64),
            ]
        ),
        expected,
    )


def test_empty_sample_file_is_skipped_and_numbers_are_kept(tmp_path, capsys):
    # 4 poses at 10% -> round(0.4) == 0: nothing to write, so a gap in the numbering.
    in_dir = make_pool(tmp_path / "in", {0: 2000, 1: 4, 2: 1500}, zst={2})
    out_dir = tmp_path / "out"
    assert run(in_dir, out_dir, 10, "--nprocs", 2) == 0
    names = sorted(p.name for p in out_dir.iterdir())
    assert names == [
        "poses-0.arc.CHECKSUM",
        "poses-0.arc.zst",
        "poses-2.arc.CHECKSUM",
        "poses-2.arc.zst",
    ]
    printed = capsys.readouterr().out
    assert "Skipped 1 file(s)" in printed and "poses-1" in printed
    # The gap is harmless to the readers.
    assert [p.name for p in discover_organized(out_dir)] == [
        "poses-0.arc.zst",
        "poses-2.arc.zst",
    ]
    assert PoseReader.get_nposes(out_dir) == 200 + 150


def test_force_and_nonempty_output(pool, tmp_path):
    in_dir, _sizes = pool
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "stale.txt").write_text("x")
    assert run(in_dir, out_dir, 50) == 1
    assert (out_dir / "stale.txt").exists()
    assert run(in_dir, out_dir, 50, "--force", "--nprocs", 1) == 0
    assert not (out_dir / "stale.txt").exists()
    # Never wipe the input.
    assert run(in_dir, in_dir, 50, "--force") == 1
    assert run(in_dir, in_dir.parent, 50, "--force") == 1
    assert (in_dir / "poses-0.arc").exists()


def test_output_files_get_the_umask_mode(pool, tmp_path):
    # The temp file is created 0600; the result must not stay owner-only.
    import os

    in_dir, _sizes = pool
    out_dir = tmp_path / "out"
    old = os.umask(0o022)
    try:
        assert run(in_dir, out_dir, 50, "--nprocs", 1) == 0
    finally:
        os.umask(old)
    for path in out_dir.glob("poses-*.arc.zst"):
        assert path.stat().st_mode & 0o777 == 0o644, path


def test_no_input_files_is_an_error(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert run(tmp_path / "empty", tmp_path / "out", 50) == 1
    assert "no organized" in capsys.readouterr().err


def test_other_files_are_not_copied(pool, tmp_path):
    in_dir, sizes = pool
    (in_dir / "INDEX").write_text("x")
    (in_dir / "provenance.npy").write_bytes(b"x")
    out_dir = tmp_path / "out"
    run(in_dir, out_dir, 50, "--nprocs", 1)
    assert {p.name for p in out_dir.iterdir()} == {
        f"poses-{i}.arc.{ext}" for i in sizes for ext in ("zst", "CHECKSUM")
    }


@pytest.mark.parametrize("block", [1000, 256])
def test_block_boundaries_with_small_blocks(tmp_path, block):
    in_dir = make_pool(tmp_path / "in", {0: 5321, 1: 999}, zst={1})
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    out_a.mkdir()
    out_b.mkdir()
    fraction = Fraction("12.5") / 100
    for out_dir, nprocs in ((out_a, 1), (out_b, 2)):
        stats = sp.sample_pose_dir(
            in_dir, out_dir, fraction, seed=2, nprocs=nprocs, block=block
        )
        assert stats["poses_out"] == sum(
            sp.scaled_round(fraction, n) for n in (5321, 999)
        )
    assert tree_bytes(out_a) == tree_bytes(out_b)
    # Each block keeps exactly its quota, drawn only from that block's rows.
    src = decode(in_dir / "poses-0.arc")
    out = decode(out_a / "poses-0.arc.zst")
    pos_of = {int(row[0]): i for i, row in enumerate(src)}
    positions = np.array([pos_of[int(row[0])] for row in out])
    assert (np.diff(positions) > 0).all()
    for b, start in enumerate(range(0, 5321, block)):
        stop = min(start + block, 5321)
        got = int(((positions >= start) & (positions < stop)).sum())
        assert got == sp.block_keep_count(fraction, start, stop)


def test_selection_of_a_block_is_fixed_by_seed_file_and_block():
    # The contract: default_rng([seed, file, block]).choice(len, k, replace=False), sorted.
    want = np.sort(np.random.default_rng([7, 3, 2]).choice(1000, 123, replace=False))
    np.testing.assert_array_equal(sp.select_block(7, 3, 2, 1000, 123), want)


def test_file_larger_than_one_block(tmp_path):
    n = sp.BLOCK * 2 + 4321
    in_dir = tmp_path / "in"
    make_file(in_dir / "poses-3.arc.zst", n, n_offsets=40, seed=11)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    assert run(in_dir, out_a, 1.5, "--seed", 1, "--nprocs", 1) == 0
    assert run(in_dir, out_b, 1.5, "--seed", 1, "--nprocs", 2) == 0
    assert tree_bytes(out_a) == tree_bytes(out_b)

    dest = out_a / "poses-3.arc.zst"
    want = expected_count("1.5", n)
    src = decode(in_dir / "poses-3.arc.zst")
    out = decode(dest)
    assert len(out) == want
    pos_of = np.empty(n, dtype=np.int64)
    pos_of[src[:, 0]] = np.arange(n)
    positions = pos_of[out[:, 0]]
    assert (np.diff(positions) > 0).all()
    np.testing.assert_array_equal(out, src[positions])
    fraction = Fraction("1.5") / 100
    for start in range(0, n, sp.BLOCK):
        stop = min(start + sp.BLOCK, n)
        got = int(((positions >= start) & (positions < stop)).sum())
        assert got == sp.block_keep_count(fraction, start, stop)
    # And the block draw really is the documented one.
    first = sp.select_block(1, 3, 0, sp.BLOCK, sp.block_keep_count(fraction, 0, sp.BLOCK))
    np.testing.assert_array_equal(positions[: len(first)], first)
