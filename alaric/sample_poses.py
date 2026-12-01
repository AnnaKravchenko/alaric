#!/usr/bin/env python3
"""Copy a random percentage of the poses of an organized pose directory.

    alaric-sample-poses INPUT_DIR OUTPUT_DIR -p PERCENTAGE [--seed N] [--nprocs N] [--force]

Every input file ``poses-<i>.arc[.zst]`` becomes ``poses-<i>.arc.zst`` (plus its
``poses-<i>.arc.CHECKSUM`` sidecar) holding the selected rows in their original order, so
an organized file stays organized. Offsets that lose all their poses are dropped and the
offset indices of the surviving rows are remapped. Output is always zstd-compressed.

Sampling is exact and reproducible:

* A file of ``n`` poses is cut into blocks of ``BLOCK`` rows (the last may be shorter).
* A block covering poses ``[a, b)`` keeps ``k = R(b) - R(a)`` rows, where ``R(x)`` is
  ``round(p/100 * x)`` (half up) evaluated in exact rational arithmetic. The per-block
  counts telescope, so a file keeps exactly ``R(n)`` poses, however large ``n`` is.
* Inside the block the rows come from
  ``default_rng([seed, file_index, block_index]).choice(block_len, k, replace=False)``.

The selection therefore depends only on ``(seed, file index, block index, p)`` -- not on
``--nprocs``, on how the file is read, or on any other file. ``BLOCK`` is part of that
contract: changing it changes which poses are selected.

``p`` is read as the decimal number typed on the command line (``0.1`` means 1/10, not the
nearest binary double), so the rounding is what a person would compute by hand.

Files are streamed: only the selected rows are held in memory, and the output is written
through a zstd compressor and a sha256 in one pass (no second copy of the payload).

Input file numbers are kept. A file whose sample is empty is not written, which leaves a
gap in the numbering; the rest of Alaric tolerates that (``discover_organized`` sorts by
index, ``PoseReader`` and ``pose_filter`` number files by position, and the checksum
sidecars are looked up by name).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing as mp
import os
from fractions import Fraction
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nprocs import default_nprocs
from poses import (
    ARC_ZSTD_FRAME_BYTES,
    MAGIC,
    MAX_NO,
    _pose_index_from_arc_name,
    _require_zstandard,
    discover_organized,
    iter_arc_pose_chunks,
    read_arc_header,
)

# Part of the reproducibility contract (see the module docstring).
BLOCK = 2**20

_P_WRITE_ROWS = 1 << 20


# -- exact sampling arithmetic ---------------------------------------------


def parse_percentage(text: str) -> Fraction:
    """The kept *fraction* (p/100) as an exact rational, from the percentage's text."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or not (0.0 < value <= 100.0):
        raise argparse.ArgumentTypeError("PERCENTAGE must satisfy 0 < p <= 100")
    # repr() is the shortest decimal that round-trips, i.e. what was typed (for any
    # sensibly written percentage), and Fraction parses it exactly.
    return Fraction(repr(value)) / 100


def scaled_round(fraction: Fraction, count: int) -> int:
    """``round(fraction * count)``, half up, in integer arithmetic."""
    num = fraction.numerator * int(count)
    den = fraction.denominator
    return (2 * num + den) // (2 * den)


def block_keep_count(fraction: Fraction, start: int, stop: int) -> int:
    """Rows kept from the block of poses ``[start, stop)``; telescopes over blocks."""
    return scaled_round(fraction, stop) - scaled_round(fraction, start)


def select_block(
    seed: int, file_index: int, block_index: int, block_len: int, keep: int
) -> np.ndarray:
    """Sorted local row numbers kept from one block."""
    if keep <= 0:
        return np.empty(0, dtype=np.int64)
    if keep >= block_len:
        return np.arange(block_len, dtype=np.int64)
    rng = np.random.default_rng([int(seed), int(file_index), int(block_index)])
    chosen = rng.choice(block_len, keep, replace=False)
    chosen.sort()
    return chosen.astype(np.int64, copy=False)


# -- one file ---------------------------------------------------------------


def _current_umask() -> int:
    # os.umask can only be read by setting it; the workers are single-threaded processes.
    mask = os.umask(0)
    os.umask(mask)
    return mask


class _FrameWriter:
    """Write ``.arc.zst`` frame by frame while hashing the uncompressed bytes.

    Frames are cut every ``ARC_ZSTD_FRAME_BYTES`` of *uncompressed* payload, from the
    start of the payload, exactly as ``write_arc_file`` does, so the output is byte-
    identical to what it would have produced and range readers keep working.
    """

    def __init__(self, handle) -> None:
        self._handle = handle
        self._compressor = _require_zstandard("write").ZstdCompressor()
        self._buffer = bytearray()
        self.hasher = hashlib.sha256()

    def write(self, data) -> None:
        view = memoryview(data).cast("B")
        self.hasher.update(view)
        self._buffer += view
        if len(self._buffer) >= ARC_ZSTD_FRAME_BYTES:
            done = (len(self._buffer) // ARC_ZSTD_FRAME_BYTES) * ARC_ZSTD_FRAME_BYTES
            buffer = memoryview(self._buffer)
            for pos in range(0, done, ARC_ZSTD_FRAME_BYTES):
                self._handle.write(
                    self._compressor.compress(buffer[pos : pos + ARC_ZSTD_FRAME_BYTES])
                )
            buffer.release()
            del self._buffer[:done]

    def finish(self) -> None:
        if self._buffer:
            self._handle.write(self._compressor.compress(bytes(self._buffer)))
            self._buffer.clear()


def sample_file(
    path: Path,
    out_dir: Path,
    *,
    file_index: int,
    fraction: Fraction,
    seed: int,
    block: int = BLOCK,
) -> tuple[int, int, int]:
    """Sample one organized file; returns ``(file_index, n_in, n_out)``.

    Nothing is written (and ``n_out`` is 0) when the sample is empty.
    """
    _M, _nO, n_in, _bucket = read_arc_header(path)
    n_in = int(n_in)
    n_out = scaled_round(fraction, n_in)
    if n_out == 0:
        return file_index, n_in, 0

    # Only the selected rows are kept; the size is known up front, so no growth/concat.
    selected = np.empty((n_out, 3), dtype=np.uint16)
    filled = 0
    offset_counts: np.ndarray | None = None
    M = O = None
    bucket_size = 0
    start = 0
    for block_index, (M, O, _C, P, bucket_size) in enumerate(
        iter_arc_pose_chunks(path, rows_per_chunk=block)
    ):
        stop = start + len(P)
        keep = block_keep_count(fraction, start, stop)
        local = select_block(seed, file_index, block_index, len(P), keep)
        rows = P[local]
        selected[filled : filled + len(rows)] = rows
        filled += len(rows)
        counts = np.bincount(rows[:, 2], minlength=len(O))
        offset_counts = counts if offset_counts is None else offset_counts + counts
        start = stop
    if start != n_in or filled != n_out or offset_counts is None:
        raise ValueError(
            f"{path}: read {start} poses and kept {filled}, expected {n_in} and {n_out}"
        )

    # Drop the offsets that lost every pose; the survivors keep their order.
    alive = offset_counts > 0
    new_index = np.cumsum(alive, dtype=np.int64) - 1
    selected[:, 2] = new_index[selected[:, 2]].astype(np.uint16)
    O_new = np.ascontiguousarray(O[alive].astype("<i2", copy=False))
    C_new = offset_counts[alive].astype("<u4")
    n_offsets = len(O_new)

    dest = out_dir / f"poses-{file_index}.arc.zst"
    with tempfile.NamedTemporaryFile(
        prefix=f"{dest.name}.", suffix=".tmp", dir=out_dir, delete=False
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        with tmp_path.open("wb") as handle:
            writer = _FrameWriter(handle)
            writer.write(MAGIC)
            writer.write(np.array([bucket_size], dtype="<u2").tobytes())
            writer.write(np.asarray(M).astype("<i2", copy=False).tobytes(order="C"))
            nO_raw = 0 if n_offsets == MAX_NO else n_offsets
            writer.write(np.array([nO_raw], dtype="<u2").tobytes())
            writer.write(np.array([n_out], dtype="<u4").tobytes())
            writer.write(O_new.tobytes(order="C"))
            writer.write(C_new.tobytes(order="C"))
            for pos in range(0, n_out, _P_WRITE_ROWS):
                piece = np.ascontiguousarray(
                    selected[pos : pos + _P_WRITE_ROWS].astype("<u2", copy=False)
                )
                writer.write(piece)
            writer.finish()
        # NamedTemporaryFile creates the file 0600, which would survive the rename and
        # (on an ACL directory) also zero the ACL mask, so nobody else could read the
        # result. Give it the mode a plain open() would have had.
        os.chmod(tmp_path, 0o666 & ~_current_umask())
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    # Same text as organize's sidecar: sha256 of the uncompressed .arc bytes.
    (out_dir / f"poses-{file_index}.arc.CHECKSUM").write_text(
        writer.hasher.hexdigest() + "\n"
    )
    return file_index, n_in, n_out


def _run_task(task: tuple[Path, int]) -> tuple[int, int, int]:
    path, file_index = task
    state = _WORKER_STATE
    return sample_file(
        path,
        state["out_dir"],
        file_index=file_index,
        fraction=state["fraction"],
        seed=state["seed"],
        block=state["block"],
    )


_WORKER_STATE: dict = {}


def _init_worker(state: dict) -> None:
    _WORKER_STATE.clear()
    _WORKER_STATE.update(state)


# -- the directory ----------------------------------------------------------


def _prepare_output_dir(out_dir: Path, *, force: bool) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f"output path is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            if not force:
                raise ValueError(
                    f"output directory is not empty: {out_dir}; use --force to replace it"
                )
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


def sample_pose_dir(
    in_dir: Path,
    out_dir: Path,
    fraction: Fraction,
    *,
    seed: int = 0,
    nprocs: int = 1,
    block: int = BLOCK,
) -> dict:
    """Sample every file of ``in_dir`` into the (existing, empty) ``out_dir``."""
    paths = discover_organized(in_dir)
    if not paths:
        raise FileNotFoundError(f"No organized poses-*.arc files found in {in_dir}")
    tasks = [(path, _pose_index_from_arc_name(path.name)) for path in paths]
    # Biggest files first, so that a straggler does not start last.
    sizes = {path: path.stat().st_size for path in paths}
    tasks.sort(key=lambda task: -sizes[task[0]])

    state = {"out_dir": out_dir, "fraction": fraction, "seed": int(seed), "block": int(block)}
    workers = max(1, min(int(nprocs), len(tasks)))
    if workers == 1:
        _init_worker(state)
        results = map(_run_task, tasks)
        collected = list(results)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(state,)) as pool:
            collected = list(pool.imap_unordered(_run_task, tasks, chunksize=1))

    collected.sort()
    return {
        "files_in": len(collected),
        "poses_in": sum(r[1] for r in collected),
        "files_out": sum(1 for r in collected if r[2] > 0),
        "poses_out": sum(r[2] for r in collected),
        "skipped": [r[0] for r in collected if r[2] == 0],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a random percentage of the poses of an organized pose directory "
            "into a new (zstd-compressed) organized pose directory."
        ),
    )
    parser.add_argument("input_dir", help="Source organized pose directory")
    parser.add_argument("output_dir", help="Output pose directory")
    parser.add_argument(
        "-p",
        "--percentage",
        required=True,
        type=parse_percentage,
        metavar="PERCENTAGE",
        help="Percentage of poses to keep, 0 < p <= 100. Each file keeps exactly "
        "round(p/100 * its poses).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (non-negative). The selection depends only on the seed, "
        "the file number and the position in the file.",
    )
    parser.add_argument(
        "--nprocs",
        type=int,
        default=default_nprocs(),
        help="Worker processes; the work is split per input file. Does not affect "
        "the result.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove OUTPUT_DIR first if it already exists and is non-empty.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.nprocs < 1:
        parser.error("--nprocs must be at least 1")
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not discover_organized(in_dir):
        print(f"error: no organized poses-*.arc files found in {in_dir}", file=sys.stderr)
        return 1
    in_resolved = in_dir.resolve()
    out_resolved = out_dir.resolve()
    if out_resolved == in_resolved or out_resolved in in_resolved.parents:
        print(
            "error: OUTPUT_DIR must not be INPUT_DIR or contain it", file=sys.stderr
        )
        return 1
    try:
        _prepare_output_dir(out_dir, force=bool(args.force))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    stats = sample_pose_dir(
        in_dir,
        out_dir,
        args.percentage,
        seed=args.seed,
        nprocs=args.nprocs,
    )
    achieved = 100.0 * stats["poses_out"] / stats["poses_in"] if stats["poses_in"] else 0.0
    print(f"Input:  {stats['files_in']:,} file(s), {stats['poses_in']:,} pose(s)", flush=True)
    print(
        f"Output: {stats['files_out']:,} file(s), {stats['poses_out']:,} pose(s)",
        flush=True,
    )
    print(
        f"Achieved percentage: {achieved:.6f}% (requested {float(args.percentage * 100):g}%)",
        flush=True,
    )
    skipped = stats["skipped"]
    if skipped:
        names = ", ".join(f"poses-{i}" for i in skipped)
        print(f"Skipped {len(skipped)} file(s) with an empty sample: {names}", flush=True)
    else:
        print("Skipped 0 file(s) with an empty sample", flush=True)
    print(f"Done: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
