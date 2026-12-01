#!/usr/bin/env python3
"""Convert alaric arc pose dir + fragment library → rotvec DOFs.

Output:
  <output-prefix>.rotvec.npy      -- (N, 6) float64  Rodrigues rotvec (0-2) +
                                      world-frame translation in Angstrom (3-5)
  <output-prefix>.conformers.npy  -- (N,) int32  0-based conformer index
"""
from __future__ import annotations

import argparse
import sys
from math import sqrt
from pathlib import Path

import numpy as np

GRID_SPACING = sqrt(3) / 3


def _existing_dir(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    if not p.is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {path}")
    return path


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value}") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("index must be positive")
    return result


def _dinucleotide_sequence(seq: str) -> str:
    seq = seq.strip().upper()
    if len(seq) != 2:
        raise argparse.ArgumentTypeError("--sequence must be a dinucleotide (length 2)")
    if any(ch not in {"A", "C", "G", "U"} for ch in seq):
        raise argparse.ArgumentTypeError("--sequence must contain only A/C/G/U")
    return seq


def _rotvecs_for(rotaconformers: np.ndarray) -> np.ndarray:
    """Return (N, 3) float64 ATTRACT-JAX/SciPy rotvecs from rotamer data."""
    if rotaconformers.ndim == 2 and rotaconformers.shape[1] == 3:
        return -rotaconformers.astype(np.float64, copy=False)
    if rotaconformers.ndim == 3 and rotaconformers.shape[1:] == (3, 3):
        from scipy.spatial.transform import Rotation
        return Rotation.from_matrix(
            np.swapaxes(rotaconformers, -1, -2)
        ).as_rotvec().astype(np.float64)
    raise ValueError(f"Unsupported rotamer shape {rotaconformers.shape}")


def _load_library(sequence: str, excluded_pdb_codes: list[str] | None = None):
    from library import config
    libraries, _ = config(verify_checksums=False)
    if sequence not in libraries:
        raise ValueError(f"Sequence {sequence} not in fragment library")
    lib_source = libraries[sequence]
    lib_source.load_rotaconformers()
    excluded = [str(code).lower() for code in (excluded_pdb_codes or [])]
    pdb_filter: str | list[str] | None = None
    if len(excluded) == 1:
        pdb_filter = excluded[0]
    elif excluded:
        pdb_filter = excluded
    return lib_source.create(pdb_filter, with_rotaconformers=True)


def _process_chunk(
    chunk,
    rotamers,
    rotamer_offsets: np.ndarray,
    rotvec_dofs: np.ndarray,
) -> None:
    """Write the selected rotations and translations into the output slice."""
    conformers = chunk.conformers
    try:
        starts = rotamer_offsets[:-1][conformers]
        counts = rotamer_offsets[1:][conformers] - starts
    except IndexError as exc:
        raise ValueError(f"Conformer index {int(conformers.max())} out of range") from exc

    rotamer_ids = chunk.rotamers
    bad = rotamer_ids >= counts
    if bad.any():
        bad_rows = np.flatnonzero(bad)
        row = bad_rows[np.argmin(conformers[bad_rows])]
        raise ValueError(
            f"Rotamer index {int(rotamer_ids[row])} out of range "
            f"for conformer {int(conformers[row])} (n_rotamers={int(counts[row])})"
        )

    starts += rotamer_ids
    rotvec_dofs[:, :3] = _rotvecs_for(rotamers[starts])
    np.multiply(
        chunk.translations_grid, GRID_SPACING,
        out=rotvec_dofs[:, 3:], dtype=np.float64,
    )


def convert_pose_chunks(chunks, nposes: int, lib) -> tuple[np.ndarray, np.ndarray]:
    """Convert decoded pose chunks into the arrays consumed by the scorer."""
    rotvec_dofs = np.empty((nposes, 6), dtype=np.float64)
    conformers = np.empty(nposes, dtype=np.int32)
    if nposes == 0:
        return rotvec_dofs, conformers

    if lib.rotaconformers is None:
        raise AttributeError("Library has no rotamers")
    index = lib.rotaconformers_index
    assert index is not None
    # The library stores cumulative end offsets, so prepend the first start.
    rotamer_offsets = np.empty(len(index) + 1, dtype=np.intp)
    rotamer_offsets[0] = 0
    rotamer_offsets[1:] = index

    start = 0
    for chunk in chunks:
        end = start + len(chunk)
        _process_chunk(chunk, lib.rotaconformers, rotamer_offsets, rotvec_dofs[start:end])
        conformers[start:end] = chunk.conformers
        start = end
    if start != nposes:
        raise ValueError(f"Expected {nposes} poses, read {start}")
    return rotvec_dofs, conformers


def save_converted_poses(prefix: str | Path, rotvec_dofs: np.ndarray, conformers: np.ndarray) -> None:
    np.save(f"{prefix}.rotvec.npy", rotvec_dofs)
    np.save(f"{prefix}.conformers.npy", conformers)


def convert_arc_dir(
    pose_dir: Path,
    pose_range: tuple[int, int] | None,
    sequence: str,
    excluded_pdb_codes: list[str] | None = None,
    pose_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rotvec_dofs, conformers).

    rotvec_dofs : (N, 6) float64 — (v0, v1, v2, tx, ty, tz)
      tx/ty/tz are world-frame translations in Angstrom
    conformers  : (N,) int32 — 0-based conformer index into the library

    ``pose_indices`` (0-based, global) selects scattered poses instead of a range; the
    output rows follow the requested order.
    """
    from poses import PoseReader, select_pose_indices

    if pose_indices is not None and pose_range is not None:
        raise ValueError("pose_indices and pose_range are mutually exclusive")
    lib = _load_library(sequence, excluded_pdb_codes)

    if pose_indices is not None:
        chunk = select_pose_indices(pose_dir, pose_indices)
        nposes = len(chunk)
        chunks = (chunk,)
    else:
        reader = PoseReader(pose_dir, pose_range=pose_range, rows_per_chunk=250_000)
        nposes = reader.selected_poses
        chunks = reader.iter_chunks()

    return convert_pose_chunks(chunks, nposes, lib)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose-dir", required=True, type=_existing_dir,
                    help="Directory containing poses-*.arc[.zst] files")
    ap.add_argument("--pose-range", nargs=2, metavar=("START", "END"),
                    type=_positive_int,
                    help="1-based end-inclusive global pose range (default: all poses)")
    ap.add_argument("--pose-indices", metavar="NPY",
                    help="NPY array of 0-based global pose indices (instead of --pose-range)")
    ap.add_argument("--sequence", required=True, type=_dinucleotide_sequence,
                    help="Dinucleotide sequence (e.g. GU)")
    ap.add_argument("--output-prefix", required=True,
                    help="Output prefix (no extension)")
    ap.add_argument("--pdb-exclude", action="append", default=[],
                    help="PDB code to exclude from the conformer library (repeatable)")
    args = ap.parse_args()

    pose_range = None
    if args.pose_range is not None:
        start, end = args.pose_range
        if start > end:
            ap.error("--pose-range START must be <= END")
        pose_range = (start, end)
    pose_indices = None
    if args.pose_indices is not None:
        if pose_range is not None:
            ap.error("--pose-indices and --pose-range are mutually exclusive")
        pose_indices = np.load(args.pose_indices, allow_pickle=False)

    rotvec_dofs, conformers = convert_arc_dir(
        Path(args.pose_dir),
        pose_range,
        args.sequence,
        args.pdb_exclude,
        pose_indices,
    )

    prefix = args.output_prefix
    save_converted_poses(prefix, rotvec_dofs, conformers)
    print(
        f"Wrote {prefix}.rotvec.npy ({rotvec_dofs.shape}) "
        f"and {prefix}.conformers.npy ({conformers.shape})"
    )


if __name__ == "__main__":
    main()
