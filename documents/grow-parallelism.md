# Grow Parallelism

Status: implemented on 2026-12-01. The trace-block default (2 MiB) was set from the
cluster-node benchmark (`grow-node-bench`), which also found the determinism problem
described below, fixed the same day.

This replaces the earlier findings ("Grow Parallelism: Why It Runs Single-Core"), which
explained the old `--nprocs 1` default. Sjoerd revoked that default on 2026-12-01.

## How the kernel groups work

`_pooled_trace_grow` works one **target** conformer at a time. It stacks the pool
rotamers of every source conformer within the cRMSD cutoff of that target (R_src rows).
It then evaluates their trace SD against all of the target's rotamers (R_tgt columns)
with one `(R_src x 9) @ (9 x R_tgt)` product, followed by elementwise passes.

That fixes what each side of the fragment library is needed for:

- **Source side:** only the pool's own (conformer, rotamer) pairs. On the 1cvj pools
  that is 89k-203k rotamers of 214M, about 0.1%.
- **Target side:** each target conformer's rotamers as one whole contiguous slice (~21.7k
  rotamers, ~260 KB). Over a whole job that is 69-83% of the library.

So the grouping that shrinks the large part of the library is by target conformer.
Grouping by source conformer does not shrink it: each source conformer feeds a median of
8-9 targets (up to 720), so any useful batch of sources reaches most of the targets.

## What runs where

- **Memory-mapped library.** grow and anchor-refe call
  `LibraryFactory.load_rotaconformers(mmap=True)`. The primary and extension rotamer
  files are mapped read-only and joined without copying by `SegmentedRotamers`. A process
  reads only the pages it uses. Those pages are shared by every process on the node (fork
  workers and separate chunk jobs alike), and the kernel can reclaim them. The
  non-mmap path, used by other actions, now copies the two files into one preallocated
  array instead of concatenating, which halves its peak.
- **Fork pool (`--nprocs`).** It defaults to the CPU allocation (`default_nprocs()`), in
  grow and in anchor-refe, which shares the kernel.
  Workers inherit everything loaded before the fork. They claim target conformers one at
  a time from a shared queue ordered by decreasing estimated work, so the pool stays
  balanced to the end. Each worker gets `--cache-size / nprocs` of the pose cache, so
  that option is now a total.
- **Chunk jobs (`--target-chunk IDX N`).** The `*-chunk/grow.sh` templates now split
  target conformers into contiguous ranges balanced by estimated work (R_src x R_tgt per
  target), instead of `--pose-range`. Organized pools are bucketed by space, so a pose
  range spans thousands of source conformers: each pose-range chunk still needed 58-79% of
  the target library.
- **Blocked trace scores (`--trace-block-mb`).** The R_src x R_tgt score matrix is
  evaluated in row blocks of at most this size, in reused buffers, with in-place passes.
  This bounds per-worker memory however large the pool. Before, the largest single-target
  matrix was 1.6 GB on frag7-anchor-grown and grew linearly with the pool. Small blocks
  also keep the passes in cache, which is what lets the kernel scale over cores.
- **Smaller fixes.** The float64 cRMSD matrix is freed right after the pivot, and the
  pivot reads it in blocks of source conformers rather than copying most of it. Source
  caches convert only the rotamers the pool uses to matrices, instead of all ~20k per
  conformer.

None of these is meant to change the result. They were bit-identical to the previous
code on four real-pool cases on the laptop: frag7- and frag4-type grows, a 3-process run
and a `--pose-range` run. The cluster benchmark then showed that the block size did
change the result on one node type. See the next section.

## Determinism near the ovRMSD threshold

On the E5-2680 v4 node, the full frag7-anchor-grown run wrote 33,191,831, 33,191,833 or
33,191,835 poses depending on `--trace-block-mb`. The count did not depend on the number
of workers or chunks. Forcing OpenBLAS's Haswell kernel (`OPENBLAS_CORETYPE=Haswell`)
reproduced this on the laptop. The cause had two parts:

- **The trace SD varies with BLAS.** OpenBLAS results change in the last bits with the
  matrix shape and the CPU kernel, and the block size changes the shapes. The float32
  trace SD is off from float64 by up to ~1e-5 A RMSD near the threshold (5,703 pairs,
  p99 6e-6, max 9.7e-6). That is as wide as the 1e-5 A band in which grow recomputed
  exactly. So a pose could fall inside the band in one configuration and outside it in
  another, and be decided by different arithmetic.
- **The "exact" check was neither exact nor fixed.** It ran through
  `einsum(optimize=True)`, which also goes through BLAS. It also added the two grid
  translations in world coordinates (up to ~130 A), where float32 loses ~5e-6 A to
  cancellation.

The fix, at no measurable speed cost:

- `TRACE_RMSD_BOUNDARY_TOLERANCE = 1e-4` A, 10x the trace error. It contains A11's
  `BOUNDARY_RECOMPUTE_TOLERANCE = 1e-5`, which stays as Preparic mirrors it (Sjoerd,
  2026-12-01). The trace prefilter and the rotamer-pair stage now keep pairs within this
  band instead of deciding them, so every pose that close to the threshold reaches the
  exact check.
- The exact check uses order-fixed elementwise float32 (`_rotate_fixed_order`,
  `_sum_of_squares_fixed_order`). It subtracts the grid translations as integers before
  scaling.

After the fix, the full run writes the same 33,192,039 poses (fingerprint
`e85142bdd1d0e175`) with either BLAS kernel and any block size. Compared with the
previous code, 324 poses dropped out and 537 came in, all within 9e-6 A of ovRMSD. Their
float64 RMSDs show the new decisions are right to within 2e-7 A, where the old ones were
off by up to 9e-6 A. `tests/test_grow_parallel.py` perturbs the trace scores by 10x the
old band and checks that no pose changes. The same test fails with the old band.

## Cluster benchmark (2026-12-01, full frag7-anchor-grown, 1.6e11 rotamer pairs)

| | EPYC 9135, 32 cores | E5-2680 v4, 28 cores |
|---|---|---|
| 1 worker, kernel | 438 s (364 M pairs/s) | 1133 s (141 M pairs/s) |
| all cores, 2 MiB blocks | 14.4 s, 30.4x | 45.6 s, 24.9x |
| all cores, 1 MiB blocks | 14.7 s | 43.3 s, 26.2x |
| all cores, 32 MiB blocks | 24.6 s, 17.8x | 71.3 s, 15.9x |
| 4 chunk jobs x N/4 workers | 14.1 s | 42.3 s |
| `--cache-size 2e8` vs 5e7 | no gain | no gain |
| peak PSS, all cores, 2 MiB | 3.5 GB, ~1.5-2.1 GB of it shared fraglib pages | 4.7 GB |
| peak RSS summed over processes | 15-18 GB | 19 GB |

Scaling is near linear on both nodes once blocks stay in cache, so the default is 2 MiB.
Chunk jobs and the fork pool perform alike. RSS summed over processes counts the
shared pages once per worker, about 4x the real use. That only matters on a scheduler
that enforces memory with RSS sums rather than cgroups. Both nodes here use cgroups:
memory.peak over the whole benchmark was 5.9 GB.

## Earlier laptop measurements (frag7-anchor-grown setup, 200-800 target conformers)

| | before | after |
|---|---|---|
| peak memory, 1 process | 6.2 GB RSS | 1.4 GB PSS (1.2 GB anonymous) |
| 4 processes | n/a (default 1) | 1.35 GB PSS in total |
| kernel speedup, 8 processes, 2 MiB blocks | | 7.0x |
| kernel speedup, 8 processes, 32 MiB blocks | | 4.9x |

The remaining peak is the cRMSD matrix during the pivot (0.78 GB for AAA).

## Open

- Results computed before 2026-12-01 can differ from new ones in poses within 1e-5 A of
  ovRMSD. Before the fix they could also differ between `--pose-range` chunkings and
  between CPU types.
- Cross-CPU determinism now rests on elementwise float32 arithmetic and on scipy's
  rotvec-to-matrix conversion. Only the BLAS kernel difference has been tested
  (Haswell vs Prescott kernels on one machine), not two different CPUs.
