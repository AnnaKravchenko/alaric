# Grow Parallelism

Status: implemented on 2026-12-01. The trace-block default is provisional until the
cluster-node benchmark (`grow-node-bench`) reports back.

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
- **Fork pool (`--nprocs`).** It defaults to the CPU allocation (`default_nprocs()`).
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

None of these change the result. Outputs, including provenance, are bit-identical to the
previous code on four real-pool cases: frag7- and frag4-type grows, a 3-process run and a
`--pose-range` run. The tests in `tests/test_grow_parallel.py` check block sizes, pool vs
single process, and chunk partitions.

## Measurements so far (laptop, frag7-anchor-grown setup, 200-800 target conformers)

| | before | after |
|---|---|---|
| peak memory, 1 process | 6.2 GB RSS | 1.4 GB PSS (1.2 GB anonymous) |
| 4 processes | n/a (default 1) | 1.35 GB PSS in total |
| kernel speedup, 8 processes, 2 MiB blocks | | 7.0x |
| kernel speedup, 8 processes, 32 MiB blocks | | 4.9x |

The remaining peak is the cRMSD matrix during the pivot (0.78 GB for AAA).

## Open

- Tune `DEFAULT_TRACE_BLOCK_MB` and confirm node scaling with the cluster benchmark.
- anchor-refe shares the kernel and the memory-mapped library, but its `--nprocs` still
  defaults to 1.
- The trace prefilter `rc_sd < total_overlap_sd` has no tolerance band. It predates this
  work. A pair whose trace SD rounds to just above the threshold can be dropped before
  the exact recheck, even when its exact SD would pass.
