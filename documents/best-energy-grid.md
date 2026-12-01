# Best-Possible-Energy Grid for Alaric Translations

Status: 2026-11-30. The *collapse* step was measured on five real anchor-raw pools
and rejected. The *pre-collapse* grid was built as throwaway code and tested per pose,
first on 100,000 random frag7 poses, then on a real 5% frag7 sample (272.9M poses).
After fixing its lower-bound error (section 5.3.1) it never rejected a passing pose.
It is now a prefilter inside the energy-filter action (section 5.8, branch
`lower-bound-filter`). The measurement code lives in
`~/sandbox/claude/best-energy-grid/` (section 6).

This document records the author's scheme, what was checked, what the measurements
said, and the direction the author chose. It is written so that the next agent can
continue without re-deriving any of it.

---

## 1. The author's scheme

The goal is to avoid evaluating the ATTRACT energy of every pose in a gigapose
pool, by precomputing a grid that holds the **best possible ATTRACT energy** of a
pose placed at a given point, and rejecting poses whose best possible energy is
already above the energy-filter threshold.

The scheme, as the author first specified it, is below. Several steps have since
been dropped or corrected:
- Steps 3, 5 and 10 (the collapse) were rejected (section 4).
- Step 2 is no longer needed (section 5.6).
- Step 7's 9-point sampling is not a lower bound (section 5.3).

1. **Lattice.** The grid uses the same lattice as Alaric translations: voxel size
   `sqrt(3)/3 = 0.5774 A` (`GRID_SPACING` in `alaric/convert_poses.py`).

2. **One bucket at a time.** Work on a single `.arc` bucket, i.e. up to 16x16x16
   translation offsets (`bucket_size`, default 16, is a per-file header field).
   Assume a full bucket of about 100M poses; buckets holding a handful of poses are
   excluded from the scheme and keep using the current path.

3. **Covering spheres.** A dinucleotide has about 14 beads of about 10 atom types.
   For bead `i`, let `R_i` be its maximum distance from the fragment origin over
   all conformers in the library. Discretise the sphere of radius `R_i` as a
   lattice kernel `K_i` (a point list, or a 0/1 kernel). The sphere must cover
   every voxel the bead could touch. There is one grid per atom **type** but one
   covering sphere per **bead**, so two beads of the same type share a grid and
   keep separate spheres.

4. **Per-type grids.** For every ligand atom type `Q`, build a grid `G_Q` whose
   value at a voxel is the best possible energy of a single bead of type `Q`
   placed anywhere in that voxel. This is the *pre-collapse* grid.

5. **Collapse onto the bucket.** For bucket offset `p`,
   `LB(p) = sum over beads i of min over v in p+K_i of G_{t_i}(v)`.
   `LB(p)` is a lower bound on the energy of any pose at offset `p`, whatever its
   conformer and rotamer, so if `LB(p)` exceeds the threshold, every pose at that
   offset can be rejected with a single grid lookup.

6. **Plateau distance.** Reduce `plateaudis` from its current 5/10 A to a few
   voxels, so that the steep part of the potential is handled by the exact
   neighbour-list term rather than by grid interpolation.

7. **`G_Q` = best nb-list energy + best potential-grid energy.**
   For the potential part, linear interpolation is not trusted at this range; take
   the lowest of a small kernel instead. The author's refinement: evaluate the
   potential at the voxel centre plus the 8 points at `+/- 0.25` voxel
   (`+/- 0.144 A`) in each axis, and take the lowest of those 9, accepting that
   minima falling strictly between the sample points are missed.
   **This turned out to be the one real lower-bound error; see section 5.3.**

8. **nb-list part.** For every (protein type, RNA type) pair, precompute the nb
   interaction on a fine lattice spanning `+/- plateaudis`, at 1/10 of a
   translation voxel, i.e. 80x80x80 (originally proposed as 1/30 of a voxel and
   180^3; reduced to 1/10 to bound storage). Because this is a *best possible*
   energy and the correction is monotone in distance, add a soft core of one
   fine-lattice-voxel diagonal to account for the discretisation of *both* atoms,
   and evaluate at the fine voxel centre.
   Following standard ATTRACT practice, the nb term is `E(d) - E(plateaudis)`,
   since `E(plateaudis)` already comes from the potential grid.

9. **Stamping.** Each translation voxel is also cut into 10x10x10 fine voxels. The
   neighbour list is traversed, and for each receptor atom the correct part of its
   precomputed lattice is copied-and-added onto the 10x10x10 grid. The lowest value
   of the 10x10x10 grid is the nb contribution; the potential contribution is added
   and the sum stored.
   Optionally, the 10 best of the 1000 points are refined on a 5x finer lattice
   (`0.577/50 A`, about `0.0115 A`) by searching the 8x8x8 points around the
   identified minimum.

10. **Extent.** The translation voxels to compute are the bucket's 16x16x16,
    convolved with the collapse radius.

**Why the stamping works.** Both the receptor atom and the candidate bead position
are snapped to the same fine lattice, so every offset is integral and a stamp is a
pure array slice-and-add. The snapping error is at most half a fine diagonal on
each side, hence at most one full diagonal in total, which is exactly what the soft
core adds. Every pair term is non-negative and monotone below `plateaudis`, so
summing per-pair lower bounds yields a lower bound. This was confirmed by brute
force (section 5.2).

---

## 2. Verified force-field facts

Everything here was computed directly from
`attract-jax/attract-original/attract.par` (`potshape 8`, 98 types) and
cross-checked against the repository's own `lj.py` / `lj.h`.

**Functional form.** `nonbon8`, an 8-6 potential:

```
rc = abc * rbc**8 ,  ac = abc * rbc**6
vlj  = rc/r**8 - ac/r**6
emin = -27/256 * abc          (well depth)
rmin = rbc * sqrt(4/3)        (well position)
E    = vlj + (ivor-1)*emin    if r**2 <  4/3*rbc**2
     = ivor * vlj             otherwise
```

`ivor` (= `ipon`) is `+1` or `-1` in the `.npz`, not `0/1` as the stale docstrings
in `lj.h` and `params.py` claim. Attractive pairs (`+1`) are the plain 8-6 curve.
Repulsive pairs (`-1`) are mirrored about `rmin`, hence always `>= 0` with no well.
There is no cap or switching. `attract.par` is `rbc`, `abc`, `ipon` in that order
(as in `convert-attract-par.py`), and all three matrices are symmetric, so the
receptor/ligand index order does not matter.

**Electrostatics is off.** The RNA bead types 32-48 carry no charge in
`alaric/reduce.dat`, and Alaric drops the protein charges too: `util/reduce-npy.py`
parses them but saves only coordinates and atom types, and
`alaric/energy_filter_action.py` passes neither `--receptor-charges` nor
`--ligand-charges`, so minfor uses zeros. **All energies in this document are
van der Waals only.**

**Type 99** is a dummy bead (backbone CA/C) with no interactions, filtered out of
both receptor and ligand.

**Distance cutoffs in minfor.** The potential grid uses a 50 A cutoff
(`_POTENTIAL_CUTOFF` in `attract-jax/util/grid_generator.py`), and the gridless
pass (`--no-grid`, `compiled_gridless.py`) evaluates all pairs. A best-energy grid
must therefore use no cutoff either (section 5.3, E2).

**The energy filter scores, it does not minimise.** `alaric/energy_filter_action.py`
calls minfor with `--filter --score-mode bulk`. A lower bound on the energy at the
pose's own position is therefore the right quantity.

**`plateaudis` / `neighbourdis`.** At grid generation every pair is evaluated as
`E(max(d, plateaudis))`, so the grid holds a flat plateau below that distance. At
runtime the compiled kernel adds `E(d) - E(plateaudis)` for every neighbour-list
pair with `d <= plateaudis` and skips the rest, so grid + correction is exact.
Lowering `plateaudis` changes cost, not energy. The neighbour-list radius is
`max(neighbourdis, plateaudis + 2*sqrt(3)*gridspacing)` with `gridspacing = 0.9`.
Alaric's cascade currently passes 5/7 then 10/12
(`DEFAULT_SCORE_FILTER` in `alaric/energy_filter.py`).

### 2.1 How small `plateaudis` can be

Over the 527 protein x RNA pairs (protein types 1-31, RNA types 32-48; DNA-only
49-52 excluded):

| `plateaudis` | Result |
|---|---|
| 5 voxels (2.887 A) | **fails**: 86 pairs have a minimum below -0.1 kcal/mol, worst -2.06 |
| 6 voxels (3.464 A) | **fails**: 185 pairs below -0.1, worst -2.11 |
| 4 voxels (2.309 A) | **works**: every pair is monotone decreasing on (0, 2.309]; first minimum at 2.3556 A (types 30-45), margin 0.046 A |
| 3 voxels (1.732 A) | works with room to spare: every pair is `>= +1.02` kcal/mol, median +714 |

The 4-voxel row was re-verified independently on a dense distance grid.

The property that matters is **monotonicity**, not positivity: the soft core is
valid because the energy never rises with distance in this range. That is what
allows 4 voxels, where 16 pairs already have a negative `E(plateaudis)` (down to
-1.92). `plateaudis = 4 voxels = 2.3094 A` is therefore the chosen value, and the
fine lattice is `+/- 40` fine units, i.e. `81^3` for a symmetric range (the corners
beyond 2.309 A are zero either way).

Note the attractive wells sit at 2.36-7.4 A (median 3.9 A), which is why 5 and 6
voxels fail: they reach into the wells of the compact polar protein beads against
the RNA base beads. The same fact means that **the potential part keeps each
pair's steep repulsive wall from 2.31 A out to the well**, which is what breaks the
9-point sampling (section 5.3).

### 2.2 Cost of the discretisation choices

**Soft core (0.1 A at 1/10 voxel).** It behaves like shrinking `plateaudis` by
0.1 A: inside that shell the correction reads as 0. Measured, where the true
correction is 1 / 5 / 20 kcal/mol, the table gives it as roughly 0. This is mild in
practice, because the position that minimises the total has a correction near 0
anyway; it matters only for voxels buried in the receptor, where the bound is large
and positive regardless.

**Missed minima between potential samples.** Rise above the true well bottom when
the sampling misses it by the given distance, measured on single pairs:

| Sampling gap | Max rise inward | Median inward | Max rise outward | Median outward |
|---|---|---|---|---|
| 0.25 A (the 9-point scheme) | 0.99 | 0.07 | 0.31 | 0.035 |
| 0.5 A (3x3x3 lattice points) | 8.34 | 0.44 | 0.77 | 0.10 |

(kcal/mol).

**Warning: this table understates the error badly.** It was measured at the
well bottom of single pairs, where the curve is flat. On the real grid the misses
happen on the repulsive wall between 2.31 A and the well, where they reach several
kcal/mol per bead for good poses and hundreds of kcal/mol for poor ones. See
section 5.3, E1.

### 2.3 Corrections to the scheme

- **Collapse radius needs `+0.25 A`** (moot now that the collapse is dropped). The
  best energy a bead can reach may lie on the surface of its reach, with the
  potential still falling outward. If that point is in the outer part of an edge
  voxel of `K_i`, every sample in that voxel lies further in, i.e. uphill, and the
  next voxel out is not in `K_i`; the bound then comes out too high by slope x
  0.25 A. Building `K_i` from `R_i + 0.25 A` fixes it.

- **The refinement must be capped to stay a bound.** Refining only the 10 best of
  the 1000 fine points raises the value there, so the result is only a valid lower
  bound if it is capped by the best *non-refined* point:
  `LB = min(refined values, 11th-best coarse value)`. Since the 10 best coarse
  points are usually neighbours in one basin, the 11th is barely higher and the gain
  is small; refining a whole basin would be needed to gain much. The refinement was
  not implemented.

- **Suggested simplification (not agreed).** Rather than minimising nb and
  potential separately and adding the two minima, which are attained at different
  positions within the voxel, interpolate the potential field onto the same 1000
  fine points and take a single minimum of the sum. That is tighter, but on its own
  it is still not a lower bound (section 5.3, E1).

---

## 3. Pool statistics (what the real data looks like)

From `alaric-stat-poses` on the five anchor-raw pools in
`~/shared/alaric-1cvj/gaussian-unfixed` (sigils resolved from each action's
`alaric.yaml`; all are AA dinucleotides, `bucket_size = 16`):

| Fragment | Protein | Sigil | Poses | Files | Buckets | Occupied voxels | Poses/voxel | Threshold |
|---|---|---|---|---|---|---|---|---|
| frag2 | range-3 | 84abaf3846 | 1.453e10 | 173 | 36 | 43,178 | 336k | -20.57 |
| frag3 | range-3 | 01fc3a8010 | 1.453e10 | 170 | 33 | 36,571 | 397k | -15.68 |
| frag6 | range-2 | b313e6e977 | 5.499e9 | 76 | 28 | 31,688 | 174k | -21.46 |
| frag7 | range-2 | 582a52ce39 | 5.457e9 | 82 | 33 | 37,868 | 144k | -15.99 |
| frag8 | range-2 | 307ba117bc | 5.458e9 | 75 | 27 | 31,775 | 172k | -20.86 |

Thresholds are from `~/shared/alaric-1cvj/DATA/energy-thresholds.json`.
`sequence: auto` and `exclude: auto` resolve to AA (`DATA/constraints.json`) and
1cvj (`DATA/pdbcode.txt`). The five most populated buckets hold 76-83% of each
run's poses.

Three facts worth carrying forward:

- **The leverage is enormous.** 14.5 billion poses occupy only 43,178 translation
  voxels, i.e. about 336,000 poses per voxel. The whole occupied region is about 43
  voxels (25 A) across. Any per-voxel quantity is therefore absurdly cheap relative
  to scoring the poses. This is what makes the grid idea attractive in the first
  place.
- **Pose counts are very unevenly spread.** About half the occupied voxels hold 98%
  of the poses; the top 12% of voxels hold over half. Pruning has to hit the
  high-count voxels to matter, so always report **pose-weighted** fractions, never
  voxel fractions.
- **`.arc` files are not buckets.** `organize` writes one file per bucket but splits
  a bucket whenever a file reaches 100M poses (`--max-poses-per-file`), so a large
  bucket spans many consecutive files (up to 44 here) and a small bucket is one tiny
  file. Pose chunks are contiguous in global pose order but routinely span 9-27
  files, so "one chunk = one bucket" does **not** hold today. With per-pose lookups
  this no longer matters: one grid covers a whole run (section 5.6).

---

## 4. The collapse step: measured and rejected

### 4.1 Method

For each pool, the *ideal* version of the bound was computed: exact pair energies,
no discretisation loss of any kind, so the real scheme can only be worse.

- Receptor: the `-aa` protein variant, as `alaric/middle/resolve.py` uses for
  ATTRACT scoring (`all_atom = action not in {"anchor", "anchor-test"}`), reduced
  with `alaric/parse_pdb.py` + `util/reduce-npy.py`; 403 beads of which 255 are
  non-dummy for range-2, 395/252 for range-3.
  Note the plain `range-3.pdb` cannot be reduced at all (an ASP at residue index 10
  is missing OD1/OD2), which is consistent with scoring using the `-aa` file.
- Ligand: `util/get-reduced-library.py AA -x 1cvj`, giving 9869 conformers x 14
  beads, types 32-38, each type exactly twice. `R_i` ranges 4.93 to 10.88 A, so
  `R_i + 0.25` is 5.18-11.13 A, i.e. 9 to 20 voxels; the balls `K_i` hold 3,000 to
  30,000 voxels each.
- Field: `F_Q(v) = sum over receptor beads j of E(type_j, Q, |v - x_j|)` with a 12 A
  cutoff, on a lattice covering the occupied voxels padded by `max R_i`.
- 1200 occupied voxels per pool were sampled **with probability proportional to
  their pose count**, so the reported fractions are pose-weighted, and
  `LB(p) = sum_i min over ball_i of F_{t_i}` computed exactly for each.

`F_Q` is the energy at the voxel *centre*, not the best-in-voxel `G_Q`. That makes
the test conservative: `G_Q <= F_Q`, so any real bound is at or below the one
measured here. The 12 A cutoff leaves out an attractive tail of 0.03-0.13
kcal/mol per bead (median; worst 0.21). That is far too small to change this
result, but it must not be copied into the real grid (section 5.3, E2).

### 4.2 Result

| Fragment | LB median | LB max | Prunable at threshold | Prunable at -30 |
|---|---|---|---|---|
| frag2 | -76.1 | -34.8 | 0.00% | 0.00% |
| frag3 | -75.8 | -40.9 | 0.00% | 0.00% |
| frag6 | -79.4 | -49.3 | 0.00% | 0.00% |
| frag7 | -77.6 | -37.6 | 0.00% | 0.00% |
| frag8 | -78.0 | -39.6 | 0.00% | 0.00% |

(kcal/mol). Not one voxel of 6000 sampled is prunable, and not even at -30, which is
10 kcal/mol more permissive than any real threshold.

An earlier, smaller probe on the 1cvj TEST data (bucket centred on the reference
RNA, thresholds -7.2 to -23.2) gave the same picture: median -56.6, and 0-5%
prunable only at the most permissive threshold.

### 4.3 Why, and why "full voxels" cannot rescue it

The hypothesis under test was that the scheme works if many translation voxels are
"full", i.e. have poor energy whatever the atom type, which would shrink the free
region each bead can choose from. Measured as the fraction of a bead's ball whose
single-bead energy is positive:

- median fullness is 0.49 to 0.55, range 0.03 to 0.90, i.e. roughly **half of each
  ball is open** — the anchor region sits on the protein surface, so each ball
  straddles protein and solvent.
- fullness does not help. Correlation between fullness and `LB` is **negative**
  (-0.04 to -0.40), and even for the fullest 1% of samples (0.87-0.90 full) the best
  bound is only -52 to -69.

The reason is structural: a ball of 30,000 voxels that is 90% full still leaves
3,000 free voxels, and each bead needs exactly one. Worse, the free remainder is
precisely the pocket and surface region where the favourable energies live, so more
nearby protein means *deeper* pockets available to every bead at once. For the bound
to reach -21 the free fraction would have to fall to a few voxels per ball, which
describes a bead buried in the core, not a bead at an interface.

**Conclusion.** The weakness is the collapse itself: `sum_i min over K_i` lets 14
rigidly-connected beads each occupy the best pocket simultaneously, which no real
fragment can do. It is not a discretisation problem and no choice of pool, bucket or
threshold fixes it.

### 4.4 Fullness of the real pre-collapse grid

The real `G_Q` was built afterwards (section 5.2) and histogrammed. For each run,
the region was the extent of its five most populated buckets: every voxel within
`Rmax + half a voxel diagonal` of the bucket's translation box, `Rmax = 10.88 A`,
116,432 voxels per bucket. The five buckets were pooled with weights proportional
to their pose counts. "Combined" below is the mean over the 7 bead types. "Full"
uses a liberal definition, `> +10 kcal/mol`.

Combined `G` (fraction of voxels):

| Run | < -4 | -4..-2 | -2..-1 | -1..0 | 0..10 | 10..100 | >= 100 |
|---|---|---|---|---|---|---|---|
| frag2 (range-3) | .005 | .024 | .042 | .744 | .057 | .061 | .068 |
| frag6 (range-2) | .006 | .029 | .054 | .697 | .057 | .074 | .084 |
| frag7 (range-2) | .008 | .039 | .073 | .597 | .073 | .099 | .112 |

frag3 is within 0.0001 per bin of frag2, and frag8 likewise of frag7, because each
pair shares the protein and the top buckets. The lowest single-bead `G` is about
-9 kcal/mol (frag7 region, per type 32..38: -3.77, -6.03, -3.40, -9.24, -8.29,
-6.86, -8.52).

**Why so few voxels are full.**
- **Geometry:** the reachable region (about 35 A across) is as large as the whole
  protein (range-2: 255 non-dummy beads, 33x22x27 A). Only 17-25% of it lies inside
  the protein's convex hull, and 64% of its voxels have fewer than 5 receptor beads
  within 8 A.
- **Force field and coarse-graining:** even inside the protein, a point 2.5 A or
  more from its nearest bead has a favourable exact energy for at least one bead
  type. Some RNA types have wells as close as 2.3-2.8 A, about 0.5 kcal/mol deep,
  and the reduced beads are about 3.4 A apart.

range-2 (frag6/7/8 extents, unweighted). "minG" is the lowest `G` over the 7 types,
i.e. full whatever the bead type. Old = the 0.577 A grid, half = a 0.289 A test
grid (see below):

| Beads within 8 A | Share | minG > 10 (old / half) | minG > 0 (old / half) |
|---|---|---|---|
| < 5 | 64% | 0 / 0 | 0 / 0 |
| 10-15 | 6% | .03 / .03 | .07 / .08 |
| 20-25 | 4% | .20 / .26 | .38 / .43 |
| >= 30 (interior) | 11% | .41 / .52 | .63 / .72 |

| Nearest bead | Share | Median minG (old / half) | Median min of F, voxel-centre energy |
|---|---|---|---|
| < 1.5 A | 5.5% | +59 / +173 | +839 |
| 1.5-2 A | 5.0% | +3.8 / +11 | +41 |
| 2-2.5 A | 4.8% | -0.01 / +1.1 | +4.0 |
| 2.5-3 A | 4.0% | -2.0 / -1.6 | -1.2 |
| >= 5 A | 69% | -0.05 / -0.05 | -0.04 |

range-3 gives the same picture.

**Voxel size cannot fix it.** A grid at half the voxel size (0.289 A, 5x5x5 fine
voxels each) was built and validated, then dropped. The ceiling is the
voxel-centre energy `F`, which is what an infinitely fine grid would give. Fraction
of voxels full for every type (pooled, weighted):

| Run | minG > 10: old / half / F limit | minG > 0: old / half / F limit |
|---|---|---|
| frag2, frag3 | .066 / .085 / .108 | .110 / .125 / .143 |
| frag6 | .082 / .104 / .131 | .134 / .153 / .174 |
| frag7, frag8 | .109 / .139 / .176 | .178 / .205 / .233 |

**Conclusion (author).** With 5-10% of voxels full, and on a liberal definition of
full, a collapse onto one voxel can never work. The half-voxel grid is dropped.

---

## 5. The chosen direction: per-pose lookups with early abort

### 5.1 Decision

Use the pre-collapse grid at the original voxel size directly, with up to 14
lookups per pose, one per bead. Abort a pose early as soon as the partial sum plus
the best possible energy of the remaining beads exceeds the threshold (section
5.5). The covering spheres, the collapse and the per-bucket restriction (sections
1.2, 1.3, 1.5, 1.10) are dropped.

For a pose with conformer `c`, rotation `R` and translation `t = GS * k` (`k`
integer), bead `i` sits at `R x_{c,i} + t`. Its voxel is
`round((R x_{c,i} + t) / GS) = round(R x_{c,i} / GS) + k`, exactly, because `t` is
on the lattice. The pose's bound is `LB = sum_i G_{type_i}(voxel_i)`. The rotation
convention is the pipeline's: `convert_poses._rotvecs_for` gives the rotvec, minfor
`--input-world-centered` applies `R x + t`, and `R` is the standard Rodrigues matrix
(`minfor.rotvec2rotmat_np`). This was validated against attract-jax to 3e-5 kcal/mol
(section 5.4).

### 5.2 The grid as built

The code is in `~/sandbox/claude/best-energy-grid/precollapse/` (`compute.py`,
`common.py`). Definitions:
- `GS = sqrt(3)/3`, `pd = 4*GS = 2.3094 A`, `fs = GS/10`; the fine diagonal is
  exactly 0.1 A.
- Translation voxel `v` covers `GS*v +/- GS/2`.
- Fine voxel `u` is centred at `fs*(u - 4.5)`; voxel `v` holds fine voxels
  `u = 10v + k`, `k` in `{0..9}^3`.
- A receptor bead `a` snaps to fine index `s_a = round(a/fs + 4.5)`.

The parts of the grid:
- **nb part (rigorous).** The stamp table is `T_pq[D] = c_pq(|D|*fs + 0.1)` for `D`
  in `[-40,40]^3`, with `c_pq(d) = E(d) - E(pd)` for `d < pd` and 0 beyond.
  Evaluating at `|D|*fs + 0.1` pushes the distance *outward* by the soft core, which
  is the correct direction because `c` is non-increasing. Then
  `N_Q(v) = min over the 1000 fine voxels of sum_a T[u - s_a]`. Stamping runs in
  x-slabs in float64; `N` is rounded toward -inf when stored as float32.
- **Potential part.** `P_Q(x) = sum over all receptor beads of E(max(|x-a|, pd))`,
  with no cutoff. It is sampled at the 9 points of section 1.7, and
  `P_Q(v)` = the lowest of them. **This sampling is not a bound** (section 5.3, E1).
- `G_Q = N_Q + P_Q`. For comparison, `F_Q` = the exact energy at the voxel centre.

Cost: about 10 s per protein for about 0.5M voxels x 7 types on a laptop. A whole
run is cheap: frag7's full occupied region plus bead reach is an 86x82x86 box
(606,472 voxels), 17 MB for `G` in float32 over 7 types.

Validation (`validate.py`, and the same checks for the half-voxel grid):
- `G <= F` holds exactly at every voxel.
- `N >= 0` everywhere.
- Brute force with 3000 random points per voxel: the exact nb correction is never
  below `N` (0 violations; smallest margin 0.009 kcal/mol).
- A grid rebuilt over a different region is bit-identical on the overlap.

### 5.3 Lower-bound errors, and how to fix them

The per-pose filter is only safe if `LB` never exceeds the energy of the pose.
These are the ways the current construction can break that, in order of
importance.

**E1. The 9-point potential sampling is not a lower bound. It must be fixed.**
- **Cause.** Because `pd = 2.31 A` is below every well (2.36-7.4 A), the potential
  part still contains each pair's repulsive wall between 2.31 A and the well, which
  is steep (hundreds of kcal/mol per A near 2.3 A). The 9 sample points sit at
  +/-0.25 voxel, so a voxel corner can be 0.25 A from the nearest sample. On the
  wall the true minimum over the voxel is at the corner furthest from the protein,
  which the sampling misses.
- **Size**, from three independent measurements:
  - *Potential part alone*, against brute force with random points: the sampled
    value is above the true minimum in nearly every voxel. The median miss is about
    1 kcal/mol near contacts and 0.005 in open space; the worst is 3029.
  - *G against the true best energy in the voxel*, from 3000 random points plus the
    27 corner, edge and face points (`check_overshoot.py`). The overshoot `G` minus
    true minimum, per bead, by the voxel's true minimum:

    Voxels with no stamped atom (N = 0), ranges over range-2 and range-3:

    | True minimum in voxel | Median overshoot | Worst overshoot |
    |---|---|---|
    | -10..-2 | 0.23-0.26 | 2.7 |
    | -2..0 | ~0 | 4.2 |
    | 0..2 | 0.1-0.4 | 11.5 |
    | 2..10 | 3.9-4.9 | 13.0 |
    | >= 100 | 115-128 | 1355 |

    - Over all N = 0 voxels, `G` is too high in 51-64% of them: median
      0.001-0.004, 99th percentile 81-93.
    - In contact voxels (N > 0, G < 10), `G` is too high in 11%, by at most 6.1.
      Most contact voxels are the other way round: `G` sits about 2.5 below the true
      minimum there, because the soft core and the voxel width make it loose.
    - The worst errors are just outside the 2.31 A plateau, where no atom is stamped
      but the wall is steepest.
  - *Per pose, on frag7* (section 5.4): 539 of 100,000 poses (0.54%) have `LB`
    above their score. That includes 106 of the 8665 poses scoring below 0 (1.2%),
    worst by 6.9 kcal/mol. Every one of them was traced to beads whose `G` exceeds
    the exact energy at the bead's actual position: 1256 beads, 247 of them by more
    than 10, the worst by 1088. No passing pose was wrongly rejected, but there
    were only 27 of them and the closest cleared the threshold by just 0.98 kcal/mol.
- **Fix (recommended), a per-atom interval bound.** For receptor bead `a` and voxel
  box `B_v`, let `dmin` and `dmax` be the nearest and farthest distances from `a`
  to `B_v` (`dmin = 0` if `a` is inside). Let `f_a(d) = E(max(d, pd))`. `f_a` is
  unimodal: flat below `pd`, non-increasing to `rmin`, non-decreasing after; for
  repulsive pairs, non-increasing throughout. Every distance in `[dmin, dmax]` is
  attained in the box, so
  `min over B_v of f_a = min(f_a(dmin), f_a(dmax), emin if attractive and max(dmin,pd) <= rmin <= dmax)`.
  `P_lb(v) = sum_a` of those minima is a rigorous lower bound. It costs about the
  same as `F`: all atoms, a few seconds per protein. Its slack is that each atom
  picks its own best point in a 0.58 A voxel, a voxel-scale collapse. **Measure
  that slack** on the same frag7 poses before adopting it: compare the score
  minus `LB` for scores between T and 0 (median 0.81 now) and the number of
  wrongly rejected poses.
- **Fallback if the interval bound is too loose.** Sample `P` at the 1000 fine-voxel
  centres (the section 2.3 simplification), and subtract a per-fine-voxel slope
  bound: `sum_a max|f_a'|` over that fine voxel's distance range, times its
  half-diagonal of 0.05 A. That is rigorous and tighter, at more cost. Sampling
  finer *without* a slope bound only shrinks the error (about 5x); it does not
  remove it.
- **Alternative.** Move each pair's wall into the rigorous stamped part, using a
  per-pair plateau at `rmin` instead of a shared 2.31 A. This is the cleanest
  idea, but tables reaching 7.4 A at 1/10 voxel would be 257^3 per pair, so it
  would need a coarser lattice for the outer part.

**E2. Cutoff.** A cutoff makes the energies too high, which is the unsafe direction
for a lower bound. A 12 A cutoff costs 0.03-0.13 kcal/mol per bead (median;
worst 0.21), i.e. 0.5-1.5 per pose. The grid must sum over all receptor beads
(minfor uses 50 A or none). The precollapse code does this; the old collapse
scripts did not.

**E3. Float32 storage.** `N` is already rounded toward -inf. `G = N + P` is rounded
to nearest, so it can be up to 1 ulp high. Round it toward -inf too, or absorb it in
the margin of E5.

**E4. Early abort uses the floor of the remaining beads.** That floor must itself be
a lower bound. The minimum of `G_Q` over the region the pose can reach is safe:
the whole run, or, tighter, the pose's bucket extent. The floor inherits any E1
error, so fix E1 first.

**E5. Reference energy and margin.** The bound is against the exact (gridless)
energy. minfor's 10/12 grid scores differ from it by -0.031 to +0.125 kcal/mol
(at most 0.03 below 1000 kcal/mol; the 0.125 is float32 quantisation of huge
energies). Following the usual Alaric practice for rounding mismatches, reject only
when `LB > T + margin`, with the margin covering E3 and E5. A margin is not a
substitute for fixing E1.

#### 5.3.1 Implementation (2026-11-30)

The interval bound recommended above was implemented first (`lb_interval.py`,
`frag7_poses/p4_*.py`). It is rigorous but too loose: on the frag7 near-misses
(T <= score < 0) it rejects 91.4% instead of 98.7%, with a median gap of 2.55
instead of 0.81. A tighter bound at the same cell size barely helped, which
located the slack: it is the size of the bead's cell, not the bound.

**The construction now used** (`precollapse/lb_subbox.py`,
`frag7_poses/p6_build_rigorous.py`):
- **No plateau, no stamping, no soft core.** Each pair energy `E_a(d)` is unimodal
  in `d`: decreasing up to `rmin`, increasing beyond, and decreasing throughout for
  repulsive pairs. So over any box `b` its minimum is
  `min(E_a(dmin), E_a(dmax), emin if attractive and dmin <= rmin <= dmax)`, with
  `dmin` and `dmax` the nearest and farthest distances from atom `a` to `b`.
- **Joint minimum over sub-boxes.** A cell is cut into `K^3` sub-boxes, and
  `G(cell) = min over sub-boxes of sum_a (per-atom box minimum)`.
  - Atoms more than 6 A from the whole cell use their cell-level minimum, which is
    no higher than their minimum over any sub-box.
  - All receptor beads are included, with no cutoff (E2).
  - Distances below 1e-3 A are raised to 1e-3. That can only lower `E(dmin)`, so
    the bound stays rigorous.
- **Bead cells of GS/3 = 0.19 A instead of GS.** The lookup stays exact integer
  arithmetic: bead cell = `round(R x / (GS/3)) + 3k` for translation `GS*k`.
  - The cells are those whose centres lie in a needed translation voxel: 7.56M for
    frag7, `K = 4`.
  - The box is 246 x 234 x 246 cells, 460 MB in float32 over 7 types.
  - The build takes 3 minutes on 14 cores; GS cells (`K = 10`) take 1 minute.
- **E3:** `G` is summed in float64 and rounded toward -inf into float32.
- **E4:** the per-type floor is the minimum of `G` over the whole grid, stored as
  `floor` in the npz.
- **E5:** the margin is 0.05 kcal/mol. The 10/12-grid scores differ from the exact
  ones by at most 0.034 below 1000 kcal/mol.

**Validation** (`p6_validate.py`):
- **Brute force:** 2000 random points plus the 27 corner, edge and face points per
  cell, over 2200 cells per grid (1500 hit by non-clashing poses, 700 uniform).
  `G` is never above the sampled minimum; the worst is -1e-6 to -3e-5.
- **The 100,000 frag7 poses:** 0 poses have `LB` above their exact score, and 0
  above their 10/12-grid score.

| Score bin | Poses | Old grid (not rigorous): rejected, median gap | GS cells: rejected, median gap | GS/3 cells: rejected, median gap |
|---|---|---|---|---|
| < T | 27 | 0%, 2.3 | 0%, 5.93 | 0%, 2.23 |
| T .. 0 | 8,638 | 98.7%, 0.81 | 93.9%, 2.30 | **98.9%, 0.81** |
| 0 .. 20 | 2,381 | 99.3%, 9.2 | 91.8%, 16.0 | **100%, 7.8** |
| 20 .. 1000 | 10,486 | 99.9%, 135 | 98.5%, 185 | **100%, 97.8** |
| >= 1000 | 78,468 | 100% | 100% | 100% |
| All | 100,000 | 99.83% | 99.10% | **99.88%** |

The smallest gaps between score and `LB` are 0.114 (GS cells) and 0.035 (GS/3
cells), the latter against the exact energy. With GS/3 cells the per-cell bound is
almost exact: the brute-force slack has a median of 0.007 kcal/mol per bead. What
remains of the gap is the bead's freedom within its 0.19 A cell.

### 5.4 Per-pose test on frag7

Code and data are in `~/sandbox/claude/best-energy-grid/precollapse/frag7_poses/`.
- **Poses.** 100,000 translations sampled from frag7's occupied voxels with
  probability proportional to pose count (seed 20261130). Conformers are uniform
  over the 9869, and rotamers uniform over each conformer's 11,742-39,773
  rotamers. The library is loaded with `convert_poses._load_library("AA", ["1cvj"])`.
- **Scoring.** minfor `--score --energy-only --output-npy` with the pipeline's
  inputs; `--score` returns before minimisation. A 1000-pose test was run gridless
  and with a 10/12 grid. Sonnet's own bead coordinates reproduced the gridless
  energies to 2.6e-5 kcal/mol (for |E| < 1000), and the grid scores matched the
  gridless ones to within 0.03 kcal/mol. All 100,000 were then scored with the 10/12
  grid.
- **Grid.** `G` was built over frag7's whole occupied region plus bead reach. No
  bead fell outside it.

Random conformer and rotamer choices clash a lot: 78% of scores are above 1000,
8.7% are below 0, and 27 poses (0.027%) are below T = -15.99. The author notes that
real frag7 poses also fail the threshold in about 99% of cases. The informative
rows are therefore the near-misses, those scoring between T and 0.

| Score range | Poses | Rejected (`LB >= T`) | Median score - LB | 5th / 95th pct | Score - LB < 0 |
|---|---|---|---|---|---|
| < T (passing) | 27 | **0** | 2.3 | min 0.82 | 0 |
| T .. 0 | 8,638 | **98.7%** | 0.81 | 0.17 / 5.6 | 1.2% |
| 0 .. 20 | 2,382 | 99.3% | 9.2 | -0.69 / 21 | 5.8% |
| 20 .. 1000 | 10,485 | 99.9% | 135 | 11 / 668 | 2.7% |
| >= 1000 | 78,468 | 100% | 8.5e4 | — | 0.02% |

Grid values at the 1.4M bead positions: 50% lie between -5 and 0, and 34% are above
10. Per type, the median is +9.2 / +13.6 / +5.4 for types 32 / 33 / 34 (about half
of their hits are above 10). For types 35-38 it is about -0.1 (25-36% above 10).

**Reading.** For poses that do not clash, the per-pose bound is tight: a median gap
of 0.8 kcal/mol over 14 beads. It rejects nearly all failing poses even though few
voxels are full. Tightness, not fullness, is what matters per pose. These numbers
use the current `G`, so the E1 errors make them slightly optimistic. They must be
re-measured after the E1 fix.

### 5.5 Early abort

Beads are looked up one at a time. Pose evaluation stops once
`partial sum + sum over remaining beads of floor(type) > T`, where `floor(type)` is
the minimum of `G_type` over the region (frag7: summed over all 14 beads, -92.2).
So one bead can end a pose only if its value is above about +70. That is common,
because 21% of bead hits are above 100. Simulated on the 100,000 frag7 lookups
(`early_abort.py`):

| Bead order | Mean lookups | Stopped after 1 / 2 / 3 | Poses with score < 0 | Poses with score >= 1000 |
|---|---|---|---|---|
| Ligand order | 4.75 | 33% / 52% / 59% | 13.3 | 3.10 |
| Most-often-full first | 4.32 | 39% / 54% / 63% | 13.1 | 2.65 |

The "most-often-full first" order is beads 1, 7, 8, 0, 2, 9, 4, 11, 10, 3, 13, 6,
12, 5 (0-based), i.e. types 33, 32, 33, 32, 34, 34, 36, 36, 35, 35, 38, 38, 37, 37.

Near-misses need almost all 14 lookups, as they must. Real poses probably clash
less than random ones, so the saving on real poses will be smaller. Per-bucket
floors would make the abort trigger earlier.

**With the rigorous grids of section 5.3.1** (`frag7_poses/early_abort_rig.py`),
using the stored floors and stopping when the bound exceeds `T + 0.05`. "Stopped
within 1 / 2 / 3" is cumulative.

| Grid, order | Mean lookups | Stopped within 1 / 2 / 3 | Score < 0 | Score >= 1000 | Rejected |
|---|---|---|---|---|---|
| GS/3, ligand order | 4.55 | 36% / 54% / 60% | 13.4 | 2.95 | 99.873% |
| GS/3, high-first | 4.18 | 42% / 56% / 64% | 13.2 | 2.53 | 99.873% |
| GS, ligand order | 5.15 | 30% / 48% / 55% | 13.6 | 3.36 | 99.086% |
| GS, high-first | 4.76 | 34% / 50% / 59% | 13.4 | 2.93 | 99.086% |

- The "high-first" order is beads 1, 7, 8, 2, 0, 9, 4, 11, 10, 3, 13, 6, 5, 12,
  ranked by how often their GS/3 hits are above 10.
- No pose scoring below T was rejected, in any combination, against either the
  exact or the 10/12-grid score.
- The summed floors are -95.7 (GS/3) and -100.0 (GS).

### 5.5.1 Real poses and a compiled filter (2026-11-30)

**Sample.** A 5% random sample of frag7-anchor-raw (`alaric-sample-poses`),
272,854,911 poses. It was scored with the score action's own command
(`score.sh`, receptor from `/srv/shared/alaric-1cvj/DATA`, batch 1,048,576) in 16
minutes: `precollapse/frag7_sample/scores.npy`.

**Filter.** `precollapse/frag7_sample/lbfilter/` is a C kernel (OpenMP, ctypes)
on the GS/3 rigorous grid, using the high-first bead order, `T = -15.99` and a
margin of 0.05.
- It reads the `.arc` rows (P, O, M) directly.
- R is computed per pose from the library's rotamer array (negated rotvec,
  Rodrigues as scipy).
- Only the beads actually needed are transformed and looked up.
- Build flags: `-O3 -march=x86-64-v2`, never `native`.

On the 100,000 random poses its survivors and per-pose lookup counts match the
simulation exactly.

**Correctness on the sample.**
- 0 poses with score < T were rejected, and 0 lookup errors occurred.
- 1,482,693 poses survive (0.543%), of which 332,285 actually pass (score < T).
- The mean is 4.69 lookups per pose.

| Score bin | Poses | Survivors |
|---|---|---|
| < T | 332,285 | 332,285 (all) |
| T .. 0 | 34,768,515 | 1,144,733 (3.3%) |
| 0 .. 20 | 7,558,069 | 5,597 |
| 20 .. 1000 | 27,530,539 | 78 |
| >= 1000 | 202,665,503 | 0 |

Real near-misses survive more often than random ones (3.3% against 1.1%). Even
so, the survivors are only 4.5x the poses that pass, so minfor would score 0.54%
of the pool.

**Speed** (Core Ultra 5 235H, 14 cores, nearly idle; the first 10 files, 28.3M
poses, 3.8 lookups per pose):

| Stage | Poses per minute |
|---|---|
| Decompress and parse `.arc`, 1 thread / 8 threads | 4.2e9 / 2.0e10 |
| Filter kernel, 1 thread (72 ns per pose) | 8.3e8 |
| Filter kernel, 14 threads | 7.4e9 |
| End to end, 14 threads with decoding overlapped | 4.6e9 |
| attract-jax `convert_poses.py` | 5.5e7 |
| attract-jax minfor score (batch 1M) | 1.8e7 |
| attract-jax convert + score | 1.3e7 |

- The filter is about 340 times faster than attract-jax end to end, and decoding
  is its limit.
- The whole sample was filtered in 4.2 s, on a lightly loaded machine.
- This matches the first-principles estimate of 50-150 ns per pose per core and
  3-10e9 poses per minute for the machine.
- Possible further gains, none needed for the requirement of section 5.7:
  - more decode threads;
  - a quantised grid rounded toward -inf;
  - caching R per rotamer;
  - an AVX2 build.

### 5.6 Practical consequences

- **One grid per run, not per bucket.** The whole-run grid is about 17 MB (frag7).
  The "15 MB for one bucket" estimate in the earlier version of this document was
  in fact the whole-run size; one bucket's extent is about 3.3 MB. So step 1.2 and
  the bucket-aligned chunker of section 3 are unnecessary: any pose chunk can use
  the run's grid.
- **Grid build cost** is negligible: seconds per protein.
- **Bead voxels are integer offsets** per (conformer, rotamer) plus the
  translation index (section 5.1). With early abort, a typical clashing pose
  needs only 1-3 of them.

### 5.7 Open questions, in order

1. **Fix E1 and re-measure.** Done (section 5.3.1): rigorous, with GS/3 bead
   cells. What remains is the grid size (460 MB per run at GS/3, against 17 MB at
   GS) and the lookup cost. GS/2 cells (8x instead of 27x the voxels) would also
   keep the lookup exact, but were not tried; the build script assumes odd `M`.
2. **Real poses.** Done on a 5% frag7 sample (section 5.5.1). The numpy analysis
   over all 272.9M poses found no pose with a bound above its score, for both grids.
   Still to do: other runs and proteins.
3. **Cost per pose.** The author's requirement is that the filter, early abort
   included, must not be slower than attract-jax scoring itself, which runs at tens
   of millions of poses per minute on a laptop. Met by a wide margin (section
   5.5.1): 4.6e9 poses per minute end to end, against 1.3e7.
4. **Placement in the cascade.** Decided: it runs before the minfor cascade, which
   is unchanged (section 5.8).
5. **Margin.** 0.05 kcal/mol. The 10/12-grid scores are within 0.034 of the exact
   energy below 1000 kcal/mol, and the final cascade decisions are gridless.

### 5.8 Integration into the energy-filter action

On branch `lower-bound-filter`, after the author decided that it is always on and
bumps `energy_filter_runtime_version` to 2:

**Code.**
- `alaric/lowerbound/lowerbound.c` is the C kernel (OpenMP): the grid builder and the
  early-abort filter.
  - It builds lazily via its `Makefile`, the same way as `nb_kernel`: the ARCH
    default is the same, never `native`, and `-ffp-contract=off`.
  - Rotamers can be rotvecs (negated, Rodrigues as scipy) or matrices (transposed).
- `alaric/lower_bound.py` is the Python wrapper and `prefilter()`.

**Flow.** `run_energy_filter` and `energy_filter_chunk.run_chunk` work as follows:
1. Reduce the receptor and ligand.
2. Bound every pose in the input (or chunk range) and keep the survivors.
3. Convert only the survivors (`convert_poses --pose-indices`).
4. Run the unchanged minfor cascade on them.
5. Map the kept local ids back through the survivor ids.

**The prefilter.**
- **Grid:** cells of GS/3; atoms within 6 A use 2^3 sub-boxes per cell, atoms beyond
  16 A use a block of 4^3 cells, and all receptor beads are included.
- **Coverage:** the region is every cell whose centre lies within the ligand radius
  plus half a cell diagonal of an occupied translation. It is computed with a
  Euclidean distance transform.
- **Size:** consecutive pose files are grouped so that each group's grid stays under
  2 GiB.
- **Floors:** taken per type, per grid.
- **Bead order:** chosen from 65,536 poses by how often each bead alone would end a
  pose. The survivor set does not depend on the order, the threads or the grouping.
- **Reject rule:** `bound > T + 0.05`.
- **Dummy beads:** type 99 is dropped on both sides, as minfor does.

**Validation.**
- The C grid with 4^3 sub-boxes and no far blocks equals the Python grid of section
  5.3.1 on all 50.8M common cells.
- The production settings (2^3 sub-boxes, far blocks at 16 A) give a 1.8 s build for
  frag7 on 14 cores. They reject 98.7% of T..0 near-misses and 99.86% of all 100k
  random poses, against 98.9% and 99.88% for the slowest setting.
- `tests/test_lower_bound.py`:
  - brute force shows the grid is a bound in every cell tested;
  - every reachable cell is covered;
  - the kernel matches numpy for both rotamer forms and any bead order;
  - invalid rows are flagged;
  - `prefilter` over a pose dir matches across file groups and pose ranges.
- The whole action, before and after, kept identical pose sets:
  - 100k random frag7 poses: 27 kept in both. The time fell from 10.6 to 5.2 s.
  - 8.3M real frag7 sample poses: 21,405 kept in both. 1.68% survived the bound,
    with 7.4 lookups per pose. The time fell from 37 to 21 s, most of it now fixed
    setup.

---

## 6. Reproducing the measurements

`alaric-stat-poses` (`alaric/stat_poses.py`) extracts, for every `poses-*.arc[.zst]` in a pose directory, the
header fields plus the full `O` and `C` tables — i.e. the complete translation-space
occupancy, every occupied voxel in absolute lattice coordinates with its exact pose
count — and writes a compact `.npz` plus a text summary. It never reads the pose
block `P`, so the payload is about 10 bytes per occupied offset: 167 KB for a
3-gigapose pool. It reuses `alaric.poses.read_arc_offsets`, which reads only the
`21 + 10*nO` byte prefix and enforces `sum(C) == nP`, and it reads files through a
thread pool (`--jobs`, default 16) because the cost is per-file latency on a shared
filesystem, not bandwidth. Note that asyncio would not help here: it has no async
path for regular files, so `aiofiles` and `asyncio.to_thread` both fall back to
threads anyway.

```
conda activate alaric
alaric-stat-poses POSE_DIR [POSE_DIR ...] --out-dir DIR [--jobs N] [--force]
```

All measurement code is throwaway and lives outside the repository, in
`~/sandbox/claude/best-energy-grid/` (not version-controlled). Each folder has a
`README.md`.

- **Top level.**
  - `ff_pair_scan.py`: the section 2.1/2.2 tables.
  - `collapse_bound_test.py` and `collapse_bound_pools.py`: section 4. These have a
    dead hardcoded input path `W`; see the README.
  - The five `arcscan_*.npz` files, made before the tool was renamed (it now
    writes `stat-poses_*.npz`): the occupancy of each pool, so nothing here
    needs cluster access.
- **`precollapse/`.**
  - `inputs/`: the reduced receptors, ligand library and types.
  - `compute.py`: builds `G`, `N`, `P` and `F`.
  - `validate.py`, `histograms.py`, `plot.py`, `plot_log.py`: section 4.4.
  - `check_overshoot.py`: E1, overshoot of `G` against the true in-voxel minimum.
  - `fullness_depth.py`: the burial and distance tables.
- **`precollapse/half/`.** The dropped half-voxel grid and the old-vs-half tables.
- **`precollapse/frag7_poses/`.** Section 5.4 and 5.5:
  - `p1_make_poses.py`, `score_cmd.sh` (the exact minfor commands),
    `p1_crosscheck.py`, `pA_test1000.py`;
  - `p2_grid.py` (the whole-run grid), `p2_lookup.py`;
  - `p3_analyze.py`, `p3_negD_diagnosis.py`, `p3_plot.py`;
  - `early_abort.py`;
  - section 5.3.1:
    - `p4_grid_lb.py` and `p4_validate_lb.py`: the interval bound on the potential
      part, which was rigorous but too loose;
    - `p5_subbox_probe.py`: sub-box count and cell size, on 2000 poses;
    - `p6_build_rigorous.py M K` and `p6_validate.py M`: the rigorous grids
      `grid_range-2_frag7all_rig_m{1,3}.npz`.
  - The bound code itself is in `precollapse/lb_interval.py` and
    `precollapse/lb_subbox.py`.

The inputs are regenerated with:

```
python alaric/parse_pdb.py DATA/range-2-aa.pdb r2aa-ppdb.npy
python util/reduce-npy.py r2aa-ppdb.npy range-2
python util/get-reduced-library.py AA lig.npy -x 1cvj
python util/ligand-atomtypes.py --sequence AA ligtypes.npy
```

(same for range-3). `DATA` is the real project's,
`/srv/shared/alaric-1cvj/DATA`, where range-2 ends at TRP 86 (403 beads).
`TEST/DATA/range-2-aa.pdb` is a different version: it has an extra SER 87, gives
408 beads, and gives different scores. Score real poses against the project
receptor. A voxel's absolute coordinate in an `alaric-stat-poses` `.npz` is
`O[k] + bucket_size * M[file(k)]`.

Everything runs in the `alaric` conda env
(`/home/agent/miniforge3/envs/alaric/bin/python`). Plotting uses the base env
(`/home/agent/miniforge3/bin/python`), which has matplotlib.
