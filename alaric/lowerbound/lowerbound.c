/*
 * lowerbound.c -- rigorous lower bound of the ATTRACT nonbon8 energy of a pose, and an
 * early-abort pose filter built on it.  Used by alaric/lower_bound.py (energy-filter).
 *
 * Grid.  For every ligand bead type t and every cell of a cubic lattice of spacing `cell`
 * (cell u covers cell*u +/- cell/2), G[t][u] <= min over x in the cell of
 * sum_a E_{type(a),t}(|x - a|), summed over ALL receptor beads a (no cutoff).
 *   - Each pair energy E(d) is unimodal in d: with r2 = d^2,
 *       E = v + (ivor-1)*emin   for r2 <  rmin2,     E = ivor*v   otherwise,
 *       v = (rc/r2 - ac) / r2^3,
 *     v decreases up to rmin2 and increases beyond, so E decreases up to rmin2 and beyond
 *     it increases (ivor > 0), stays flat (ivor == 0) or decreases (ivor < 0).  Over any
 *     box whose distance range to atom a is [dmin, dmax] (every distance in between is
 *     attained, the box being connected) the minimum of E is therefore
 *       min(E(dmin), E(dmax), ivor*emin if ivor > 0 and dmin^2 <= rmin2 <= dmax^2).
 *   - min over the cell of a sum >= sum of the per-atom minima over any box containing
 *     the cell, and >= the minimum over sub-boxes of the per-sub-box sums.  Atoms are
 *     bounded per block of cells (far), per cell (mid) or per sub-box (near).
 *   - Distances below 1e-3 A are raised to 1e-3 A: E is decreasing there, so that can
 *     only lower E(dmin).  Pairs with rc == ac == 0 contribute nothing.
 *   - Sums are in double and stored as float rounded toward -inf.
 *
 * Filter.  Pose = (conformer c, rotamer r, offset k) of an .arc row; translation
 * t = GS*(O[k] + bucket*M); bead b sits at R x[c,b] + t and looks up the cell
 * rint(p/cell).  Beads are looked up in `order`; the pose is rejected as soon as
 * partial sum + sum of the per-type floors of the beads not yet looked up > thr.  The
 * survivor set is exactly {sum of all bead values <= thr}, whatever the order.
 *
 * Build with the Makefile (never -march=native: the .so is shared between nodes).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define LB_MAXT 16          /* ligand bead types per grid */
#define LB_MAXB 32          /* beads per ligand conformer */
#define LB_BLK 16           /* poses staged together in the filter */
#define LB_ALIGN ((size_t)2 << 20)
#define LB_DFLOOR2 1e-6
#define LB_NPAR 5           /* rc, ac, ivor, emin, rmin2 */

static void lb_threads(int nthreads)
{
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
#else
    (void)nthreads;
#endif
}

static void *lb_alloc(size_t bytes, size_t *alloc_out)
{
    size_t alloc = (bytes + LB_ALIGN - 1) / LB_ALIGN * LB_ALIGN;
    if (alloc == 0) alloc = LB_ALIGN;
    void *p = aligned_alloc(LB_ALIGN, alloc);
#ifdef MADV_HUGEPAGE
    if (p) madvise(p, alloc, MADV_HUGEPAGE);   /* advisory: fewer TLB misses on random reads */
#endif
    *alloc_out = alloc;
    return p;
}

/* ------------------------------------------------------------------ grid */

typedef struct {
    float *G;                 /* (ntypes, s0, s1, s2), C order */
    size_t alloc;
    int64_t shape[3], origin[3], vol;
    int ntypes;
    double cell;
    double floor[LB_MAXT];    /* per-type minimum over the built cells */
} lb_grid;

lb_grid *lb_grid_new(const int64_t *shape, const int64_t *origin, double cell, int ntypes)
{
    if (ntypes < 1 || ntypes > LB_MAXT || shape[0] < 1 || shape[1] < 1 || shape[2] < 1 || !(cell > 0))
        return NULL;
    lb_grid *g = (lb_grid *)calloc(1, sizeof *g);
    if (!g) return NULL;
    memcpy(g->shape, shape, sizeof g->shape);
    memcpy(g->origin, origin, sizeof g->origin);
    g->vol = shape[0] * shape[1] * shape[2];
    g->ntypes = ntypes;
    g->cell = cell;
    size_t n = (size_t)ntypes * (size_t)g->vol;
    g->G = (float *)lb_alloc(n * sizeof(float), &g->alloc);
    if (!g->G) { free(g); return NULL; }
    for (size_t i = 0; i < n; i++) g->G[i] = NAN;
    for (int t = 0; t < LB_MAXT; t++) g->floor[t] = INFINITY;
    return g;
}

void lb_grid_free(lb_grid *g)
{
    if (g) { free(g->G); free(g); }
}

void lb_grid_floor(const lb_grid *g, double *out)
{
    for (int t = 0; t < g->ntypes; t++) out[t] = g->floor[t];
}

void lb_grid_copy(const lb_grid *g, float *out)
{
    memcpy(out, g->G, (size_t)g->ntypes * (size_t)g->vol * sizeof(float));
}

static inline double lb_e(const double *p, double r2)
{
    double rr2 = 1.0 / r2;
    double v = (p[0] * rr2 - p[1]) * rr2 * rr2 * rr2;
    return r2 < p[4] ? v + (p[2] - 1.0) * p[3] : p[2] * v;
}

/* minimum of the pair energy over squared distances [lo2, hi2] */
static inline double lb_imin(const double *p, double lo2, double hi2)
{
    if (p[0] == 0.0 && p[1] == 0.0) return 0.0;
    if (lo2 < LB_DFLOOR2) lo2 = LB_DFLOOR2;
    if (hi2 < LB_DFLOOR2) hi2 = LB_DFLOOR2;
    double a = lb_e(p, lo2), b = lb_e(p, hi2);
    double m = a < b ? a : b;
    if (p[2] > 0.0 && lo2 <= p[4] && p[4] <= hi2) {
        double w = p[2] * p[3];
        if (w < m) m = w;
    }
    return m;
}

/* squared distance range from point a to the box centre c +/- h (per axis) */
static inline void lb_range(const double *a, const double *c, const double *h, double *lo2, double *hi2)
{
    double lo = 0.0, hi = 0.0;
    for (int k = 0; k < 3; k++) {
        double d = fabs(c[k] - a[k]);
        double e = d - h[k];
        if (e > 0.0) lo += e * e;
        hi += (d + h[k]) * (d + h[k]);
    }
    *lo2 = lo;
    *hi2 = hi;
}

static inline float lb_round_down(double x)
{
    float f = (float)x;
    if ((double)f > x) f = nextafterf(f, -INFINITY);
    return f;
}

/*
 * Fill every cell with mask != 0.  xyz: (na,3) receptor beads; par: (na, ntypes, 5).
 * K: sub-boxes per cell edge; rnear: atoms closer than this to a cell are bounded per
 * sub-box; rfar: atoms at least this far from a block of bs^3 cells are bounded per block.
 */
int lb_grid_build(lb_grid *g, const uint8_t *mask, int64_t na, const double *xyz, const double *par,
                  int K, double rnear, double rfar, int bs, int nthreads)
{
    if (K < 1 || bs < 1 || na < 0) return 1;
    const int nt = g->ntypes;
    const double cell = g->cell, rnear2 = rnear * rnear, rfar2 = rfar * rfar;
    const int64_t s0 = g->shape[0], s1 = g->shape[1], s2 = g->shape[2];
    const int64_t nb0 = (s0 + bs - 1) / bs, nb1 = (s1 + bs - 1) / bs, nb2 = (s2 + bs - 1) / bs;
    const int64_t nblocks = nb0 * nb1 * nb2;
    const int nsub = K * K * K;
    double *sub = (double *)malloc((size_t)nsub * 3 * sizeof(double));
    if (!sub) return 2;
    for (int i = 0, s = 0; i < K; i++)
        for (int j = 0; j < K; j++)
            for (int k = 0; k < K; k++, s++) {
                sub[3 * s + 0] = ((i + 0.5) / K - 0.5) * cell;
                sub[3 * s + 1] = ((j + 0.5) / K - 0.5) * cell;
                sub[3 * s + 2] = ((k + 0.5) / K - 0.5) * cell;
            }
    int failed = 0;
    double gfloor[LB_MAXT];
    for (int t = 0; t < LB_MAXT; t++) gfloor[t] = INFINITY;
    lb_threads(nthreads);
#pragma omp parallel
    {
        int64_t *cand = (int64_t *)malloc((size_t)(na > 0 ? na : 1) * sizeof(int64_t));
        int64_t *nearl = (int64_t *)malloc((size_t)(na > 0 ? na : 1) * sizeof(int64_t));
        double lfloor[LB_MAXT];
        for (int t = 0; t < LB_MAXT; t++) lfloor[t] = INFINITY;
        if (!cand || !nearl) {
#pragma omp atomic write
            failed = 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < nblocks; blk++) {
            if (failed) continue;
            int64_t b0 = blk / (nb1 * nb2), b1 = (blk / nb2) % nb1, b2 = blk % nb2;
            int64_t lo[3] = {b0 * bs, b1 * bs, b2 * bs};
            int64_t hi[3] = {lo[0] + bs < s0 ? lo[0] + bs : s0, lo[1] + bs < s1 ? lo[1] + bs : s1,
                             lo[2] + bs < s2 ? lo[2] + bs : s2};
            int any = 0;
            for (int64_t i = lo[0]; i < hi[0] && !any; i++)
                for (int64_t j = lo[1]; j < hi[1] && !any; j++)
                    for (int64_t k = lo[2]; k < hi[2]; k++)
                        if (mask[(i * s1 + j) * s2 + k]) { any = 1; break; }
            if (!any) continue;
            /* block box: from the low edge of its first cell to the high edge of its last */
            double bc[3], bh[3];
            for (int k = 0; k < 3; k++) {
                double e0 = (g->origin[k] + lo[k] - 0.5) * cell, e1 = (g->origin[k] + hi[k] - 0.5) * cell;
                bc[k] = 0.5 * (e0 + e1);
                bh[k] = 0.5 * (e1 - e0);
            }
            double bfar[LB_MAXT];
            for (int t = 0; t < nt; t++) bfar[t] = 0.0;
            int64_t ncand = 0;
            for (int64_t a = 0; a < na; a++) {
                double lo2, hi2;
                lb_range(xyz + 3 * a, bc, bh, &lo2, &hi2);
                if (lo2 >= rfar2) {
                    const double *p = par + (size_t)a * nt * LB_NPAR;
                    for (int t = 0; t < nt; t++) bfar[t] += lb_imin(p + t * LB_NPAR, lo2, hi2);
                } else {
                    cand[ncand++] = a;
                }
            }
            const double ch[3] = {0.5 * cell, 0.5 * cell, 0.5 * cell};
            const double sh[3] = {0.5 * cell / K, 0.5 * cell / K, 0.5 * cell / K};
            for (int64_t i = lo[0]; i < hi[0]; i++)
                for (int64_t j = lo[1]; j < hi[1]; j++)
                    for (int64_t k = lo[2]; k < hi[2]; k++) {
                        int64_t flat = (i * s1 + j) * s2 + k;
                        if (!mask[flat]) continue;
                        double c[3] = {(g->origin[0] + i) * cell, (g->origin[1] + j) * cell,
                                       (g->origin[2] + k) * cell};
                        double acc[LB_MAXT], best[LB_MAXT];
                        for (int t = 0; t < nt; t++) acc[t] = bfar[t];
                        int64_t nnear = 0;
                        for (int64_t q = 0; q < ncand; q++) {
                            int64_t a = cand[q];
                            double lo2, hi2;
                            lb_range(xyz + 3 * a, c, ch, &lo2, &hi2);
                            if (lo2 >= rnear2 || K == 1) {
                                const double *p = par + (size_t)a * nt * LB_NPAR;
                                for (int t = 0; t < nt; t++) acc[t] += lb_imin(p + t * LB_NPAR, lo2, hi2);
                            } else {
                                nearl[nnear++] = a;
                            }
                        }
                        if (nnear == 0) {
                            for (int t = 0; t < nt; t++) best[t] = 0.0;
                        } else {
                            for (int t = 0; t < nt; t++) best[t] = INFINITY;
                            for (int s = 0; s < nsub; s++) {
                                double sc[3] = {c[0] + sub[3 * s], c[1] + sub[3 * s + 1], c[2] + sub[3 * s + 2]};
                                double sum[LB_MAXT];
                                for (int t = 0; t < nt; t++) sum[t] = 0.0;
                                for (int64_t q = 0; q < nnear; q++) {
                                    int64_t a = nearl[q];
                                    double lo2, hi2;
                                    lb_range(xyz + 3 * a, sc, sh, &lo2, &hi2);
                                    const double *p = par + (size_t)a * nt * LB_NPAR;
                                    for (int t = 0; t < nt; t++) sum[t] += lb_imin(p + t * LB_NPAR, lo2, hi2);
                                }
                                for (int t = 0; t < nt; t++)
                                    if (sum[t] < best[t]) best[t] = sum[t];
                            }
                        }
                        for (int t = 0; t < nt; t++) {
                            float f = lb_round_down(acc[t] + best[t]);
                            g->G[(size_t)t * g->vol + flat] = f;
                            if (f < lfloor[t]) lfloor[t] = f;
                        }
                    }
        }
#pragma omp critical
        {
            for (int t = 0; t < nt; t++)
                if (lfloor[t] < gfloor[t]) gfloor[t] = lfloor[t];
        }
        free(cand);
        free(nearl);
    }
    free(sub);
    if (failed) return 2;
    for (int t = 0; t < nt; t++) g->floor[t] = gfloor[t];
    return 0;
}

/* ------------------------------------------------------------------ filter */

typedef struct {
    const lb_grid *g;
    const double *lig;        /* (nconf, nb, 3) */
    int64_t nconf;
    int nb;
    const float *rot;         /* rotvec form: (nrot,3), rv = -rot; matrix form: (nrot,3,3), R = rot^T */
    int rot_matrix;
    const int64_t *rot_end;   /* (nconf) cumulative end index into rot */
    int64_t nrot;
    int32_t order[LB_MAXB];   /* bead lookup order */
    int32_t slot[LB_MAXB];    /* grid type slot per bead */
    double suffix[LB_MAXB];   /* suffix[q] = sum of the floors of the beads after position q */
    double thr, GS;
} lb_filter;

lb_filter *lb_filter_new(const lb_grid *g, const double *lig, int64_t nconf, int nb, const float *rot,
                         int rot_matrix, const int64_t *rot_end, int64_t nrot, const int32_t *order,
                         const int32_t *slot, double thr, double GS)
{
    if (nb < 1 || nb > LB_MAXB) return NULL;
    for (int b = 0; b < nb; b++)
        if (slot[b] < 0 || slot[b] >= g->ntypes || order[b] < 0 || order[b] >= nb) return NULL;
    lb_filter *f = (lb_filter *)calloc(1, sizeof *f);
    if (!f) return NULL;
    f->g = g; f->lig = lig; f->nconf = nconf; f->nb = nb;
    f->rot = rot; f->rot_matrix = rot_matrix; f->rot_end = rot_end; f->nrot = nrot;
    memcpy(f->order, order, (size_t)nb * sizeof(int32_t));
    memcpy(f->slot, slot, (size_t)nb * sizeof(int32_t));
    double acc = 0.0;
    for (int q = nb - 1; q >= 0; q--) {
        f->suffix[q] = acc;
        acc += g->floor[slot[order[q]]];
    }
    f->thr = thr; f->GS = GS;
    return f;
}

void lb_filter_free(lb_filter *f) { free(f); }

/* rotation matrix as scipy Rotation.from_rotvec(rv).as_matrix() */
static inline void lb_rodrigues(const double rv[3], double R[9])
{
    double a2 = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2];
    double angle = sqrt(a2), scale;
    if (angle <= 1e-3) scale = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0;
    else scale = sin(angle * 0.5) / angle;
    double x = scale * rv[0], y = scale * rv[1], z = scale * rv[2], w = cos(angle * 0.5);
    double x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w;
    double xy = x * y, zw = z * w, xz = x * z, yw = y * w, yz = y * z, xw = x * w;
    R[0] = x2 - y2 - z2 + w2;  R[1] = 2.0 * (xy - zw);      R[2] = 2.0 * (xz + yw);
    R[3] = 2.0 * (xy + zw);    R[4] = -x2 + y2 - z2 + w2;   R[5] = 2.0 * (yz - xw);
    R[6] = 2.0 * (xz - yw);    R[7] = 2.0 * (yz + xw);      R[8] = -x2 - y2 + z2 + w2;
}

static inline void lb_rotation(const lb_filter *f, int64_t row, double R[9])
{
    if (f->rot_matrix) {
        const float *m = f->rot + 9 * row;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) R[3 * i + j] = (double)m[3 * j + i];
    } else {
        const float *v = f->rot + 3 * row;
        double rv[3] = {-(double)v[0], -(double)v[1], -(double)v[2]};
        lb_rodrigues(rv, R);
    }
}

/* flat grid index of a bead, or -1 outside the box */
static inline int64_t lb_cell(const lb_grid *g, const double R[9], const double t[3], const double *x, int slot)
{
    double px = (R[0] * x[0] + R[1] * x[1] + R[2] * x[2]) + t[0];
    double py = (R[3] * x[0] + R[4] * x[1] + R[5] * x[2]) + t[1];
    double pz = (R[6] * x[0] + R[7] * x[1] + R[8] * x[2]) + t[2];
    int64_t i0 = (int64_t)rint(px / g->cell) - g->origin[0];
    int64_t i1 = (int64_t)rint(py / g->cell) - g->origin[1];
    int64_t i2 = (int64_t)rint(pz / g->cell) - g->origin[2];
    if ((uint64_t)i0 >= (uint64_t)g->shape[0] || (uint64_t)i1 >= (uint64_t)g->shape[1] ||
        (uint64_t)i2 >= (uint64_t)g->shape[2]) return -1;
    return (int64_t)slot * g->vol + (i0 * g->shape[1] + i1) * g->shape[2] + i2;
}

/* decode one .arc row; returns 0 and fills rotation row, conformer, translation, or 1 if invalid */
static inline int lb_decode(const lb_filter *f, const uint16_t *p, const int16_t *O, int64_t nO,
                            const int32_t base[3], int64_t *rotrow, int64_t *conf, double t[3])
{
    int64_t cf = p[0], r = p[1], oi = p[2];
    if (cf >= f->nconf || oi >= nO) return 1;
    int64_t start = cf ? f->rot_end[cf - 1] : 0, end = f->rot_end[cf];
    if (r >= end - start || start + r >= f->nrot) return 1;
    const int16_t *o = O + 3 * oi;
    t[0] = (double)(o[0] + base[0]) * f->GS;
    t[1] = (double)(o[1] + base[1]) * f->GS;
    t[2] = (double)(o[2] + base[2]) * f->GS;
    *rotrow = start + r;
    *conf = cf;
    return 0;
}

/*
 * P: (n,3) uint16 rows (conformer, rotamer, offset index); O: (nO,3) int16; M: int32[3].
 * mask: 0 rejected, 1 survivor, 2 invalid row or bead outside the grid (n_err counts them).
 * nlook (optional): lookups per pose.  out[3] = {sum of lookups, n_err, first error row (-1)}.
 */
int lb_filter_run(const lb_filter *f, int64_t n, const uint16_t *P, const int16_t *O, int64_t nO,
                  const int32_t *M, int32_t bucket, int nthreads, uint8_t *mask, uint8_t *nlook, int64_t *out)
{
    const lb_grid *g = f->g;
    const int nb = f->nb;
    const int32_t base[3] = {bucket * M[0], bucket * M[1], bucket * M[2]};
    const int64_t CH = 8192, nchunk = (n + CH - 1) / CH;
    int64_t sum_look = 0, nerr = 0, first_err = -1;
    lb_threads(nthreads);
#pragma omp parallel
    {
        int64_t lsum = 0, lerr = 0, lfirst = -1;
        double R[LB_BLK][9], T[LB_BLK][3];
        int64_t first[LB_BLK], conf[LB_BLK], rotrow[LB_BLK];
        uint8_t bad[LB_BLK];
#pragma omp for schedule(dynamic, 1)
        for (int64_t ch = 0; ch < nchunk; ch++) {
            int64_t c0 = ch * CH, c1 = c0 + CH < n ? c0 + CH : n;
            for (int64_t b0 = c0; b0 < c1; b0 += LB_BLK) {
                int m = (int)(c1 - b0 < LB_BLK ? c1 - b0 : LB_BLK);
                for (int k = 0; k < m; k++) {
                    bad[k] = (uint8_t)lb_decode(f, P + 3 * (b0 + k), O, nO, base, &rotrow[k], &conf[k], T[k]);
                    if (!bad[k]) __builtin_prefetch(f->rot + (f->rot_matrix ? 9 : 3) * rotrow[k], 0, 0);
                }
                const int bead0 = f->order[0];
                for (int k = 0; k < m; k++) {
                    if (bad[k]) { first[k] = -1; continue; }
                    lb_rotation(f, rotrow[k], R[k]);
                    first[k] = lb_cell(g, R[k], T[k], f->lig + ((size_t)conf[k] * nb + bead0) * 3, f->slot[bead0]);
                    if (first[k] >= 0) __builtin_prefetch(g->G + first[k], 0, 0);
                }
                for (int k = 0; k < m; k++) {
                    int64_t row = b0 + k;
                    int q = 0, err = bad[k], rej = 0;
                    if (!err) {
                        const double *x = f->lig + (size_t)conf[k] * nb * 3;
                        double part = 0.0;
                        for (q = 0; q < nb; q++) {
                            int b = f->order[q];
                            int64_t idx = q ? lb_cell(g, R[k], T[k], x + 3 * b, f->slot[b]) : first[k];
                            if (idx < 0) { err = 1; q++; break; }
                            float h = g->G[idx];
                            if (h != h) { err = 1; q++; break; }
                            part += (double)h;
                            if (part + f->suffix[q] > f->thr) { rej = 1; q++; break; }
                        }
                    }
                    lsum += q;
                    if (nlook) nlook[row] = (uint8_t)q;
                    if (err) {
                        mask[row] = 2;
                        lerr++;
                        if (lfirst < 0 || row < lfirst) lfirst = row;
                    } else {
                        mask[row] = rej ? 0 : 1;
                    }
                }
            }
        }
#pragma omp critical
        {
            sum_look += lsum;
            nerr += lerr;
            if (lfirst >= 0 && (first_err < 0 || lfirst < first_err)) first_err = lfirst;
        }
    }
    out[0] = sum_look; out[1] = nerr; out[2] = first_err;
    return nerr ? 1 : 0;
}

/* all bead values of each pose, in bead order (n, nb) float; NaN for invalid rows or beads */
int lb_filter_hits(const lb_filter *f, int64_t n, const uint16_t *P, const int16_t *O, int64_t nO,
                   const int32_t *M, int32_t bucket, int nthreads, float *hits)
{
    const lb_grid *g = f->g;
    const int nb = f->nb;
    const int32_t base[3] = {bucket * M[0], bucket * M[1], bucket * M[2]};
    lb_threads(nthreads);
#pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < n; row++) {
        double R[9], T[3];
        int64_t rotrow, conf;
        float *h = hits + (size_t)row * nb;
        if (lb_decode(f, P + 3 * row, O, nO, base, &rotrow, &conf, T)) {
            for (int b = 0; b < nb; b++) h[b] = NAN;
            continue;
        }
        lb_rotation(f, rotrow, R);
        const double *x = f->lig + (size_t)conf * nb * 3;
        for (int b = 0; b < nb; b++) {
            int64_t idx = lb_cell(g, R, T, x + 3 * b, f->slot[b]);
            h[b] = idx < 0 ? NAN : g->G[idx];
        }
    }
    return 0;
}
