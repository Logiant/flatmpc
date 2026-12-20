// Tier 3: general LQ cost. See include/flatmpc/general.hpp.
#include "../include/flatmpc/flatmpc.hpp"
#include "internal.hpp"
#include "setup.hpp"

#include <math.h>
#include <string.h>

namespace flatmpc {
using namespace detail;

// =====================================================================================
// General LQ cost: GeneralSolver. R-scaled inputs vt = Lc^T v,
// Hamiltonian state z = (s, lambda). Arc solution in the set's basis W (modal stable/unstable
// blocks, centre block Tc): z(t) = W y(t),
//   y_s = e^{Ls (t - t0)} a + yp_s,  [y_c; 1] = e^{[Tc yp_c; 0 0](t - t0)} [c; 1],
//   y_u = e^{Lu (t - t1)} b + yp_u.
// The linear BVP for fixed junction times is a forward sweep of a 12-row relation
// C z(tau_k) = d_k plus a backward recovery of the arc coefficients (a, c, b); the relations
// are stored at NCK checkpoints and recomputed in between.
// =====================================================================================
namespace {

const double CHORD = 0.1;           // Newton: reuse the factored J while the residual contracts by this
                                     // shortcut: policy (a contraction rate, no tolerance behind it), tune by timing
const double GTOL = 1e-12;           // junction residual tolerance (relative to R)
// shortcut: WRESET is tuned (not derivable from the tolerances: a policy on stale plans). Measured, closed loops caps
// 100 / 5 (nominal + 20 x0): never reset 1963 / 941, always reset 1956 / 1602, 0.3 R 1966 / 1603 (nominal cap 5
// 85), one box scale R 1966 / 1610 (nominal cap 5 85 -> 80, J_cl +2 %). Upgrade: a warm-start success model.
const double WRESET = 0.3;          // warm start: a capped plan violating PMP by > WRESET*R restarts cold

// exp and log without libm's lookup tables (a Teensy keeps those in RAM)
double xexp(double x) {
    if (!(x == x)) return x;                           // NaN
    if (x < -745.0) return 0.0;
    if (x > 709.0) return HUGE_VAL;
    const double k = floor(x * 1.4426950408889634 + 0.5);
    const double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    static const double inv[14] = {0, 1.0, 1.0 / 2, 1.0 / 3, 1.0 / 4, 1.0 / 5, 1.0 / 6, 1.0 / 7,
                                   1.0 / 8, 1.0 / 9, 1.0 / 10, 1.0 / 11, 1.0 / 12, 1.0 / 13};
    double p = 1.0;                                    // (no divisions: slow on a Cortex-M7)
    for (int i = 13; i >= 1; --i) p = 1.0 + p * r * inv[i];
    return ldexp(p, (int)k);
}

double xlog(double x) {
    if (!(x > 0.0) || x == HUGE_VAL) return (x == 0.0) ? -HUGE_VAL : (x > 0.0) ? x : NAN;
    int e;
    double m = frexp(x, &e);                       // x = m 2^e, m in [0.5, 1)
    if (m < 0.70710678118654752) { m *= 2.0; --e; }
    const double s = (m - 1.0) / (m + 1.0), s2 = s * s;
    double p = 0.0;
    for (int i = 23; i >= 1; i -= 2) p = p * s2 + 1.0 / i;
    return 2.0 * s * p + e * 0.69314718055994530942;
}

// exponential of the modal block at column i over L: 1x1 or 2x2 (row-major), returns the size
inline int modal_block_exp(const double* re, const double* im, int i, double L, double E[4]) {
    const double e = xexp(re[i] * L);
    if (im[i] == 0.0) { E[0] = e; return 1; }
    const double c = cos(im[i] * L) * e, s = sin(im[i] * L) * e;
    E[0] = c; E[1] = s; E[2] = -s; E[3] = c;
    return 2;
}

// g[j] = t^j phi_j(lam t), j = 0..K, complex lam = (lr, li): phi_0 = e^z, phi_j(z) = sum_i z^i/(i+j)!,
// the divided differences of e^{z} at (0, .., 0, z) that couple a slow centre mode to the nilpotent
// block (g_j' = solver_{j-1}, g_0' = lam g_0). |z| <= 4: phi_K by 40 terms of its series, then the stable
// downward recurrence phi_{j-1} = z phi_j + 1/(j-1)!; |z| > 4: upward, phi_j = (phi_{j-1} - 1/(j-1)!)/z
// from e^z. Relative error <= 1e-13 for K <= 10 (checked against 40-digit values): a fixed
// evaluation of entire functions, like xexp. (K <= 3 MAXK + 1: w_moments' moments of a slow block)
void phi_funcs(double lr, double li, double t, int K, double (*g)[2]) {
    const double zr = lr * t, zi = li * t, z2 = zr * zr + zi * zi;
    if (z2 > 16.0) {
        const double e = xexp(zr);
        g[0][0] = e * cos(zi); g[0][1] = e * sin(zi);
        double fk = 1.0;                               // 1/(j-1)!
        for (int j = 1; j <= K; ++j) {
            const double ar = g[j - 1][0] - fk, ai = g[j - 1][1];
            g[j][0] = (ar * zr + ai * zi) / z2;
            g[j][1] = (ai * zr - ar * zi) / z2;
            fk /= j;
        }
    } else {
        double fk = 1.0;                               // 1/K!
        for (int j = 2; j <= K; ++j) fk /= j;
        static const double inv[3 * MAXK + 42] = {      // 1/n (no divisions: slow on a Cortex-M7)
            0, 1.0, 1.0 / 2, 1.0 / 3, 1.0 / 4, 1.0 / 5, 1.0 / 6, 1.0 / 7, 1.0 / 8, 1.0 / 9, 1.0 / 10,
            1.0 / 11, 1.0 / 12, 1.0 / 13, 1.0 / 14, 1.0 / 15, 1.0 / 16, 1.0 / 17, 1.0 / 18, 1.0 / 19,
            1.0 / 20, 1.0 / 21, 1.0 / 22, 1.0 / 23, 1.0 / 24, 1.0 / 25, 1.0 / 26, 1.0 / 27, 1.0 / 28,
            1.0 / 29, 1.0 / 30, 1.0 / 31, 1.0 / 32, 1.0 / 33, 1.0 / 34, 1.0 / 35, 1.0 / 36, 1.0 / 37,
            1.0 / 38, 1.0 / 39, 1.0 / 40, 1.0 / 41, 1.0 / 42, 1.0 / 43, 1.0 / 44, 1.0 / 45, 1.0 / 46,
            1.0 / 47, 1.0 / 48, 1.0 / 49, 1.0 / 50, 1.0 / 51, 1.0 / 52, 1.0 / 53};
        static_assert(3 * MAXK + 42 == 54, "inv: 1/0 .. 1/53");
        double sr = 0.0, si = 0.0, tr = fk, ti = 0.0;
        for (int i = 1; i <= 40; ++i) {                // (i + K <= 53: K <= 3 MAXK + 1)
            sr += tr; si += ti;
            const double nr = (tr * zr - ti * zi) * inv[i + K], ni = (tr * zi + ti * zr) * inv[i + K];
            tr = nr; ti = ni;
        }
        g[K][0] = sr; g[K][1] = si;
        for (int j = K; j >= 1; --j) {
            fk *= j;                                   // 1/(j-1)!
            g[j - 1][0] = zr * g[j][0] - zi * g[j][1] + fk;
            g[j - 1][1] = zr * g[j][1] + zi * g[j][0];
        }
    }
    double tj = 1.0;
    for (int j = 0; j <= K; ++j) { g[j][0] *= tj; g[j][1] *= tj; tj *= t; }
}

// action of a block function G = [[gr, gi], [-gi, gr]] (q = (gr, gi); 1x1 block: gr) of width w:
// o += s G v (column), o += r G (row); dot: A = <c, v> = P - iQ (P = c0 v0 + c1 v1, Q = c0 v1 - c1 v0)
__attribute__((noinline)) void col(const double* q, const double* v, int w, double* o, double s) {
    if (w == 1) { o[0] += s * q[0] * v[0]; return; }
    o[0] += s * (q[0] * v[0] + q[1] * v[1]);
    o[1] += s * (q[0] * v[1] - q[1] * v[0]);
}
__attribute__((noinline)) void rowa(const double* q, const double* r, int w, double* o) {
    if (w == 1) { o[0] += r[0] * q[0]; return; }
    o[0] += r[0] * q[0] - r[1] * q[1];
    o[1] += r[0] * q[1] + r[1] * q[0];
}
__attribute__((noinline)) void dot(const double* c, const double* v, int w, double* A0, double* A1) {
    *A0 += c[0] * v[0] + ((w == 2) ? c[1] * v[1] : 0.0);
    if (w == 2) *A1 -= c[0] * v[1] - c[1] * v[0];
}

// Householder reflection H with H x = alpha e_p for the column x = R[.][col] over the rows
// R[0..nr-1] (eliminates that unknown; row p is its pivot). Column col is then replaced by eta,
// the coefficients of the unknown that takes its place, and H is applied to columns [0, c1)
// and to the optional vector extra.
void reflect(double* const* R, int nr, int p, int col, int c1, const double* eta, double* extra) {
    double v[MAXN + 2], sg = 0.0;
    for (int i = 0; i < nr; ++i) {
        v[i] = R[i][col];
        sg += v[i] * v[i];
        R[i][col] = eta[i];
    }
    sg = sqrt(sg);
    double vv = 0.0;
    if (sg > 0.0) {
        v[p] -= (v[p] > 0) ? -sg : sg;
        for (int i = 0; i < nr; ++i) vv += v[i] * v[i];
    }
    if (vv == 0.0) return;
    for (int c = 0; c <= c1; ++c) {
        double* col_c = nullptr;
        double s = 0.0;
        if (c == c1) {
            if (!extra) break;
            col_c = extra;
            for (int i = 0; i < nr; ++i) s += v[i] * extra[i];
        } else {
            for (int i = 0; i < nr; ++i) s += v[i] * R[i][c];
        }
        if (s == 0.0) continue;
        s *= 2.0 / vv;
        for (int i = 0; i < nr; ++i) {
            if (col_c) col_c[i] -= s * v[i];
            else R[i][c] -= s * v[i];
        }
    }
}

// rows[0..nr) <- rows M (M row-major n x n, n even), in place; each entry is the same sum over i in the same order in
// both forms. FLATMPC_FLASH (M may live in flash, slow on a Teensy 4.1 when read out of order): four rows per pass over M,
// read row by row. Else blocks of 4 rows x 2 columns accumulate in registers (a missing row of the last block reads
// zeros): rel_times_winv 1.5x faster from RAM on a Teensy 4.1, but a 1.3x slower cold solve with the table in flash (measured).
#ifdef FLATMPC_FLASH
void rel_times_winv(double (*rows)[NCOL], int nr, const double* M, int n) {
    for (int r0 = 0; r0 < nr; r0 += 4) {
        double t[4][N2];
        const int k = (nr - r0 < 4) ? nr - r0 : 4;
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < n; ++j) t[q][j] = 0.0;
        for (int i = 0; i < n; ++i) {
            const double* Mi = M + i * n;
            const double a0 = rows[r0][i], a1 = (k > 1) ? rows[r0 + 1][i] : 0.0,
                         a2 = (k > 2) ? rows[r0 + 2][i] : 0.0, a3 = (k > 3) ? rows[r0 + 3][i] : 0.0;
            for (int j = 0; j < n; ++j) {
                const double m = Mi[j];
                t[0][j] += a0 * m; t[1][j] += a1 * m; t[2][j] += a2 * m; t[3][j] += a3 * m;
            }
        }
        for (int q = 0; q < k; ++q)
            for (int j = 0; j < n; ++j) rows[r0 + q][j] = t[q][j];
    }
}
#else
void rel_times_winv(double (*rows)[NCOL], int nr, const double* M, int n) {
    static const double zero[N2] = {};
    for (int r0 = 0; r0 < nr; r0 += 4) {
        double t[4][N2];
        const int k = (nr - r0 < 4) ? nr - r0 : 4;
        const double *R0 = rows[r0], *R1 = (k > 1) ? rows[r0 + 1] : zero, *R2 = (k > 2) ? rows[r0 + 2] : zero,
                     *R3 = (k > 3) ? rows[r0 + 3] : zero;
        for (int j = 0; j < n; j += 2) {
            double c00 = 0.0, c01 = 0.0, c10 = 0.0, c11 = 0.0, c20 = 0.0, c21 = 0.0, c30 = 0.0, c31 = 0.0;
            for (int i = 0; i < n; ++i) {
                const double m0 = M[i * n + j], m1 = M[i * n + j + 1], a0 = R0[i], a1 = R1[i], a2 = R2[i], a3 = R3[i];
                c00 += a0 * m0; c01 += a0 * m1; c10 += a1 * m0; c11 += a1 * m1;
                c20 += a2 * m0; c21 += a2 * m1; c30 += a3 * m0; c31 += a3 * m1;
            }
            t[0][j] = c00; t[0][j + 1] = c01; t[1][j] = c10; t[1][j + 1] = c11;
            t[2][j] = c20; t[2][j + 1] = c21; t[3][j] = c30; t[3][j + 1] = c31;
        }
        for (int q = 0; q < k; ++q)
            for (int j = 0; j < n; ++j) rows[r0 + q][j] = t[q][j];
    }
}
#endif

// W^-1 without a stored inverse (SetBasis): W^-1 = Om^-1 W^T J, Om^-1 the signed partner of each paired column
// (partner) and Gi on the group. w = W^T J z, reading the rows of W in order:
void wt_j(const double* W, int n, const double* z, double* w) {
    const int h = n / 2;
    for (int c = 0; c < n; ++c) w[c] = 0.0;
    for (int k = 0; k < h; ++k) {
        const double *r0 = W + k * n, *r1 = W + (k + h) * n;
        const double a = z[k + h], b = z[k];
        for (int c = 0; c < n; ++c) w[c] += r0[c] * a - r1[c] * b;
    }
}

// eta = Om^-1 w (always inlined: no new symbol, so tiers 1 and 2, which link this file, build byte-identical)
inline __attribute__((always_inline)) void ominv(const SetBasis& sb, int n, const double* w, double* eta) {
    double wg[N2];
    int gi[N2], ng = 0;
    for (int i = 0; i < n; ++i) {
        const int p = sb.partner[i];
        if (p > 0) eta[i] = w[p - 1];
        else if (p < 0) eta[i] = -w[-p - 1];
        else { gi[ng] = i; wg[ng++] = w[i]; }
    }
    for (int r = 0; r < ng; ++r) {
        double s = 0.0;
        for (int c = 0; c < ng; ++c) s += sb.Gi[r * ng + c] * wg[c];
        eta[gi[r]] = s;
    }
}

// rows[0..nr) <- rows W^-1 = (rows Om^-1) W^T J, in place: four rows per pass over W, its rows read in order (as
// rel_times_winv's flash form); one form for every build
static void rel_times_winv_om(double (*rows)[NCOL], int nr, const SetBasis& sb, int n) {
    const int h = n / 2;
    int gi[N2], ng = 0;
    for (int i = 0; i < n; ++i)
        if (!sb.partner[i]) gi[ng++] = i;
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const int k = (nr - r0 < 4) ? nr - r0 : 4;
        double t[4][N2];
        for (int q = 0; q < 4; ++q) {
            const double* r = rows[r0 + ((q < k) ? q : 0)];
            for (int i = 0; i < n; ++i) {
                const int p = sb.partner[i];
                if (p > 0) t[q][p - 1] = r[i];
                else if (p < 0) t[q][-p - 1] = -r[i];
            }
            for (int c = 0; c < ng; ++c) {
                double s = 0.0;
                for (int g = 0; g < ng; ++g) s += r[gi[g]] * sb.Gi[g * ng + c];
                t[q][gi[c]] = s;
            }
        }
        for (int l = 0; l < n; ++l) {
            const double* Wr = sb.W + ((l < h) ? l + h : l - h) * n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int c = 0; c < n; ++c) {
                const double m = Wr[c];
                s0 += t[0][c] * m; s1 += t[1][c] * m; s2 += t[2][c] * m; s3 += t[3][c] * m;
            }
            const double sg = (l < h) ? -1.0 : 1.0, o[4] = {s0, s1, s2, s3};
            for (int q = 0; q < k; ++q) rows[r0 + q][l] = sg * o[q];   // row l done: rows[.][l] no longer read
        }
    }
}

// rows[0..nr) <- rows W^-1. Om = W^T J W squares cond W: on a basis where that is unstable (sb.refine_inverse) one refinement
// step, x += (y - x W) W^-1, row by row (small stack), brings the rows to the accuracy W itself allows
void rel_times_winv_refined(double (*rows)[NCOL], int nr, const SetBasis& sb, int n) {
    if (!sb.refine_inverse) { rel_times_winv_om(rows, nr, sb, n); return; }
    for (int q = 0; q < nr; ++q) {
        double y[N2], r[1][NCOL];
        for (int j = 0; j < n; ++j) y[j] = rows[q][j];
        rel_times_winv_om(rows + q, 1, sb, n);
        for (int j = 0; j < n; ++j) {
            double t = y[j];
            for (int i = 0; i < n; ++i) t -= rows[q][i] * sb.W[i * n + j];
            r[0][j] = t;
        }
        rel_times_winv_om(r, 1, sb, n);
        for (int j = 0; j < n; ++j) rows[q][j] += r[0][j];
    }
}

// eta = W^-1 z (Om form), plus the refinement step on a basis with sb.refine_inverse
void w_solve(const SetBasis& sb, int n, const double* z, double* eta) {
    double t[N2];
    wt_j(sb.W, n, z, t);
    ominv(sb, n, t, eta);
    if (!sb.refine_inverse) return;
    double r[N2] = {}, d[N2];
    for (int i = 0; i < n; ++i) {
        double s = z[i];
        for (int j = 0; j < n; ++j) s -= sb.W[i * n + j] * eta[j];
        r[i] = s;
    }
    wt_j(sb.W, n, r, t);
    ominv(sb, n, t, d);
    for (int i = 0; i < n; ++i) eta[i] += d[i];
}

// t = M v (M row-major n x n, row stride ld), two rows at a time
void matvec(const double* M, int n, int ld, const double* v, double* t) {
    int i = 0;
    for (; i + 2 <= n; i += 2) {
        const double *m0 = M + i * ld, *m1 = m0 + ld;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int j = 0;
        for (; j + 2 <= n; j += 2) {
            s0 += m0[j] * v[j]; s1 += m0[j + 1] * v[j + 1];
            s2 += m1[j] * v[j]; s3 += m1[j + 1] * v[j + 1];
        }
        if (j < n) { s0 += m0[j] * v[j]; s2 += m1[j] * v[j]; }
        t[i] = s0 + s1;
        t[i + 1] = s2 + s3;
    }
    if (i < n) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += M[i * ld + j] * v[j];
        t[i] = s;
    }
}

}  // namespace

// sb.refine_inverse for the builder: on unit vectors z = e_c a refinement step is a repair (the second correction is below half
// the first) and the first exceeds the rounding of an n-term sum, gamma_n |eta| (else it is the conditioning floor)
bool needs_refinement(const SetBasis& sb, int n) {
    // floor: the forward error any backward-stable inverse has on this basis, u ||W||_inf ||W^-1||_inf
    // (||W^-1|| from the unit solves, each refined once). Below it the Om form is as good as the data allow.
    double er[N2] = {}, wn = 0.0, win = 0.0;
    for (int c = 0; c < n; ++c) {
        double z[N2] = {}, e[N2], t[N2], r[N2];
        z[c] = 1.0;
        wt_j(sb.W, n, z, t);
        ominv(sb, n, t, e);
        for (int i = 0; i < n; ++i) {
            double s = z[i];
            for (int j = 0; j < n; ++j) s -= sb.W[i * n + j] * e[j];
            r[i] = s;
        }
        wt_j(sb.W, n, r, t);
        ominv(sb, n, t, z);
        for (int i = 0; i < n; ++i) er[i] += fabs(e[i] + z[i]);
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += fabs(sb.W[i * n + j]);
        wn = fmax(wn, s);
        win = fmax(win, er[i]);
    }
    const double fl = (DBL_EPSILON / 2) * wn * win;
    // probes z = W x, |x_j| = 1 (all ones, alternating): the Om form's error grows with |Om^-1| |W|^2 (forming Om
    // squares cond W), which unit z do not show. Refine when one step contracts and its correction exceeds the floor.
    for (int pr = 0; pr < 2; ++pr) {
        double x[N2], z[N2], e[N2], t[N2], r[N2], d[N2], d1 = 0.0, d2 = 0.0;
        for (int j = 0; j < n; ++j) x[j] = (pr && (j & 1)) ? -1.0 : 1.0;
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += sb.W[i * n + j] * x[j];
            z[i] = s;
        }
        wt_j(sb.W, n, z, t);
        ominv(sb, n, t, e);
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n; ++i) {
                double s = z[i];
                for (int j = 0; j < n; ++j) s -= sb.W[i * n + j] * e[j];
                r[i] = s;
            }
            wt_j(sb.W, n, r, t);
            ominv(sb, n, t, d);
            double dm = 0.0;
            for (int i = 0; i < n; ++i) { dm = fmax(dm, fabs(d[i])); e[i] += d[i]; }
            (pass ? d2 : d1) = dm;
        }
        if (d2 < 0.5 * d1 && d1 > fl) return true;
    }
    return false;
}

bool GeneralSolver::setup(const Problem& p, BasisLookup fn, void* ctx) {
    FLATMPC_PROF_SCOPE(G_SETUP);
    for (ModalTable& t : modal_tables_) t.basis = nullptr;
    gap_basis_ = nullptr;
    arc_map_ok_ = warm_corrector_ = false;
    setup_failure = fn ? check_problem(p) : FLATMPC_STR("no BasisLookup");
    if (setup_failure) return false;
    problem_ = &p;
    basis_lookup_ = fn;
    basis_context_ = ctx;
    m_ = p.m;
    n_ = 0;
    for (int j = 0; j < m_; ++j) {
        chain_offset_[j] = n_;
        n_ += p.orders[j];
        chain_end_[j] = n_ - 1;
    }
    setup_failure = FLATMPC_STR("non-finite problem data");        // (check_problem skips R, Q, Qf with has_cost = 0, M without bounds)
    bool fin = true;
    for (int i = 0; i < n_; ++i)
        for (int j = 0; j < n_; ++j) fin = fin && isfinite(p.Q[i][j]) && (!p.has_Qf || isfinite(p.Qf[i][j]));
    for (int r = 0; r < m_; ++r)
        for (int j = 0; j < m_; ++j) fin = fin && isfinite(p.R[r][j]) && isfinite(p.M[r][j]);
    if (!fin) return false;
    setup_failure = FLATMPC_STR("Qf not PSD");
    if (p.has_Qf && !psd_factor(p.Qf, n_, Cf_)) return false;   // (terminal_defect's Cf)
    setup_failure = FLATMPC_STR("R not SPD");
    set_x0(p.x0);
    if (!r_factor(p, m_, Lc_)) return false;           // R = Lc Lc^T
    for (int c = 0; c < m_; ++c)                       // LiT = Lc^{-T}: Lc^T X = I
        for (int i = m_ - 1; i >= 0; --i) {
            double s = (i == c) ? 1.0 : 0.0;
            for (int k = i + 1; k < m_; ++k) s -= Lc_[k][i] * LiT_[k][c];
            LiT_[i][c] = s / Lc_[i][i];
        }
    double Mrow[MAXM][MAXM];                           // rows on vt: M Lc^-T
    for (int r = 0; r < m_; ++r)
        for (int k = 0; k < m_; ++k) {
            double s = 0.0;
            for (int j = 0; j < m_; ++j) s += p.M[r][j] * LiT_[j][k];
            Mrow[r][k] = s;
        }
    const auto ma = [&](int r, int k) {                // Mrow's terms
        double sa = 0.0;
        for (int j = 0; j < m_; ++j) sa += fabs(p.M[r][j] * LiT_[j][k]);
        return sa;
    };
    if ((setup_failure = build_rows(p, Mrow, ma, rows_, rhs_, bound_finite_, row_norm2_, &R_))) return false;
    for (int k = 0; k < 2 * m_; ++k) rhs_given_[k] = rhs_[k];
    for (int i = 0; i < n_; ++i) stop_scale_[i] = fabs(p.xf[i]);
    double V[MAXM * ((1 << MAXM) + MAXM)];
    if (box_vertices(p, rhs_, bound_finite_, V)) box_reach(p, V, stop_scale_);
    // clamp_u inverts M only when it is regular to rounding: kappa_inf(M) m EPS < 1 (box_vertices' rule)
    double A[MAXM * MAXM], Mi[MAXM * MAXM], mn = 0.0, mi = 0.0;
    for (int r = 0; r < m_; ++r) {
        double s = 0.0;
        for (int j = 0; j < m_; ++j) { A[r * MAXM + j] = p.M[r][j]; Mi[r * MAXM + j] = r == j; s += fabs(p.M[r][j]); }
        mn = fmax(mn, s);
    }
    m_regular_ = p.has_bounds && lu_solve(A, m_, MAXM, Mi, m_, MAXM);
    for (int r = 0; m_regular_ && r < m_; ++r) {
        double s = 0.0;
        for (int j = 0; j < m_; ++j) s += fabs(Mi[r * MAXM + j]);
        mi = fmax(mi, s);
    }
    m_regular_ = m_regular_ && mn * mi * m_ * DBL_EPSILON < 1.0;
    num_sets_ = 0;
    for_sets(m_, bound_finite_, [&](uint16_t) { ++num_sets_; return false; });
    uint32_t h = 2166136261u;                          // FNV-1a over the bytes of what H_S depends on
    auto mix = [&h](const void* v, size_t nb) {
        for (size_t i = 0; i < nb; ++i) h = (h ^ static_cast<const unsigned char*>(v)[i]) * 16777619u;
    };
    mix(&p.m, sizeof p.m);
    mix(p.orders, m_ * sizeof p.orders[0]);
    for (int i = 0; i < n_; ++i) mix(p.Q[i], n_ * sizeof p.Q[i][0]);
    for (int r = 0; r < m_; ++r) { mix(p.R[r], m_ * sizeof p.R[r][0]); mix(p.M[r], m_ * sizeof p.M[r][0]); }
    problem_hash_ = h;
    return true;
}

bool GeneralSolver::set_x0(const double* x0) {
    x0_ok_ = true;
    for (int i = 0; i < n_; ++i) { x0_[i] = x0[i]; x0_ok_ = x0_ok_ && isfinite(x0[i]); }
    return x0_ok_;
}


uint16_t GeneralSolver::set(int i) const {
    uint16_t out = 0;
    for_sets(m_, bound_finite_, [&](uint16_t S) { if (i-- == 0) { out = S; return true; } return false; });
    return out;
}

bool GeneralSolver::affine(uint16_t S, double P[MAXM][MAXM], double q[MAXM]) const {
    int idx[MAXM], na;
    double X[MAXM * (MAXM + 1)];
    return project(rows_, rhs_, m_, S, true, P, q, X, idx, &na);
}

// wt = -Bt^T lambda (Bt = B Lc^-T has the rows LiT_[j] at the chain ends)
void GeneralSolver::wt_at(const double* lam, double* wt) const {
    for (int k = 0; k < m_; ++k) {
        double s = 0.0;
        for (int j = 0; j < m_; ++j) s -= LiT_[j][k] * lam[chain_end_[j]];
        wt[k] = s;
    }
}

// out = H_S z for the augmented z = (s, lambda, 1)
void GeneralSolver::h_times(const double P[MAXM][MAXM], const double* q, const double* z, double* out) const {
    const int n = n_;
    const double* s = z;
    const double* lam = z + n;
    double wt[MAXM], vt[MAXM];
    wt_at(lam, wt);
    for (int i = 0; i < m_; ++i) {
        double a = q[i] * z[2 * n];
        for (int j = 0; j < m_; ++j) a += P[i][j] * wt[j];
        vt[i] = a;
    }
    for (int i = 0; i < n; ++i) {
        out[i] = 0.0;
        double b = 0.0;
        for (int j = 0; j < n; ++j) b -= 0.5 * (problem_->Q[i][j] + problem_->Q[j][i]) * s[j];
        out[n + i] = b;
    }
    for (int j = 0; j < m_; ++j) {
        double a = 0.0;
        for (int k = 0; k < m_; ++k) a += LiT_[j][k] * vt[k];
        out[chain_end_[j]] = a;
    }
    for (int j = 0; j < m_; ++j)
        for (int r = 0; r + 1 < problem_->orders[j]; ++r) {
            const int i = chain_offset_[j] + r;
            out[i] += s[i + 1];
            out[n + i + 1] -= lam[i];
        }
    out[2 * n] = 0.0;
}

bool GeneralSolver::hmat(uint16_t S, double* H) const {
    double P[MAXM][MAXM], q[MAXM], e[N2 + 1], o[N2 + 1];
    if (!affine(S, P, q)) return false;
    const int n2 = 2 * n_;
    for (int i = 0; i < m_; ++i) q[i] = 0.0;       // homogeneous (q may be inf for a basis key)
    for (int c = 0; c < n2; ++c) {
        for (int i = 0; i <= n2; ++i) e[i] = (i == c) ? 1.0 : 0.0;
        h_times(P, q, e, o);
        for (int i = 0; i < n2; ++i) H[i * n2 + c] = o[i];
    }
    return true;
}

// arc k of the structure (seq, tau): basis, projection, particular part
bool GeneralSolver::arc(int k, const uint16_t* seq, int N, const double* tau, Arc& a) const {
    FLATMPC_PROF_SCOPE(G_ARC);
    a.t0 = (k == 0) ? 0.0 : tau[k - 1];
    a.L = ((k == N - 1) ? problem_->T : tau[k]) - a.t0;
    a.S = seq[k];
    a.basis = basis_lookup_(basis_context_, basis_key(seq[k]));
    a.x = nullptr;
    if (!a.basis || a.basis->nc - a.basis->nz > NSD) { missing_basis_key_ = basis_key(seq[k]); return false; }   // (NSD: a table
                                                                                        // built larger)
    if (a.basis->hash != problem_hash_) { missing_basis_key_ = 0x8000u; return false; }   // a table of another problem (keys < 0x8000)
    if (!affine(seq[k], a.P, a.q)) return false;
    const SetBasis& b = *a.basis;
    const int n2 = 2 * n_, s1 = b.ns + b.nc;
    double f[MAXM];
    for (int j = 0; j < m_; ++j) {
        double s = 0.0;
        for (int k2 = 0; k2 < m_; ++k2) s += LiT_[j][k2] * a.q[k2];
        f[j] = s;                                      // (Bt q) at row chain_end_[j]
    }
    double w[N2] = {}, phi[N2];                        // phi = W^-1 z, z = f at the rows chain_end_: w = W^T J z
    if (b.refine_inverse) {
        for (int j = 0; j < m_; ++j) w[chain_end_[j]] = f[j];   // here w is z itself
        w_solve(b, n2, w, phi);
    } else {
        for (int j = 0; j < m_; ++j) {
            const double* r = b.W + (chain_end_[j] + n_) * n2;
            for (int c = 0; c < n2; ++c) w[c] -= r[c] * f[j];
        }
        ominv(b, n2, w, phi);
    }
    for (int i = 0; i < n2;) {
        if (i >= b.ns && i < s1) { a.yp[i] = phi[i]; ++i; continue; }   // centre: forcing
        const double al = b.re[i], be = b.im[i];
        if (be == 0.0) { a.yp[i] = -phi[i] / al; ++i; continue; }
        const double det = al * al + be * be;
        a.yp[i] = -(al * phi[i] - be * phi[i + 1]) / det;
        a.yp[i + 1] = -(be * phi[i] + al * phi[i + 1]) / det;
        i += 2;
    }
    return true;
}

// y <- e^{M L} y (column) or y <- y e^{M L} (row), M = [[Tc, aff ? yp_c : 0], [0, 0]], y has nc + 1
// entries; Tc = [[N, X], [0, Ls]] (SetBasis). Exact closed form (N^ni = 0):
//   y_s(L) = G0 y_s + G1 g_s,  y_N(L) = sum_{k<ni} N^k [y_N L^k/k! + g_N L^(k+1)/(k+1)! + X (G(k+1) y_s + G(k+2) g_s)]
// with the slow blocks' G(j) = L^j phi_j(Ls L) (phi_funcs), the sum by Horner in N; the row form is its
// transpose. No truncation, no substeps.
void GeneralSolver::exp_apply(const Arc& a, double L, double* y, bool row, bool aff) const {
    FLATMPC_PROF_SCOPE(G_EXP_APPLY);
    const SetBasis& b = *a.basis;
    const int nc = b.nc, nz = b.nz, ni = b.ni;
    if (nc == 0 || L == 0.0) return;
    const double* T = b.Tc;                            // row stride nc
    const double* g = a.yp + b.ns;
    const double* bre = b.re + b.ns;
    const double* bim = b.im + b.ns;
    const double af = aff ? (row ? 1.0 : y[nc]) : 0.0;
    double G[NSD][NPOLY + 2][2], fk[NPOLY + 2];
    int nb = 0, cb[NSD + 1];
    for (int c = nz; c < nc; c += (bim[c] != 0.0) ? 2 : 1) {
        phi_funcs(bre[c], bim[c], L, ni + 1, G[nb]);
        cb[nb++] = c;
    }
    cb[nb] = nc;
    fk[0] = 1.0;
    for (int k = 1; k <= ni + 1; ++k) fk[k] = fk[k - 1] * L / k;
    if (!row) {
        double acc[N2], v[N2], xs[N2];
        for (int k = ni - 1; k >= 0; --k) {
            for (int l = nz; l < nc; ++l) xs[l] = 0.0;
            for (int q = 0; q < nb; ++q) {
                const int c = cb[q], w = cb[q + 1] - c;
                col(G[q][k + 1], y + c, w, xs + c, 1.0);
                col(G[q][k + 2], g + c, w, xs + c, af);
            }
            for (int i = 0; i < nz; ++i) {
                double s = y[i] * fk[k] + af * g[i] * fk[k + 1];
                for (int l = nz; l < nc; ++l) s += T[i * nc + l] * xs[l];
                if (k < ni - 1)
                    for (int l = i + 1; l < nz; ++l) s += T[i * nc + l] * acc[l];
                v[i] = s;
            }
            for (int i = 0; i < nz; ++i) acc[i] = v[i];
        }
        for (int l = nz; l < nc; ++l) xs[l] = 0.0;
        for (int q = 0; q < nb; ++q) {
            const int c = cb[q], w = cb[q + 1] - c;
            col(G[q][0], y + c, w, xs + c, 1.0);
            col(G[q][1], g + c, w, xs + c, af);
        }
        for (int i = 0; i < nz; ++i) y[i] = acc[i];
        for (int l = nz; l < nc; ++l) y[l] = xs[l];
        return;
    }
    // row: w_k = r_N N^k; out_N = sum w_k L^k/k!, out_s = r_s G0 + sum (w_k X) G(k+1),
    // affine slot += sum (w_k g_N) L^(k+1)/(k+1)! + r_s G1 g_s + sum (w_k X) G(k+2) g_s
    double w[N2], wn[N2], out[N2 + 1], c[N2], t2[2];
    for (int i = 0; i <= nc; ++i) out[i] = 0.0;
    out[nc] = y[nc];
    for (int q = 0; q < nb; ++q) {
        const int c0 = cb[q], ww = cb[q + 1] - c0;
        rowa(G[q][0], y + c0, ww, out + c0);
        t2[0] = t2[1] = 0.0;
        rowa(G[q][1], y + c0, ww, t2);
        for (int l = 0; l < ww; ++l) out[nc] += af * t2[l] * g[c0 + l];
    }
    for (int i = 0; i < nz; ++i) w[i] = y[i];
    int lo = 0;                                        // w[0..lo) = 0 (w N^k moves down the staircase)
    for (int k = 0; k < ni; ++k) {
        while (lo < nz && w[lo] == 0.0) ++lo;
        double wg = 0.0;
        for (int i = lo; i < nz; ++i) { out[i] += w[i] * fk[k]; wg += w[i] * g[i]; }
        out[nc] += af * wg * fk[k + 1];
        for (int l = nz; l < nc; ++l) {
            double s = 0.0;
            for (int i = lo; i < nz; ++i) s += w[i] * T[i * nc + l];
            c[l] = s;
        }
        for (int q = 0; q < nb; ++q) {
            const int c0 = cb[q], ww = cb[q + 1] - c0;
            rowa(G[q][k + 1], c + c0, ww, out + c0);
            t2[0] = t2[1] = 0.0;
            rowa(G[q][k + 2], c + c0, ww, t2);
            for (int l = 0; l < ww; ++l) out[nc] += af * t2[l] * g[c0 + l];
        }
        if (k + 1 < ni) {
            for (int j = lo; j < nz; ++j) {
                double s = 0.0;
                for (int i = lo; i < j; ++i) s += w[i] * T[i * nc + j];
                wn[j] = s;
            }
            for (int i = lo; i < nz; ++i) w[i] = wn[i];
        }
    }
    for (int i = 0; i <= nc; ++i) y[i] = out[i];
}

// z (augmented, z[2n] = 1) at t0 + sig on arc a
// za (optional): za_i = sum_j |W_ij y_j|, the terms of z_i (its scale and rounding)
void GeneralSolver::z_at(const Arc& a, double sig, double* z, double* za) const {
    FLATMPC_PROF_SCOPE(G_Z_AT);
    const SetBasis& b = *a.basis;
    const int n2 = 2 * n_, ns = b.ns, nc = b.nc, s1 = ns + nc;
    const double* x = a.x;
    const double* cs = b.cs;
    double y[N2 + 1], E[4];
    for (int i = 0; i < ns;) {
        const int sz = modal_block_exp(b.re, b.im, i, sig, E);
        if (sz == 1) y[i] = E[0] * x[i] / cs[i] + a.yp[i];
        else {
            const double x0 = x[i] / cs[i], x1 = x[i + 1] / cs[i + 1];
            y[i] = E[0] * x0 + E[1] * x1 + a.yp[i];
            y[i + 1] = E[2] * x0 + E[3] * x1 + a.yp[i + 1];
        }
        i += sz;
    }
    if (nc) {                                          // [y_c; 1] in y[ns .. s1]
        for (int i = ns; i < s1; ++i) y[i] = x[i] / cs[i];
        y[s1] = 1.0;
        exp_apply(a, sig, y + ns, false, true);
    }
    for (int i = s1; i < n2;) {
        const int sz = modal_block_exp(b.re, b.im, i, sig - a.L, E);
        if (sz == 1) y[i] = E[0] * x[i] / cs[i] + a.yp[i];
        else {
            const double x0 = x[i] / cs[i], x1 = x[i + 1] / cs[i + 1];
            y[i] = E[0] * x0 + E[1] * x1 + a.yp[i];
            y[i + 1] = E[2] * x0 + E[3] * x1 + a.yp[i + 1];
        }
        i += sz;
    }
    matvec(b.W, n2, n2, y, z);
    z[n2] = 1.0;
    for (int i = 0; i < n2 && za; ++i) {
        double s = 0.0;
        for (int j = 0; j < n2; ++j) s += fabs(b.W[i * n2 + j] * y[j]);
        za[i] = s;
    }
}

void GeneralSolver::z_start(const uint16_t* seq, int N, const double* tau, int k, double* z) const {
    if (!arc(k, seq, N, tau, scratch_arc_)) { for (int i = 0; i <= 2 * n_; ++i) z[i] = 0.0; return; }
    scratch_arc_.x = result_->x[k];
    z_at(scratch_arc_, 0.0, z);
}

// Switching rows of set S (one solve for the projection and the multipliers): inactive rows ->
// gap a_r vt - b_r = G wt + g0; active rows -> -mu_r |a_r|^2. Both must stay <= 0. -1: singular Gram (no face)
int GeneralSolver::switching_rows(uint16_t S, int keys[2 * MAXM], double G[2 * MAXM][MAXM], double g0[2 * MAXM]) const {
    int idx[MAXM], na;
    double X[MAXM * (MAXM + 1)], P[MAXM][MAXM], q[MAXM];
    const int ldx = MAXM + 1;
    if (!project(rows_, rhs_, m_, S, true, P, q, X, idx, &na)) return -1;
    int nk = 0;
    for (int key = 0; key < 2 * m_; ++key) {
        if (!bound_finite_[key] || (S & (1u << key))) continue;
        keys[nk] = key;
        double c0 = -rhs_[key];
        for (int j = 0; j < m_; ++j) {
            double a = 0.0;
            for (int i = 0; i < m_; ++i) a += rows_[key][i] * P[i][j];
            G[nk][j] = a;
            c0 += rows_[key][j] * q[j];
        }
        g0[nk++] = c0;
    }
    for (int a = 0; a < na; ++a) {
        keys[nk] = idx[a];
        for (int j = 0; j < m_; ++j) G[nk][j] = -X[a * ldx + j] * row_norm2_[idx[a]];
        g0[nk++] = X[a * ldx + m_] * row_norm2_[idx[a]];
    }
    return nk;
}

// ---- wt on an arc as exponential-polynomials ----
// Channel j: wt_j(sig) = c_j + sum_k p_jk sig^k + sum_i Re[A_ji e^{lam_i (sig - anc_i)}] with the
// modal eigenvalues lam_i (stable: anchor 0, unstable: anchor L; a complex pair stores P, Q of
// A = P - iQ in its two slots) and the centre part e^{M sig} [c; 1], M = [[Tc, yp_c], [0, 0]],
// a polynomial of ni + 1 terms (M^(ni+1) = 0).
bool GeneralSolver::channels(const Arc& a, ArcFunction& F, const double (*Bx)[N2], int mx) const {
    FLATMPC_PROF_SCOPE(G_CHANNELS);
    const SetBasis& b = *a.basis;
    const int n = n_, n2 = 2 * n, ns = b.ns, nc = b.nc, s1 = ns + nc;
    double (*Bw)[N2] = F.amp;                          // wt = Bw y (y: modal coordinates); the
    const int mm = Bx ? mx : m_;                       // (Bx: the rows Bx z instead of wt)
    for (int j = 0; j < mm; ++j) {                     // centre columns stay Bw, the rest become
        for (int i = 0; i < n2; ++i) Bw[j][i] = Bx ? Bx[j][i] : 0.0;   // amplitudes in place
        for (int l = 0; !Bx && l < m_; ++l) {
            const double f = -LiT_[l][j];
            const double* Wr = b.W + (n + chain_end_[l]) * n2;
            for (int i = 0; i < n2; ++i) Bw[j][i] += f * Wr[i];
        }
        F.c[j] = 0.0;
    }
    F.basis = a.basis;
    F.L = a.L;
    F.m = mm;
    F.num_poly = F.num_slow_blocks = 0;
    for (int i = 0; i < n2;) {
        if (i == ns && nc) { i = s1; continue; }
        const double x0 = a.x[i] / b.cs[i];
        if (b.im[i] == 0.0) {
            for (int j = 0; j < mm; ++j) { F.c[j] += Bw[j][i] * a.yp[i]; F.amp[j][i] = Bw[j][i] * x0; }
            ++i;
        } else {
            const double x1 = a.x[i + 1] / b.cs[i + 1];
            for (int j = 0; j < mm; ++j) {
                const double b0 = Bw[j][i], b1 = Bw[j][i + 1];
                F.c[j] += b0 * a.yp[i] + b1 * a.yp[i + 1];
                F.amp[j][i] = b0 * x0 + b1 * x1;
                F.amp[j][i + 1] = b0 * x1 - b1 * x0;
            }
            i += 2;
        }
    }
    if (!nc) return true;
    const double* g = a.yp + ns;
    const int nz = b.nz, ni = b.ni;
    double v[N2 + 1], u[N2 + 1], y0[N2];
    for (int i = 0; i < nc; ++i) y0[i] = v[i] = a.x[ns + i] / b.cs[ns + i];
    v[nz] = 1.0;
    if (ni >= NPOLY) return false;
    F.num_poly = ni + 1;
    for (int k = 0; k <= ni; ++k) {                    // N part: v = M^k [c_N; 1] / k!, M = [[N, g_N], [0, 0]]
        for (int j = 0; j < mm; ++j) {
            double s = 0.0;
            for (int i = 0; i < nz; ++i) s += Bw[j][ns + i] * v[i];
            F.poly[j][k] = s;
        }
        matvec(b.Tc, nz, nc, v, u);
        for (int i = 0; i < nz; ++i) v[i] = (u[i] + g[i] * v[nz]) / (k + 1);
        v[nz] = 0.0;
    }
    // slow blocks: sum_k Re[A_k g_k(sig)] with A_0 = <Bw_s, y_s>, A_1 = <Bw_s, g_s> + <Bw_N X, y_s>,
    // A_(k+1) += <Bw_N N^k X, y_s>, A_(k+2) += <Bw_N N^k X, g_s>; <c, v> of a pair = P - iQ,
    // P = c0 v0 + c1 v1, Q = c0 v1 - c1 v0 (Re[(P - iQ) g] = c G v)
    F.slow_terms = ni + 2;
    F.nz = nz;
    for (int c = nz; c < nc; c += (b.im[ns + c] != 0.0) ? 2 : 1) F.slow_col[F.num_slow_blocks++] = c;
    if (!F.num_slow_blocks) return true;
    for (int j = 0; j < mm; ++j) {
        double r[N2], rn[N2], cx[N2];
        for (int q = 0; q < nc - nz; ++q)
            for (int k = 0; k < F.slow_terms; ++k) F.slow[j][q][k] = 0.0;
        for (int i = 0; i < nz; ++i) r[i] = Bw[j][ns + i];
        for (int k = 0; k < ni; ++k) {
            for (int l = nz; l < nc; ++l) {
                double s = 0.0;
                for (int i = 0; i < nz; ++i) s += r[i] * b.Tc[i * nc + l];
                cx[l] = s;
            }
            for (int q = 0; q < F.num_slow_blocks; ++q) {
                const int c = F.slow_col[q], w = ((q + 1 < F.num_slow_blocks) ? F.slow_col[q + 1] : nc) - c;
                double* s0 = F.slow[j][c - nz];
                double* s1 = F.slow[j][c - nz + w - 1];  // (= s0 for a real block, unused)
                if (k == 0) {
                    dot(Bw[j] + ns + c, y0 + c, w, s0, s1);
                    dot(Bw[j] + ns + c, g + c, w, s0 + 1, s1 + 1);
                }
                dot(cx + c, y0 + c, w, s0 + k + 1, s1 + k + 1);
                dot(cx + c, g + c, w, s0 + k + 2, s1 + k + 2);
            }
            for (int jj = 0; jj < nz; ++jj) {
                double s = 0.0;
                for (int i = 0; i < jj; ++i) s += r[i] * b.Tc[i * nc + jj];
                rn[jj] = s;
            }
            for (int i = 0; i < nz; ++i) r[i] = rn[i];
        }
    }
    return true;
}

// row function g0 + G wt on the arc of F
void GeneralSolver::row_fn(const ArcFunction& F, const double* G, double g0, RowFunction& f) const {
    const SetBasis& b = *F.basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    f.arc = &F;
    for (int j = 0; j < MAXM; ++j) f.G[j] = (j < m_) ? G[j] : 0.0;
    double c0 = g0, sc = 0.0, Lk = 1.0;
    for (int j = 0; j < m_; ++j) c0 += G[j] * F.c[j];
    for (int i = 0; i < n2; ++i)
        if (i < ns || i >= s1) sc += fabs(f.modal(i));
    for (int k = 0; k < F.num_poly; ++k) { sc += fabs(f.poly(k)) * Lk; Lk *= F.L; }
    f.c0 = c0;
    f.scale = sc + fabs(c0) + (F.num_slow_blocks ? slow_bound(f, 0, F.L, false) : 0.0);
}

// Slow blocks of the row f (F.slow): coefficients A (complex, F.slow_terms terms) of block q, differentiated
// nder times (d/dsig sum A_k g_k = sum A'_k g_k with A'_0 = lam A_0 + A_1, A'_k = A_(k+1))
void GeneralSolver::slow_coeffs(const RowFunction& f, int q, int nder, double (*A)[2]) const {
    const ArcFunction& F = *f.arc;
    const double lr = F.basis->re[F.basis->ns + F.slow_col[q]], li = F.basis->im[F.basis->ns + F.slow_col[q]];
    for (int k = 0; k < F.slow_terms; ++k) { A[k][0] = f.slow(q, k, 0); A[k][1] = f.slow(q, k, 1); }
    for (int d = 0; d < nder; ++d) {
        const double r0 = lr * A[0][0] - li * A[0][1] + A[1][0], i0 = lr * A[0][1] + li * A[0][0] + A[1][1];
        A[0][0] = r0; A[0][1] = i0;
        for (int k = 1; k < F.slow_terms; ++k) {
            A[k][0] = (k + 1 < F.slow_terms) ? A[k + 1][0] : 0.0;
            A[k][1] = (k + 1 < F.slow_terms) ? A[k + 1][1] : 0.0;
        }
    }
}

// bound of |slow part^(nder)| on [0, t] (t >= 0; |g_k(t)| <= t^k/k! e^{max(0, Re lam t)}), or with
// full = true the Taylor majorant at radius t (e^{|lam| t})
double GeneralSolver::slow_bound(const RowFunction& f, int nder, double t, bool full) const {
    const ArcFunction& F = *f.arc;
    double B = 0.0, A[NPOLY + 1][2];
    for (int q = 0; q < F.num_slow_blocks; ++q) {
        const double lr = F.basis->re[F.basis->ns + F.slow_col[q]], li = F.basis->im[F.basis->ns + F.slow_col[q]];
        slow_coeffs(f, q, nder, A);
        double s = 0.0, tk = 1.0;
        for (int k = 0; k < F.slow_terms; ++k) { s += sqrt(A[k][0] * A[k][0] + A[k][1] * A[k][1]) * tk; tk *= t / (k + 1); }
        B += s * xexp(full ? sqrt(lr * lr + li * li) * t : fmax(0.0, lr * t));
    }
    return B;
}

// fills a slot of modal_tables_ (-> modal_current_) for the arc of F at sig (and its bound factors of kind 1 or 2 at half-width h; kind 2:
// node [lo, hi] with midpoint sig)
void GeneralSolver::modal_table(const ArcFunction& F, double sig, double h, int kind, double lo, double hi) const {
    FLATMPC_PROF_SCOPE(G_MODAL_TABLE);
    const SetBasis& b = *F.basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    ModalTable* t = &modal_tables_[kind];
    for (int k = 1; kind == 0 && k < 3; ++k)          // kind 0 (e, cs only): any slot at this point
        if (modal_tables_[k].basis == F.basis && modal_tables_[k].S == b.S && modal_tables_[k].L == F.L && modal_tables_[k].sig == sig) t = &modal_tables_[k];
    modal_current_ = t;
    const bool at = (t->basis == F.basis && t->S == b.S && t->L == F.L && t->sig == sig);   // (S: attach() reuses addresses)
    if (at && (kind == 0 || (t->h == h && t->lo == lo && t->hi == hi))) return;
    for (int i = 0; i < n2; ++i) {
        if (i == ns && s1 > ns) { i = s1 - 1; continue; }
        const double re = b.re[i], om = b.im[i], anc = (i < ns) ? 0.0 : F.L, tt = sig - anc;
        if (!at) {
            t->e[i] = xexp(re * tt);
            if (om != 0.0) { t->e[i + 1] = t->e[i]; t->cs[i] = cos(om * tt); t->cs[i + 1] = sin(om * tt); }
        }
        if (kind == 1) t->bnd[i] = xexp(re * tt + sqrt(re * re + om * om) * h);
        if (kind == 2) t->bnd[i] = xexp(re * (((re > 0) ? hi : lo) - anc));
        if (om != 0.0) { t->bnd[i + 1] = t->bnd[i]; ++i; }
    }
    t->basis = F.basis; t->S = b.S; t->L = F.L; t->sig = sig;
    t->h = h; t->lo = lo; t->hi = hi;
}

// derivatives d[0..nd] of f at sig (closed form)
void GeneralSolver::row_derivs(const RowFunction& f, double sig, int nd, double* d) const {
    FLATMPC_PROF_SCOPE(G_ROW_DERIVS);
    const SetBasis& b = *f.arc->basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    for (int k = 0; k <= nd; ++k) d[k] = 0.0;
    d[0] = f.c0;
    modal_table(*f.arc, sig, 0.0, 0);
    for (int i = 0; i < n2;) {
        if (i == ns && s1 > ns) { i = s1; continue; }
        const double re = b.re[i], e = modal_current_->e[i];
        if (b.im[i] == 0.0) {
            double v = f.modal(i) * e;
            for (int k = 0; k <= nd; ++k) { d[k] += v; v *= re; }
            ++i;
        } else {
            const double om = b.im[i], c = modal_current_->cs[i], sn = modal_current_->cs[i + 1], P = f.modal(i), Q = f.modal(i + 1);
            double x = e * (P * c + Q * sn), y = e * (P * sn - Q * c);
            for (int k = 0; k <= nd; ++k) {
                d[k] += x;
                const double xn = re * x - om * y;
                y = re * y + om * x;
                x = xn;
            }
            i += 2;
        }
    }
    add_poly(f, sig, nd, d);
    add_slow(f, sig, nd, d);
}

// adds the derivatives 0..nd at sig of the slow blocks (sum_k Re[A_k g_k], closed form)
void GeneralSolver::add_slow(const RowFunction& f, double sig, int nd, double* d) const {
    const ArcFunction& F = *f.arc;
    for (int q = 0; q < F.num_slow_blocks; ++q) {
        double A[NPOLY + 1][2], gk[NPOLY + 2][2];
        const double lr = F.basis->re[F.basis->ns + F.slow_col[q]], li = F.basis->im[F.basis->ns + F.slow_col[q]];
        phi_funcs(lr, li, sig, F.slow_terms - 1, gk);
        for (int n = 0; n <= nd; ++n) {
            slow_coeffs(f, q, n, A);
            for (int k = 0; k < F.slow_terms; ++k) d[n] += A[k][0] * gk[k][0] - A[k][1] * gk[k][1];
        }
    }
}

// adds the derivatives 0..nd at sig of the centre polynomial: k! sum_j C(j, k) p_j sig^(j - k)
void GeneralSolver::add_poly(const RowFunction& f, double sig, int nd, double* d) const {
    const int np = f.arc->num_poly;
    double fk = 1.0;
    for (int k = 0; k <= nd && k < np; ++k) {
        double s = 0.0, c = 1.0, sp = 1.0;
        for (int j = k; j < np; ++j) {
            s += f.poly(j) * c * sp;
            c = c * (j + 1) / (j + 1 - k);
            sp *= sig;
        }
        d[k] += fk * s;
        fk *= k + 1;
    }
}

// One node [lo, hi] of branch_bound(): d = (f, f') at the midpoint m, *M2 >= |f''| on the node (modal
// envelopes, largest at the end nearer the anchor, plus the centre polynomial's second derivative
// bounded by its Taylor coefficients at m). Returns an upper bound of f on the node: the smaller of
// f(m) + |f'(m)| h + M2 h^2 / 2 and the same bound for the slow modes plus the envelopes
// |A| e^{Re lam (t - anc)} of the fast ones (|lam| h > 1), which only decay away from their anchor.
double GeneralSolver::node(const RowFunction& f, double lo, double hi, double* d, double* M2p) const {
    FLATMPC_PROF_SCOPE(G_NODE);
    const SetBasis& b = *f.arc->basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc, np = f.arc->num_poly;
    const double m = 0.5 * (lo + hi), h = 0.5 * (hi - lo), L = f.arc->L;
    double d0 = f.c0, d1 = 0.0, M2 = 0.0, v = f.c0, v1 = 0.0, M2s = 0.0, E = 0.0;
    modal_table(*f.arc, m, h, 2, lo, hi);
    for (int i = 0; i < n2;) {
        if (i == ns && s1 > ns) { i = s1; continue; }
        const double re = b.re[i], om = b.im[i], e = modal_current_->e[i], ee = modal_current_->bnd[i];
        double x, x1, A;
        if (om == 0.0) {
            const double u = f.modal(i);
            x = u * e; x1 = re * x; A = fabs(u);
            ++i;
        } else {
            const double P = f.modal(i), Q = f.modal(i + 1), c = modal_current_->cs[i], sn = modal_current_->cs[i + 1];
            x = e * (P * c + Q * sn);
            const double y = e * (P * sn - Q * c);
            x1 = re * x - om * y;
            A = sqrt(P * P + Q * Q);
            i += 2;
        }
        const double l2 = re * re + om * om;
        d0 += x; d1 += x1; M2 += A * l2 * ee;
        if (l2 * h * h > 1.0) E += A * ee;
        else { v += x; v1 += x1; M2s += A * l2 * ee; }
    }
    if (np > 0) {                                      // p''(m + t) = sum_k p^(k+2)(m) t^k / k!
        double pd[NPOLY + 1] = {0.0}, s = 0.0, hk = 1.0;
        add_poly(f, m, (np > 1) ? np - 1 : 1, pd);
        for (int k = 0; k + 2 < np; ++k) { s += fabs(pd[k + 2]) * hk; hk *= h / (k + 1); }
        d0 += pd[0]; d1 += pd[1]; M2 += s;
        v += pd[0]; v1 += pd[1]; M2s += s;
    }
    if (f.arc->num_slow_blocks) {                                    // slow blocks: exact f, f'; |f''| bound on [0, hi]
        double sd[2] = {0.0, 0.0};
        add_slow(f, m, 1, sd);
        const double s2 = slow_bound(f, 2, hi, false);
        d0 += sd[0]; d1 += sd[1]; M2 += s2;
        v += sd[0]; v1 += sd[1]; M2s += s2;
    }
    d[0] = d0;
    d[1] = d1;
    *M2p = M2;
    return fmin(d0 + fabs(d1) * h + 0.5 * M2 * h * h, v + fabs(v1) * h + 0.5 * M2s * h * h + E);
}

// root of f in [lo, hi] with f(lo) <= 0 < f(hi): safeguarded Newton
double GeneralSolver::row_root(const RowFunction& f, double lo, double hi) const {
    FLATMPC_PROF_SCOPE(G_ROW_ROOT);
    double x = 0.5 * (lo + hi), d[2];
    for (int it = 0; it < 200; ++it) {
        row_derivs(f, x, 1, d);
        if (d[0] <= 0.0) lo = x;
        else hi = x;
        double xn = (d[1] != 0.0) ? x - d[0] / d[1] : 0.5 * (lo + hi);
        if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
        if (xn <= lo || xn >= hi || xn == x) break;
        x = xn;
    }
    return 0.5 * (lo + hi);
}

// Branch and bound over the dyadic subintervals of [a, b], depth-first, left to right (no stack).
// A node [lo, hi] (midpoint m, half-width h) is cleared when its upper bound (node()) is at most
// the level, or when f is monotone on it (|f'(m)| >= M2 h; its maximum is then an end).
// first: the first point where f > thr; *root is the crossing of 0 that brackets it, *simple when
// f is increasing there. Otherwise: max f to within atol above max(level, floor), returned.
// NaN when f is not finite.
double GeneralSolver::branch_bound(const RowFunction& f, double a, double b, double thr, double atol, bool first,
                   double* root, bool* simple) const {
    FLATMPC_PROF_SCOPE(G_BRANCH_BOUND);
    const SetBasis& sb = *f.arc->basis;
    if (sb.nc == 2 * n_ && !f.arc->num_slow_blocks) return poly_branch_bound(f, a, b, thr, first, root, simple);
    const double minw = TEPS * problem_->T;
    double best = -HUGE_VAL;
    int level = 0;
    uint64_t k = 0;
    for (;;) {
        const double w = ldexp(b - a, -level), lo = a + (double)k * w;
        const double hi = (k + 1 == ((uint64_t)1 << level)) ? b : lo + w;
        const double m = 0.5 * (lo + hi), h = 0.5 * (hi - lo);
        double d[2], e[1], M2;
        const double ub = node(f, lo, hi, d, &M2);
        if (!(ub < HUGE_VAL) || !isfinite(d[0])) return NAN;   // non-finite data: every test fails
        const double lvl = first ? thr : fmax(fmax(best, d[0]), thr) + atol;
        best = fmax(best, d[0]);
        const bool inc = d[1] - M2 * h >= 0.0, dec = d[1] + M2 * h <= 0.0;
        bool leaf = true;
        if (ub <= lvl) {
        } else if (dec) {                              // max at lo
            if (!first) { row_derivs(f, lo, 0, e); best = fmax(best, e[0]); }
        } else if (inc || h <= minw || level >= 60) {
            row_derivs(f, hi, 0, e);
            best = fmax(best, e[0]);
            if (first && fmax(d[0], e[0]) > thr) {
                const double x1 = (!inc && d[0] > e[0]) ? m : hi;
                row_derivs(f, lo, 0, e);
                if (e[0] <= 0.0) { *root = row_root(f, lo, x1); *simple = inc; }
                else { *root = lo; *simple = false; }
                return 1.0;
            }
        } else {
            leaf = false;
        }
        if (!leaf) { ++level; k *= 2; continue; }      // descend to the left child
        while (level > 0 && (k & 1)) { --level; k >>= 1; }   // up while a right child
        if (level == 0) return first ? 0.0 : best;
        ++k;                                           // right sibling
    }
}

// branch_bound() for a pure polynomial row (a vertex arc: H nilpotent, no modes), exactly: the critical points
// are the roots of p', isolated from the roots of p'', ... (each derivative is monotone between the
// roots of the next one; one root per sign change, safeguarded Newton). Same contract as branch_bound().
double GeneralSolver::poly_branch_bound(const RowFunction& f, double a, double b, double thr, bool first, double* root,
                    bool* simple) const {
    FLATMPC_PROF_SCOPE(G_POLY_BRANCH_BOUND);
    const int np = f.arc->num_poly;
    double P[NPOLY] = {0.0}, Pl[NPOLY], Pd[NPOLY], x[NPOLY + 1], y[NPOLY + 1];
    for (int k = 0; k < np; ++k) P[k] = f.poly(k) + ((k == 0) ? f.c0 : 0.0);
    if (!isfinite(P[0])) return NAN;
    int lv = 0;                                        // Pl = p^(lv), Pd = p^(lv+1)
    auto level = [&](int l) {
        for (int k = 0; k < np; ++k) Pl[k] = P[k];
        for (int j = 0; j <= l; ++j) {
            for (int k = 0; k + j + 1 < np; ++k) Pd[k] = Pl[k + 1] * (k + 1);
            if (j < l) for (int k = 0; k + j + 1 < np; ++k) Pl[k] = Pd[k];
        }
        lv = l;
    };
    auto val = [&](int l, double t) { if (l != lv) level(l); return horner(Pl, np - l, t); };
    auto zero = [&](int l, double lo, double hi) { if (l != lv) level(l); return poly_zero(Pl, Pd, np - l, lo, hi); };
    level(0);
    int nx = 0;                                        // roots of p^(l) in (a, b), sorted, l = np-2 .. 1
    for (int l = np - 2; l >= 1; --l) {
        int ny = 0;
        double lo = a, vlo = val(l, a);
        for (int i = 0; i <= nx; ++i) {
            const double hi = (i < nx) ? x[i] : b, vhi = val(l, hi);
            if ((vlo < 0 && vhi > 0) || (vlo > 0 && vhi < 0)) y[ny++] = zero(l, lo, hi);
            lo = hi; vlo = vhi;
        }
        for (int i = 0; i < ny; ++i) x[i] = y[i];
        nx = ny;
    }
    // p is monotone between a, x[0..nx), b
    double best = -HUGE_VAL, lo = a, vlo = val(0, a);
    for (int i = 0; i <= nx; ++i) {
        const double hi = (i < nx) ? x[i] : b, vhi = val(0, hi);
        best = fmax(best, fmax(vlo, vhi));
        if (first && fmax(vlo, vhi) > thr) {
            if (vlo <= 0.0 && vhi > 0.0) { *root = zero(0, lo, hi); *simple = true; }
            else { *root = lo; *simple = false; }
            return 1.0;
        }
        lo = hi; vlo = vhi;
    }
    return first ? 0.0 : best;
}

// local scale of the Taylor sign tests: |lam| h <= 2 for the fastest mode
double GeneralSolver::taylor_scale(const SetBasis& b) const {
    double r = b.tc_norm;
    for (int i = 0; i < 2 * n_; ++i) r = fmax(r, sqrt(b.re[i] * b.re[i] + b.im[i] * b.im[i]));
    return fmin(problem_->T, 2.0 / fmax(r, 1e-300));
}

// Taylor coefficients cs[0..GN) at sig of the row g0 + G wt
void GeneralSolver::row_taylor(const ArcFunction& F, const double* G, double g0, double sig, double* cs) const {
    RowFunction f;
    row_fn(F, G, g0, f);
    row_derivs(f, sig, GN - 1, cs);
    double fk = 1.0;
    for (int k = 1; k < GN; ++k) { fk *= k; cs[k] /= fk; }
}

// ev: rows of a walk event, zero at sig by construction (as in tiers 1 and 2): their sign is that of the derivatives
bool GeneralSolver::lex_valid(uint16_t S, const ArcFunction& F, double sig, double h, double* tol, uint16_t ev) const {
    int keys[2 * MAXM], il;
    double G[2 * MAXM][MAXM], g0[2 * MAXM];
    const int nk = switching_rows(S, keys, G, g0);
    if (nk < 0) return false;
    for (int r = 0; r < nk; ++r)
        if (lead(F, G[r], g0[r], sig, h, &tol[r], &il, (ev >> keys[r]) & 1u) > 0) return false;
    return true;
}

// the minimiser's set just right of sig; tol[r] gets the lead() tolerances of its rows
bool GeneralSolver::lex_active_set(const ArcFunction& F, double sig, double h, uint16_t guess, uint16_t* out, double* tol,
                       uint16_t ev) const {
    FLATMPC_PROF_SCOPE(G_LEX_ACTIVE_SET);
    if (guess != 0xFFFFu && valid_set(guess, m_, bound_finite_) && lex_valid(guess, F, sig, h, tol, ev)) { *out = guess; return true; }
    return for_sets(m_, bound_finite_, [&](uint16_t S) {
        if (!lex_valid(S, F, sig, h, tol, ev)) return false;
        *out = S;
        return true;
    });
}

// R + a majorant of the row f's Taylor series at sig with radius h: sum_k |c_k| h^k <= it
double GeneralSolver::majorant(const ArcFunction& F, const RowFunction& f, double sig, double h) const {
    const SetBasis& b = *F.basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    double B = fabs(f.c0) + R_, x = 1.0;
    modal_table(F, sig, h, 1);
    for (int i = 0; i < n2;) {
        if (i == ns && s1 > ns) { i = s1; continue; }
        const double om = b.im[i];
        const double A = (om == 0.0) ? fabs(f.modal(i)) : sqrt(f.modal(i) * f.modal(i) + f.modal(i + 1) * f.modal(i + 1));
        B += A * modal_current_->bnd[i];
        i += (om == 0.0) ? 1 : 2;
    }
    for (int k = 0; k < F.num_poly; ++k) { B += fabs(f.poly(k)) * x; x *= fabs(sig) + h; }
    if (F.num_slow_blocks) B += slow_bound(f, 0, fabs(sig) + h, true);
    return B;
}

// Leading Taylor coefficient at sig of the row g0 + G wt (coefficients that matter at scale h;
// 0 if none), its order and the tolerance used; ev: the row is zero at sig by construction (a walk event), its
// value there (a root's rounding, amplified by nearly dependent rows) is not used
double GeneralSolver::lead(const ArcFunction& F, const double* G, double g0, double sig, double h, double* tolp,
                     int* ilead, bool ev) const {
    FLATMPC_PROF_SCOPE(G_LEAD);
    if (!ev) {   // cheap case: f(sig) above a bound of the tolerance (sum_k |c_k| h^k <= this sum)
        RowFunction f;
        row_fn(F, G, g0, f);
        const double B = majorant(F, f, sig, h);
        double d0;
        row_derivs(f, sig, 0, &d0);
        if (fabs(d0) > GTOL * B) { *tolp = GTOL * B; *ilead = 0; return d0; }
    }
    double cs[GN], tol = 0.0, hk = 1.0;
    row_taylor(F, G, g0, sig, cs);
    if (ev) cs[0] = 0.0;
    for (int k = 0; k < GN; ++k) { tol += fabs(cs[k]) * hk; hk *= h; }
    tol = GTOL * (tol + R_);
    *tolp = tol;
    *ilead = 0;
    hk = 1.0;
    for (int k = 0; k < GN; ++k, hk *= h)
        if (fabs(cs[k]) * hk > tol) { *ilead = k; return cs[k]; }
    return 0.0;
}

// Events of set S's switching rows on (sig, L] of the arc of F (a row whose leading Taylor
// coefficient at sig is positive switches at sig; when lex_valid(S) at sig just passed, lexed holds
// its row tolerances and none does): first root per row, *s1 the earliest. ev: the rows of the event at sig
// (lead()); *imm gets the rows already beyond tolerance at sig (order 0: not zero there). thrk: each event's row level.
int GeneralSolver::events(const ArcFunction& F, uint16_t S, double sig, double h, double* rootk, bool* simplek,
                    int* keyk, double* thrk, double* s1p, const double* lexed, uint16_t ev, uint16_t* imm) {
    FLATMPC_PROF_SCOPE(G_EVENTS);
    int keys[2 * MAXM], nc = 0;
    double G[2 * MAXM][MAXM], g0[2 * MAXM], s1 = HUGE_VAL;
    const int nk = switching_rows(S, keys, G, g0);
    for (int r = 0; r < nk; ++r) {
        double tol = lexed ? lexed[r] : 0.0;           // lexed: lex_valid(S) at sig passed, no lead > 0
        int ilead;
        if (!lexed && lead(F, G[r], g0[r], sig, h, &tol, &ilead, (ev >> keys[r]) & 1u) > 0) {
            rootk[nc] = sig; simplek[nc] = (ilead == 1); thrk[nc] = tol; keyk[nc++] = keys[r];
            if (sig < s1) s1 = sig;
            if (ilead == 0) *imm |= (uint16_t)(1u << keys[r]);
            continue;
        }
        RowFunction f;
        row_fn(F, G[r], g0[r], f);
        double root;
        bool simple;
        const double vt = GTOL * (f.scale + R_), thr = fmax(tol, vt);   // (vt: verify's tolerance without noise)
        walk_max_level_ = fmax(walk_max_level_, thr);
        walk_max_ratio_ = fmax(walk_max_ratio_, thr / vt);
        const double fb = (sig < F.L) ? branch_bound(f, sig, F.L, thr, 0.0, true, &root, &simple) : 0.0;
        if (fb != fb) return -1;
        if (fb > 0) {
            rootk[nc] = root; simplek[nc] = simple; thrk[nc] = thr; keyk[nc++] = keys[r];
            if (root < s1) s1 = root;
        }
    }
    *s1p = s1;
    return nc;
}

// Time from sig after which the row g0 + G wt has surely moved by more than E: the smallest d < h with
// |c_K| d^K - sum_{0<k<K} |c_k| d^k - B (d/h)^(K+1) >= E (Taylor terms c_k at sig; B >= sum_k |c_k| h^k, so the
// terms past K are at most B (d/h)^(K+1)), for the lowest order K that has one. h if none (the row may stay within E for the whole window).
double GeneralSolver::leave_time(const ArcFunction& F, const double* G, double g0, double sig, double h, double E) const {
    RowFunction f;
    row_fn(F, G, g0, f);
    const double B = majorant(F, f, sig, h);
    double c[GN];
    row_derivs(f, sig, 1, c);                              // a clear slope (the usual crossing) needs c_1 only
    int nk = 2;
    for (int K = 1; K < GN; ++K) {
        if (K == nk) { row_taylor(F, G, g0, sig, c); nk = GN; }
        if (c[K] == 0.0) continue;
        const double cK = fabs(c[K]);
        double d = 0.0;
        for (int it = 0; it < GN; ++it) {             // increasing fixed point: d stays below the smallest root
            double s = E, dk = d;
            for (int k = 1; k < K; ++k, dk *= d) s += fabs(c[k]) * dk;
            const double q = d / h, tail = (K == 1) ? B * q * q : (q > 0.0 ? B * xexp((K + 1) * xlog(q)) : 0.0);
            const double dn = (K == 1) ? (s + tail) / cK : xexp(xlog((s + tail) / cK) / K);
            if (!(dn < h)) { d = HUGE_VAL; break; }
            if (dn <= d) break;                       // the bound holds at d (else d is below the root: tighter)
            d = dn;
        }
        if (d < h) return d;
    }
    return h;
}

// Exact event walk of the pointwise H-minimiser along the current BVP solution -> walk_seq_/walk_tau_.
// Per arc of the iterate, the switching rows are exponential-polynomials: the first crossing is
// found by branch_bound() (certified, no grid), the set after it by the Taylor sign tests at the event.
bool GeneralSolver::event_walk(const uint16_t* seq, int N, const double* tau, double jd, int* ndeg) {
    FLATMPC_PROF_SCOPE(G_EVENT_WALK);
    const double T = problem_->T;
    *ndeg = 0;
    int ns = 0;
    if (!problem_->has_bounds) {
        walk_seq_[0] = 0;
        num_walk_arcs_ = 1;
        return true;
    }
    uint16_t S = 0xFFFFu, zev = 0;                   // zev: rows of the last event (at zt), zero there by construction
    double zt = -1.0, zdt = 0.0;                     // zdt: that event's time uncertainty (walk_tau_error_)
    ArcFunction F;
    walk_max_level_ = walk_max_ratio_ = 0.0;
    for (int ka = 0; ka < N; ++ka) {
        Arc& a = scratch_arc_;
        if (!arc(ka, seq, N, tau, a)) return false;
        a.x = result_->x[ka];
        if (!channels(a, F)) return false;
        const double h = taylor_scale(*a.basis), t0 = a.t0;
        double ltol[2 * MAXM];
        bool lexed = false;
        if (S == 0xFFFFu) {
            if (!lex_active_set(F, 0.0, h, 0, &S, ltol, 0)) return false;    // (a) initial set
            walk_seq_[ns++] = S;
            lexed = true;
        }
        double sig = 0.0;
        int stall = 0;
        // an event at the junction keeps its rows: the walk's event and the plan's junction are one when they agree to the
        // event's time uncertainty (as the corrector compares them); exact equality dropped rows zero by construction there
        if (fabs(zt - t0) > zdt) zev = 0;
        for (;;) {
            double rootk[2 * MAXM], thrk[2 * MAXM], s1 = HUGE_VAL;
            bool simplek[2 * MAXM];
            int keyk[2 * MAXM];
            uint16_t imm = 0;
            const int nc = events(F, S, sig, h, rootk, simplek, keyk, thrk, &s1, lexed ? ltol : nullptr, zev, &imm);
            lexed = false;
            if (nc < 0) return false;
            if (nc == 0) break;
            if (t0 + s1 >= T * (1 - TEPS)) break;
            const uint16_t S0 = S;
            const int ns0 = ns;
            if (!walk_next(
                    nc,
                    [&](int q, int* key, double* root, bool* simple) {
                        *key = keyk[q]; *root = rootk[q]; *simple = simplek[q];
                        return true;
                    },
                    s1, TEPS * T, imm, [&](uint16_t cand) { return valid_set(cand, m_, bound_finite_); },
                    [&](uint16_t guess, uint16_t zv, uint16_t* out) {
                        ++*ndeg;
                        return lexed = lex_active_set(F, s1, h, valid_set(guess, m_, bound_finite_) ? guess : 0xFFFFu, out, ltol, zv);
                    },
                    &zev, S, walk_seq_, walk_tau_, t0 + s1, ns, NA, &capacity_exceeded_, stall))
                return false;
            // the event's time uncertainty: the walk's grouping plus the time its rows take to move by their event
            // level, the junction residual Newton left (a row the plan zeroes at tau is within junction_residual_max_ of zero there) and
            // the continuity defect jd (the walk reads the left arc)
            zdt = TEPS * T;
            int keys[2 * MAXM];
            double G[2 * MAXM][MAXM], g0[2 * MAXM];
            const int nk = switching_rows(S0, keys, G, g0);
            for (int q = 0; q < nc; ++q)
                if (rootk[q] <= s1 + TEPS * T)
                    for (int r = 0; r < nk; ++r)
                        if (keys[r] == keyk[q]) zdt = fmax(zdt, TEPS * T + leave_time(F, G[r], g0[r], s1, h, thrk[q] + junction_residual_max_ + jd));
            if (ns > ns0) walk_tau_error_[ns - 2] = zdt;
            zt = t0 + s1;
            sig = s1;
        }
    }
    num_walk_arcs_ = ns;
    return true;
}

// The BVP's continuity defect at the junctions in row units: max |row on the left arc's end - row on the right arc's
// start| over each junction's switching rows (inactive side, as junction_rows). Newton's junction residual reads the right side;
// a row is not determined better than this (measured: 1e-11..1e-8, above junction_residual_max_, where the plan's and the walk's junction
// times differed beyond TEPS T + leave_time(junction_residual_max_) and where verify's rows exceeded its tolerance near a junction)
double GeneralSolver::junction_defect(const uint16_t* seq, int N, const double* tau) const {
    double jd = 0.0;
    for (int j = 1; j < N; ++j) {
        double zl[N2 + 1], zr[N2 + 1], wl[MAXM], wr[MAXM], G[2 * MAXM][MAXM], g0[2 * MAXM];
        int keys[2 * MAXM];
        Arc& a = scratch_arc_;
        if (!arc(j - 1, seq, N, tau, a)) return NAN;
        a.x = result_->x[j - 1];
        z_at(a, a.L, zl);
        z_start(seq, N, tau, j, zr);
        wt_at(zl + n_, wl);
        wt_at(zr + n_, wr);
        const uint16_t X = (uint16_t)(seq[j - 1] ^ seq[j]);
        for (int key = 0; key < 2 * m_; ++key) {
            if (!(X >> key & 1u)) continue;
            const int nk = switching_rows((seq[j] >> key & 1u) ? seq[j - 1] : seq[j], keys, G, g0);   // (junction_rows' side)
            for (int q = 0; q < nk; ++q) {
                if (keys[q] != key) continue;
                double d = 0.0;
                for (int c = 0; c < m_; ++c) d += G[q][c] * (wl[c] - wr[c]);
                if (d != d) return NAN;
                jd = fmax(jd, fabs(d));
            }
        }
    }
    return jd;
}

// How well the plan's switching rows are determined, in row units: the junction residuals the tau stop left
// (junction_newton's resid: a row's value at its own junction, zero at the exact junction time; Newton's exit bounds it by
// GTOL R, or BOXTOL R at a stall) plus junction_defect, the plan's measured row misfit across its junctions. No rounding term:
// re-rounding the BVP moves the rows by up to 70x BOXTOL R at plans the exact re-simulation certifies (the rows are
// noisier than any per-row tolerance there, while the plan is optimal), and the term bound gamma_{N 2n} S sat below
// that noise anyway, rejecting 48 certified plans and no wrong one (results/numerical_conditioning.md).
double GeneralSolver::junction_accuracy(const uint16_t* seq, int N, const double* tau) const {
    FLATMPC_PROF_SCOPE(G_JUNCTION_ACCURACY);
    double r = 0.0, z[N2 + 1], za[N2 + 1], wt[MAXM], l[MAXM], G[2 * MAXM][MAXM], g0[2 * MAXM];
    Arc a;
    for (int k = 0; k < N; ++k) {
        if (!arc(k, seq, N, tau, a)) return HUGE_VAL;
        a.x = result_->x[k];
        for (int e = 0; e < 2; ++e) {
            z_at(a, e ? a.L : 0.0, z, za);
            wt_at(z + n_, wt);
            for (int c = 0; c < m_; ++c) {             // |wt|'s terms: sum_j |LiT_jc| za(lambda at chain end j)
                l[c] = 0.0;
                for (int j = 0; j < m_; ++j) l[c] += fabs(LiT_[j][c]) * za[n_ + chain_end_[j]];
            }
            const uint16_t X = (uint16_t)(e || !k ? 0 : seq[k - 1] ^ seq[k]);   // (b): junction k, right arc's side
            for (int sd = 0; sd < (X ? 2 : 1); ++sd) {
                int keys[2 * MAXM];
                const int nk = switching_rows(seq[k - sd], keys, G, g0);
                for (int q = 0; q < nk; ++q) {
                    double t = fabs(g0[q]), j = g0[q];
                    for (int c = 0; c < m_; ++c) { t += fabs(G[q][c]) * l[c]; j += G[q][c] * wt[c]; }
                    if (t != t || j != j) return NAN;
                    if ((X >> keys[q] & 1u) && !(seq[k - sd] >> keys[q] & 1u)) r = fmax(r, fabs(j));
                }
            }
        }
    }
    // (a row at its junction is r, and the left arc's row differs by junction_defect)
    return r + junction_defect(seq, N, tau);
}

// max over the trajectory of the switching rows of each arc's own set (<= 0 at a PMP point). Returns the largest ratio
// of a row's max to its tolerance vt = GTOL (amplitude + R) + min(cerr, BOXTOL) amplitude + D (tier 1's event_tol(amp), the
// walk's event tolerance, plus the basis's costate-row error the builder measured, at most BOXTOL (above it the plan's
// own costate check, costate_gap, decides), plus D = junction_accuracy: a row is not determined better than the tau stop left it at its
// junction, nor than its junction defect); a box row (inactive: a gap in input units) is also held to
// BOXTOL R - D, so its true value is within the box acceptance. bb's max is within its level of the true one, a tenth of vt. *worst = the largest row max
double GeneralSolver::verify(const uint16_t* seq, int N, const double* tau, double D, double* worst) {
    FLATMPC_PROF_SCOPE(G_VERIFY);
    double q = 0.0;
    ArcFunction F;
    RowFunction f;
    *worst = HUGE_VAL;
    double w = 0.0;
    for (int ka = 0; ka < N; ++ka) {
        Arc& a = scratch_arc_;
        if (!arc(ka, seq, N, tau, a)) return HUGE_VAL;
        a.x = result_->x[ka];
        int keys[2 * MAXM];
        double G[2 * MAXM][MAXM], g0[2 * MAXM];
        const int nk = switching_rows(a.S, keys, G, g0);
        if (nk < 0) return HUGE_VAL;
        if (nk == 0) continue;
        if (!channels(a, F)) return HUGE_VAL;
        for (int r = 0; r < nk; ++r) {
            row_fn(F, G[r], g0[r], f);
            const double vt = GTOL * (f.scale + R_) + fmin(a.basis->costate_error, BOXTOL) * f.scale + D;
            const double v = branch_bound(f, 0.0, a.L, 0.1 * vt, 0.1 * vt, false, nullptr, nullptr);
            if (v != v) return HUGE_VAL;
            w = fmax(w, v);
            q = fmax(q, v / vt);
            if (!(a.S >> keys[r] & 1u)) q = fmax(q, (v + D) / (BOXTOL * R_));
        }
    }
    *worst = w;
    return (D <= BOXTOL * R_) ? q : HUGE_VAL;          // NaN fails
}

namespace {
// phi1(z) = (e^z - 1) / z for complex z = (zr, zi) with zr <= ~0
void cphi1(double zr, double zi, double* or_, double* oi) {
    if (zr * zr + zi * zi < 0.25) {                    // series: sum z^k / (k+1)!
        double tr = 1.0, ti = 0.0, sr = 1.0, si = 0.0;
        for (int k = 1; k < 20; ++k) {
            const double nr = (tr * zr - ti * zi) / (k + 1), ni = (tr * zi + ti * zr) / (k + 1);
            tr = nr; ti = ni;
            sr += tr; si += ti;
        }
        *or_ = sr; *oi = si;
        return;
    }
    const double e = xexp(zr), nr = e * cos(zi) - 1.0, ni = e * sin(zi), d = zr * zr + zi * zi;
    *or_ = (nr * zr + ni * zi) / d;
    *oi = (ni * zr - nr * zi) / d;
}
}  // namespace

// I_j = int_sa^sb wt_j on the arc of F (closed form): modes e^{lam (sa - anc)} len phi1(lam len)
// (stable) or e^{lam (sb - anc)} len phi1(-lam len) (unstable), plus the integrated polynomial
void GeneralSolver::w_integral(const ArcFunction& F, double sa, double sb, double* I) const {
    const SetBasis& b = *F.basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    const double len = sb - sa;
    for (int j = 0; j < m_; ++j) {
        double s = F.c[j] * len, ka = sa, kb = sb;
        for (int k = 0; k < F.num_poly; ++k) { s += F.poly[j][k] * (kb - ka) / (k + 1); ka *= sa; kb *= sb; }
        for (int q = 0; q < F.num_slow_blocks; ++q) {              // slow: int g_k = solver_(k+1)
            double ga[NPOLY + 2][2], gb[NPOLY + 2][2];
            const double lr = b.re[ns + F.slow_col[q]], li = b.im[ns + F.slow_col[q]];
            phi_funcs(lr, li, sa, F.slow_terms, ga);
            phi_funcs(lr, li, sb, F.slow_terms, gb);
            const double* s0 = F.slow[j][F.slow_col[q] - F.nz];
            const double* s1 = F.slow[j][F.slow_col[q] - F.nz + ((li != 0.0) ? 1 : 0)];
            for (int k = 0; k < F.slow_terms; ++k)
                s += s0[k] * (gb[k + 1][0] - ga[k + 1][0]) - ((li != 0.0) ? s1[k] : 0.0) * (gb[k + 1][1] - ga[k + 1][1]);
        }
        I[j] = s;
    }
    for (int i = 0; i < n2;) {
        if (i == ns && s1 > ns) { i = s1; continue; }
        const bool pair = b.im[i] != 0.0, st = i < ns;
        const double re = b.re[i], om = pair ? b.im[i] : 0.0, sg = st ? len : -len;
        const double t = st ? sa : sb - F.L, e = xexp(re * t), c = cos(om * t), sn = sin(om * t);
        double pr, pi;
        cphi1(re * sg, om * sg, &pr, &pi);
        const double gr = len * e * (c * pr - sn * pi), gi = len * e * (c * pi + sn * pr);   // e^{lam t} len phi1
        for (int j = 0; j < m_; ++j) {
            const double P = F.amp[j][i], Q = pair ? F.amp[j][i + 1] : 0.0;
            I[j] += P * gr + Q * gi;                   // Re[(P - iQ)(gr + i gi)]
        }
        i += pair ? 2 : 1;
    }
}

// I_j,k = int_0^L (L - s)^k / k! wt_j(s) ds, k < MAXK, on the arc of F (closed form, the moments e^{A(L-s)} B needs):
// a mode anchored at 0 gives L^(k+1) phi_(k+1)(lam L) = solver_(k+1)(L); one anchored at L (r = L - s) gives
// int_0^L r^k/k! e^{-lam r} dr = sum_i (-1)^i L^(k-i)/(k-i)! solver_(i+1)(L) of -lam; the centre polynomial's s^p gives
// p! L^(k+p+1)/(k+p+1)!, a slow block's g_p (the p-fold integral of its exponential) gives solver_(p+k+1)(L)
void GeneralSolver::w_moments(const ArcFunction& F, double I[MAXM][MAXK]) const {
    const SetBasis& b = *F.basis;
    const int n2 = 2 * n_, ns = b.ns, s1 = ns + b.nc;
    const double L = F.L;
    double Lp[NPOLY + MAXK], g[3 * MAXK + 2][2];      // Lp[i] = L^i / i!
    Lp[0] = 1.0;
    for (int i = 1; i < NPOLY + MAXK; ++i) Lp[i] = Lp[i - 1] * L / i;
    for (int j = 0; j < F.m; ++j)
        for (int k = 0; k < MAXK; ++k) {
            double s = F.c[j] * Lp[k + 1];
            for (int q = 0; q < F.num_poly; ++q) s += F.poly[j][q] * factorial(q) * Lp[k + q + 1];
            I[j][k] = s;
        }
    for (int q = 0; q < F.num_slow_blocks; ++q) {
        const double lr = b.re[ns + F.slow_col[q]], li = b.im[ns + F.slow_col[q]];
        phi_funcs(lr, li, L, F.slow_terms + MAXK - 1, g);
        for (int j = 0; j < F.m; ++j) {
            const double* s0 = F.slow[j][F.slow_col[q] - F.nz];
            const double* s1 = F.slow[j][F.slow_col[q] - F.nz + ((li != 0.0) ? 1 : 0)];
            for (int k = 0; k < MAXK; ++k)
                for (int p = 0; p < F.slow_terms; ++p)
                    I[j][k] += s0[p] * g[p + k + 1][0] - ((li != 0.0) ? s1[p] * g[p + k + 1][1] : 0.0);
        }
    }
    for (int i = 0; i < n2;) {
        if (i == ns && s1 > ns) { i = s1; continue; }
        const bool pair = b.im[i] != 0.0, st = i < ns;
        phi_funcs(st ? b.re[i] : -b.re[i], st ? b.im[i] : -b.im[i], L, MAXK, g);
        for (int k = 0; k < MAXK; ++k) {
            double gr = g[k + 1][0], gi = g[k + 1][1];
            if (!st) {
                gr = gi = 0.0;
                for (int l = 0; l <= k; ++l) {
                    const double f = (l % 2 ? -1.0 : 1.0) * Lp[k - l];
                    gr += f * g[l + 1][0];
                    gi += f * g[l + 1][1];
                }
            }
            for (int j = 0; j < F.m; ++j) I[j][k] += F.amp[j][i] * gr + (pair ? F.amp[j][i + 1] * gi : 0.0);
        }
        i += pair ? 2 : 1;
    }
}

// The input applied is eval_u's, made from the plan's lambda; eval_x's state must be the one that input drives. Per arc,
// in closed form (w_moments): the gap x(t1) - [e^{AL} x(t0) + int e^{A(t1-s)} B u ds], plus the state jump into the arc (from
// x0 at the first), carried to T with e^{As} >= 0 (entrywise, on the chains; so the sum at T bounds every arc end).
// Not implied by the other checks: a stiff set's basis rounding (|H W - W Lam| ~ EPS |H| |W|) integrated over a long arc
// moves the state rows against the input by far more than the BVP leaves (a cold accept off by 1.3e-6, J by 2e-6, with
// x(T) on xf to 3e-15). Returns max_i e_i / X, X = max |x_i| over x0, xf and the arc ends (the plan's state scale).
// A one-arc plan on a modal set (no centre: the MPC median step) is first bounded without evaluating it: the gap is
// int e^{A(L-s)} (E y(s))_x ds, E = H_S W - W Lam (its state rows, per column eps_c = max_i |E_ic|, once per set),
// so |gap_i| <= sum_l (e^{AL})_il sum_c eps_c int_0^L |y_c|, int_0^L |y_c| <= (|a_c| + |a_pair|) min(L, 1/|Re lam|) + |yp_c| L
// (|y_c(s)| <= |coefficients| e^{-|Re lam| |s - anchor|}). L = T and yp are fixed for the set, so per coefficient
// kap_c = (eps_c + eps_pair) min(T, 1/|Re lam|) / cs_c and the yp term are kept with the set (gap_basis_); the
// closed form runs only when that bound (against max |x0|, |xf| <= X) is not already within the tolerance.
// shortcut: the check's own rounding (~EPS times its terms) is not charged; it is far below BOXTOL X unless the arc's
// terms cancel by 1e8, upgrade: carry the terms' magnitudes as terminal_defect does (za).
double GeneralSolver::state_gap(const GeneralResult& R) {
    FLATMPC_PROF_SCOPE(G_STATE_GAP);
    const int n = n_, n2 = 2 * n;
    double e[MAXN], en[MAXN], z0[N2 + 1], z1[N2 + 1], I[MAXM][MAXK], Lp[MAXK + 1], X = 0.0;
    for (int i = 0; i < n; ++i) { e[i] = 0.0; z1[i] = x0_[i]; X = fmax(X, fmax(fabs(x0_[i]), fabs(problem_->xf[i]))); }
    if (R.narcs == 1) {
        Arc& a = scratch_arc_;
        if (!arc(0, R.S, 1, R.t1, a)) return HUGE_VAL;
        const SetBasis& b = *a.basis;
        if (b.nc == 0) {
            if (gap_basis_ != a.basis || gap_set_ != b.S || gap_L_ != a.L) {   // (a pointer + set key, as modal_tables_)
                double w[N2 + 1], o[N2 + 1], q0[MAXM] = {0.0, 0.0, 0.0, 0.0}, eps[N2];
                gap_yp_ = 0.0;
                for (int c = 0; c < n2; ++c) {
                    const int pc = (b.im[c] > 0.0) ? c + 1 : (b.im[c] < 0.0) ? c - 1 : c;   // pair partner
                    for (int i = 0; i < n2; ++i) w[i] = b.W[i * n2 + c];
                    w[n2] = 0.0;
                    h_times(a.P, q0, w, o);
                    double m = 0.0;                    // (W Lam)_ic = re W_ic - im_c W_i,pc
                    for (int i = 0; i < n; ++i) m = fmax(m, fabs(o[i] - (b.re[c] * w[i] - b.im[c] * b.W[i * n2 + pc])));
                    eps[c] = m;
                    gap_yp_ += m * fabs(a.yp[c]) * a.L;
                }
                for (int c = 0; c < n2; ++c) {
                    const int pc = (b.im[c] > 0.0) ? c + 1 : (b.im[c] < 0.0) ? c - 1 : c;
                    gap_factor_[c] = (eps[c] + (pc == c ? 0.0 : eps[pc])) * fmin(a.L, 1.0 / fabs(b.re[c])) / b.cs[c];
                }
                gap_basis_ = a.basis;
                gap_set_ = b.S;
                gap_L_ = a.L;
            }
            double sm = gap_yp_, ph = 0.0;
            for (int c = 0; c < n2; ++c) sm += gap_factor_[c] * fabs(R.x[0][c]);
            for (int j = 0; j < m_; ++j) {             // max_i sum_l (e^{AL})_il: a chain's first row
                double f = 0.0, t = 1.0;
                for (int d = 0; d <= chain_end_[j] - chain_offset_[j]; ++d) { f += t; t *= a.L / (d + 1); }
                ph = fmax(ph, f);
            }
            if (ph * sm <= BOXTOL * X) return ph * sm / X;
        }
    }
    ArcFunction F;
    for (int k = 0; k < R.narcs; ++k) {
        Arc& a = scratch_arc_;
        if (!arc(k, R.S, R.narcs, R.t1, a)) return HUGE_VAL;
        a.x = R.x[k];
        if (!channels(a, F)) return HUGE_VAL;
        for (int i = 0; i < n; ++i) z0[i] = z1[i];    // (the previous arc's end)
        z_at(a, 0.0, z1);
        for (int i = 0; i < n; ++i) { e[i] += fabs(z1[i] - z0[i]); z0[i] = z1[i]; }
        z_at(a, a.L, z1);
        w_moments(F, I);
        Lp[0] = 1.0;
        for (int i = 1; i <= MAXK; ++i) Lp[i] = Lp[i - 1] * a.L / i;
        for (int j = 0; j < m_; ++j)
            for (int i = chain_offset_[j]; i <= chain_end_[j]; ++i) {
                const int d = chain_end_[j] - i;             // int (L-s)^d/d! u_j, u = LiT vt, vt = P wt + q
                double x = 0.0, ei = 0.0;
                for (int c = 0; c < m_; ++c) {
                    double v = a.q[c] * Lp[d + 1];
                    for (int l = 0; l < m_; ++l) v += a.P[c][l] * I[l][d];
                    x += LiT_[j][c] * v;
                }
                for (int l = i; l <= chain_end_[j]; ++l) { x += Lp[l - i] * z0[l]; ei += Lp[l - i] * e[l]; }
                en[i] = ei + fabs(z1[i] - x);
                X = fmax(X, fabs(z1[i]));
            }
        for (int i = 0; i < n; ++i) e[i] = en[i];
    }
    double r = 0.0;
    for (int i = 0; i < n; ++i) {
        const double q = (e[i] > 0.0) ? e[i] / X : 0.0;
        if (!(q <= r)) r = q;                          // NaN propagates
    }
    return r;
}

// The plan's costate against its own state (tier 3's plans are made of the costate; state_gap checks the state side). Per
// arc in closed form: on the chains lambda_i' = -(Q x)_i - lambda_(i-1), so
//   lambda_i(L) = sum_(l <= i) (-1)^(i-l) [L^(i-l)/(i-l)! lambda_l(0) - int_0^L (L-s)^(i-l)/(i-l)! (Q x)_l ds]
// (w_moments' moments, the rows (Q x)_l as channels). The gaps, and the costate jumps at junctions, are carried to T with
// the kernel's moduli (entrywise >= 0) and returned relative to the plan's costate scale (max |lambda| over the arc
// ends), as state_gap does for the state. (In switching-row units the same rounding is magnified by |LiT|: 1e-12 relative
// gaps become 1e-4 R at plans the exact re-simulation certifies, as with junction_accuracy's rounding term.)
// shortcut: the check's own rounding is not charged (as state_gap), upgrade: carry the moments' term magnitudes.
double GeneralSolver::costate_gap(const GeneralResult& R) {
    FLATMPC_PROF_SCOPE(G_STATE_GAP);
    const int n = n_, n2 = 2 * n;
    double e[MAXN], en[MAXN], z0[N2 + 1], z1[N2 + 1], zp[N2 + 1], Lp[MAXK + 1], X = 0.0;
    double Bx[MAXM][N2], I[MAXM][MAXK], Iq[MAXN][MAXK];
    for (int i = 0; i < n; ++i) e[i] = 0.0;
    ArcFunction F;
    for (int k = 0; k < R.narcs; ++k) {
        Arc& a = scratch_arc_;
        if (!arc(k, R.S, R.narcs, R.t1, a)) return HUGE_VAL;
        a.x = R.x[k];
        const SetBasis& b = *a.basis;
        z_at(a, 0.0, z0);
        z_at(a, a.L, z1);
        for (int i = 0; i < n; ++i) X = fmax(X, fmax(fabs(z0[n + i]), fabs(z1[n + i])));
        if (k > 0)
            for (int i = 0; i < n; ++i) e[i] += fabs(z0[n + i] - zp[n + i]);
        for (int l0 = 0; l0 < n; l0 += MAXM) {          // moments of (Q x)_l, MAXM rows at a time
            const int mm = (n - l0 < MAXM) ? n - l0 : MAXM;
            for (int j = 0; j < mm; ++j)
                for (int c = 0; c < n2; ++c) {
                    double t = 0.0;
                    for (int q = 0; q < n; ++q) t += problem_->Q[l0 + j][q] * b.W[q * n2 + c];
                    Bx[j][c] = t;
                }
            if (!channels(a, F, Bx, mm)) return HUGE_VAL;
            w_moments(F, I);
            for (int j = 0; j < mm; ++j)
                for (int d = 0; d < MAXK; ++d) Iq[l0 + j][d] = I[j][d];
        }
        Lp[0] = 1.0;
        for (int i = 1; i <= MAXK; ++i) Lp[i] = Lp[i - 1] * a.L / i;
        for (int j = 0; j < m_; ++j)
            for (int i = chain_offset_[j]; i <= chain_end_[j]; ++i) {
                double pr = 0.0, ei = 0.0;
                for (int l = chain_offset_[j]; l <= i; ++l) {
                    const int d = i - l;
                    pr += ((d & 1) ? -1.0 : 1.0) * (Lp[d] * z0[n + l] - Iq[l][d]);
                    ei += Lp[d] * e[l];
                }
                en[i] = ei + fabs(z1[n + i] - pr);
            }
        for (int i = 0; i < n; ++i) { e[i] = en[i]; zp[n + i] = z1[n + i]; }
    }
    double r = 0.0;
    for (int i = 0; i < n; ++i) {
        const double q = (e[i] > 0.0) ? e[i] / X : 0.0;
        if (!(q <= r)) r = q;                          // NaN propagates
    }
    return r;
}

// lambda(0)'x0 - lambda(T)'s(T)
double GeneralSolver::end_terms(const uint16_t* seq, int N, const double* tau) const {
    FLATMPC_PROF_SCOPE(G_END_TERMS);
    double z0[N2 + 1], J = 0.0;
    z_start(seq, N, tau, 0, z0);
    for (int i = 0; i < n_; ++i) J += z0[n_ + i] * x0_[i] - zT_[n_ + i] * zT_[i];
    return J;
}

// Running cost in closed form (ends = end_terms()). Along an extremal d/dt (lambda's) = -s'Qs - |vt|^2 - mu'b (mu' (Mt vt - b) = 0),
// so int = 1/2 [lambda(0)'x0 - lambda(T)'s(T) - int mu'b dt] (the terminal cost: terminal_defect); mu is linear in wt
// on a saturated arc, and int wt = sum of modal phi1 terms + the integrated polynomial.
double GeneralSolver::cost(const uint16_t* seq, int N, const double* tau, double ends) {
    FLATMPC_PROF_SCOPE(G_COST);
    double J = ends, mub = 0.0;
    ArcFunction F;
    for (int ka = 0; ka < N; ++ka) {
        if (!seq[ka]) continue;
        Arc& a = scratch_arc_;
        if (!arc(ka, seq, N, tau, a)) return HUGE_VAL;
        a.x = result_->x[ka];
        if (!channels(a, F)) return HUGE_VAL;
        double I[MAXM];                                // int_0^L wt_j
        w_integral(F, 0.0, a.L, I);
        int keys[2 * MAXM];
        double G[2 * MAXM][MAXM], g0[2 * MAXM];
        const int nk = switching_rows(seq[ka], keys, G, g0);
        if (nk < 0) return HUGE_VAL;
        for (int r = 0; r < nk; ++r) {
            if (!(seq[ka] & (1u << keys[r]))) continue;   // active row: -mu |a|^2 = G wt + g0
            double v = g0[r] * a.L;
            for (int j = 0; j < m_; ++j) v += G[r][j] * I[j];
            mub -= rhs_[keys[r]] * v / row_norm2_[keys[r]];
        }
    }
    return 0.5 * (J - mub);
}

void GeneralSolver::scale_bounds(double kap) {
    FLATMPC_PROF_SCOPE(G_SCALE_BOUNDS);
    bound_scale_ = kap;
    for (int k = 0; k < 2 * m_; ++k) rhs_[k] = rhs_given_[k] * kap;
}

// max_t of (row r of the unscaled bounds) / bound along the current trajectory (exact max)
double GeneralSolver::max_bound_ratio(const uint16_t* seq, int N, const double* tau) {
    FLATMPC_PROF_SCOPE(G_MAX_BOUND_RATIO);
    double r = 0.0;
    ArcFunction F;
    RowFunction f;
    for (int ka = 0; ka < N; ++ka) {
        Arc& a = scratch_arc_;
        if (!arc(ka, seq, N, tau, a)) return HUGE_VAL;
        a.x = result_->x[ka];
        if (!channels(a, F)) return HUGE_VAL;
        for (int k = 0; k < 2 * m_; ++k) {
            if (!bound_finite_[k] || !(rhs_given_[k] > 0)) continue;
            double G[MAXM], g0 = 0.0;                  // rows_[k] (P wt + q) / rhs0
            for (int j = 0; j < m_; ++j) {
                double s = 0.0;
                for (int i = 0; i < m_; ++i) s += rows_[k][i] * a.P[i][j];
                G[j] = s / rhs_given_[k];
                g0 += rows_[k][j] * a.q[j] / rhs_given_[k];
            }
            row_fn(F, G, g0, f);
            // (to the box acceptance BOXTOL, in bound units: it only decides ratio <= 1 and seeds kappa)
            const double v = branch_bound(f, 0.0, a.L, -HUGE_VAL, BOXTOL, false, nullptr, nullptr);
            if (v != v) return HUGE_VAL;
            r = fmax(r, v);
        }
    }
    return r;
}

// ---- linear BVP for fixed junction times ----
// relation rows relation_[r] (r < n): [z coefficients (2n) | rhs (col N2) | nb sensitivity columns]
void GeneralSolver::init_relation() {
    for (int r = 0; r < n_; ++r) {
        for (int c = 0; c < NCOL; ++c) relation_[r][c] = 0;
        relation_[r][r] = 1;
        relation_[r][N2] = homogeneous_sweep_ ? 0.0 : x0_[r];             // (refine: x0's defect enters at junction 0)
    }
}

// Advance the relation from the start of arc a to its end (z-space at both ends).
bool GeneralSolver::sweep_arc(const Arc& a, int nb) {
    FLATMPC_PROF_SCOPE(G_SWEEP_ARC);
    const SetBasis& b = *a.basis;
    const int n = n_, n2 = 2 * n, ns = b.ns, nc = b.nc, s1 = ns + nc;
    const int c1 = N2 + 1 + nb;
    if (nc == n2) { sweep_vertex_arc(a); return reorthonormalize(c1); }
    double E[4], eu[N2];
    for (int i = s1; i < n2;) {                        // e^{-Lu L}: (e) or (e cos, e sin) per block
        const int sz = modal_block_exp(b.re, b.im, i, -a.L, E);
        eu[i] = E[0];
        if (sz == 2) eu[i + 1] = E[1];
        i += sz;
    }
    rel_times_winv(relation_, n, b.W, n2);                          // modal coordinates: rows W
    for (int r = 0; r < n; ++r) {
        double* t = relation_[r];
        double d = t[N2];
        for (int j = 0; j < ns; ++j) d -= t[j] * a.yp[j];
        for (int j = s1; j < n2; ++j) d -= t[j] * a.yp[j];
        for (int i = s1; i < n2;) {                    // unstable part anchored at the arc end
            const int sz = (b.im[i] == 0.0) ? 1 : 2;
            E[0] = E[3] = eu[i];
            if (sz == 2) { E[1] = eu[i + 1]; E[2] = -eu[i + 1]; }
            if (sz == 1) t[i] *= E[0];
            else {
                const double u0 = t[i] * E[0] + t[i + 1] * E[2], u1 = t[i] * E[1] + t[i + 1] * E[3];
                t[i] = u0;
                t[i + 1] = u1;
            }
            i += sz;
        }
        for (int j = s1; j < n2; ++j) d += t[j] * a.yp[j];
        if (nc) {                                      // centre: [c; 1] = e^{-M L} [eta_c; 1]
            const double tu = t[s1];                   // t[s1] is the row's affine slot meanwhile
            t[s1] = 0.0;
            exp_apply(a, -a.L, t + ns, true, true);
            d -= t[s1];
            t[s1] = tu;
        }
        t[N2] = d;
    }
    // eliminate the stable coefficients a with E_s a - eta_s = -yp_s (lower rows); the column of
    // a_i then holds the coefficients of eta_i
    double low[2][NCOL], *R[MAXN + 2], e1[MAXN + 2], e2[MAXN + 2];
    for (int r = 0; r < n; ++r) R[r] = relation_[r];
    R[n] = low[0];
    R[n + 1] = low[1];
    for (int i = 0; i < ns;) {
        const int sz = modal_block_exp(b.re, b.im, i, a.L, E);
        for (int l = 0; l < sz; ++l) {
            for (int c = 0; c < c1; ++c) low[l][c] = 0;
            low[l][i] = E[2 * l];
            if (sz == 2) low[l][i + 1] = E[2 * l + 1];
            low[l][N2] = -a.yp[i + l];
        }
        for (int r = 0; r < n + 2; ++r) e1[r] = e2[r] = 0.0;
        e1[n] = -1.0;
        if (sz == 1) {
            reflect(R, n + 1, n, i, c1, e1, nullptr);
        } else {
            e2[n + 1] = -1.0;
            reflect(R, n + 2, n, i, c1, e1, e2);
            R[n] = low[1];                             // low[0] is the pivot row of a_i
            e2[n] = e2[n + 1];
            reflect(R, n + 1, n, i + 1, c1, e2, nullptr);
            R[n] = low[0];
        }
        i += sz;
    }
    rel_times_winv_refined(relation_, n, b, n2);                        // back to z: eta = W^-1 z
    return reorthonormalize(c1);
}

// Vertex arc (every channel fixed: P = 0, H = [[A, 0], [-Q, -A^T]] nilpotent, forcing f = (Bt q, 0)),
// in z directly: C' = C e^{-HL} = sum_k w_k, w_k = C (-HL)^k / k!, d' = d + sum_k (w_k f) L / (k + 1)
// (= C int_0^L e^{-Hs} f ds). Finite sums: w_k = 0 for k >= the nilpotency index (<= 2 n).
void GeneralSolver::sweep_vertex_arc(const Arc& a) {
    FLATMPC_PROF_SCOPE(G_SWEEP_VERTEX_ARC);
    const int n = n_, n2 = 2 * n;
    double f[MAXM];
    for (int j = 0; j < m_; ++j) {
        double s = 0.0;
        for (int k = 0; k < m_; ++k) s += LiT_[j][k] * a.q[k];
        f[j] = s;                                      // (Bt q) at row chain_end_[j]
    }
    for (int r = 0; r < n; ++r) {
        double* row = relation_[r];
        double w[N2], v[N2], d = row[N2];
        for (int j = 0; j < n2; ++j) w[j] = row[j];
        for (int k = 0; k <= n2; ++k) {
            double wf = 0.0, nz = 0.0;
            for (int j = 0; j < m_; ++j) wf += w[chain_end_[j]] * f[j];
            d += wf * a.L / (k + 1);
            if (k) for (int j = 0; j < n2; ++j) row[j] += w[j];
            for (int j = 0; j < n2; ++j) v[j] = 0.0;   // v = w H: s-part w_s A - w_l Q, l-part -w_l A^T
            for (int i = 0; i < n; ++i)
                if (w[n + i] != 0.0)                   // (w_l vanishes after the longest chain's steps)
                    for (int j = 0; j < n; ++j) v[j] -= w[n + i] * 0.5 * (problem_->Q[i][j] + problem_->Q[j][i]);
            for (int j = 0; j < m_; ++j)
                for (int q = 0; q + 1 < problem_->orders[j]; ++q) {
                    const int i = chain_offset_[j] + q;
                    v[i + 1] += w[i];
                    v[n + i] -= w[n + i + 1];
                }
            const double c = -a.L / (k + 1);
            for (int j = 0; j < n2; ++j) { w[j] = c * v[j]; nz += fabs(w[j]); }
            if (nz == 0.0) break;
        }
        row[N2] = d;
    }
}

// re-orthonormalise the relation rows (modified Gram-Schmidt, twice), same ops on rhs/sensitivities
bool GeneralSolver::reorthonormalize(int c1) {
    FLATMPC_PROF_SCOPE(G_REORTHONORMALIZE);
    const int n = n_, n2 = 2 * n;
    for (int i = 0; i < n; ++i) {
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < i; ++k) {
                const double s = dot(n2, relation_[i], relation_[k]);
                axpy(n2, s, relation_[k], relation_[i]);
                axpy(c1 - N2, s, relation_[k] + N2, relation_[i] + N2);
            }
        const double nn = sqrt(dot(n2, relation_[i], relation_[i]));
        if (nn == 0.0) return false;
        for (int j = 0; j < n2; ++j) relation_[i][j] = (relation_[i][j] / nn);
        for (int j = N2; j < c1; ++j) relation_[i][j] = (relation_[i][j] / nn);
    }
    return true;
}

// Vector-field jump (f_{j-1} - f_j)(z(tau_j)) = (Bt (vt_{j-1} - vt_j), 0): only the chain-end
// entries chain_end_[i] are nonzero; D[i] holds them.
void GeneralSolver::jump(const uint16_t* seq, int N, const double* tau, int j, double* D) const {
    FLATMPC_PROF_SCOPE(G_JUMP);
    double z[N2 + 1], wt[MAXM], P[MAXM][MAXM], q[MAXM], dv[MAXM];
    z_start(seq, N, tau, j, z);
    wt_at(z + n_, wt);
    for (int side = 0; side < 2; ++side) {
        affine(seq[j - 1 + side], P, q);
        for (int i = 0; i < m_; ++i) {
            double s = q[i];
            for (int k = 0; k < m_; ++k) s += P[i][k] * wt[k];
            dv[i] = side ? dv[i] - s : s;
        }
    }
    for (int jj = 0; jj < m_; ++jj) {
        double s = 0.0;
        for (int k = 0; k < m_; ++k) s += LiT_[jj][k] * dv[k];
        D[jj] = s;
    }
}

// sensitivity column of junction k enters the relation at tau_k (jumps of the block in Dj_)
void GeneralSolver::inject(int k, int b0, int nb) {
    if (!nb || k < 1 || k - 1 < b0 || k - 1 >= b0 + nb) return;
    const int col = N2 + 1 + (k - 1 - b0);
    for (int r = 0; r < n_; ++r) {
        double s = 0.0;
        for (int i = 0; i < m_; ++i) s += relation_[r][chain_end_[i]] * Dj_[k - 1 - b0][i];
        relation_[r][col] += s;
    }
}

bool GeneralSolver::advance(const uint16_t* seq, int N, const double* tau, int k, int b0, int nb) {
    inject(k, b0, nb);
    if (!defect_jump(seq, N, tau, k) || !arc(k, seq, N, tau, scratch_arc_)) return false;
    if (homogeneous_sweep_ || unit_x0_map_) make_homogeneous(scratch_arc_);
    return sweep_arc(scratch_arc_, nb);
}

// plan defect at junction k of result_->x on (seq, tau): z_k(tau_k^+) - z_{k-1}(tau_k^-); k = 0: (s_0(0) - x0, 0)
bool GeneralSolver::plan_defect(const uint16_t* seq, int N, const double* tau, int k, double* d) const {
    Arc a;
    double z[N2 + 1], w[N2 + 1];
    if (!arc(k, seq, N, tau, a)) return false;
    a.x = result_->x[k];
    z_at(a, 0.0, z);
    if (k == 0)
        for (int i = 0; i < n_; ++i) { w[i] = x0_[i]; w[n_ + i] = z[n_ + i]; }
    else {
        if (!arc(k - 1, seq, N, tau, a)) return false;
        a.x = result_->x[k - 1];
        z_at(a, a.L, w);
    }
    for (int i = 0; i < 2 * n_; ++i) d[i] = z[i] - w[i];
    return true;
}

// correction sweep (homogeneous_sweep_): the relation at tau_k^+ takes the plan's defect, delta(tau_k^+) = delta(tau_k^-) - D_k
bool GeneralSolver::defect_jump(const uint16_t* seq, int N, const double* tau, int k) {
    if (!homogeneous_sweep_) return true;
    double D[N2];
    if (!plan_defect(seq, N, tau, k, D)) return false;
    for (int r = 0; r < n_; ++r) {
        double s = 0.0;
        for (int j = 0; j < 2 * n_; ++j) s += relation_[r][j] * D[j];
        relation_[r][N2] -= s;
    }
    return true;
}

// the correction is homogeneous: no particular part, no forcing
void GeneralSolver::make_homogeneous(Arc& a) const {
    for (int i = 0; i < 2 * n_; ++i) a.yp[i] = 0.0;
    for (int i = 0; i < m_; ++i) a.q[i] = 0.0;
}

bool GeneralSolver::forward(const uint16_t* seq, int N, const double* tau, int b0, int nb, int* stride) {
    FLATMPC_PROF_SCOPE(G_FORWARD);
    const int st = (N + NCK) / NCK;                    // ceil((N + 1) / NCK)
    const int w = N2 + 1 + nb;
    // A later block of sensitivities() (b0 > 0) resumes at the last checkpoint up to its first junction b0 + 1: before it, the
    // block's columns are zero (exactly: zero columns stay zero through every row operation) and the rest of the
    // relation is the previous block's, at the same junction times.
    const int k0 = b0 > 0 ? (b0 + 1) / st * st : 0;
    if (k0 == 0) init_relation();
    for (int c = 0; c < k0 / st; ++c)
        for (int r = 0; r < n_; ++r)
            for (int j = N2 + 1; j < w; ++j) checkpoints_[c][r][j] = 0.0;
    if (k0 > 0)
        for (int r = 0; r < n_; ++r)
            for (int c = 0; c < w; ++c) relation_[r][c] = checkpoints_[k0 / st - 1][r][c];
    for (int k = k0; k <= N; ++k) {
        if (k > k0 && k % st == 0)
            for (int r = 0; r < n_; ++r)
                for (int c = 0; c < w; ++c) checkpoints_[k / st - 1][r][c] = relation_[r][c];
        if (k < N && !advance(seq, N, tau, k, b0, nb)) return false;
    }
    *stride = st;
    return true;
}

// relation at tau_k^+ (start of arc k) from the nearest stored one
bool GeneralSolver::load_relation(const uint16_t* seq, int N, const double* tau, int k, int stride, int b0, int nb) {
    FLATMPC_PROF_SCOPE(G_LOAD_RELATION);
    const int c = k / stride, w = N2 + 1 + nb;
    if (c == 0) init_relation();
    else
        for (int r = 0; r < n_; ++r) {
            for (int j = 0; j < w; ++j) relation_[r][j] = checkpoints_[c - 1][r][j];
        }
    for (int j = c * stride; j < k; ++j)
        if (!advance(seq, N, tau, j, b0, nb)) return false;
    inject(k, b0, nb);                                 // relation at tau_k^+
    return defect_jump(seq, N, tau, k);
}

// Terminal conditions with the relation at T: s(T) = xf, or lambda(T) = Qf (s(T) - xf).
// Column 0 (rhs) -> zT (if given); sensitivity columns (homogeneous) -> Z_.
// zp (refine): the plan's z(T); column 0 is then the correction delta with zp + delta meeting the condition.
bool GeneralSolver::terminal(int nb, double* zT, const double* zp) {
    FLATMPC_PROF_SCOPE(G_TERMINAL);
    const int n = n_;
    const bool qf = problem_->has_Qf;
    static const double zero[MAXN] = {};
    const double* xf = unit_x0_map_ ? zero : problem_->xf;           // (solve_bvp_one_arc's map columns: homogeneous)
    double cs[MAXN], cl[MAXN];
    for (int r = 0; r < n; ++r) {
        double* row = relation_[r];
        for (int j = 0; j < n; ++j) { cs[j] = row[j]; cl[j] = row[n + j]; }
        double d = row[N2];
        for (int j = 0; j < n; ++j) {
            if (qf) {
                double s = cs[j], u = 0.0;
                for (int i = 0; i < n; ++i) {
                    const double q = 0.5 * (problem_->Qf[i][j] + problem_->Qf[j][i]);
                    s += cl[i] * q;
                    u += q * (zp ? zp[i] - xf[i] : xf[i]);
                }
                row[j] = s;
                if (zp) d -= cl[j] * (u - zp[n + j]);  // delta_l = Qf delta_s + Qf (s_p - xf) - lambda_p
                else d += cl[j] * u;
            } else {
                row[j] = cl[j];
                d -= cs[j] * (zp ? xf[j] - zp[j] : xf[j]);
            }
        }
        row[N2] = d;
    }
    if (!lu_solve(&relation_[0][0], n, NCOL, &relation_[0][N2], 1 + nb, NCOL)) return false;
    for (int c = 0; c <= nb; ++c) {
        double z[N2];
        for (int i = 0; i < n; ++i) {
            const double v = relation_[i][N2 + c];
            if (qf) z[i] = v;
            else { z[i] = (c > 0) ? 0.0 : zp ? xf[i] - zp[i] : xf[i]; z[n + i] = v; }
        }
        if (qf)
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int j = 0; j < n; ++j)
                    s += 0.5 * (problem_->Qf[i][j] + problem_->Qf[j][i]) * (z[j] - ((c > 0) ? 0.0 : zp ? xf[j] - zp[j] : xf[j]));
                z[n + i] = (zp && c == 0) ? s - zp[n + i] : s;
            }
        for (int i = 0; i < 2 * n; ++i) {
            if (c > 0) Z_[i][c - 1] = (real)z[i];
            else if (zT) zT[i] = z[i];
        }
    }
    return true;
}

// recover()'s end rows for refine(), in z units: W_s (E_s a - eta_s) = 0 for the rhs column (the defects it
// corrects are z-space misfits; the modal rows weight them by W's column norms, up to 3e3 in TINY)
void GeneralSolver::end_rows(const Arc& a, const double* eta) {
    const SetBasis& b = *a.basis;
    const int n2 = 2 * n_, ns = b.ns;
    double E[4], lr[N2];
    for (int r = 0; r < n2; ++r) {
        for (int i = 0; i < ns;) {
            const int sz = modal_block_exp(b.re, b.im, i, a.L, E);
            for (int m = 0; m < sz; ++m) {
                double s = 0.0;
                for (int l = 0; l < sz; ++l) s += b.W[r * n2 + i + l] * E[2 * l + m];
                lr[i + m] = s;
            }
            i += sz;
        }
        double lc = 0.0;
        for (int i = 0; i < ns; ++i) lc += b.W[r * n2 + i] * (eta[i] - a.yp[i]);
        for (int j = 0; j < ns; ++j) {                // Givens: rotate the row into R row j
            if (lr[j] == 0.0) continue;
            const double rj = relation_[j][j], hh = sqrt(rj * rj + lr[j] * lr[j]);
            const double cg = rj / hh, sg = lr[j] / hh;
            for (int k = j; k < ns; ++k) {
                const double u = relation_[j][k], w = lr[k];
                relation_[j][k] = (cg * u + sg * w);
                lr[k] = -sg * u + cg * w;
            }
            const double u = relation_[j][N2];
            relation_[j][N2] = (cg * u + sg * lc);
            lc = -sg * u + cg * lc;
        }
    }
}

// Backward step over arc a: given z(t1) (zb for the BVP column, Z_ for nb homogeneous
// sensitivity columns) and the relation at t0 in relation_, solve for the arc coefficients
// (-> xout for the BVP column) and replace the columns by z(t0).
bool GeneralSolver::recover(const Arc& a, int nb, bool aff, double* xout, double* zb) {
    FLATMPC_PROF_SCOPE(G_RECOVER);
    const SetBasis& b = *a.basis;
    const int n = n_, n2 = 2 * n, ns = b.ns, nc = b.nc, s1 = ns + nc;
    const int ncols = aff ? 1 : nb, c0 = aff ? N2 : N2 + 1;
    if (ns > n) return false;
    double E[4], t[N2];
    // per column: eta = W^-1 z(t1) -> (eta_s | c | u0), u0 = y_u(t0)
    for (int c = 0; c < ncols; ++c) {
        double y[N2], e[N2 + 1];
        for (int i = 0; i < n2; ++i) y[i] = aff ? zb[i] : (double)Z_[i][c];
        w_solve(b, n2, y, e);
        if (nc) {
            double v[N2 + 1];
            for (int i = 0; i < nc; ++i) v[i] = e[ns + i];
            v[nc] = aff ? 1.0 : 0.0;
            exp_apply(a, -a.L, v, false, aff);
            for (int i = 0; i < nc; ++i) e[ns + i] = v[i];
        }
        if (aff) for (int i = s1; i < n2; ++i) e[i] -= a.yp[i];    // b
        if (aff && xout) for (int i = ns; i < n2; ++i) xout[i] = (e[i] * b.cs[i]);
        for (int i = s1; i < n2;) {
            const int sz = modal_block_exp(b.re, b.im, i, -a.L, E);
            if (sz == 1) e[i] = E[0] * e[i];
            else {
                const double u0 = E[0] * e[i] + E[1] * e[i + 1], u1 = E[2] * e[i] + E[3] * e[i + 1];
                e[i] = u0;
                e[i + 1] = u1;
            }
            i += sz;
        }
        if (aff) for (int i = s1; i < n2; ++i) e[i] += a.yp[i];
        for (int i = 0; i < n2; ++i) {
            if (aff) zb[i] = e[i];
            else Z_[i][c] = (real)e[i];
        }
    }
    // upper rows: (C W)_s a = rhs - (C W)_s yp_s - (C W)_c c - (C W)_u u0
    rel_times_winv(relation_, n, b.W, n2);
    for (int r = 0; r < n; ++r) {
        double* row = relation_[r];
        for (int c = 0; c < ncols; ++c) {
            double s = row[c0 + c];
            if (aff) for (int j = 0; j < ns; ++j) s -= row[j] * a.yp[j];
            for (int j = ns; j < n2; ++j) s -= row[j] * (aff ? zb[j] : (double)Z_[j][c]);
            row[c0 + c] = s;
        }
    }
    // QR of the upper a-part (Householder), then absorb the lower rows E_s a = eta_s - yp_s
    for (int k = 0; k < ns; ++k) {
        double v[MAXN], sg = 0.0;
        for (int r = k; r < n; ++r) { v[r] = relation_[r][k]; sg += v[r] * v[r]; }
        sg = sqrt(sg);
        if (sg == 0.0) continue;
        const double alpha = (v[k] > 0) ? -sg : sg;
        v[k] -= alpha;
        double vv = 0.0;
        for (int r = k; r < n; ++r) vv += v[r] * v[r];
        if (vv == 0.0) continue;
        for (int c = k; c < c0 + ncols; ++c) {
            if (c >= ns && c < c0) continue;
            double s = 0.0;
            for (int r = k; r < n; ++r) s += v[r] * relation_[r][c];
            s *= 2.0 / vv;
            for (int r = k; r < n; ++r) relation_[r][c] = (relation_[r][c] - s * v[r]);
        }
    }
    if (homogeneous_sweep_) end_rows(a, zb);
    else
        for (int i = 0; i < ns;) {
            const int sz = modal_block_exp(b.re, b.im, i, a.L, E);
            for (int l = 0; l < sz; ++l) {
                double lr[N2], lc[NB + 1];
                for (int j = 0; j < ns; ++j) lr[j] = 0.0;
                lr[i] = E[2 * l];
                if (sz == 2) lr[i + 1] = E[2 * l + 1];
                for (int c = 0; c < ncols; ++c)
                    lc[c] = aff ? zb[i + l] - a.yp[i + l] : (double)Z_[i + l][c];
                for (int j = i; j < ns; ++j) {        // Givens: rotate the row into R row j
                    if (lr[j] == 0.0) continue;
                    const double rj = relation_[j][j], hh = sqrt(rj * rj + lr[j] * lr[j]);
                    const double cg = rj / hh, sg = lr[j] / hh;
                    for (int k = j; k < ns; ++k) {
                        const double u = relation_[j][k], w = lr[k];
                        relation_[j][k] = (cg * u + sg * w);
                        lr[k] = -sg * u + cg * w;
                    }
                    for (int c = 0; c < ncols; ++c) {
                        const double u = relation_[j][c0 + c], w = lc[c];
                        relation_[j][c0 + c] = (cg * u + sg * w);
                        lc[c] = -sg * u + cg * w;
                    }
                }
            }
            i += sz;
        }
    for (int c = 0; c < ncols; ++c)                    // back substitution -> a in relation_ col c0+c
        for (int i = ns - 1; i >= 0; --i) {
            double s = relation_[i][c0 + c];
            for (int k = i + 1; k < ns; ++k) s -= relation_[i][k] * relation_[k][c0 + c];
            if (relation_[i][i] == 0) return false;
            relation_[i][c0 + c] = (s / relation_[i][i]);
        }
    // z(t0) = W (a + yp_s, c, u0)
    for (int c = 0; c < ncols; ++c) {
        double y[N2];
        for (int i = 0; i < ns; ++i) {
            y[i] = relation_[i][c0 + c] + (aff ? a.yp[i] : 0.0);
            if (aff && xout) xout[i] = (relation_[i][c0 + c] * b.cs[i]);
        }
        for (int i = ns; i < n2; ++i) y[i] = aff ? zb[i] : (double)Z_[i][c];
        matvec(b.W, n2, n2, y, t);
        for (int i = 0; i < n2; ++i) {
            if (aff) zb[i] = t[i];
            else Z_[i][c] = (real)t[i];
        }
    }
    return true;
}

// Linear BVP for fixed junction times -> arc coefficients result_->x, zT_
bool GeneralSolver::solve_bvp(const uint16_t* seq, int N, const double* tau) {
    FLATMPC_PROF_SCOPE(G_SOLVE_BVP);
    if (N > NA) { capacity_exceeded_ = true; return false; }
    if (N == 1 && warm_corrector_) return solve_bvp_one_arc(seq, tau);
    int stride;
    if (!forward(seq, N, tau, 0, 0, &stride) || !terminal(0, zT_)) return false;
    double zb[N2];
    for (int i = 0; i < 2 * n_; ++i) zb[i] = zT_[i];
    for (int k = N - 1; k >= 0; --k) {
        if (!load_relation(seq, N, tau, k, stride, 0, 0) || !arc(k, seq, N, tau, scratch_arc_)) return false;
        if (unit_x0_map_) make_homogeneous(scratch_arc_);
        if (!recover(scratch_arc_, 0, true, result_->x[k], zb)) return false;
        for (int i = 0; i < 2 * n_; ++i)
            if (!isfinite(result_->x[k][i])) return false;
    }
    for (int i = 0; i < 2 * n_; ++i)
        if (!isfinite(zT_[i])) return false;
    if (unit_x0_map_) return true;                              // (solve_bvp_one_arc's map columns: the map's affine part is refined)
    // the BVP's conditioning shows in the arcs: defect corrections while the terminal residual is above its tolerance
    // and its own rounding (terminal_defect) and they lower it (each one a BVP, from the iteration budget). Here, not on the
    // final plan only: Newton must zero the junction rows of the refined arcs (g1 ww: refining only the final plan
    // fixed a 2e-11 residual and moved a junction row from 5e-8 to 5e-7, unrefined its state missed state_gap)
    double jf, q, r = terminal_defect(seq, N, tau, &jf, fmax(GTOL, (n_ + 2) * DBL_EPSILON), &q);
    for (double r0 = HUGE_VAL; budget_ > 0 && !(q <= 1.0) && r < r0; --budget_) {
        r0 = r;
        if (!refine(seq, N, tau)) return false;
        r = terminal_defect(seq, N, tau, &jf, fmax(GTOL, (n_ + 2) * DBL_EPSILON), &q);
    }
    return true;
}

// One-arc BVP in warm steps. For a fixed set and bounds, the arc's coefficients and z(T) are affine in x0: x = c + M x0
// with c the sweep's solution for x0 = 0 and M's columns its homogeneous solutions (x0 = e_i, no forcing, xf = 0). The
// map is built once per (set, bounds, T) and reused while they stay the same: a one-arc MPC plan keeps its set and its
// length T under the shift, so only x0 changes. The plan still passes the same walk / terminal_defect / verify gates.
bool GeneralSolver::solve_bvp_one_arc(const uint16_t* seq, const double* tau) {
    FLATMPC_PROF_SCOPE(G_SOLVE_BVP_ONE_ARC);
    const int n = n_, n2 = 2 * n;
    bool hit = arc_map_ok_ && arc_map_set_ == seq[0] && arc_map_T_ == problem_->T;
    for (int k = 0; hit && k < 2 * m_; ++k) hit = arc_map_rhs_[k] == rhs_[k];
    if (!hit) {
        double xs[MAXN];
        bool ok = true;
        arc_map_ok_ = warm_corrector_ = false;
        for (int i = 0; i < n; ++i) xs[i] = x0_[i];
        for (int c = 0; ok && c <= n; ++c) {
            for (int i = 0; i < n; ++i) x0_[i] = (i == c - 1) ? 1.0 : 0.0;
            unit_x0_map_ = c > 0;
            ok = solve_bvp(seq, 1, tau);
            for (int i = 0; ok && i < n2; ++i) {
                if (c == 0) { arc_map_c_[0][i] = result_->x[0][i]; arc_map_c_[1][i] = zT_[i]; }
                else { arc_map_M_[0][i][c - 1] = result_->x[0][i]; arc_map_M_[1][i][c - 1] = zT_[i]; }
            }
        }
        unit_x0_map_ = false;
        warm_corrector_ = true;
        for (int i = 0; i < n; ++i) x0_[i] = xs[i];
        if (!ok) return false;
        arc_map_ok_ = true;
        arc_map_set_ = seq[0];
        arc_map_T_ = problem_->T;
        for (int k = 0; k < 2 * m_; ++k) arc_map_rhs_[k] = rhs_[k];
    }
    for (int i = 0; i < n2; ++i) {
        double s = arc_map_c_[0][i], t = arc_map_c_[1][i];
        for (int j = 0; j < n; ++j) { s += arc_map_M_[0][i][j] * x0_[j]; t += arc_map_M_[1][i][j] * x0_[j]; }
        result_->x[0][i] = s;
        zT_[i] = t;
        if (!isfinite(s) || !isfinite(t)) return false;
    }
    return true;
}

// One defect correction (iterative refinement) of the BVP solution result_->x of (seq, tau): the backward recovery
// fits each arc's stable part in least squares to its start relation and its end value, so the plan the arcs
// represent misses x0, continuity and the terminal condition by the BVP's conditioning times rounding. Those
// defects drive the same sweep without particular parts; the correction is added to the arcs, zT_ follows.
bool GeneralSolver::refine(const uint16_t* seq, int N, const double* tau) {
    FLATMPC_PROF_SCOPE(G_REFINE);
    double zp[N2 + 1], zb[N2], dT[N2], dx[N2], D[N2];
    Arc a;
    if (!arc(N - 1, seq, N, tau, a)) return false;
    a.x = result_->x[N - 1];
    z_at(a, a.L, zp);
    homogeneous_sweep_ = true;
    int stride;
    bool ok = forward(seq, N, tau, 0, 0, &stride) && terminal(0, zb, zp);
    for (int i = 0; i < 2 * n_; ++i) dT[i] = zb[i];
    for (int k = N - 1; ok && k >= 0; --k) {
        ok = load_relation(seq, N, tau, k, stride, 0, 0) && arc(k, seq, N, tau, scratch_arc_);
        if (ok) make_homogeneous(scratch_arc_);
        ok = ok && recover(scratch_arc_, 0, true, dx, zb) && (k == 0 || plan_defect(seq, N, tau, k, D));
        for (int i = 0; ok && i < 2 * n_; ++i) {
            result_->x[k][i] += dx[i];                   // (D_k is taken before arc k changes)
            if (k) zb[i] += D[i];
            ok = isfinite(result_->x[k][i]);
        }
    }
    homogeneous_sweep_ = false;
    for (int i = 0; ok && i < 2 * n_; ++i) zT_[i] = zp[i] + dT[i];
    return ok;
}

// Residual rows of the junction conditions: one per switching row, evaluated on the side where
// the row is inactive (control continuity). Returns -1 if there are more than NR.
int GeneralSolver::junction_rows(const uint16_t* seq, int N) {
    FLATMPC_PROF_SCOPE(G_JUNCTION_ROWS);
    int nr = 0;
    for (int j = 1; j < N; ++j) {
        const uint16_t L = seq[j - 1], Rr = seq[j], X = (uint16_t)(L ^ Rr);
        for (int key = 0; key < 2 * m_; ++key) {
            if (!(X & (1u << key))) continue;
            const uint16_t side = (Rr & (1u << key)) ? L : Rr;
            int keys[2 * MAXM];
            double Gs[2 * MAXM][MAXM], gs[2 * MAXM];
            const int nk = switching_rows(side, keys, Gs, gs);
            for (int q = 0; q < nk; ++q)
                if (keys[q] == key) {
                    if (nr >= NR) { capacity_exceeded_ = true; return -1; }
                    row_junction_[nr] = (int8_t)j;
                    row_key_[nr] = (int8_t)key;
                    ++nr;
                }
        }
    }
    num_rows_ = nr;
    return nr;
}

bool GeneralSolver::junction_row(const uint16_t* seq, int q, double G[MAXM], double* g0) const {
    const int j = row_junction_[q], key = row_key_[q];
    const uint16_t side = (seq[j] & (1u << key)) ? seq[j - 1] : seq[j];
    int keys[2 * MAXM];
    double Gs[2 * MAXM][MAXM], gs[2 * MAXM];
    const int nk = switching_rows(side, keys, Gs, gs);
    for (int r = 0; r < nk; ++r)
        if (keys[r] == key) {
            for (int c = 0; c < m_; ++c) G[c] = Gs[r][c];
            *g0 = gs[r];
            return true;
        }
    for (int c = 0; c < m_; ++c) G[c] = 0.0;
    *g0 = 0.0;
    return false;
}

double GeneralSolver::junction_residual(const uint16_t* seq, int N, const double* tau, double* rv) const {
    FLATMPC_PROF_SCOPE(G_JUNCTION_RESIDUAL);
    double mx = 0.0;
    for (int q = 0; q < num_rows_; ++q) {
        double z[N2 + 1], wt[MAXM], G[MAXM], g0 = 0.0;
        junction_row(seq, q, G, &g0);
        z_start(seq, N, tau, row_junction_[q], z);
        wt_at(z + n_, wt);
        double v = g0;
        for (int c = 0; c < m_; ++c) v += G[c] * wt[c];
        rv[q] = v;
        mx = fmax(mx, fabs(v));
    }
    return mx;
}

// Jacobian of the junction residuals w.r.t. the junction times (implicit part): moving tau_j
// injects the jump D_j into the homogeneous BVP. Columns in blocks of NB -> J_.
bool GeneralSolver::sensitivities(const uint16_t* seq, int N, const double* tau) {
    FLATMPC_PROF_SCOPE(G_SENSITIVITIES);
    const int nj = N - 1;
    for (int b0 = 0; b0 < nj; b0 += NB) {
        const int nb = (nj - b0 < NB) ? nj - b0 : NB;
        int stride;
        for (int c = 0; c < nb; ++c) jump(seq, N, tau, b0 + c + 1, Dj_[c]);
        if (!forward(seq, N, tau, b0, nb, &stride) || !terminal(nb, nullptr)) return false;
        for (int k = N - 1; k >= 0; --k) {
            if (k + 1 <= N - 1)                        // Z_ = dz(tau_{k+1}^-): rows of junction k+1
                for (int q = 0; q < num_rows_; ++q) {
                    if (row_junction_[q] != k + 1) continue;
                    double G[MAXM], g0;
                    junction_row(seq, q, G, &g0);
                    for (int c = 0; c < nb; ++c) {
                        double lam[MAXN], wt[MAXM], v = 0.0;
                        for (int i = 0; i < n_; ++i) lam[i] = Z_[n_ + i][c];
                        wt_at(lam, wt);
                        for (int cc = 0; cc < m_; ++cc) v += G[cc] * wt[cc];
                        J_[q][b0 + c] = (real)v;
                    }
                }
            if (!load_relation(seq, N, tau, k, stride, b0, nb) || !arc(k, seq, N, tau, scratch_arc_)) return false;
            if (!recover(scratch_arc_, nb, false, nullptr, nullptr)) return false;
            if (k >= 1 && k - 1 >= b0 && k - 1 < b0 + nb)    // left limit at tau_k
                for (int i = 0; i < m_; ++i)
                    Z_[chain_end_[i]][k - 1 - b0] = (real)(Z_[chain_end_[i]][k - 1 - b0] - Dj_[k - 1 - b0][i]);
        }
    }
    return true;
}

// Set of the middle arc j once its two switches (different rows) swap order, 0xFFFF if they cannot: the neighbours
// differ in exactly those two rows and the swapped set is valid.
uint16_t GeneralSolver::swapped_set(const uint16_t* seq, int N, int j) const {
    if (j <= 0 || j >= N - 1) return 0xFFFFu;
    const uint16_t A = seq[j - 1], D = (uint16_t)(A ^ seq[j + 1]), first = (uint16_t)(A ^ seq[j]);
    const bool one = first && !(first & (first - 1));
    int nd = 0;
    for (uint16_t x = D; x; x &= (uint16_t)(x - 1)) ++nd;
    if (!(nd == 2 && one && (first & D) == first)) return 0xFFFFu;
    const uint16_t Mn = (uint16_t)(A ^ (D & ~first));
    return valid_set(Mn, m_, bound_finite_) ? Mn : 0xFFFFu;
}

// Exact event: arc j shrinks to zero length along a Newton step. Equal neighbours -> merge
// them; neighbours that differ in two rows -> the two switches swap order; else drop the arc.
void GeneralSolver::collapse(uint16_t* seq, int* N, double* tau, int j) const {
    const int n = *N;
    if (j == 0 || j == n - 1) {
        if (j == 0) {
            for (int k = 0; k + 1 < n; ++k) seq[k] = seq[k + 1];
            for (int k = 0; k + 2 < n; ++k) tau[k] = tau[k + 1];
        }
        *N = n - 1;
        return;
    }
    const double mid = 0.5 * (tau[j - 1] + tau[j]);
    if (seq[j - 1] == seq[j + 1]) {
        for (int k = j; k + 2 < n; ++k) seq[k] = seq[k + 2];
        for (int k = j - 1; k + 2 < n - 1; ++k) tau[k] = tau[k + 2];
        *N = n - 2;
        return;
    }
    const uint16_t Mn = swapped_set(seq, n, j);
    if (Mn != 0xFFFFu) {
        seq[j] = Mn;
        tau[j - 1] = mid;
        tau[j] = mid + 2 * TEPS * problem_->T;   // just above the gap: Newton sizes the swapped arc
        return;
    }
    for (int k = j; k + 1 < n; ++k) seq[k] = seq[k + 1];
    tau[j - 1] = mid;
    for (int k = j; k + 2 < n; ++k) tau[k] = tau[k + 1];
    *N = n - 1;
}

// Structure (sq, t) at the junction times tn when switches of different rows have crossed: each middle arc of negative
// length is a pair of switches in the wrong order, swapped (swapped_set) until the times are sorted. false: a crossing that
// is not a swap, or an arc not longer than collapse's gap (both are events)
bool GeneralSolver::cross(const uint16_t* seq, int N, const double* tn, uint16_t* sq, double* t) const {
    for (int j = 0; j < N; ++j) sq[j] = seq[j];
    for (int j = 0; j + 1 < N; ++j) t[j] = tn[j];
    for (int it = 0; it < N * N; ++it) {                // (bubble sort: at most N^2 swaps)
        int j = 1;
        while (j < N - 1 && t[j] >= t[j - 1]) ++j;
        if (j >= N - 1) break;
        const uint16_t Mn = swapped_set(sq, N, j);
        if (Mn == 0xFFFFu) return false;
        sq[j] = Mn;
        const double x = t[j - 1];
        t[j - 1] = t[j];
        t[j] = x;
    }
    const double gap = TEPS * problem_->T;
    double pv = 0.0;
    for (int j = 0; j + 1 < N; ++j) {
        if (!(t[j] - pv > gap)) return false;
        pv = t[j];
    }
    return problem_->T - pv > gap;
}

// explicit part of d r_q / d tau_k: the evaluation point moves, z(tau_k^-)' = zdot, whose lambda
// part -Q s - A^T lambda is the same on both sides
double GeneralSolver::explicit_term(const uint16_t* seq, int N, const double* tau, int q) const {
    FLATMPC_PROF_SCOPE(G_EXPLICIT_TERM);
    const int k = row_junction_[q];
    double z[N2 + 1], ld[MAXN], wt[MAXM], G[MAXM], g0, v = 0.0;
    z_start(seq, N, tau, k, z);
    for (int i = 0; i < n_; ++i) {
        double s = 0.0;
        for (int j = 0; j < n_; ++j) s -= 0.5 * (problem_->Q[i][j] + problem_->Q[j][i]) * z[j];
        ld[i] = s;
    }
    for (int j = 0; j < m_; ++j)
        for (int rr = 0; rr + 1 < problem_->orders[j]; ++rr) ld[chain_offset_[j] + rr + 1] -= z[n_ + chain_offset_[j] + rr];
    wt_at(ld, wt);
    junction_row(seq, q, G, &g0);
    for (int c = 0; c < m_; ++c) v += G[c] * wt[c];
    return v;
}

// Newton on the junction times with exact derivatives. Arc collapse inside a step is an exact
// event. Fails fast when the residual does not contract. seq/N/tau are updated in place.
bool GeneralSolver::junction_newton(uint16_t* seq, int* Np, double* tau, int* its) {
    FLATMPC_PROF_SCOPE(G_JUNCTION_NEWTON);
    *its = 0;
    junction_residual_max_ = 0.0;
    int N = *Np;
    if (!solve_bvp(seq, N, tau)) return false;
    int nr = junction_rows(seq, N);
    if (nr < 0) return false;
    if (nr == 0) return true;
    double r[NR], rn[NR], tn[NA], d[NR];
    double& rmax = junction_residual_max_;                              // the walk's junction time uncertainty uses it (event_walk)
    rmax = junction_residual(seq, N, tau, r);
    // a homotopy step inside the true bounds only hands the walk its structure and the next step its start: the walk
    // certifies a plan whose rows are within BOXTOL R (the loosest row tolerance the verification accepts, and the
    // walk's junction times carry junction_residual_max_). Only the plan at the true bounds is solved to GTOL.
    const double tol = (bound_scale_ > 1.0 ? BOXTOL : GTOL) * R_, gap = TEPS * problem_->T;
    double prev = HUGE_VAL, hv[NJ], hvv[NJ];
    int bad = 0;
    bool fact = false;                                // J_ holds the QR of the current structure's J
    int nfresh = 0, nchord = 0;
    while (nfresh < MAX_TAU_NEWTON && nchord < 2 * MAX_TAU_NEWTON && budget_ > 0) {
        const int nj = N - 1;
        if (rmax <= tol) { *Np = N; return true; }
        // shortcut: policy: 3 steps contracting by less than 2x end Newton as a stall; earlier gives up sooner, later spends budget
        if (rmax > 0.5 * prev && ++bad > 2) { *Np = N; return rmax <= BOXTOL * R_; }   // stall: see below
        // chord step (reuse the factored J) while the last step contracted well
        const bool chord = fact && rmax <= CHORD * prev;
        prev = rmax;
        ++*its;
        --budget_;
        bool sing = false;
        if (chord) ++nchord;
        else ++nfresh;
        if (chord) {
            FLATMPC_PROF_SCOPE(N_CHORD);
            for (int q = 0; q < nr; ++q) J_[q][nj] = (real)(-r[q]);
            for (int k = 0; k < nj; ++k) {              // stored reflections (v below the diagonal)
                double s = hv[k] * J_[k][nj];
                for (int q = k + 1; q < nr; ++q) s += J_[q][k] * J_[q][nj];
                s *= 2.0 / hvv[k];
                J_[k][nj] = (real)(J_[k][nj] - s * hv[k]);
                for (int q = k + 1; q < nr; ++q) J_[q][nj] = (real)(J_[q][nj] - s * J_[q][k]);
            }
        } else {
        FLATMPC_PROF_SCOPE(N_SENS_QR);
        if (nr < nj || !sensitivities(seq, N, tau)) { *Np = N; return false; }
        for (int q = 0; q < nr; ++q) {
            const int k = row_junction_[q];
            J_[q][k - 1] = (real)(J_[q][k - 1] + explicit_term(seq, N, tau, q));
            J_[q][nj] = (real)(-r[q]);
        }
        // Gauss-Newton step: least squares J d = -r by Householder QR (in place)
        FLATMPC_PROF_SCOPE(N_QR);
        double jmax = 0.0;
        for (int q = 0; q < nr; ++q)
            for (int c = 0; c < nj; ++c) jmax = fmax(jmax, fabs(J_[q][c]));
        sing = !(jmax > 0.0);
        for (int k = 0; k < nj && !sing; ++k) {
            double sg = 0.0, *v = rn;                  // rn is free until the line search
            for (int q = k; q < nr; ++q) { v[q] = J_[q][k]; sg += v[q] * v[q]; }
            sg = sqrt(sg);
            if (sg <= nr * EPS * jmax) { sing = true; break; }   // rank: within the QR's rounding (nr >= nj terms)
            const double alpha = (v[k] > 0) ? -sg : sg;
            v[k] -= alpha;
            double vv = 0.0;
            for (int q = k; q < nr; ++q) vv += v[q] * v[q];
            for (int c = k; c <= nj; ++c) {
                double s = 0.0;
                for (int q = k; q < nr; ++q) s += v[q] * J_[q][c];
                s *= 2.0 / vv;
                for (int q = k; q < nr; ++q) J_[q][c] = (real)(J_[q][c] - s * v[q]);
            }
            hv[k] = v[k];
            hvv[k] = vv;
            for (int q = k + 1; q < nr; ++q) J_[q][k] = (real)v[q];
        }
        fact = !sing;
        }
        if (sing) { *Np = N; return false; }
        FLATMPC_PROF_SCOPE(N_SOLVE);
        for (int i = nj - 1; i >= 0; --i) {
            double s = J_[i][nj];
            for (int k = i + 1; k < nj; ++k) s -= J_[i][k] * d[k];
            d[i] = s / J_[i][i];
        }
        FLATMPC_PROF_END(N_SOLVE);
        // the line searches' floor on alpha: a step shorter than the junction times' rounding (gap = TEPS T) cannot change
        // the iterate. shortcut: alpha > 1e-3 kept, as fail-fast policy: no computable noise of |r| fits. Measured jitter of
        // |r| along d vs its rounding bound nu (junction_accuracy's (a)): 0.003..2.4 nu on ordinary cases, up to 2e6 nu on g1 ww (BVP
        // conditioning). Stopping at alpha |r| <= 2 nu lost 35 of 317 quick cases (tiny accepted steps spend the budget);
        // with 1e-3 kept and the stop added, 5 gained 10 lost (nu 10..300x above the jitter stops real decreases); nu +
        // junction_defect (smooth in tau, cancels in the comparison) lost 48. Upgrade with a dichotomy-constant bound.
        double dmax = 0.0, rn0 = 0.0;                  // (rn0: |r|, the merit's start)
        for (int j = 0; j < nj; ++j) dmax = fmax(dmax, fabs(d[j]));
        for (int q = 0; q < nr; ++q) rn0 += r[q] * r[q];
        rn0 = sqrt(rn0);
        auto steps = [&](double alpha) { return alpha * dmax > gap && alpha > 1e-3; };
        // exact arc-collapse event along the full step
        double amax = 1.0;
        int jc = -1;
        for (int j = 0; j <= nj; ++j) {
            const double L = ((j == nj) ? problem_->T : tau[j]) - ((j == 0) ? 0.0 : tau[j - 1]);
            const double dL = ((j == nj) ? 0.0 : d[j]) - ((j == 0) ? 0.0 : d[j - 1]);
            if (dL < 0 && L + dL <= gap && L / -dL < amax) { amax = L / -dL; jc = j; }
        }
        // Cold solve: when the first event is two switches of different rows crossing, the step keeps going. The swap
        // only re-sorts the same unknowns (cross()), so the step is judged by the merit line search like any other
        // instead of stopping at the crossing without a merit test (measured: such events, swapped back and forth, took
        // most of the corrector's fresh Jacobians). Events are left for deaths (no swap partner) and the warm path.
        if (jc >= 0 && !warm_corrector_ && swapped_set(seq, N, jc) != 0xFFFFu) {
            FLATMPC_PROF_SCOPE(N_LINE_SEARCH);
            double ad = HUGE_VAL;                       // first event that is not a swap: the step stops short of it
            for (int j = 0; j <= nj; ++j) {
                const double L = ((j == nj) ? problem_->T : tau[j]) - ((j == 0) ? 0.0 : tau[j - 1]);
                const double dL = ((j == nj) ? 0.0 : d[j]) - ((j == 0) ? 0.0 : d[j - 1]);
                if (dL < 0 && L + dL <= gap && L / -dL < ad && swapped_set(seq, N, j) == 0xFFFFu) ad = L / -dL;
            }
            uint16_t sq[NA];
            double t2[NA];
            bool acc = false;
            for (double alpha = 1.0; steps(alpha) && !acc; alpha *= 0.5) {
                if (alpha >= ad) continue;
                for (int j = 0; j < nj; ++j) tn[j] = tau[j] + alpha * d[j];
                if (!cross(seq, N, tn, sq, t2) || junction_rows(sq, N) != nr || !solve_bvp(sq, N, t2)) continue;
                const double mx = junction_residual(sq, N, t2, rn);
                double nn = 0.0;
                for (int q = 0; q < nr; ++q) nn += rn[q] * rn[q];
                // (Armijo 1e-4: shortcut: the textbook sufficient-decrease policy, not a tolerance)
                if (sqrt(nn) <= (1 - 1e-4 * alpha) * rn0 || mx <= tol) { acc = true; rmax = mx; }
            }
            if (acc) {
                bool same = true;
                for (int j = 0; j < N; ++j) { same = same && sq[j] == seq[j]; seq[j] = sq[j]; }
                for (int j = 0; j < nj; ++j) tau[j] = t2[j];
                for (int q = 0; q < nr; ++q) r[q] = rn[q];
                if (!same) { ++num_events_; fact = false; }
                if (diverged(false)) { *Np = N; return false; }
                continue;
            }
            junction_rows(seq, N);                              // no acceptable step: the event at amax, as before
            if (!solve_bvp(seq, N, tau)) { *Np = N; return false; }
        }
        if (jc >= 0) {
            FLATMPC_PROF_SCOPE(N_COLLAPSE);
            uint16_t sq[NA];                          // undo copy (tn is free here)
            const int N0 = N;
            for (int j = 0; j < N; ++j) sq[j] = seq[j];
            for (int j = 0; j < nj; ++j) { tn[j] = tau[j]; tau[j] += amax * d[j]; }
            collapse(seq, &N, tau, jc);
            double pv = 0.0;
            bool ok = true;
            for (int j = 0; j + 1 < N; ++j) { ok = ok && tau[j] > pv; pv = tau[j]; }
            ok = ok && problem_->T > pv && solve_bvp(seq, N, tau) && (nr = junction_rows(seq, N)) >= 0;
            if (!ok) {                                // restore the iterate (callers walk result_->x)
                N = N0;
                for (int j = 0; j < N; ++j) seq[j] = sq[j];
                for (int j = 0; j < nj; ++j) tau[j] = tn[j];
                solve_bvp(seq, N, tau);
                junction_rows(seq, N);
                *Np = N;
                return false;
            }
            ++num_events_;
            fact = false;
            if (nr == 0) { *Np = N; return true; }
            rmax = junction_residual(seq, N, tau, r);
            prev = HUGE_VAL;
            bad = 0;
            continue;
        }
        FLATMPC_PROF_SCOPE(N_LINE_SEARCH);
        double alpha = 1.0;
        bool acc = false;
        while (steps(alpha)) {
            for (int j = 0; j < nj; ++j) tn[j] = tau[j] + alpha * d[j];
            if (solve_bvp(seq, N, tn)) {
                const double mx = junction_residual(seq, N, tn, rn);
                double nn = 0.0;
                for (int q = 0; q < nr; ++q) nn += rn[q] * rn[q];
                if (sqrt(nn) <= (1 - 1e-4 * alpha) * rn0 || mx <= tol) { acc = true; rmax = mx; break; }
            }
            alpha *= 0.5;
        }
        FLATMPC_PROF_END(N_LINE_SEARCH);
        if (!acc && chord && solve_bvp(seq, N, tau)) { fact = false; continue; }   // retry with a fresh J
        if (!acc) {
            solve_bvp(seq, N, tau);                         // restore the state of tau
            *Np = N;
            // Stall: the residual is at the BVP's noise (measured: stalls at r ~ the rows' junction mismatch).
            // A junction residual is the plan's switching-row value at the junction, so the plan can pass verify only if
            // it is within the loosest row tolerance (BOXTOL R): the walk and verify decide, Newton cannot do better.
            return rmax <= BOXTOL * R_;
        }
        for (int j = 0; j < nj; ++j) tau[j] = tn[j];
        for (int q = 0; q < nr; ++q) r[q] = rn[q];
        if (diverged(false)) { *Np = N; return false; }
    }
    *Np = N;
    // Cold solve: the iteration limit with the residual within BOXTOL R is a stall at the BVP's noise as above (measured:
    // the board's nominal TINY cold solve hit the limit at 1.5 GTOL R and rejected that homotopy step)
    return rmax <= tol || (!warm_corrector_ && rmax <= BOXTOL * R_);
}

// Exact event walk along the current BVP solution -> walk_seq_/walk_tau_ (round-off chatter removed)
bool GeneralSolver::propose(const uint16_t* seq, int N, const double* tau, int* ndeg) {
    FLATMPC_PROF_SCOPE(G_PROPOSE);
    // jd: the walk reads the left arc, Newton's junction_residual_max_ the right (here, not in event_walk: its frame would stack on event_walk's)
    const double jd = problem_->has_bounds ? junction_defect(seq, N, tau) : 0.0;
    if (jd != jd || !event_walk(seq, N, tau, jd, ndeg)) return false;
    for (int i = 1; i + 1 < num_walk_arcs_;) {
        const double len = walk_tau_[i] - walk_tau_[i - 1];
        // shortcut: 1e-10 T not derived. The ends' time uncertainty wdt (event level at kappa > 1 is BOXTOL R: up to 1e-4 T)
        // removed arcs being born (lost 13/720); TEPS T is a no-op (the walk groups events at TEPS T). Upgrade: the time
        // the rows' own rounding (not their event level) gives.
        if (len < 1e-10 * problem_->T && walk_seq_[i - 1] == walk_seq_[i + 1]) {
            for (int k = i; k + 2 < num_walk_arcs_; ++k) walk_seq_[k] = walk_seq_[k + 2];
            for (int k = i - 1; k + 2 < num_walk_arcs_ - 1; ++k) { walk_tau_[k] = walk_tau_[k + 2]; walk_tau_error_[k] = walk_tau_error_[k + 2]; }
            num_walk_arcs_ -= 2;
        } else {
            ++i;
        }
    }
    return true;
}

// Corrector at a fixed bound scale from the predicted structure pred_seq_/pred_tau_: Newton on tau, then
// the exact walk; repeat with the walked structure (at most `rounds` times). On failure pred_seq_/pred_tau_
// hold the last iterate's structure.
bool GeneralSolver::correct(int* its, int* outer, int* ndeg, int rounds) {
    FLATMPC_PROF_SCOPE(G_CORRECT);
    uint16_t seq[NA];
    double tau[NA];
    int N = num_pred_arcs_, retry = (rounds > 3) ? rounds : 1;   // walks after a failed Newton (warm: every round)
    for (int i = 0; i < N; ++i) seq[i] = pred_seq_[i];
    for (int i = 0; i + 1 < N; ++i) tau[i] = pred_tau_[i];
    bool ok = true;
    for (int o = 0; o < rounds && ok; ++o) {
        int k = 0;
        ok = junction_newton(seq, &N, tau, &k);
        *its += k;
        if (!ok && (infeasible_ || budget_ <= 0 || retry-- == 0 || (o > 0 && rounds <= 3))) break;
        ok = propose(seq, N, tau, ndeg);
        if (!ok) break;
        bool same = (num_walk_arcs_ == N);
        for (int i = 0; same && i < N; ++i) {
            if (walk_seq_[i] != seq[i]) same = false;
            if (i > 0 && fabs(walk_tau_[i - 1] - tau[i - 1]) > walk_tau_error_[i - 1]) same = false;
        }
        if (same) {
            certified_ = true;
            num_pred_arcs_ = N;
            for (int i = 0; i < N; ++i) pred_seq_[i] = seq[i];
            for (int i = 0; i + 1 < N; ++i) pred_tau_[i] = tau[i];
            return true;
        }
        if (budget_ <= 0) { ok = false; break; }        // cap: return the Newton iterate
        N = num_walk_arcs_;
        for (int i = 0; i < N; ++i) seq[i] = walk_seq_[i];
        for (int i = 0; i + 1 < N; ++i) tau[i] = walk_tau_[i];
        ++*outer;
    }
    num_pred_arcs_ = N;
    for (int i = 0; i < N; ++i) pred_seq_[i] = seq[i];
    for (int i = 0; i + 1 < N; ++i) pred_tau_[i] = tau[i];
    return false;
}

void GeneralSolver::begin(GeneralResult& R, int max_its) {
    result_ = &R;
    R.iterations = R.outer_iterations = R.degenerate_events = 0;
    R.cost = R.residual = R.pmp_violation = HUGE_VAL;
    R.converged = false;
    R.failure = nullptr;
    for (int k = 0; k < 2 * m_; ++k) rhs_[k] = rhs_given_[k];
    bound_scale_ = 1.0;
    num_events_ = 0;
    capacity_exceeded_ = false;
    budget_ = max_its;
    certified_ = infeasible_ = false;
    walk_max_level_ = walk_max_ratio_ = junction_residual_max_ = 0.0;
    costate_bound_ = NAN;                                       // diverged() computes it on first use
    missing_basis_key_ = 0xFFFFu;
}

// "basis/dichotomy failed for key k" when a basis was missing (BasisLookup returned null), "basis table does not match the
// problem" on a hash mismatch, else null
const char* GeneralSolver::basis_failure() {
    if (missing_basis_key_ == 0xFFFFu) return nullptr;
    if (missing_basis_key_ == 0x8000u) return FLATMPC_STR("basis table does not match the problem");
    static const char pre[] = "basis/dichotomy failed for key ";
    int i = 0, k = missing_basis_key_;
    for (; pre[i]; ++i) failure_text_[i] = pre[i];
    char d[6];
    int nd = 0;
    do { d[nd++] = (char)('0' + k % 10); k /= 10; } while (k);
    while (nd) failure_text_[i++] = d[--nd];
    failure_text_[i] = 0;
    return failure_text_;
}

bool GeneralSolver::solve(GeneralResult& R) { return cold(R, MAX_GEN_ITS); }

bool GeneralSolver::cold(GeneralResult& R, int max_its) {
    FLATMPC_PROF_SCOPE(G_COLD);
    warm_corrector_ = false;
    begin(R, max_its);
    R.narcs = 0;
    if (!x0_ok_) { R.failure = FLATMPC_STR("non-finite x0"); return false; }
    int its = 0, outer = 0, ndeg = 0, nsteps = 0;
    num_pred_arcs_ = 1;
    pred_seq_[0] = 0;
    bool conv = false;
    const char* why = nullptr;
    if (!solve_bvp(pred_seq_, 1, pred_tau_)) {
        R.failure = basis_failure() ? basis_failure() : problem_->has_Qf ? FLATMPC_STR("linear BVP singular (ill-conditioned data?)")
                                                   : FLATMPC_STR("linear BVP singular (infeasible endpoint?)");
        return false;
    }
    if (!problem_->has_bounds) {
        certified_ = conv = true;
    } else {
        const double ratio = max_bound_ratio(pred_seq_, 1, pred_tau_);
        if (!(ratio < HUGE_VAL)) { R.failure = FLATMPC_STR("non-finite trajectory"); return false; }
        if (ratio <= 1.0 && propose(pred_seq_, 1, pred_tau_, &ndeg))
            certified_ = conv = (num_walk_arcs_ == 1 && walk_seq_[0] == 0);
        if (!conv && diverged(true))                 // (the plain solution is the PMP point of its own bound scale)
            why = infeasible_ ? FLATMPC_STR("infeasible endpoint (no feasible input)") : FLATMPC_STR("costate diverged (ill-conditioned: |x0| too large?)");
        if (!conv && !why) {
            // homotopy in the bound scale kappa: exact collapse events inside
            // the tau-Newton, secant predictor, step halving on failure
            // shortcut: policy: 1.05 is a margin over the plain plan's own scale (it already fits at kappa = ratio), so the
            // first corrector starts strictly inside; smaller saves path length, larger keeps births off the first step
            double kap = 1.05 * fmax(ratio, 1.0);
            // shortcut: policy: the first step is the whole way (ratio <= KAP_PLAIN) or a third of it: steps vs failed correctors
            double dl = xlog(kap) * ((ratio <= KAP_PLAIN) ? 1.0 : 1.0 / 3.0);
            scale_bounds(kap);
            if (!solve_bvp(pred_seq_, 1, pred_tau_)) { R.failure = FLATMPC_STR("linear BVP failed"); return false; }
            num_hom_arcs_ = 0;
            bool capped = false;
            uint16_t sseq[NA];
            double stau[NA];
            for (;;) {
                if (kap == 1.0) { conv = true; break; }
                if (infeasible_ || diverged(true)) { why = infeasible_ ? FLATMPC_STR("infeasible endpoint (no feasible input)") : FLATMPC_STR("costate diverged (ill-conditioned: |x0| too large?)"); break; }
                if (budget_ <= 0) { why = FLATMPC_STR("iteration cap reached"); break; }
                // a step below BOXTOL moves every bound by less than the box acceptance (relative): no progress it can certify
                if (dl < BOXTOL) { why = capped ? FLATMPC_STR("arc capacity NA exceeded")
                                         : problem_->has_Qf ? FLATMPC_STR("homotopy stalled at bound scale > 1 (ill-conditioned: |x0| too large?)")
                                                      : FLATMPC_STR("homotopy stalled at bound scale > 1 (bounds infeasible?)"); break; }
                const int sn = num_pred_arcs_;
                for (int i = 0; i < sn; ++i) sseq[i] = pred_seq_[i];
                for (int i = 0; i + 1 < sn; ++i) stau[i] = pred_tau_[i];
                const double kt = fmax(1.0, kap * xexp(-dl));
                scale_bounds(kt);
                ++nsteps;
                bool same = (num_hom_arcs_ == sn);
                for (int i = 0; same && i < sn; ++i) same = (hom_seq_[i] == sseq[i]);
                if (same) {                                  // secant predictor
                    double pv = 0.0;
                    bool ord = true;
                    for (int i = 0; i + 1 < sn; ++i) {
                        const double t = stau[i] + (stau[i] - hom_tau_[i]) / (kap - hom_scale_) * (kt - kap);
                        pred_tau_[i] = t;
                        if (!(t > pv)) ord = false;
                        pv = t;
                    }
                    if (!ord || !(problem_->T > pv))
                        for (int i = 0; i + 1 < sn; ++i) pred_tau_[i] = stau[i];
                }
                // shortcut: policy: 3 Newton+walk rounds per step (one walk after a failed Newton); more rounds per step vs shorter steps
                if (correct(&its, &outer, &ndeg, 3)) {
                    num_hom_arcs_ = sn;
                    for (int i = 0; i < sn; ++i) hom_seq_[i] = sseq[i];
                    for (int i = 0; i + 1 < sn; ++i) hom_tau_[i] = stau[i];
                    hom_scale_ = kap;
                    kap = kt;
                    dl *= 1.5;                          // shortcut: policy: growth after a success, fewer steps vs more rejections
                } else {
                    // a walk past NA arcs from a corrector's iterate rejects this step, like any failed corrector: the
                    // plan at a shorter step may fit (measured: TINY loop x0 #2 on the board sizes). Reported if the steps stall on it.
                    capped = capacity_exceeded_;                  // the last rejection names the stall
                    capacity_exceeded_ = false;
                    dl *= 0.5;                          // shortcut: policy: cut after a rejection, faster recovery vs more retries
                    scale_bounds(kap);
                    num_pred_arcs_ = sn;
                    for (int i = 0; i < sn; ++i) pred_seq_[i] = sseq[i];
                    for (int i = 0; i + 1 < sn; ++i) pred_tau_[i] = stau[i];
                    if (!solve_bvp(pred_seq_, num_pred_arcs_, pred_tau_)) { why = FLATMPC_STR("linear BVP failed (bounds infeasible?)"); break; }
                }
            }
        }
    }
    return finish(R, conv, why, its, nsteps, ndeg);
}

// MPC warm start: R holds the previous solution of this problem; the Problem's x0
// has been updated by the caller. The previous arc structure, with its junction times moved by
// -dt (arcs that ended are dropped, the last arc is stretched to T), is corrected by Newton on
// tau and the exact walk at the true bounds: no homotopy. If that fails with iterations left, the
// cold solve (homotopy) takes over. At most max_its Newton iterations in all; when the cap is hit,
// R is the current iterate (it satisfies the dynamics and both boundary conditions) with
// converged = false. A previous plan that is not converged and violates PMP by more than WRESET*R
// (a stale active set asking for inputs far outside the box) is not reused: cold restart.
bool GeneralSolver::solve_warm(GeneralResult& R, int max_its, double dt) {
    FLATMPC_PROF_SCOPE(G_WARM);
    if (!isfinite(dt)) { R.converged = false; R.failure = FLATMPC_STR("dt not finite"); return false; }
    if (R.narcs < 1 || R.narcs > NA || !x0_ok_ || (!R.converged && !(R.pmp_violation <= WRESET * R_)))
        return cold(R, max_its);
    FLATMPC_PROF_SCOPE(G_SHIFT);
    const double T = problem_->T;
    num_pred_arcs_ = 0;
    for (int k = 0; k < R.narcs; ++k) {
        const bool last = (k == R.narcs - 1);
        const double t1 = last ? T : R.t1[k] - dt;
        if (!last && t1 <= TEPS * T) continue;         // this arc has ended (to rounding; Newton collapses the rest)
        pred_seq_[num_pred_arcs_] = R.S[k];
        if (!last) pred_tau_[num_pred_arcs_] = t1;
        ++num_pred_arcs_;
    }
    FLATMPC_PROF_END(G_SHIFT);
    begin(R, max_its);
    warm_corrector_ = true;
    int its = 0, outer = 0, ndeg = 0;
    // shortcut: policy: 12 rounds at the true bounds before the cold fallback; a longer warm try vs an earlier restart
    if (correct(&its, &outer, &ndeg, 12)) return finish(R, true, nullptr, its, 0, ndeg);
    if (infeasible_) return finish(R, false, FLATMPC_STR("infeasible endpoint (no feasible input)"), its, 0, ndeg);
    if (budget_ > 0 && !capacity_exceeded_) {                    // cold fallback with the iterations left
        const bool ok = cold(R, budget_);
        R.iterations += its;
        return ok;
    }
    return finish(R, false, capacity_exceeded_ ? FLATMPC_STR("arc capacity NA exceeded") : FLATMPC_STR("iteration cap reached"), its, 0, ndeg);
}

// Terminal condition of the plan the arcs represent: z(T) of the last arc. (The BVP recovers the arcs backward from
// zT_, which meets the condition by construction; an ill-conditioned BVP shows only in the arcs.) Per state, as tier 1's
// relative stop: fixed endpoint F_i = s_i(T) - xf_i, terms a_i = sig_i; Qf = Cf^T Cf: F = Cf e - mu with
// Cf^T mu = lambda(T) (tier 1's transversality form, Cf units), terms a_i = |mu_i| + sum_j |Cf_ij| sig_j; a zero
// pivot of the semidefinite Cf leaves lambda_i - (Cf^T mu)_i (lambda units), terms zl_i + sum_k |Cf_ki| a_k.
// sig_i = max(stop_scale_, |free_i|, zs_i) (free = e^{AT} x0; zs, zl: the modal terms of s_i(T), lambda_i(T), as tier 1's
// terms of s(T)). Returns max_i |F_i| / a_i; *jf = 1/2 |Cf (s(T) - xf)|^2 at
// zT_ (factored: e'Qf e cancels below 0 for an ill-conditioned Qf). *q = max_i |F_i| / max(tol a_i, gamma_{N 2n} m_i):
// F_i's own rounding as junction_accuracy's (a): z(T) comes through N recoveries of 2n terms, m_i is a_i with each z_j's terms
// taken at their largest over the arc ends (an honest stiff plan's terms exceed z(T)'s by up to 1e5 there).
// shortcut: the BVP's conditioning is not charged (as junction_accuracy), upgrade with it.
double GeneralSolver::terminal_defect(const uint16_t* seq, int N, const double* tau, double* jf, double tol, double* q) const {
    FLATMPC_PROF_SCOPE(G_TERMINAL_DEFECT);
    const int n = n_;
    double z[N2 + 1], za[N2], zm[N2], sg[MAXN], r = 0.0;
    Arc a;
    *q = HUGE_VAL;
    for (int i = 0; i < 2 * n; ++i) zm[i] = 0.0;
    if (N < 1 || !arc(N - 1, seq, N, tau, a)) return HUGE_VAL;
    a.x = result_->x[N - 1];
    z_at(a, a.L, z, za);
    // q only falls as zm grows, so zm = 0 first (the residual against tol alone); the arc-end scan only when q > 1 there
    for (int pass = 0;; ++pass) {
        if (pass) {
            for (int k = 0; k < N; ++k) {                 // zm: each z_j's largest terms over the arc ends
                if (!arc(k, seq, N, tau, a)) return HUGE_VAL;
                a.x = result_->x[k];
                for (int e = 0; e < 2; ++e) {
                    z_at(a, e ? a.L : 0.0, z, za);
                    for (int i = 0; i < 2 * n; ++i) zm[i] = fmax(zm[i], za[i]);
                }
            }
            r = 0.0;
        }
        for (int i = 0; i < 2 * n; ++i)                   // (z, za: the last arc's end)
            if (!isfinite(za[i])) return HUGE_VAL;
        const double gam = N * 2 * n * DBL_EPSILON;
        double qq = 0.0;
        for (int j = 0; j < m_; ++j)
            for (int i = chain_offset_[j]; i <= chain_end_[j]; ++i) {   // e^{AT} x0 on chain j
                double f = 0.0;
                for (int l = i; l <= chain_end_[j]; ++l) f += ipow(problem_->T, l - i) / factorial(l - i) * x0_[l];
                sg[i] = fmax(stop_scale_[i], fmax(fabs(f), za[i]));
            }
        *jf = 0.0;
        if (!problem_->has_Qf) {
            for (int i = 0; i < n; ++i) {
                const double d = fabs(z[i] - problem_->xf[i]);
                if (d > 0.0) r = fmax(r, d / sg[i]);       // (d > 0: sg_i >= |s_i| or |xf_i| > 0)
                if (d > 0.0) qq = fmax(qq, d / fmax(tol * sg[i], gam * zm[i]));
            }
            *q = qq;
            if (pass || qq <= 1.0) return r;
            continue;
        }
        const double* Cf = Cf_;
        double mu[MAXN], am[MAXN], mm[MAXN];
        for (int i = 0; i < n; ++i) {                     // Cf^T mu = lambda (lower triangular), mu_i = 0 on a zero pivot
            double s = z[n + i], b = za[n + i], bm = zm[n + i];
            for (int k = 0; k < i; ++k) {
                s -= Cf[k * MAXN + i] * mu[k];
                b += fabs(Cf[k * MAXN + i]) * am[k];
                bm += fabs(Cf[k * MAXN + i]) * mm[k];
            }
            double ce = 0.0, ct = 0.0, cm = 0.0, cmm = 0.0;
            for (int j = i; j < n; ++j) {
                ce += Cf[i * MAXN + j] * (z[j] - problem_->xf[j]);
                ct += Cf[i * MAXN + j] * (zT_[j] - problem_->xf[j]);
                cm += fabs(Cf[i * MAXN + j]) * sg[j];
                cmm += fabs(Cf[i * MAXN + j]) * fmax(sg[j], zm[j]);
            }
            *jf += 0.5 * ct * ct;
            if (Cf[i * MAXN + i] > 0.0) {
                mu[i] = s / Cf[i * MAXN + i];
                am[i] = fabs(mu[i]) + cm;
                mm[i] = bm / Cf[i * MAXN + i] + cmm;
                const double d = fabs(ce - mu[i]);
                if (d > 0.0) r = fmax(r, d / am[i]);
                if (d > 0.0) qq = fmax(qq, d / fmax(tol * am[i], gam * mm[i]));
            } else {
                mu[i] = am[i] = mm[i] = 0.0;
                if (s != 0.0) r = fmax(r, fabs(s) / b);   // (b >= |lambda_i|)
                if (s != 0.0) qq = fmax(qq, fabs(s) / fmax(tol * b, gam * bm));
            }
        }
        *q = qq;
        if (pass || qq <= 1.0) return r;
    }
}

// Weak-duality infeasibility certificate for a fixed endpoint: tier 1's, on the same chains with Q ignored (the input
// constraint alone decides feasibility). Any input with lo <= M u <= hi that reaches xf has
// nu'(xf - e^{AT} x0) = int w'u dt <= int sum_r max(g_r hi_r, g_r lo_r) dt, w_j = sum_i nu_i (T - t)^(end_j - i) / (end_j - i)!
// on chain j and g = M^-T w (polynomials of degree < MAXK, integrated exactly between their roots). A nu breaking this by
// more than its rounding proves that no such input exists: exact, no threshold. nu = -+lambda(T) of the BVP solution in
// place (an infeasible problem's costate runs off along a separating nu; any nu is valid, so both signs are tried).
bool GeneralSolver::infeasible() const {
    FLATMPC_PROF_SCOPE(G_INFEASIBLE);
    static_assert(MAXK == 4, "g = g[0..3]: g' has degree <= 2");
    if (problem_->has_Qf || !problem_->has_bounds || !m_regular_) return false;
    auto pv = [](const double* c, double x) { double v = 0.0; for (int k = MAXK - 1; k >= 0; --k) v = v * x + c[k]; return v; };
    const int n = n_, m = m_, ldb = MAXK + MAXM;
    const double T = problem_->T;
    double d[MAXN];
    for (int j = 0; j < m; ++j)
        for (int i = chain_offset_[j]; i <= chain_end_[j]; ++i) {
            double f = 0.0;
            for (int l = i; l <= chain_end_[j]; ++l) f += ipow(T, l - i) / factorial(l - i) * x0_[l];
            d[i] = problem_->xf[i] - f;
        }
    for (int sg = -1; sg <= 1; sg += 2) {
        double A[MAXM * MAXM], B[MAXM * (MAXK + MAXM)], val = 0.0, ab = 0.0, I = 0.0, abI = 0.0, mn = 0.0, mi = 0.0;
        for (int i = 0; i < n; ++i) { const double t = sg * zT_[n + i] * d[i]; val += t; ab += fabs(t); }
        for (int j = 0; j < m; ++j) {                  // A = M^T, B = [w_j coefficients in s = T - t | I]
            for (int i = 0; i < m; ++i) A[j * MAXM + i] = problem_->M[i][j];
            for (int k = 0; k < ldb; ++k) B[j * ldb + k] = 0.0;
            for (int k = 0; k <= chain_end_[j] - chain_offset_[j]; ++k) B[j * ldb + k] = sg * zT_[n + chain_end_[j] - k] / factorial(k);
            B[j * ldb + MAXK + j] = 1.0;
        }
        if (!lu_solve(A, m, MAXM, B, ldb, ldb)) return false;
        for (int i = 0; i < m; ++i) {                  // kappa_inf(M^T): the solve's relative error is below kappa m EPS
            double a = 0.0, b = 0.0;
            for (int j = 0; j < m; ++j) { a += fabs(problem_->M[j][i]); b += fabs(B[i * ldb + MAXK + j]); }
            mn = fmax(mn, a);
            mi = fmax(mi, b);
        }
        bool ok = true;
        for (int r = 0; r < m && ok; ++r) {
            const double* g = B + r * ldb;
            double cr[2] = {0.0, 0.0}, pts[4];
            int np = 0, nc = 0;
            const double a2 = 3.0 * g[3], b1 = 2.0 * g[2], c0 = g[1], disc = b1 * b1 - 4.0 * a2 * c0;   // g' = 0
            if (a2 != 0.0 && disc > 0.0) {
                const double qq = -0.5 * (b1 + (b1 >= 0.0 ? sqrt(disc) : -sqrt(disc)));
                cr[0] = qq / a2; cr[1] = (qq != 0.0) ? c0 / qq : 0.0; nc = 2;
                if (cr[0] > cr[1]) { const double t = cr[0]; cr[0] = cr[1]; cr[1] = t; }
            } else if (a2 == 0.0 && b1 != 0.0) {
                cr[0] = -c0 / b1; nc = 1;
            }
            pts[np++] = 0.0;
            for (int q = 0; q < nc; ++q) if (cr[q] > pts[np - 1] && cr[q] < T) pts[np++] = cr[q];
            pts[np++] = T;
            double a = 0.0;                            // pieces between sign changes (g monotone between pts)
            for (int q = 1; q < np && ok; ++q) {
                const double ga = pv(g, pts[q - 1]), gb = pv(g, pts[q]);
                double z = pts[q];
                if (ga * gb < 0.0)                     // the root of the monotone piece, bisected to rounding
                    for (double lo = pts[q - 1], hi = pts[q];;) {
                        const double mid = 0.5 * (lo + hi);
                        if (!(mid > lo && mid < hi)) { z = mid; break; }
                        if ((pv(g, mid) > 0.0) == (ga > 0.0)) lo = mid; else hi = mid;
                    }
                for (int h = 0; h < 2; ++h) {
                    const double b = h ? pts[q] : z;
                    if (!(b > a)) continue;
                    const double gm = pv(g, 0.5 * (a + b));
                    const double bnd = gm > 0.0 ? problem_->hi[r] : problem_->lo[r];
                    double P = 0.0, Pa = 0.0;
                    for (int k = 0; k < MAXK; ++k) {
                        const double c = g[k] / (k + 1), e = ipow(b, k + 1) - ipow(a, k + 1);
                        P += c * e;
                        Pa += fabs(c) * e;
                    }
                    if (gm != 0.0 && !isfinite(bnd)) { ok = false; break; }   // the box is open along g: no bound
                    if (gm != 0.0) { I += bnd * P; abI += fabs(bnd) * Pa; }
                    a = b;
                }
            }
        }
        if (ok && val - I > DBL_EPSILON * ((n + 4 * m * (MAXK + 2) + 2) * (ab + abI) + m * mn * mi * abI)) return true;
    }
    return false;
}

// Divergence test of the BVP solution in place (cold homotopy, junction_newton, warm path). Fixed endpoint: the certificate
// (sets infeasible_: a proof, valid at any iterate). Qf, at a PMP point (pmp: the homotopy's accepted points) of any bound
// scale >= 1: lambda(T) = Qf e and |Qf e|^2 <= tr(Qf) e'Qf e <= 2 tr(Qf) J* <= 2 tr(Qf) J0 (J0 = cost of u = 0, feasible
// when 0 is in the box, so in every scaled box): a costate beyond that is not a PMP point, the BVP has diverged. Not a
// test for Newton iterates (measured: they pass the bound by up to 190x on their way to an optimum).
// shortcut: no test without a certificate (fixed endpoint, M singular) or with 0 outside the box (Qf, costate_bound_ < 0): the
// homotopy's step floor or the iteration cap ends a diverging run there; a feasible point's cost would be the upgrade.
bool GeneralSolver::diverged(bool pmp) {
    FLATMPC_PROF_SCOPE(G_DIVERGED);
    if (!problem_->has_Qf) return infeasible_ = infeasible();
    if (!pmp) return false;
    if (costate_bound_ != costate_bound_) free_bound();
    if (!(costate_bound_ >= 0.0)) return false;
    double l2 = 0.0;
    for (int i = 0; i < n_; ++i) l2 += zT_[n_ + i] * zT_[n_ + i];
    return !(l2 <= costate_bound_);                             // NaN: diverged
}

// costate_bound_ = 2 tr(Qf) J0 (+ rounding), J0 = 1/2 int x'Qx + 1/2 e'Qf e of the free response x_i = sum_k x0_(i+k) t^k / k!
// (-1: no bound). Per solve, on the first homotopy test only (warm steps that stay warm never need it)
void GeneralSolver::free_bound() {
    costate_bound_ = -1.0;
    for (int k = 0; k < 2 * m_; ++k)
        if (bound_finite_[k] && rhs_given_[k] < 0.0) return;      // u = 0 infeasible
    if (!problem_->has_Qf) return;
    const double T = problem_->T;
    double c[MAXN][MAXK], e[MAXN], J = 0.0, Ja = 0.0, tr = 0.0;
    for (int j = 0; j < m_; ++j)
        for (int i = chain_offset_[j]; i <= chain_end_[j]; ++i) {
            double f = 0.0;
            for (int k = 0; k < MAXK; ++k) {
                c[i][k] = (i + k <= chain_end_[j]) ? x0_[i + k] / factorial(k) : 0.0;
                f += c[i][k] * ipow(T, k);
            }
            e[i] = f - problem_->xf[i];
        }
    double tp[2 * MAXK];                               // int_0^T t^k dt
    for (int k = 0; k < 2 * MAXK; ++k) tp[k] = ipow(T, k + 1) / (k + 1);
    for (int i = 0; i < n_; ++i) {
        tr += problem_->Qf[i][i];
        for (int j = 0; j < n_; ++j) {
            double I = 0.0;
            for (int k = 0; k < MAXK; ++k)
                for (int l = 0; l < MAXK; ++l) I += c[i][k] * c[j][l] * tp[k + l];
            const double t = 0.5 * (problem_->Q[i][j] * I + problem_->Qf[i][j] * e[i] * e[j]);
            J += t;
            Ja += fabs(t);
        }
    }
    costate_bound_ = 2.0 * tr * (J + (n_ * n_ * MAXK * MAXK + 2) * DBL_EPSILON * Ja);
    if (!(costate_bound_ >= 0.0)) costate_bound_ = -1.0;                // (NaN, e.g. Qf = 0 with an overflowing J0: no bound)
}

bool GeneralSolver::finish(GeneralResult& R, bool conv, const char* why, int its, int nsteps, int ndeg) {
    FLATMPC_PROF_SCOPE(G_FINISH);
    R.iterations = its;
    R.outer_iterations = nsteps;
    R.degenerate_events = ndeg;
    bool loose = false;                                // stopped at a bound scale > 1: back to the true
    for (int k = 0; k < 2 * m_; ++k) loose = loose || rhs_[k] != rhs_given_[k];   // bounds (eval_u, mean_u)
    scale_bounds(1.0);
    // a converged corrector or walk left the BVP solution of pred_seq_/pred_tau_ in place and certified it
    const bool cert = conv && certified_ && !loose;
    if (!cert && !solve_bvp(pred_seq_, num_pred_arcs_, pred_tau_)) {
        R.narcs = 0;                                   // R.x is not a plan
        R.failure = why ? why : FLATMPC_STR("linear BVP failed");
        return false;
    }
    R.narcs = num_pred_arcs_;
    for (int k = 0; k < num_pred_arcs_; ++k) {
        R.S[k] = pred_seq_[k];
        R.t1[k] = (k == num_pred_arcs_ - 1) ? problem_->T : pred_tau_[k];
    }
    double jf = 0.0, q;
    R.residual = terminal_defect(R.S, R.narcs, R.t1, &jf, fmax(GTOL, (n_ + 2) * DBL_EPSILON), &q);
    // the walk's certificate suffices when each row's level was its verification tolerance without noise (levels up to
    // BOXTOL R are not a verification: G1 ww' s = 2 was accepted with J off by 1.8e-6)
    double rat = walk_max_ratio_;
    R.pmp_violation = walk_max_level_;
    if (!(cert && walk_max_ratio_ <= 1.0 && walk_max_level_ <= BOXTOL * R_))
        rat = verify(R.S, R.narcs, R.t1, junction_accuracy(R.S, R.narcs, R.t1), &R.pmp_violation);
    if (conv && !(rat <= 1.0)) { conv = false; why = FLATMPC_STR("optimality check failed"); }   // NaN fails
    if (conv && !(q <= 1.0)) { conv = false; why = FLATMPC_STR("terminal condition check failed"); }
    // the state the applied input drives is the plan's to the box spec (BOXTOL: a decade below the 1e-6 acceptance of
    // the exact re-simulation; GTOL is not reachable here: an honest stiff plan's gap is EPS |H| times its terms)
    bool cold = false;                                 // a basis whose costate rows the builder's bound did not cover
    for (int k = 0; k < R.narcs && conv; ++k) { const SetBasis* b = basis_lookup_(basis_context_, basis_key(R.S[k])); cold = cold || !b || b->costate_error > BOXTOL; }
    if (conv && cold && !(costate_gap(R) <= BOXTOL)) { conv = false; why = FLATMPC_STR("plan costate does not follow its state"); }
    if (conv && !(state_gap(R) <= BOXTOL)) { conv = false; why = FLATMPC_STR("plan state does not follow its input"); }
    R.cost = loose ? HUGE_VAL : cost(R.S, R.narcs, R.t1, end_terms(R.S, R.narcs, R.t1)) + jf;
    if (conv && !isfinite(R.cost)) { conv = false; why = FLATMPC_STR("non-finite cost"); }
    R.converged = conv;
    R.failure = conv ? nullptr : basis_failure() ? basis_failure() : (why ? why : FLATMPC_STR("not converged"));
    return conv;
}

void GeneralSolver::eval_x(const GeneralResult& R, double t, double x[MAXN]) const {
    double z[N2 + 1];
    for (int i = 0; i < n_; ++i) x[i] = 0.0;
    if (R.narcs < 1) return;
    if (t < 0.0) t = 0.0;
    if (t > problem_->T) t = problem_->T;
    int k = 0;
    while (k < R.narcs - 1 && t >= R.t1[k]) ++k;
    Arc a;
    if (!arc(k, R.S, R.narcs, R.t1, a)) return;
    a.x = R.x[k];
    z_at(a, t - a.t0, z);
    for (int i = 0; i < n_; ++i) x[i] = z[i];
}

// u = Lc^-T vt (R = Lc Lc^T), saturated to lo <= M u <= hi
void GeneralSolver::clamp_u(double* u) const {
    FLATMPC_PROF_SCOPE(G_CLAMP_U);
    for (int i = m_ - 1; i >= 0; --i) {
        double s = u[i];
        for (int k = i + 1; k < m_; ++k) s -= Lc_[k][i] * u[k];
        u[i] = s / Lc_[i][i];
    }
    if (!problem_->has_bounds) return;
    double w[MAXM], A[MAXM * MAXM];
    bool out = false;
    for (int r = 0; r < m_; ++r) {
        double s = 0.0;
        for (int j = 0; j < m_; ++j) { s += problem_->M[r][j] * u[j]; A[r * MAXM + j] = problem_->M[r][j]; }
        w[r] = fmin(fmax(s, problem_->lo[r]), problem_->hi[r]);
        out = out || w[r] != s;
    }
    if (out && m_regular_ && lu_solve(A, m_, MAXM, w, 1, 1))   // (M singular to rounding: u as projected)
        for (int j = 0; j < m_; ++j) u[j] = w[j];
}

bool GeneralSolver::eval_u(const GeneralResult& R, double t, double u[MAXM]) const {
    double z[N2 + 1], wt[MAXM], v[MAXM];
    if (R.narcs < 1) return false;
    if (t < 0.0) t = 0.0;
    if (t > problem_->T) t = problem_->T;
    int k = 0;
    while (k < R.narcs - 1 && t >= R.t1[k]) ++k;
    Arc a;
    if (!arc(k, R.S, R.narcs, R.t1, a)) return false;
    a.x = R.x[k];
    z_at(a, t - a.t0, z);
    wt_at(z + n_, wt);
    for (int i = 0; i < m_; ++i) {
        double s = a.q[i];
        for (int j = 0; j < m_; ++j) s += a.P[i][j] * wt[j];
        v[i] = s;
    }
    clamp_u(v);
    for (int i = 0; i < m_; ++i) u[i] = v[i];
    return true;
}

// mean input over [t0, t1] (closed form); u is left unchanged on failure
bool GeneralSolver::mean_u(const GeneralResult& R, double t0, double t1, double u[MAXM]) const {
    FLATMPC_PROF_SCOPE(G_MEAN_U);
    double v[MAXM] = {0.0, 0.0, 0.0, 0.0};
    if (R.narcs < 1 || !(t1 > t0)) return false;
    Arc a;
    ArcFunction F;
    for (int k = 0; k < R.narcs; ++k) {
        if (!arc(k, R.S, R.narcs, R.t1, a)) return false;
        const double sa = fmax(t0, a.t0) - a.t0, sb = fmin(t1, a.t0 + a.L) - a.t0;
        if (!(sb > sa)) continue;
        a.x = R.x[k];
        double I[MAXM];
        if (!channels(a, F)) return false;
        w_integral(F, sa, sb, I);
        for (int i = 0; i < m_; ++i) {
            double s = a.q[i] * (sb - sa);
            for (int j = 0; j < m_; ++j) s += a.P[i][j] * I[j];
            v[i] += s / (t1 - t0);
        }
    }
    clamp_u(v);
    for (int i = 0; i < m_; ++i) u[i] = v[i];
    return true;
}

int GeneralSolver::switch_times(const GeneralResult& R, double* out, int maxout) const {
    int k = 0;
    for (int a = 0; a + 1 < R.narcs && k < maxout; ++a) out[k++] = R.t1[a];
    return k;
}

}  // namespace flatmpc
