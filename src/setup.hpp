// Setup shared by tier 1 (Solver, energy.cpp) and tier 3 (GeneralSolver, general.cpp): templates on the scalar type
// (float tier 1 / double tier 3), so each tier instantiates its own. Not part of the API.
#ifndef FLATMPC_SETUP_HPP
#define FLATMPC_SETUP_HPP

#include "internal.hpp"

#include <math.h>

namespace flatmpc {
namespace detail {

// TS of the scalar type T (a double GeneralSolver in a float build keeps the double tolerances)
template <class T> constexpr double ts_of() { return sizeof(T) == sizeof(real) ? (double)TS : 1.0; }

// S = C^T C (C upper triangular, row stride MAXN): semidefinite Cholesky of the unit-diagonal Ss = D S D, D = diag(S)^-1/2
// (pivots are scale-free; a zero pivot leaves a zero row and needs a zero column, else S is indefinite). false: not PSD
template <class T>
bool psd_factor(const double (*S)[MAXN], int n, T* C) {
    for (int i = 0; i < MAXN * MAXN; ++i) C[i] = 0.0;
    T D[MAXN];
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k)          // a zero diagonal needs a zero row (else indefinite)
            if (S[i][i] < 0.0 || (S[i][i] == 0.0 && S[i][k] != 0.0)) return false;
        D[i] = S[i][i] > 0.0 ? 1.0 / sqrt((T)S[i][i]) : 0.0;
    }
    // a pivot of the unit-diagonal Ss is 1 - sum of j squares <= 1: rounding 2 n eps (tol)
    const T eps = sizeof(T) == 4 ? FLT_EPSILON : DBL_EPSILON, tol = 2 * n * eps;
    for (int j = 0; j < n; ++j) {
        T d = D[j] > 0.0 ? 1.0 : 0.0;
        for (int k = 0; k < j; ++k) d -= C[k * MAXN + j] * C[k * MAXN + j];
        // indefinite only beyond the pivot's sensitivity to S's own rounding (the caller's eps per entry plus our scaling,
        // 4 eps |Ss_ij| <= 4 eps): the Schur complement d moves by up to 4 eps (1 + |x|_1)^2, x = C_lead^+ C_j (zero rows: 0)
        // (x lives in row j's unused lower part, cleared after: no stack array on the setup path)
        T* x = C + j * MAXN, x1 = 0.0;
        for (int k = j - 1; k >= 0; --k) {
            T s = C[k * MAXN + j];
            for (int l = k + 1; l < j; ++l) s -= C[k * MAXN + l] * x[l];
            x[k] = C[k * MAXN + k] > 0.0 ? s / C[k * MAXN + k] : 0.0;
            x1 += fabs(x[k]);
        }
        for (int k = 0; k < j; ++k) x[k] = 0.0;
        const T dz = tol + 4 * eps * (1 + x1) * (1 + x1);   // d's uncertainty: |d| <= dz is zero
        if (d < -dz) return false;
        const bool zero = d <= dz;
        if (!zero) C[j * MAXN + j] = sqrt(d);
        for (int i = j + 1; i < n; ++i) {
            T s = S[i][j] * D[i] * D[j];
            for (int k = 0; k < j; ++k) s -= C[k * MAXN + i] * C[k * MAXN + j];
            if (zero) {   // PSD: s^2 <= d * Ss_ii <= dz
                if (s * s > dz) return false;
            } else {
                C[j * MAXN + i] = s / C[j * MAXN + j];
            }
        }
    }
    for (int j = 0; j < n; ++j)                  // undo the scaling: C = Cs D^-1 (columns)
        for (int i = 0; i <= j; ++i) C[i * MAXN + j] = D[j] > 0.0 ? C[i * MAXN + j] / D[j] : 0.0;
    return true;
}
// Box rows on vt (Mrow = M Lc^-T): rows[2r] = Mrow[r] <= hi_r, rows[2r+1] = -Mrow[r] <= -lo_r. Parallel rows
// (duplicate, opposing, multiple: row r = a row q) make the active-row Gram singular: row r's bounds tighten
// row q's, row r is dropped. ma(r, j) = the product's terms sum_k |M_rk| |Lc^-T_kj| (= |M| without Lc), computed
// only for the pairs tested (no m x m array on the setup path). rownorm2 = |rows|^2;
// R = 1 + the largest finite bound. nullptr if fine
template <class T, class F>
const char* build_rows(const Problem& p, const T (*Mrow)[MAXM], const F& ma, T (*rows)[MAXM], T* rhs,
                       bool* finite, T* rownorm2, T* R, T one = 1.0) {
    const int m = p.m;
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < m; ++j) {
            rows[2 * r][j] = Mrow[r][j];
            rows[2 * r + 1][j] = -Mrow[r][j];
        }
        rhs[2 * r] = p.hi[r];
        rhs[2 * r + 1] = -p.lo[r];
        finite[2 * r] = p.has_bounds && isfinite(p.hi[r]);
        finite[2 * r + 1] = p.has_bounds && isfinite(p.lo[r]);
    }
    for (int r = 1; r < m; ++r)
        for (int q = 0; q < r && (finite[2 * r] || finite[2 * r + 1]); ++q) {
            T dot = 0.0, n2 = 0.0;
            bool par = true;
            for (int j = 0; j < m; ++j) { dot += Mrow[q][j] * Mrow[r][j]; n2 += Mrow[q][j] * Mrow[q][j]; }
            if (!(n2 > 0.0)) continue;
            const T a = dot / n2;
            // M's rows parallel to their own rounding (eps per entry): Mrow_r - a Mrow_q is then within the rounding of
            // both products (gamma_m Ma), of a (dot / n2: (2m + 1) eps) and of the difference: (3m + 3) eps (Ma_r + |a| Ma_q).
            // Lc^-T's own error is common to both rows and cancels
            const T ge = (3 * m + 3) * (sizeof(T) == 4 ? FLT_EPSILON : DBL_EPSILON);
            for (int j = 0; j < m; ++j) par = par && fabs(Mrow[r][j] - a * Mrow[q][j]) <= ge * (ma(r, j) + fabs(a) * ma(q, j));
            if (!par || a == 0.0) continue;
            const T hi = finite[a > 0.0 ? 2 * r : 2 * r + 1] ? (a > 0.0 ? rhs[2 * r] : -rhs[2 * r + 1]) / a : HUGE_VAL;
            const T lo = finite[a > 0.0 ? 2 * r + 1 : 2 * r] ? (a > 0.0 ? -rhs[2 * r + 1] : rhs[2 * r]) / a : -HUGE_VAL;
            if (isfinite(hi) && (!finite[2 * q] || hi < rhs[2 * q])) { rhs[2 * q] = hi; finite[2 * q] = true; }
            if (isfinite(lo) && (!finite[2 * q + 1] || -lo < rhs[2 * q + 1])) { rhs[2 * q + 1] = -lo; finite[2 * q + 1] = true; }
            if (finite[2 * q] && finite[2 * q + 1] && rhs[2 * q] < -rhs[2 * q + 1]) return FLATMPC_STR("bounds: lo > hi");
            finite[2 * r] = finite[2 * r + 1] = false;
        }
    T mx = 0.0;
    for (int k = 0; k < 2 * m; ++k) {
        T s = 0.0;
        for (int j = 0; j < m; ++j) s += rows[k][j] * rows[k][j];
        rownorm2[k] = s;
        if (finite[k]) mx = fmax(mx, fabs(rhs[k]));
    }
    // shortcut (one = 1, tier 3): the absolute 1 is in input units (not scale invariant); tier 3 needs it as margin for its
    // unbounded BVP noise (without it quick 317 -> 215); upgrade with a BVP conditioning bound. Tier 1: one = 0, the
    // controls' scale is the largest finite bound
    *R = one + mx;
    return nullptr;
}

// Vertices v = M^-1 u of the box {lo <= M v <= hi} on the merged rows: column k < 2^m of V (row stride 2^m + m;
// the last m columns get M^-1). false: unbounded (a side disabled, or a row dropped as parallel: the box is open
// along M's null direction), or M singular to rounding (kappa_inf(M) m EPS >= 1, LU's relative forward-error bound
// reaches 1: the vertices are undetermined, counted as unbounded like an exactly singular M)
template <class T>
bool box_vertices(const Problem& p, const T* rhs, const bool* finite, T* V) {
    const int m = p.m;
    for (int k = 0; k < 2 * m; ++k)
        if (!finite[k]) return false;
    T A[MAXM * MAXM];
    const int nv = 1 << m, ld = nv + m;
    T mn = 0.0, mi = 0.0;
    for (int r = 0; r < m; ++r) {
        T s = 0.0;
        for (int j = 0; j < m; ++j) {
            A[r * MAXM + j] = p.M[r][j];
            s += fabs(A[r * MAXM + j]);
            V[r * ld + nv + j] = r == j ? 1.0 : 0.0;
        }
        mn = fmax(mn, s);
        for (int k = 0; k < nv; ++k) V[r * ld + k] = (k >> r & 1) ? rhs[2 * r] : -rhs[2 * r + 1];
    }
    if (!lu_solve(A, m, MAXM, V, ld, ld)) return false;
    for (int r = 0; r < m; ++r) {
        T s = 0.0;
        for (int j = 0; j < m; ++j) s += fabs(V[r * ld + nv + j]);
        mi = fmax(mi, s);
    }
    return mn * mi * m * (sizeof(T) == sizeof(real) ? EPS : DBL_EPSILON) < 1.0;
}

// sig_i = max(sig_i, reach of state i under the box: umax_j T^e / e!, e = order - derivative index), V from box_vertices
template <class T>
void box_reach(const Problem& p, const T* V, T* sig) {
    const int nv = 1 << p.m, ld = nv + p.m;
    for (int j = 0, o = 0; j < p.m; o += p.orders[j++]) {
        T um = 0.0;
        for (int k = 0; k < nv; ++k) um = fmax(um, fabs(V[j * ld + k]));
        for (int q = 0; q < p.orders[j]; ++q) {
            const int e = p.orders[j] - q;
            sig[o + q] = fmax(sig[o + q], um * ipow(p.T, e) / factorial(e));
        }
    }
}

// Projection on the face of the active rows S (m inputs): P = I - A^T G^-1 A, q = A^T G^-1 b with G = A A^T;
// X (row stride MAXM + 1) = G^-1 [A | b] for the multipliers, idx/na the active rows. zfull: P = 0 exactly when
// every input is fixed (na == m). false (P = I, q = 0) on more than MAXM rows or a singular Gram
template <class T>
bool project(const T (*rows)[MAXM], const T* rhs, int m, uint16_t S, bool zfull, T P[MAXM][MAXM], T q[MAXM],
             T* X, int* idx, int* nap) {
    int na = 0;
    *nap = 0;
    for (int i = 0; i < m; ++i) {
        q[i] = 0.0;
        for (int j = 0; j < m; ++j) P[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int k = 0; k < 2 * m; ++k)
        if (S & (1u << k)) { if (na >= MAXM) return false; idx[na++] = k; }
    if (na == 0) return true;
    T G[MAXM * MAXM];
    const int ldx = MAXM + 1;
    for (int a = 0; a < na; ++a) {
        for (int b = 0; b < na; ++b) {
            T s = 0.0;
            for (int j = 0; j < m; ++j) s += rows[idx[a]][j] * rows[idx[b]][j];
            G[a * MAXM + b] = s;
        }
        for (int j = 0; j < m; ++j) X[a * ldx + j] = rows[idx[a]][j];
        X[a * ldx + m] = rhs[idx[a]];
    }
    if (!lu_solve(G, na, MAXM, X, m + 1, ldx)) return false;
    for (int i = 0; i < m; ++i)
        for (int a = 0; a < na; ++a) {
            const T ai = rows[idx[a]][i];
            for (int j = 0; j < m; ++j) P[i][j] = (zfull && na == m) ? 0.0 : P[i][j] - ai * X[a * ldx + j];
            q[i] += ai * X[a * ldx + m];
        }
    *nap = na;
    return true;
}

// R = Lc Lc^T: Cholesky of the symmetrised R, 0.5 (R_ij + R_ji), in the tier's scalar type T (tiers 1 and 3: rows act
// on vt = Lc^T v, so the cost is |vt|^2). false: R not SPD (a pivot <= 0). Each tier forms its own inverse factor
// (tier 1 Lc^-1 by forward, tier 3 Lc^-T by back substitution): tier 3's accept set is sensitive to the last bits of
// Lc^-T (TINY's R, cond ~2e6: one rounding flips about 4 % of random cases either way), so its arithmetic is kept.
template <class T>
bool r_factor(const Problem& p, int m, T (*Lc)[MAXM]) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) Lc[i][j] = 0.0;
    for (int j = 0; j < m; ++j) {
        T d = p.R[j][j];
        for (int k = 0; k < j; ++k) d -= Lc[j][k] * Lc[j][k];
        if (!(d > 0.0)) return false;
        Lc[j][j] = sqrt(d);
        for (int i = j + 1; i < m; ++i) {
            T s = 0.5 * (p.R[i][j] + p.R[j][i]);
            for (int k = 0; k < j; ++k) s -= Lc[i][k] * Lc[j][k];
            Lc[i][j] = s / Lc[j][j];
        }
    }
    return true;
}

}  // namespace detail
}  // namespace flatmpc

#endif
