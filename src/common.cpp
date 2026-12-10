// Code shared by the solver tiers: profiler storage (-DLQOCP_PROF), polynomial and linear-algebra helpers and the
// problem checks. See internal.hpp and setup.hpp. No heap, no exceptions, no STL.
#include "../include/flatmpc/flatmpc.hpp"
#include "internal.hpp"
#include "setup.hpp"

#include <math.h>
#include <string.h>

namespace lqocp {
#ifdef LQOCP_PROF
namespace prof {
#define LQOCP_PROF_NAME(x) #x,
const char* const name[NID] = {"top", LQOCP_PROF_IDS(LQOCP_PROF_NAME)};
uint64_t incl[NID], excl[NID], pincl[NID][NID];
uint32_t calls[NID], pcalls[NID][NID], depth[NID];
int cur = NONE;
uint64_t* cur_child = nullptr;
#if defined(__arm__)
uint32_t lo_, hi_;
#else
}  // namespace prof
}  // namespace lqocp
#include <chrono>
namespace lqocp {
namespace prof {
uint64_t now() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif
void reset() {
    memset(incl, 0, sizeof incl); memset(excl, 0, sizeof excl); memset(pincl, 0, sizeof pincl);
    memset(calls, 0, sizeof calls); memset(pcalls, 0, sizeof pcalls);
}
}  // namespace prof
#endif

namespace pd {   // polynomial/linear-algebra helpers (lqocp_pd.hpp)

const real GL_X[4] = {-0.86113631159405257522, -0.33998104358485626480,
                        0.33998104358485626480, 0.86113631159405257522};
const real GL_W[4] = {0.34785484513745385737, 0.65214515486254614263,
                        0.65214515486254614263, 0.34785484513745385737};

real fact(int k) {
    real f = 1.0;
    for (int i = 2; i <= k; ++i) f *= i;
    return f;
}

real ipow(real x, int k) {
    real r = 1.0;
    for (int i = 0; i < k; ++i) r *= x;
    return r;
}

template <class T>
bool lu_solve(T* A, int n, int ld, T* B, int nrhs, int ldb) {
    T amax = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) amax = fmax(amax, fabs(A[i * ld + j]));
    if (amax == T(0)) return false;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        T best = fabs(A[k * ld + k]);
        for (int i = k + 1; i < n; ++i)
            if (fabs(A[i * ld + k]) > best) { best = fabs(A[i * ld + k]); piv = i; }
        if (best <= T(1e-300) || best < T(1e-15) * amax * T(1e-3)) return false;
        if (piv != k) {
            for (int j = 0; j < n; ++j) { T t = A[k * ld + j]; A[k * ld + j] = A[piv * ld + j]; A[piv * ld + j] = t; }
            for (int j = 0; j < nrhs; ++j) { T t = B[k * ldb + j]; B[k * ldb + j] = B[piv * ldb + j]; B[piv * ldb + j] = t; }
        }
        for (int i = k + 1; i < n; ++i) {
            T f = A[i * ld + k] / A[k * ld + k];
            if (f == T(0)) continue;
            for (int j = k + 1; j < n; ++j) A[i * ld + j] -= f * A[k * ld + j];
            for (int j = 0; j < nrhs; ++j) B[i * ldb + j] -= f * B[k * ldb + j];
        }
    }
    for (int j = 0; j < nrhs; ++j) {
        for (int i = n - 1; i >= 0; --i) {
            T s = B[i * ldb + j];
            for (int k = i + 1; k < n; ++k) s -= A[i * ld + k] * B[k * ldb + j];
            B[i * ldb + j] = s / A[i * ld + i];
        }
    }
    return true;
}
template bool lu_solve<double>(double*, int, int, double*, int, int);
#ifdef LQOCP_FLOAT
template bool lu_solve<float>(float*, int, int, float*, int, int);   // tier 1's scalar in a float build
#endif

}  // namespace pd
using namespace pd;

namespace pd {

// own frame: the factor's scratch lives only during the check
__attribute__((noinline)) bool psd_ok(const double (*S)[MAXN], int n) {
    double C[MAXN * MAXN];
    return psd_factor(S, n, C);
}

bool symmetric(const double (*S)[MAXN], int n) {   // relative to |S_ij| <= sqrt(S_ii S_jj) of a PSD S
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (fabs(S[i][j] - S[j][i]) > 1e-12 * (fabs(S[i][j]) + fabs(S[j][i]) + sqrt(fabs(S[i][i] * S[j][j]))))
                return false;
    return true;
}

// input checks at the trust boundary (tiers 1 and 3); nullptr if fine
const char* check_problem(const Problem& p) {
    if (p.m < 1 || p.m > MAXM) return LQOCP_STR("unsupported number of chains");
    int n = 0;
    for (int j = 0; j < p.m; ++j) {
        if (p.orders[j] < 1 || p.orders[j] > MAXK) return LQOCP_STR("unsupported chain order");
        n += p.orders[j];
    }
    if (n > MAXN) return LQOCP_STR("too many states");
    if (!(p.T > 0.0) || !isfinite(p.T)) return LQOCP_STR("T must be finite and > 0");
    for (int i = 0; i < n; ++i)
        if (!isfinite(p.x0[i])) return LQOCP_STR("x0 not finite");
    for (int i = 0; i < n; ++i)
        if (!isfinite(p.xf[i])) return LQOCP_STR("xf not finite");
    if (p.has_bounds) {
        for (int r = 0; r < p.m; ++r) {
            for (int j = 0; j < p.m; ++j)
                if (!isfinite(p.M[r][j])) return LQOCP_STR("Umap not finite");
            // -inf lo / +inf hi disable a side (documented); NaN, +inf lo, -inf hi are errors
            if (isnan(p.lo[r]) || isnan(p.hi[r]) || p.lo[r] == HUGE_VAL || p.hi[r] == -HUGE_VAL)
                return LQOCP_STR("bounds NaN or infinite on the wrong side");
            if (p.lo[r] > p.hi[r]) return LQOCP_STR("bounds: lo > hi");
        }
    }
    if (p.has_cost) {
        for (int i = 0; i < p.m; ++i)
            for (int j = 0; j < p.m; ++j) {
                if (!isfinite(p.R[i][j])) return LQOCP_STR("R not finite");
                if (fabs(p.R[i][j] - p.R[j][i]) > 1e-12 * (fabs(p.R[i][j]) + fabs(p.R[j][i])))
                    return LQOCP_STR("R not symmetric");       // (rounding-level asymmetry is accepted)
            }
        bool q0 = true;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                if (!isfinite(p.Q[i][j])) return LQOCP_STR("Q not finite");
                q0 = q0 && p.Q[i][j] == 0.0;
            }
        if (!q0 && !symmetric(p.Q, n)) return LQOCP_STR("Q not symmetric");
        if (!q0 && !psd_ok(p.Q, n)) return LQOCP_STR("Q not PSD");   // (Qf: by each solver's own factor)
        if (p.has_Qf) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    if (!isfinite(p.Qf[i][j])) return LQOCP_STR("Qf not finite");
            if (!symmetric(p.Qf, n)) return LQOCP_STR("Qf not symmetric");
        }
    }
    return nullptr;
}
}  // namespace pd

namespace pd {

real pval(const real* b, int len, real s) {
    real r = 0.0;
    for (int i = len - 1; i >= 0; --i) r = r * s + b[i];
    return r;
}

// coefficients of p(t0 + s) from those of p(t) (len <= 4)
void shift(const real* a, int len, real t0, real* b) {
    for (int i = 0; i < len; ++i) {
        real s = 0.0;
        for (int p = i; p < len; ++p) s += a[p] * (fact(p) / (fact(i) * fact(p - i))) * ipow(t0, p - i);
        b[i] = s;
    }
}

real pscale(const real* b, int len, real L) {
    real s = 0.0;
    for (int i = 0; i < len; ++i) s += fabs(b[i]) * ipow(L, i);
    return s;
}

// Divide out the root at s=0 (drop leading coefficients with |b_i| L^i <= tol).
// Returns reduced length (0 if ~identically zero); k = multiplicity removed.
int strip(const real* b, int len, real L, real tol, real* red, int* kout) {
    int k = 0;
    while (k < len && fabs(b[k]) * ipow(L, k) <= tol) ++k;
    *kout = k;
    if (k == len) return 0;
    int rl = len - k;
    for (int i = 0; i < rl; ++i) red[i] = b[k + i];
    while (rl > 1 && fabs(red[rl - 1]) * ipow(L, rl - 1 + k) <= tol * EPS) --rl;
    return rl;
}

// real roots of a degree <= 2 polynomial (ascending), sorted; returns count
int roots_le2(const real* d0, int len, real* out) {
    real d[3] = {0, 0, 0};
    for (int i = 0; i < len && i < 3; ++i) d[i] = d0[i];
    while (len > 0 && d[len - 1] == 0.0) --len;
    if (len <= 1) return 0;
    if (len == 2) { out[0] = -d[0] / d[1]; return 1; }
    const real c0 = d[0], b1 = d[1], a2 = d[2];
    const real disc = b1 * b1 - 4 * a2 * c0;
    if (disc < 0) {
        if (disc > -1e-14 * TS * (b1 * b1 + fabs(4 * a2 * c0))) { out[0] = -b1 / (2 * a2); return 1; }
        return 0;
    }
    const real sq = sqrt(disc);
    const real qq = -0.5 * (b1 + (b1 >= 0 ? sq : -sq));
    if (qq == 0.0) { out[0] = 0.0; return 1; }
    real r0 = qq / a2, r1 = c0 / qq;
    if (r0 > r1) { real t = r0; r0 = r1; r1 = t; }
    out[0] = r0; out[1] = r1;
    return 2;
}

real bisect(const real* r, int len, real a, real b) {
    real fa = pval(r, len, a);
    for (int it = 0; it < 200; ++it) {
        const real mid = 0.5 * (a + b);
        if (mid <= a || mid >= b) break;
        const real fm = pval(r, len, mid);
        if (((fm > 0) == (fa > 0)) && fm != 0.0) { a = mid; fa = fm; }
        else b = mid;
    }
    return 0.5 * (a + b);
}

// Sign changes of phi(s) = s^k red(s) on (0, L] (tangential touches are not events).
void crossings(const real* red, int len, int k, real L, real tol, Cross& o) {
    o.n = 0;
    if (len <= 1) return;
    real d[3];
    for (int i = 1; i < len; ++i) d[i - 1] = i * red[i];
    real cr[2];
    const int nc = roots_le2(d, len - 1, cr);
    real pts[4], vals[4];
    int np = 0;
    pts[np++] = 0.0;
    for (int i = 0; i < nc; ++i)
        if (cr[i] > 0.0 && cr[i] < L && (np == 1 || cr[i] != pts[np - 1])) pts[np++] = cr[i];
    pts[np++] = L;
    vals[0] = red[0];
    for (int i = 1; i < np; ++i) vals[i] = pval(red, len, pts[i]);
    int zeros[4], nz = 0;
    real sig = vals[0] > 0 ? 1.0 : -1.0;
    for (int i = 1; i < np; ++i) {
        const real v = vals[i], x = pts[i];
        if (fabs(v) * ipow(x, k) <= tol) {
            if (i < np - 1) zeros[nz++] = i;
            continue;
        }
        const real sg = v > 0 ? 1.0 : -1.0;
        if (sg != sig) {
            if (vals[i - 1] * v <= 0) {
                o.root[o.n] = bisect(red, len, pts[i - 1], x);
                o.simple[o.n] = (nz == 0);
            } else {
                o.root[o.n] = pts[zeros[nz - 1]];          // odd root at a flat point
                o.simple[o.n] = false;
            }
            ++o.n;
            sig = sg;
        }
        nz = 0;
    }
}

// Earliest event of a walk on [t, t + L] (tiers 1 and 2): rows key < nrows with has[key], polynomial phi[key] in time,
// shifted to t. Rows of the last event (zev) are zero at t by construction: their constant term is set to 0, else a new
// multiplier's root error, amplified by nearly dependent rows (B near T*), stalls the walk. Per row: evk, rootk (from
// t), simplek; *imm: rows already beyond tolerance at t (not zero there). Returns the earliest root (HUGE_VAL: none).
real first_event(const real (*phi)[4], const bool* has, int nrows, uint16_t zev, real t, real L, real T, real R,
                 real* rootk, bool* simplek, bool* evk, uint16_t* imm) {
    real s1 = HUGE_VAL;
    *imm = 0;
    for (int key = 0; key < nrows; ++key) {
        evk[key] = false;
        if (!has[key]) continue;
        real b[4], red[4];
        int k;
        shift(phi[key], 4, t, b);
        if ((zev >> key) & 1u) b[0] = 0.0;
        const real tol = 1e-12 * TS * (pscale(b, 4, T) + R);   // as lex_ok: no stall on a tiny last arc
        const int rl = strip(b, 4, L, tol, red, &k);
        if (rl == 0) continue;
        if (red[0] > 0) {                            // inconsistent at t+: degenerate event
            evk[key] = true; rootk[key] = 0.0; simplek[key] = false;
            s1 = 0.0;
            if (!k) *imm |= (uint16_t)(1u << key);
            continue;
        }
        Cross cr;
        crossings(red, rl, k, L, tol, cr);
        if (cr.n) {
            evk[key] = true; rootk[key] = cr.root[0]; simplek[key] = cr.simple[0];
            if (cr.root[0] < s1) s1 = cr.root[0];
        }
    }
    return s1;
}

}  // namespace pd

}  // namespace lqocp
