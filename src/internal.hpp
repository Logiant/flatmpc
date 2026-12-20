// Internal helpers of the solver core, defined in common.cpp and shared by the tiers (energy.cpp, state.cpp,
// general.cpp, general_basis.cpp). Not part of the API.
#ifndef FLATMPC_INTERNAL_HPP
#define FLATMPC_INTERNAL_HPP

#include <float.h>
#include <math.h>

#include "../include/flatmpc/flatmpc.hpp"

// Failure texts in flash where const data is otherwise copied to RAM (Teensy 4 builds set FLATMPC_FLASH; its flash is
// memory-mapped, so the pointer reads as usual). One section per text: GCC rejects function-local statics of
// different functions in one named section ("section type conflict").
#ifdef FLATMPC_FLASH
#define FLATMPC_SN2(k) #k
#define FLATMPC_SN(k) FLATMPC_SN2(k)
#define FLATMPC_STR(s) \
    ({ static const char flatmpc_str_[] __attribute__((section(".progmem.flatmpc" FLATMPC_SN(__COUNTER__)))) = s; &flatmpc_str_[0]; })
#else
#define FLATMPC_STR(s) (s)
#endif

namespace flatmpc {

static const char* const CAPFAIL = "arc capacity FLATMPC_MAXARC_E exceeded";   // failure texts of tiers 1 and 3
static const char* const INFEAS = "infeasible endpoint (no feasible input)";

namespace detail {

// Round-off tolerances are written for double as k * DBL_EPSILON; TS rescales them to
// the scalar type (1 in double, FLATMPC_FTOL FLT_EPSILON / 1e-12 in float).
constexpr real EPS = sizeof(real) == 4 ? FLT_EPSILON : DBL_EPSILON;
// a time relative to T to rounding in double (tiers 2, 3): T rounds to eps T / 2; a few sums
constexpr double TEPS = 4 * DBL_EPSILON;
#ifndef FLATMPC_FTOL
#define FLATMPC_FTOL 32
#endif
constexpr real TS = sizeof(real) == 4 ? FLATMPC_FTOL * FLT_EPSILON / 1e-12 : 1.0;
// Tier 1's row accuracy relative to (amplitude + R): its Newton stop (double; tier 3's GTOL), the walk's event and
// verify's tolerance. double-typed so a float build's products round as before.
constexpr double ROWTOL = 1e-12 * TS;
// a row (or v) of amplitude amp known to ROWTOL relative to (amp + R): tier 1's event_tol, the walks' event rows
// (the sum in the operands' type, the product in double: a float build rounds as each caller did before)
template <class T> inline double row_tol(T amp, T R) { return ROWTOL * (amp + R); }
// Calls f(S) for the candidate active sets of m rows (each inactive, upper or lower; a row's bound active only where finite,
// finite[2 r]: upper, finite[2 r + 1]: lower), by increasing size, until f returns true (tiers 1 and 3)
template <class F> bool for_sets(int m, const bool* finite, F f) {
    int total = 1;
    for (int r = 0; r < m; ++r) total *= 3;
    for (int sz = 0; sz <= m; ++sz)
        for (int code = 0; code < total; ++code) {
            uint16_t S = 0;
            int cc = code, cnt = 0;
            bool ok = true;
            for (int r = 0; r < m; ++r) {
                const int d = cc % 3;
                cc /= 3;
                if (d == 1) { S |= (uint16_t)(1u << (2 * r)); ++cnt; if (!finite[2 * r]) ok = false; }
                if (d == 2) { S |= (uint16_t)(1u << (2 * r + 1)); ++cnt; if (!finite[2 * r + 1]) ok = false; }
            }
            if (ok && cnt == sz && f(S)) return true;
        }
    return false;
}

// Box acceptance in input units, relative to R (tier 1's verify): the validator's 1e-6 with a decade of margin
// (float: its rounding). Also the loosest switching-row tolerance tier 3 accepts.
constexpr real BOXTOL = sizeof(real) == 4 ? 1e-4 : 1e-7;

extern const real GL_X[4], GL_W[4];   // 4-point Gauss-Legendre nodes / weights on [-1, 1]

const char* check_problem(const Problem& p);   // input checks at the trust boundary (tiers 1 and 3); nullptr if fine
real factorial(int k);
real ipow(real x, int k);
// In-place LU solve of A x = b (A n x n, row stride ld); nrhs columns of B (row stride ldb). false if singular.
template <class T> bool lu_solve(T* A, int n, int ld, T* B, int nrhs, int ldb);
real poly_eval(const real* b, int len, real s);
inline double poly_deriv(const double* b, double t) { return (3 * b[3] * t + 2 * b[2]) * t + b[1]; }   // d/dt of the cubic b (poly_eval order)
void taylor_shift(const real* a, int len, real t0, real* b);
real poly_scale(const real* b, int len, real L);
int strip_root(const real* b, int len, real L, real tol, real* red, int* kout);
int quadratic_roots(const real* d0, int len, real* out);
struct Cross {
    int n;
    real root[4];
    bool simple[4];
};
void crossings(const real* red, int len, int k, real L, real tol, Cross& o);

// Set S (bit 2r: row r at its upper bound, 2r+1: at its lower) is admissible (tiers 1 to 3); see common.cpp.
bool valid_set(uint16_t S, int m, const bool* finite);

// Earliest event of a walk on [t, t + L] (tiers 1 and 2): rows key < nrows with has[key], polynomial phi[key] in time,
// shifted to t. Rows of the last event (zev) are zero at t by construction: their constant term is set to 0, else a new
// multiplier's root error, amplified by nearly dependent rows (B near T*), stalls the walk. Per row: evk, rootk (from
// t), simplek; *imm: rows already beyond tolerance at t (not zero there). Returns the earliest root (HUGE_VAL: none).
inline real first_event(const real (*phi)[4], const bool* has, int nrows, uint16_t zev, real t, real L, real T, real R,
                 real* rootk, bool* simplek, bool* evk, uint16_t* imm) {
    real s1 = HUGE_VAL;
    *imm = 0;
    for (int key = 0; key < nrows; ++key) {
        evk[key] = false;
        if (!has[key]) continue;
        real b[4], red[4];
        int k;
        taylor_shift(phi[key], 4, t, b);
        if ((zev >> key) & 1u) b[0] = 0.0;
        const real tol = row_tol(poly_scale(b, 4, T), R);   // as lex_valid: no stall on a tiny last arc
        const int rl = strip_root(b, 4, L, tol, red, &k);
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

// Dense row kernels shared by tier 2's orth / qr and tier 3's ortho (Gram-Schmidt): a . b, and y -= s x
inline double dot(int n, const double* a, const double* b) { double s = 0.0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; }
inline void axpy(int n, double s, const double* x, double* y) { for (int i = 0; i < n; ++i) y[i] -= s * x[i]; }

// Polynomial sum_k P[k] t^k of np terms (Horner), and its root on [lo, hi] where it is monotone with a sign change:
// safeguarded Newton (D: the derivative's coefficients; a step that leaves the bracket bisects; stops when the Newton step
// does not move the iterate, f is 0 there, or the bracket closes). The one root refinement of tiers 1-3. noinline: one
// arithmetic for every caller (FMA contraction on ARM follows inlining).
template <class T> __attribute__((noinline)) T horner(const T* P, int np, T t) {
    T s = 0.0;
    for (int k = np - 1; k >= 0; --k) s = s * t + P[k];
    return s;
}
template <class T> __attribute__((noinline)) T poly_zero(const T* P, const T* D, int np, T lo, T hi, int* its = nullptr) {
    const T flo = horner(P, np, lo);
    if (flo == 0.0) { if (its) *its = 0; return lo; }   // lo is the root (else the sign test has no side)
    T t = 0.5 * (lo + hi), dx = hi - lo, dxo = dx;
    int it = 0;
    // no iteration cap: a Newton step is taken only inside the bracket and at most half the step before the last one
    // (else a bisection, which halves the bracket), so the steps shrink geometrically between bisections and the bracket
    // does at each: t stops moving after finitely many doubles (rtsafe's safeguard, Numerical Recipes 9.4; against the
    // last step instead, early Newton steps just over half of it are bisected: +21 % iterations, nothing gained)
    for (;; ++it) {
        const T ft = horner(P, np, t), dt = horner(D, np - 1, t);
        if ((ft > 0) == (flo > 0)) lo = t; else hi = t;
        T tn = (dt != 0.0) ? t - ft / dt : 0.5 * (lo + hi);
        if (ft == 0.0 || tn == t) break;   // Newton has converged: t is the root to rounding
        if (!(tn > lo && tn < hi) || fabs(tn - t) > 0.5 * fabs(dxo)) tn = 0.5 * (lo + hi);
        if (tn == t || !(hi > lo)) break;
        dxo = dx; dx = tn - t;
        t = tn;
    }
    if (its) *its = it;
    return t;
}

// Tail of the event walks (tiers 1-3; the row detection before it is each tier's own). The events q < nev
// (ev(q, &key, &root, &simple); false: row q has none) within gtol of the earliest s1 form the group, and
// *zev = their rows less imm (rows already beyond tolerance there, not zero by construction). One simple event
// toggles its row (control continuity) when ok(S ^ row); otherwise fb(S ^ group, *zev, &Snew) picks the set
// (degenerate event). A new set is appended at tn (capacity cap: *capfail). The same set again: prog (tier 1) fails
// only an event that made no progress (s1 = 0; otherwise time advances over finitely many roots); else (tiers 2, 3)
// more than 3 in a row fail (shortcut: policy).
template <class Real, class Event, class Valid, class Fallback>
bool walk_next(int nev, Event ev, Real s1, double gtol, uint16_t imm, Valid ok, Fallback fb, uint16_t* zev, uint16_t& S,
               uint16_t* seq, Real* tau, Real tn, int& ns, int cap, bool* capfail, int& stall, bool prog = false) {
    int ngroup = 0, gkey = -1;
    bool gsimple = false;
    uint16_t gmask = 0;
    for (int q = 0; q < nev; ++q) {
        int key;
        Real root;
        bool simple;
        if (ev(q, &key, &root, &simple) && root <= s1 + gtol) {
            ++ngroup; gkey = key; gsimple = simple; gmask |= (uint16_t)(1u << key);
        }
    }
    *zev = (uint16_t)(gmask & ~imm);
    uint16_t Snew = 0xFFFFu;
    if (ngroup == 1 && gsimple) {                    // add the row whose gap hit 0 / drop the row whose mu hit 0
        const uint16_t cand = (uint16_t)(S ^ (1u << gkey));
        if (ok(cand)) Snew = cand;
    }
    if (Snew == 0xFFFFu && !fb((uint16_t)(S ^ gmask), *zev, &Snew)) return false;
    if (Snew != S) {
        if (ns >= cap) {
            if (capfail) *capfail = true;
            return false;
        }
        tau[ns - 1] = tn;
        seq[ns++] = Snew;
        S = Snew;
        stall = 0;
    } else if (prog ? !(s1 > 0) : ++stall > 3) {
        return false;
    }
    return true;
}

// Newton direction on a concave dual (tiers 1, 2). solve(shift, x): (H + shift I) x = x in place, H = -Hess D (PSD);
// false if singular. H singular to rounding: one shift by the LU's backward error n EPS |H| (to the LU, H and H plus
// that are the same matrix). Still singular (H = 0 to rounding: D linear along what is left): steepest ascent -F, its
// length set by ray_search.
template <class Real, class Solve> void newton_dir(int n, Real hmax, const Real* F, Real* dir, Solve solve) {
    for (int a = 0; a < 2; ++a) {
        for (int i = 0; i < n; ++i) dir[i] = -F[i];
        if (solve(a ? n * EPS * hmax : 0.0, dir)) return;
    }
    for (int i = 0; i < n; ++i) dir[i] = -F[i];
}

// Line search on a concave dual phi(a) = D(iterate + a step) (tiers 1, 2): phi'(a) = -F(a) . dir (dir: the step in F's
// coordinates), nonincreasing in a; slope = phi'(0), D0 = phi(0), Dn = D's rounding, F20 = |F(0)|^2. A step is taken if
// it raises D beyond its rounding (ascent), or, where a slope is within that rounding (D cannot tell), if it lowers |F|;
// the full step also if it does not pass the ray's maximum (phi'(1) >= 0 to phi''s accuracy). Else the maximum itself:
// a root of phi' bracketed in [lo, hi] (regula falsi, Illinois; a trial whose walk fails counts as overshot and is
// bisected), to phi''s accuracy. If the bracket closes in working precision first, lo (phi' > 0 there: still uphill).
// trial(a, &D, &g, &gt, &F2, &dn): 1 evaluated (D to its rounding dn, g = phi'(a) to its accuracy gt, F2 = |F|^2; the point stays the
// caller's current trial), 0 its walk failed, -1 the step no longer moves the iterate. Returns the accepted a, 0: none.
// amin > 0: fail once the maximum is known to lie below amin (tier 2's fail fast, see dual_newton()).
template <class Real, class Trial> Real ray_search(Real slope, Real D0, Real Dn, Real F20, Trial trial, int* nback, Real amin = 0.0) {
    Real lo = 0.0, hi = 1.0, glo = slope, ghi = 0.0, a = 1.0;
    bool hv = false;
    int last = 0;                                    // Illinois: the side moved last time
    for (;;) {
        Real D, g, gt, F2, dn;
        const int st = trial(a, &D, &g, &gt, &F2, &dn);
        if (st < 0) {
            if (!(lo > 0) || a == lo) return 0.0;
            a = lo;                                  // closed: the uphill end
            continue;
        }
        if (st > 0) {
            // an ascent is taken as the full step, or inside the ray once its slope has fallen to c2 of the start's (strong
            // Wolfe curvature condition; shortcut: c2 = 0.9 is the standard Newton value, a declared hyperparameter)
            // a slope rule (the full step not past the maximum, or a at it, to phi''s accuracy) needs D not to have fallen
            // beyond its rounding (both points'): a concave phi below phi(0) has passed its maximum, however loose the
            // trial's slope accuracy (a trial far out, |y| ~ 1e25, has gt so large that g >= -gt holds trivially)
            const Real dnm = Dn > dn ? Dn : dn;
            const bool past = D < D0 - 2 * dnm;
            const bool up = (D > D0 + 2 * Dn || (a * slope <= 2 * Dn && F2 < F20)) && (a == 1.0 || fabs(g) <= 0.9 * slope);
            if (a == lo || up || (!past && ((a == 1.0 && g >= -gt) || fabs(g) <= gt))) return a;
            if (past && g >= 0) g = -gt;                 // past the maximum: the downhill side of the bracket
            if (g > 0) { lo = a; glo = g; if (last > 0) ghi *= 0.5; last = 1; }
            else { hi = a; ghi = g; hv = true; if (last < 0) glo *= 0.5; last = -1; }
        } else {
            if (a == lo) return 0.0;
            hi = a; hv = false;
        }
        if (hi < amin) return 0.0;
        a = hv ? (lo * ghi - hi * glo) / (ghi - glo) : 0.5 * (lo + hi);
        if (!(a > lo && a < hi)) a = 0.5 * (lo + hi);
        if (!(a > lo && a < hi)) return lo;          // no double inside the bracket: lo, the last ascent (0: none)
        ++*nback;
    }
}

}  // namespace detail

// general.cpp: W^-1 by the Om form is unstable on this basis (BasisBuilder sets SetBasis::ref from it)
bool needs_refinement(const SetBasis& sb, int n);
}  // namespace flatmpc

#endif
