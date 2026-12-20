// Tier 2: thrust box + first-order state box, energy cost. See include/flatmpc/state.hpp.
// Compiled out by -DFLATMPC_NO_STATE (tier-1-only builds: the tier-1 scratch is then too small for tier 2) and by
// -DFLATMPC_FLOAT (tier 2 is double-only).
#if !defined(FLATMPC_NO_STATE) && !defined(FLATMPC_FLOAT)
#include "../include/flatmpc/state.hpp"
#include "internal.hpp"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace flatmpc {

// Continuation driver: follow a solved problem at s = 0 to the target at s = 1.
// Step control only; the client owns the unknowns, the residual, its exact Jacobian and the events.
// No heap, no virtuals: Client is a plain struct whose calls inline. Client provides, for its last accepted point:
//   void back();                        working point := last accepted point
//   void predict(double s, double s1);  move the working point along the exact (IFT) path tangent to s1
//   bool correct(double s1, bool fine); Newton corrector at s1 with its events (structure births and deaths); fine: ds
//                                       cannot be halved again
//   void accept();                      last accepted point := working point (now at s1)
//   bool spent() const;                 iteration budget exhausted: stop now
//   void restart();                     the direct step 0 -> 1 failed (e.g. rebase the s = 0 problem)
// The first step is 0 -> 1 (the direct solve). A failed step is halved (stop below hmin), an accepted
// one doubles the next. Returns 1 when the target is solved, else the last accepted s (< 1).
// shortcut: hmin 1/256 (8 halvings) is policy, not derived
template <class Client> double continuation(Client& p, double hmin = 1.0 / 256) {
    double s = 0.0, ds = 1.0;
    for (;;) {
        const double s1 = (s + ds >= 1.0) ? 1.0 : s + ds;
        p.back();
        p.predict(s, s1);
        if (p.correct(s1, ds * 0.5 < hmin)) {
            if (s1 >= 1.0) return 1.0;
            p.accept();
            s = s1;
            ds = (2.0 * ds < 1.0 - s) ? 2.0 * ds : 1.0 - s;   // shortcut: policy (x2 up, x0.5 down): fewer steps vs more rejections
        } else if (p.spent() || (ds *= 0.5) < hmin) {
            return s;
        } else if (s == 0.0 && ds == 0.5) {
            p.restart();
        }
    }
}

using namespace detail;

namespace {
const double TOL_X = BOXTOL;         // state violation, relative to max(|b|, state_scale): the box acceptance
// an event time known to its residual's accuracy tol over the residual's slope, plus the time rounding (junctions, euler_poisson)
static inline double time_accuracy(double T, double tol, double slope) { return TEPS * T + (slope != 0.0 ? tol / fabs(slope) : 0.0); }
const double TOL_SIGN = BOXTOL;      // eta >= 0 on a boundary arc, relative: the box acceptance (tier 3's sign test)
const char CH[4] = {'x', 'y', 'z', 'p'};
// rows closer than this (relative) to the span of others count as dependent: their multipliers' rounding EPS / DEP
// would pass the acceptance BOXTOL
const double DEP = EPS / BOXTOL;
const int ZC = 2 * MAXSA;            // columns of Z_: one per free junction time
static_assert(MAXARC_E <= 32, "check: dependent pieces are a 32-bit mask");

// real roots of a polynomial (len <= 8) in (0, L), ascending: monotone pieces between the roots of
// the derivative (recursively), one safeguarded Newton (poly_zero) per sign change
int poly_roots(const double* a, int len, double L, double* out) {
    while (len > 1 && a[len - 1] == 0.0) --len;
    if (len <= 1) return 0;
    double d[8], pts[9];
    for (int i = 1; i < len; ++i) d[i - 1] = i * a[i];
    int np = 0;
    pts[np++] = 0.0;
    np += poly_roots(d, len - 1, L, pts + 1);
    pts[np++] = L;
    int nr = 0;
    for (int i = 0; i + 1 < np; ++i) {
        const double fa = poly_eval(a, len, pts[i]), fb = poly_eval(a, len, pts[i + 1]);
        if ((fa < 0 && fb > 0) || (fa > 0 && fb < 0)) out[nr++] = poly_zero(a, d, len, pts[i], pts[i + 1]);
        else if (fb == 0.0 && i + 2 < np) out[nr++] = pts[i + 1];
    }
    return nr;
}
}  // namespace

double StateSolver::exit_tol(int i, double b) const { return TOL_X * fmax(fabs(b), state_scale(i)); }
double StateSolver::top_state_tol(int j, double b) const { return exit_tol(tier1_.chain_offset_[j] + tier1_.problem_->orders[j] - 1, b); }

bool StateSolver::setup(const Problem& p, const double* slo, const double* shi) {
    FLATMPC_PROF_SCOPE(S_SETUP);
    num_state_arcs_ = 0;
    homotopy_s_ = 1.0;
    cache_set_ = 0xFFFFu;
    if (!tier1_.setup(p)) { setup_error_ = tier1_.setup_failure(); return false; }
    if (tier1_.has_state_cost_) { setup_error_ = "tier 2 needs Q = 0 (energy cost)"; return false; }
    setup_error_ = nullptr;
    for (int j = 0; j < tier1_.m_; ++j) {
        const int o = tier1_.chain_offset_[j], k = p.orders[j];
        for (int r = 0; r < k; ++r) {
            const double l = slo[o + r], h = shi[o + r];
            if (isnan(l) || isnan(h) || l == HUGE_VAL || h == -HUGE_VAL) { setup_error_ = "state bound NaN or infinite on the wrong side"; return false; }
            if (l > h) { setup_error_ = "state bound lo > hi"; return false; }
            state_lo_[o + r] = given_state_lo_[o + r] = l;
            state_hi_[o + r] = given_state_hi_[o + r] = h;
        }
        start_lo_[j] = slo[o + k - 1];
        start_hi_[j] = shi[o + k - 1];
    }
    {   // v's range over the thrust box: v = M^-1 u, u in [lo, hi] (interval arithmetic; relax's braking input)
        const int m = tier1_.m_;
        double A[MAXM * MAXM], Mi[MAXM * MAXM];
        for (int a = 0; a < m; ++a) for (int c = 0; c < m; ++c) { A[a * MAXM + c] = p.M[a][c]; Mi[a * MAXM + c] = a == c; }
        v_range_ok_ = lu_solve(A, m, MAXM, Mi, m, MAXM);
        for (int a = 0; a < m && v_range_ok_; ++a) {
            v_lo_[a] = v_hi_[a] = 0.0;
            for (int c = 0; c < m; ++c) {
                const double g = Mi[a * MAXM + c];
                if (g == 0.0) continue;
                const double l = p.has_bounds ? p.lo[c] : -HUGE_VAL, h = p.has_bounds ? p.hi[c] : HUGE_VAL;
                v_lo_[a] += fmin(g * l, g * h);
                v_hi_[a] += fmax(g * l, g * h);
            }
        }
    }
    return true;
}

void StateSolver::poly_coeffs(const double* y, double* c) const {
    const Solver& B = tier1_;
    const int n = B.n_;
    double nu[MAXN];
    for (int i = 0; i < n; ++i) {
        double s = y[i];
        if (B.has_terminal_cost_) { s = 0.0; for (int j = 0; j <= i; ++j) s += B.Cf_[j * MAXN + i] * y[j]; }
        nu[i] = s;
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += B.Lm_[i * MAXN + j] * nu[j];
        c[i] = s;
    }
}

// w~ = Lc^-1 w on the piece containing tm: w_j = poly(c) + sum of Delta_q (chain j, tm < t1_q).
// zero: chains whose w is left out (pinned: v does not depend on their w, which can be huge)
void StateSolver::w_on_piece(const double* c, const double* y, const StateArc* sa, int nsa, double tm,
                        double Wc[MAXM][4], uint16_t zero) const {
    const Solver& B = tier1_;
    double wp[MAXM][4];
    for (int l = 0; l < B.m_; ++l)
        for (int p = 0; p < 4; ++p) wp[l][p] = (p < B.problem_->orders[l] && !(zero >> l & 1u)) ? c[B.chain_offset_[l] + p] : 0.0;
    for (int q = 0; q < nsa; ++q)
        if (!sa[q].from_start && tm < sa[q].t1 && !(zero >> sa[q].chain & 1u)) wp[sa[q].chain][0] += y[B.n_ + q];
    for (int j = 0; j < B.m_; ++j)
        for (int p = 0; p < 4; ++p) {
            double s = 0.0;
            for (int k = 0; k <= j; ++k) s += B.Lci_[j][k] * wp[k][p];
            Wc[j][p] = s;
        }
}

namespace {
// v -= its components on the orthonormal rows Q[0..n) (Gram-Schmidt twice), c = those components
void orth(int m, const double Q[MAXM][MAXM], int n, double* v, double* c) {
    for (int i = 0; i < n; ++i) c[i] = 0.0;
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < n; ++i) {
            const double d = dot(m, Q[i], v);
            c[i] += d;
            axpy(m, d, Q[i], v);
        }
}

// QR of the rows rp[0..n) (Gram-Schmidt twice): rp[j] = sum_{i<=j} Rt[j][i] Q[i]; false if they are dependent
bool qr(int m, const double* const* rp, int n, double Q[MAXM][MAXM], double Rt[MAXM][MAXM]) {
    for (int j = 0; j < n; ++j) {
        for (int l = 0; l < m; ++l) Q[j][l] = rp[j][l];
        orth(m, Q, j, Q[j], Rt[j]);
        const double nz = sqrt(dot(m, Q[j], Q[j]));
        if (!(nz > DEP * sqrt(dot(m, rp[j], rp[j])))) return false;
        Rt[j][j] = nz;
        for (int l = 0; l < m; ++l) Q[j][l] /= nz;
    }
    return true;
}

// r = R^-1 c (R = Rt^T upper triangular)
void rsolve(int n, const double Rt[MAXM][MAXM], const double* c, double* r) {
    for (int j = n - 1; j >= 0; --j) {
        double s = c[j];
        for (int k = j + 1; k < n; ++k) s -= Rt[k][j] * r[k];
        r[j] = s / Rt[j][j];
    }
}

// a_p = sum_j r_j a_W[j] + z with z orthogonal to the rows of W; false if those are dependent
bool split(int m, const double (*a)[MAXM], const int* W, int n, const double* ap, double* z, double* r) {
    double Q[MAXM][MAXM], Rt[MAXM][MAXM], c[MAXM];
    const double* rp[MAXM] = {};
    for (int j = 0; j < n; ++j) rp[j] = a[W[j]];
    if (!qr(m, rp, n, Q, Rt)) return false;
    for (int l = 0; l < m; ++l) z[l] = ap[l];
    orth(m, Q, n, z, c);
    rsolve(n, Rt, c, r);
    return true;
}

// Projection of w onto {a_k x = 0 (k < ne), a_k x <= b_k (ne <= k < nc)}: the dual active-set method of
// Goldfarb and Idnani with H = I (finite and exact; x stays the projection onto the working face).
// Out: x, the working set W (n independent rows) with multipliers u: w - x = sum u_j a_W[j], u >= 0 on
// inequalities. tol: the violation below which a row counts as satisfied. false: infeasible.
bool proj(int m, const double (*a)[MAXM], const double* b, int ne, int nc, const double* tol, const double* w,
          double* x, int* W, double* u, int* nw) {
    double z[MAXM], r[MAXM];
    int n = 0;
    for (int i = 0; i < m; ++i) x[i] = w[i];
    for (int k = 0; k < ne; ++k) {                   // equalities; a dependent one is implied by the others
        if (!split(m, a, W, n, a[k], z, r)) return false;
        const double z2 = dot(m, z, z);
        if (!(z2 > DEP * DEP * dot(m, a[k], a[k]))) continue;
        const double s = dot(m, a[k], x) / z2;
        for (int i = 0; i < m; ++i) x[i] -= s * z[i];
        for (int j = 0; j < n; ++j) u[j] -= s * r[j];
        u[n] = s; W[n++] = k;
    }
    for (int guard = 0; guard < 8 * nc; ++guard) {   // termination guard only (the method is finite)
        int p = -1;
        double worst = 0.0;
        for (int k = ne; k < nc; ++k) {
            bool in = false;
            for (int j = 0; j < n; ++j) in = in || W[j] == k;
            const double v = dot(m, a[k], x) - b[k] - tol[k];
            if (!in && v > worst) { worst = v; p = k; }
        }
        if (p < 0) { *nw = n; return true; }
        double up = 0.0;
        for (;;) {                                   // add p: a full step, or partial steps that drop rows
            if (!split(m, a, W, n, a[p], z, r)) return false;
            const double z2 = dot(m, z, z);
            const double t1 = (z2 > DEP * DEP * dot(m, a[p], a[p])) ? (dot(m, a[p], x) - b[p]) / z2 : HUGE_VAL;
            double t2 = HUGE_VAL;
            int jd = -1;
            for (int j = 0; j < n; ++j)
                if (W[j] >= ne && r[j] > 0.0 && u[j] / r[j] < t2) { t2 = u[j] / r[j]; jd = j; }
            if (t1 == HUGE_VAL && jd < 0) return false;
            const double st = fmin(t1, t2);
            if (t1 < HUGE_VAL) for (int i = 0; i < m; ++i) x[i] -= st * z[i];
            for (int j = 0; j < n; ++j) u[j] -= st * r[j];
            up += st;
            if (t1 <= t2) { u[n] = up; W[n++] = p; break; }
            for (int j = jd; j + 1 < n; ++j) { W[j] = W[j + 1]; u[j] = u[j + 1]; }
            --n;
        }
    }
    return false;
}
}  // namespace

// Pointwise KKT on thrust set S (bits 0..7) with chains pinned (bits 8+j: v_j = 0):
// v = Pv w + q, Vv = v's coefficients, phi/has the row functions of Solver::row_polys,
// sig[j] the pin multiplier of chain j in w units (R v = w - sig_j e_j - ...). Pv = nullptr: not wanted. false: singular.
bool StateSolver::kkt(uint16_t S, const double Wc[MAXM][4], double Pv[MAXM][MAXM], double Vv[MAXM][4],
                      double phi[2 * MAXM][4], bool has[2 * MAXM], double sig[MAXM][4]) const {
    FLATMPC_PROF_SCOPE(S_KKT);
    const Solver& B = tier1_;
    const int m = B.m_;
    double rw[MAXM][MAXM], rh[MAXM];
    int key[MAXM], na = 0;
    for (int k = 0; k < 2 * m; ++k)
        if (S & (1u << k)) {
            if (na >= m) return false;
            for (int i = 0; i < m; ++i) rw[na][i] = B.rows_[k][i];
            rh[na] = B.rhs_[k]; key[na++] = k;
        }
    for (int j = 0; j < m; ++j)
        if (S & (1u << (8 + j))) {
            if (na >= m) return false;
            for (int i = 0; i < m; ++i) rw[na][i] = B.Lci_[i][j];
            rh[na] = 0.0; key[na++] = -1 - j;
        }
    // v and its projector come from the QR of the active rows alone (no multipliers), so nearly dependent rows
    // blur only the multipliers X = R^-1 c
    double Q[MAXM][MAXM], Rt[MAXM][MAXM], e[MAXM], c[MAXM], X[4][MAXM], Pt[MAXM][MAXM], Vt[MAXM][4];
    const double* rp[MAXM] = {};
    for (int a = 0; a < na; ++a) rp[a] = rw[a];
    if (!qr(m, rp, na, Q, Rt)) return false;
    for (int a = 0; a < na; ++a) {                   // e = R^-T rh
        double s = rh[a];
        for (int i = 0; i < a; ++i) s -= Rt[a][i] * e[i];
        e[a] = s / Rt[a][a];
    }
    for (int p = 0; p < 4; ++p) {                    // c = Q w - e, vt = w - Q^T c
        for (int a = 0; a < na; ++a) {
            double s = (p == 0) ? -e[a] : 0.0;
            for (int i = 0; i < m; ++i) s += Q[a][i] * Wc[i][p];
            c[a] = s;
        }
        for (int i = 0; i < m; ++i) {             // a vertex (na = m): P = 0, vt = Q^T e exactly (w - Q^T Q w only rounds)
            double s = (na < m) ? Wc[i][p] : 0.0;
            for (int a = 0; a < na; ++a) s -= Q[a][i] * ((na < m) ? c[a] : (p == 0 ? -e[a] : 0.0));
            Vt[i][p] = s;
        }
        rsolve(na, Rt, c, X[p]);
    }
    for (int i = 0; i < m && Pv; ++i)
        for (int j = 0; j < m; ++j) {
            double s = (i == j) ? 1.0 : 0.0;
            for (int a = 0; a < na; ++a) s -= Q[a][i] * Q[a][j];
            Pt[i][j] = s;
        }
    for (int i = 0; i < m; ++i) {                    // v = Lc^-T vt, Pv = Lci^T Pt Lci
        for (int p = 0; p < 4; ++p) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) s += B.Lci_[k][i] * Vt[k][p];
            Vv[i][p] = s;
        }
        for (int j = 0; j < m && Pv; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k)
                for (int l = 0; l < m; ++l) s += B.Lci_[k][i] * Pt[k][l] * B.Lci_[l][j];
            Pv[i][j] = s;
        }
        for (int p = 0; p < 4; ++p) sig[i][p] = 0.0;
    }
    for (int k = 0; k < 2 * m; ++k) {
        has[k] = B.bound_finite_[k];
        if (!has[k] || (S & (1u << k))) continue;
        for (int p = 0; p < 4; ++p) {
            double s = (p == 0) ? -B.rhs_[k] : 0.0;
            for (int i = 0; i < m; ++i) s += B.rows_[k][i] * Vt[i][p];
            phi[k][p] = s;
        }
    }
    for (int a = 0; a < na; ++a)
        for (int p = 0; p < 4; ++p) {
            if (key[a] >= 0) phi[key[a]][p] = -X[p][a] * B.row_norm2_[key[a]];
            else sig[-1 - key[a]][p] = X[p][a];
        }
    return true;
}


// Thrust set of the walk just after t: the projection of w~(t + s) onto the thrust box (in vt = Lc^T v) for small
// s > 0, solved order by order in s (lexicographic). Order q projects the s^q coefficient of w~ onto the critical
// cone of order q-1: rows with a positive multiplier stay at their bound (equalities), rows touching with zero
// multiplier stay inequalities (bound 0), the others leave. The primal solution is unique even where nearly
// dependent rows leave the multipliers ill-determined (B with a pinned chain), so every test is made in v: a row
// touches if its residual is below the walk's tolerance, and its multiplier counts as positive if dropping the
// row would move v by more than that (multiplier x distance of the row from the span of the others).
// ev: rows of a walk event, zero at t by construction: judged from order 1 on.
bool StateSolver::thrust_set_after(const double Wc[MAXM][4], uint16_t pin, double t, double L, uint16_t ev, uint16_t* out) const {
    const Solver& B = tier1_;
    const int m = B.m_;
    double wq[4][MAXM], sh[4], sc = 0.0;
    for (int i = 0; i < m; ++i) { taylor_shift(Wc[i], 4, t, sh); for (int q = 0; q < 4; ++q) wq[q][i] = sh[q]; }
    for (int q = 0; q < 4; ++q) sc += sqrt(dot(m, wq[q], wq[q])) * ipow(L, q);
    uint16_t eq = 0, in = 0, last = 0;
    for (int k = 0; k < 2 * m; ++k) if (B.bound_finite_[k]) in |= (uint16_t)(1u << k);
    for (int q = 0; q < 4 && in; ++q) {
        double a[3 * MAXM][MAXM], b[3 * MAXM], tol[3 * MAXM], x[MAXM], u[MAXM], z[MAXM], r[MAXM];
        int key[3 * MAXM], W[MAXM], nc = 0, nw;
        for (int j = 0; j < m; ++j)
            if (pin >> j & 1u) { for (int i = 0; i < m; ++i) a[nc][i] = B.Lci_[i][j]; b[nc] = 0.0; key[nc++] = -1; }
        int ne = 0;
        for (int pass = 0; pass < 2; ++pass) {        // equalities first
            if (pass) ne = nc;
            for (int k = 0; k < 2 * m; ++k)
                if (((pass ? in : eq) >> k) & 1u) {
                    for (int i = 0; i < m; ++i) a[nc][i] = B.rows_[k][i];
                    b[nc] = q ? 0.0 : B.rhs_[k];
                    tol[nc] = ROWTOL * (sqrt(B.row_norm2_[k]) * sc + tier1_.R_) / ipow(L, q);   // the walk's tolerance
                    key[nc++] = k;
                }
        }
        if (!proj(m, a, b, ne, nc, tol, wq[q], x, W, u, &nw)) return false;
        uint16_t nin = 0;
        last = 0;
        for (int c = ne; c < nc; ++c) {
            const int k = key[c];
            const bool evq = q == 0 && ((ev >> k) & 1u);
            int jw = -1;
            for (int j = 0; j < nw; ++j) if (W[j] == c) jw = j;
            if (jw >= 0 && !evq) {                   // the multiplier's effect in v (in row units, as tol)
                int Wo[MAXM], no = 0;
                for (int j = 0; j < nw; ++j) if (j != jw) Wo[no++] = W[j];
                if (!split(m, a, Wo, no, a[c], z, r)) return false;
                if (u[jw] * sqrt(dot(m, z, z) * B.row_norm2_[k]) > tol[c]) { eq |= (uint16_t)(1u << k); continue; }
            }
            if (jw >= 0) last |= (uint16_t)(1u << k);
            if (jw >= 0 || evq || fabs(dot(m, a[c], x) - b[c]) <= tol[c]) nin |= (uint16_t)(1u << k);
        }
        in = nin;
    }
    *out = (uint16_t)(eq | (in ? last : 0) | (pin << 8));
    return true;
}

// The event walk of w~ = Wc on [ta, tb] with the pins fixed, its sets appended to e from ns (Ts: the time scale of the
// row tolerances and of the time rounding)
bool StateSolver::walk_segment(const double Wc[MAXM][4], uint16_t pin, double ta, double tb, double Ts, Evaluation& e, int& ns, uint16_t zv0) const {
    const Solver& B = tier1_;
    uint16_t S = 0;
    double Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    if (!thrust_set_after(Wc, pin, ta, tb - ta, zv0, &S)) return false;
    if (ns >= MAXARC_E) return false;
    if (ns) e.tau[ns - 1] = ta;
    e.S[ns++] = S;
    double t = ta;
    int stall = 0;
    uint16_t zev = zv0;                                // rows of the last event: zero at t by construction
    for (;;) {
        const double L = tb - t;
        if (!kkt(S, Wc, nullptr, Vv, phi, has, sig)) return false;
        double rootk[2 * MAXM];
        bool simplek[2 * MAXM], evk[2 * MAXM];
        uint16_t imm;                                // rows already beyond tolerance at t: not zero there
        const double s1 = first_event(phi, has, 2 * B.m_, zev, t, L, Ts, tier1_.R_, rootk, simplek, evk, &imm);
        if (s1 == HUGE_VAL || t + s1 >= tb - TEPS * Ts) break;
        // a simple event's time is known to its row's tolerance (first_event's) over the row's slope there: events
        // whose uncertainty overlaps the earliest one's cannot be ordered, so they are one (degenerate) event
        double u[2 * MAXM], u0 = 0.0;
        for (int q = 0; q < 2 * B.m_; ++q) {
            u[q] = 0.0;
            if (!evk[q] || !simplek[q]) continue;
            double b[4];
            taylor_shift(phi[q], 4, t, b);
            if ((zev >> q) & 1u) b[0] = 0.0;
            const double r = rootk[q];
            u[q] = row_tol(poly_scale(b, 4, Ts), tier1_.R_) / fabs(poly_deriv(b, r));
            if (r == s1) u0 = fmax(u0, u[q]);
        }
        t += s1;
        if (!walk_next(
                2 * B.m_,
                [&](int q, int* key, double* root, bool* simple) {
                    if (!evk[q] || rootk[q] > s1 + TEPS * Ts + u0 + u[q]) return false;
                    *key = q; *root = rootk[q]; *simple = simplek[q];
                    return true;
                },
                // progress (walk_next's s1 with gtol HUGE_VAL): an event beyond its own time's uncertainty, else a
                // same-set event repeats without end (t += s1 below t's rounding)
                s1, HUGE_VAL, imm,
                [&](uint16_t cand) { return valid_set(cand, B.m_, B.bound_finite_) && kkt(cand, Wc, nullptr, Vv, phi, has, sig); },
                [&](uint16_t, uint16_t zv, uint16_t* out) { return thrust_set_after(Wc, pin, t, tb - t, zv, out); },
                &zev, S, e.S, e.tau, t, ns, MAXARC_E, nullptr, stall, true))
            return false;
    }
    return true;
}

// Event walk (Solver::walk) on each piece between boundary-arc junctions
bool StateSolver::walk(const double* c, const double* y, Evaluation& e) const {
    FLATMPC_PROF_SCOPE(S_WALK);
    if (num_pieces_) {                                           // prescribed structure: no event detection
        for (int i = 0; i + 1 < num_pieces_; ++i) if (!(breakpoints_[i] > (i ? breakpoints_[i - 1] : 0.0)) || !(breakpoints_[i] < tier1_.problem_->T)) return false;
        e.narcs = num_pieces_;
        for (int a = 0; a < num_pieces_; ++a) e.S[a] = piece_sets_[a];
        for (int i = 0; i + 1 < num_pieces_; ++i) e.tau[i] = breakpoints_[i];
        return true;
    }
    const Solver& B = tier1_;
    const double T = B.problem_->T;
    double bp[2 * MAXSA + 2];
    int nb = 0;
    bp[nb++] = 0.0;
    for (int q = 0; q < num_state_arcs_; ++q) {
        if (!state_arcs_[q].from_start) bp[nb++] = state_arcs_[q].t1;
        if (!state_arcs_[q].to_end) bp[nb++] = state_arcs_[q].t2;
    }
    bp[nb++] = T;
    for (int i = 1; i < nb; ++i)
        for (int k = i; k > 0 && bp[k - 1] > bp[k]; --k) { double x = bp[k]; bp[k] = bp[k - 1]; bp[k - 1] = x; }
    int ns = 0;
    double Wc[MAXM][4];
    for (int k = 0; k + 1 < nb; ++k) {
        const double ta = bp[k], tb = bp[k + 1];
        if (!(tb > ta)) continue;
        const double tm = 0.5 * (ta + tb);
        uint16_t pin = 0;
        for (int q = 0; q < num_state_arcs_; ++q)
            if (state_arcs_[q].t1 <= tm && tm < state_arcs_[q].t2) pin |= (uint16_t)(1u << state_arcs_[q].chain);
        w_on_piece(c, y, state_arcs_, num_state_arcs_, tm, Wc, pin);
        if (!walk_segment(Wc, pin, ta, tb, T, e, ns)) return false;
    }
    e.narcs = ns;
    return true;
}

void StateSolver::v_on_arc(const uint16_t* S, const double* tau, int n, int a, const double* c, const double* y,
                        const StateArc* sa, int nsa, double V[MAXM][4]) const {
    double t0, t1, Wc[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    tier1_.arc_span(tau, n, a, &t0, &t1);
    w_on_piece(c, y, sa, nsa, 0.5 * (t0 + t1), Wc, S[a] >> 8);
    if (!kkt(S[a], Wc, nullptr, V, phi, has, sig))
        for (int j = 0; j < MAXM; ++j) for (int p = 0; p < 4; ++p) V[j][p] = 0.0;
}

__attribute__((always_inline)) inline bool StateSolver::arc_kkt(const Evaluation& e, int a, const double* c, const double* y, double Wc[MAXM][4], double Pv[MAXM][MAXM],
                       double Vv[MAXM][4], double phi[2 * MAXM][4], bool has[2 * MAXM], double sig[MAXM][4], double* t0,
                       double* t1) const {
    tier1_.arc_span(e.tau, e.narcs, a, t0, t1);
    w_on_piece(c, y, state_arcs_, num_state_arcs_, 0.5 * (*t0 + *t1), Wc, e.S[a] >> 8);
    return kkt(e.S[a], Wc, Pv, Vv, phi, has, sig);
}

// F = -grad D (terminal residual, then D_top(t1) - b per arc); H = -Hess D in H_ when wantH (with Qf: after finish_hessian)
bool StateSolver::evaluate(const double* y, Evaluation& e, bool wantH) {
    FLATMPC_PROF_SCOPE(S_EVALUATE);
    double c[MAXN];
    poly_coeffs(y, c);
    return walk(c, y, e) && integrate(c, y, e, wantH);
}

// the integrals of evaluate (own frame: its buffers are not on the stack under walk)
__attribute__((noinline)) bool StateSolver::integrate(const double* c, const double* y, Evaluation& e, bool wantH) {
    FLATMPC_PROF_SCOPE(S_INTEGRATE);
    const Solver& B = tier1_;
    const Problem& p = *B.problem_;
    const int n = B.n_, ny = n + num_state_arcs_;
    const double T = p.T;
    double ab[NY], ci[NY], v[MAXM], w[MAXM];
    int li[NY];
    for (int i = 0; i < ny; ++i) { e.F[i] = 0.0; ab[i] = 0.0; }
    // one arc, no boundary arc: H depends only on S[0] and T (and setup), the MPC median step's case: kept in hessian_cache_
    const bool one = wantH && num_state_arcs_ == 0 && e.narcs == 1, hit = one && cache_set_ == e.S[0] && cache_T_ == T;
    keep_hessian_ = false;
    if (wantH) { for (int i = 0; i < NY * NY; ++i) H_[i] = 0.0; hessian_pending_ny_ = 0; }
    if (one && !hit) { keep_hessian_ = true; cache_set_next_ = e.S[0]; }   // finish_hessian keeps the finished H in hessian_cache_
    if (hit) for (int i = 0; i < n; ++i) for (int k = 0; k < n; ++k) H_[i * NY + k] = hessian_cache_[i * MAXN + k];
    wantH = wantH && !hit;
    for (int l = 0; l < B.m_; ++l)
        for (int r = 0; r < p.orders[l]; ++r) li[B.chain_offset_[l] + r] = l;
    for (int q = 0; q < num_state_arcs_; ++q) li[n + q] = state_arcs_[q].chain;
    double D = 0.0, Da = 0.0;                            // Da: the sum of |D's terms|
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1, Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
        bool has[2 * MAXM];
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        if (!(t1 > t0)) continue;
        const double tm = 0.5 * (t0 + t1);
        w_on_piece(c, y, state_arcs_, num_state_arcs_, tm, Wc, e.S[a] >> 8);
        if (!kkt(e.S[a], Wc, wantH ? Pv : nullptr, Vv, phi, has, sig)) return false;
        const double hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            const double t = t0 + hw * (GL_X[g] + 1.0), wg = GL_W[g] * hw;
            for (int j = 0; j < B.m_; ++j) {
                v[j] = poly_eval(Vv[j], 4, t);
                double s = 0.0, tp = 1.0;                 // raw w_j (Wc is Lc^-1 w)
                for (int k = 0; k < p.orders[j]; ++k) { s += c[B.chain_offset_[j] + k] * tp; tp *= t; }
                for (int q = 0; q < num_state_arcs_; ++q)
                    if (!state_arcs_[q].from_start && tm < state_arcs_[q].t1 && state_arcs_[q].chain == j) s += y[n + q];
                w[j] = s;
            }
            for (int l = 0; l < B.m_; ++l)
                for (int r = 0; r < p.orders[l]; ++r)
                    ci[B.chain_offset_[l] + r] = ipow(T - t, p.orders[l] - 1 - r) / factorial(p.orders[l] - 1 - r);
            for (int q = 0; q < num_state_arcs_; ++q) ci[n + q] = (!state_arcs_[q].from_start && tm < state_arcs_[q].t1) ? 1.0 : 0.0;
            for (int i = 0; i < ny; ++i) {
                const double f = wg * ci[i] * v[li[i]];
                e.F[i] += f;
                ab[i] += fabs(f);
            }
            if (wantH)
                for (int i = 0; i < ny; ++i) {
                    if (ci[i] == 0.0) continue;
                    for (int k = 0; k < ny; ++k) H_[i * NY + k] += wg * ci[i] * ci[k] * Pv[li[i]][li[k]];
                }
            double s = 0.0, sa = 0.0;
            for (int j = 0; j < B.m_; ++j) {
                const double h = 0.5 * v[j] * (B.r_is_identity_ ? v[j] : B.r_times(j, v)), u = w[j] * v[j];
                s += h - u;
                sa += fabs(h) + fabs(u);
            }
            D += wg * s;
            Da += wg * sa;
        }
    }
    double sc = 0.0;                                 // F's terms (all zero: F = 0 exactly)
    for (int i = 0; i < n; ++i) {
        e.F[i] += B.free_response_[i] - p.xf[i];
        sc = fmax(sc, fmax(fabs(p.xf[i]), fabs(B.free_response_[i])));
        sc = fmax(sc, ab[i] + fabs(B.free_response_[i]));
    }
    for (int q = 0; q < num_state_arcs_; ++q) {
        const int j = state_arcs_[q].chain;
        const double x0t = B.x0_[B.chain_offset_[j] + p.orders[j] - 1];
        if (state_arcs_[q].from_start) {                               // no entry: Delta_q = 0
            e.F[n + q] = y[n + q];
            D -= 0.5 * y[n + q] * y[n + q];
            Da += 0.5 * y[n + q] * y[n + q];
            if (wantH) H_[(n + q) * NY + n + q] = 1.0;
        } else {
            e.F[n + q] += x0t - state_arcs_[q].b;
            D += y[n + q] * (state_arcs_[q].b - x0t);
            Da += fabs(y[n + q] * (state_arcs_[q].b - x0t));
            sc = fmax(sc, fmax(fabs(state_arcs_[q].b), ab[n + q] + fabs(x0t)));
        }
    }
    if (B.has_terminal_cost_) {   // mu: F = Cf (s(T) - xf) + mu, -Hess = C H C^T + diag(I, 0), C = diag(Cf, I)
        double r[MAXN], sq = 0.0;
        for (int i = 0; i < n; ++i) r[i] = e.F[i];
        for (int i = 0; i < n; ++i) {
            double f = y[i], a = fabs(y[i]);
            for (int j = i; j < n; ++j) { f += B.Cf_[i * MAXN + j] * r[j]; a += fabs(B.Cf_[i * MAXN + j]) * sc; }
            e.F[i] = f;
            sq = fmax(sq, a);
            D += y[i] * (B.g_[i] - 0.5 * y[i]);
            Da += fabs(y[i] * B.g_[i]) + 0.5 * y[i] * y[i];
        }
        sc = fmax(sc, sq);
        if (wantH) hessian_pending_ny_ = ny;                            // the congruence: finish_hessian, where H_ is used
    } else {
        for (int i = 0; i < n; ++i) { D += y[i] * (p.xf[i] - B.free_response_[i]); Da += fabs(y[i] * (p.xf[i] - B.free_response_[i])); }
    }
    e.scale = sc;
    e.D = D;
    e.Dn = (4 * B.m_ * e.narcs + 2 * ny) * EPS * Da;  // gamma_k |terms|, k: D's summands (4 Gauss points x m per arc, 2 per unknown)
    return true;
}

// Qf: integrate's H_ to -Hess D in mu, C H C^T + diag(I, 0), in place (Cf upper triangular: entry i reads entries >= i):
// H = C H, then H = H C^T + diag(I, 0). Deferred from integrate: the H of a converged or rejected iterate is mostly unused.
// Then (keep_hessian_) the finished H goes to hessian_cache_ (integrate's one-arc case).
void StateSolver::finish_hessian() {
    const Solver& B = tier1_;
    const int n = B.n_, ny = hessian_pending_ny_;
    if (keep_hessian_) cache_set_ = 0xFFFFu;                         // hessian_cache_ is being replaced
    hessian_pending_ny_ = 0;
    for (int i = 0; i < n && ny; ++i)
        for (int k = 0; k < ny; ++k) {
            double s = 0.0;
            for (int j = i; j < n; ++j) s += B.Cf_[i * MAXN + j] * H_[j * NY + k];
            H_[i * NY + k] = s;
        }
    for (int i = 0; i < ny; ++i)
        for (int k = 0; k < n; ++k) {
            double s = 0.0;
            for (int j = k; j < n; ++j) s += H_[i * NY + j] * B.Cf_[k * MAXN + j];
            H_[i * NY + k] = s + ((i == k) ? 1.0 : 0.0);
        }
    if (!keep_hessian_) return;
    keep_hessian_ = false;
    for (int i = 0; i < n; ++i) for (int k = 0; k < n; ++k) hessian_cache_[i * MAXN + k] = H_[i * NY + k];
    cache_set_ = cache_set_next_;
    cache_T_ = B.problem_->T;
}

// Newton on the concave dual for fixed junction times (as tier 1, plus the arcs' Delta)
bool StateSolver::dual_newton(double* y, int max_its) {
    FLATMPC_PROF_SCOPE(S_DUAL_NEWTON);
    const int ny = tier1_.n_ + num_state_arcs_;
    int cur = 0;
    // weak duality (tier 1's infeasible(), without Qf): any feasible input lies in the thrust box, so J* <= T max_running_cost_ (the
    // state box only removes inputs); a dual value D above that by more than its rounding (Dn, and J's own: the same term count)
    // proves the problem infeasible. Exact, no threshold; with an unbounded box (max_running_cost_ = HUGE_VAL) it never fires.
    const double Jt = tier1_.problem_->T * tier1_.max_running_cost_;
    if (!evaluate(y, evals_[cur], true)) { strcpy(failure_text_, "event walk failed"); return false; }
    for (int it = 0;; ++it) {
        const Evaluation& E = evals_[cur];
        double Fn = 0.0;
        for (int i = 0; i < ny; ++i) Fn = fmax(Fn, fabs(E.F[i]));
        if (!tier1_.has_terminal_cost_ && E.D - Jt > E.Dn + (4 * tier1_.m_ * E.narcs + 2 * ny) * EPS * Jt) {   // (Qf: J* is not <= T max_running_cost_)
            strcpy(failure_text_, "dual exceeds every feasible cost (infeasible)");
            return false;
        }
        if (Fn <= ROWTOL * E.scale) { if (cur) evals_[0] = evals_[1]; return true; }
        if (it >= max_its || iterations_ >= budget_) { if (cur) evals_[0] = evals_[1]; strcpy(failure_text_, "iteration cap"); return false; }
        ++iterations_;
        double d[NY], yn[NY], hmax = 0.0;
        finish_hessian();
        for (int i = 0; i < NY * NY; ++i) hmax = fmax(hmax, fabs(H_[i]));
        double* const Hs = Z_;                           // upper triangle of H_ (symmetric): H_ is factored in place
        for (int i = 0, q = 0; i < ny; ++i) for (int k = i; k < ny; ++k) Hs[q++] = H_[i * NY + k];
        int att = 0;
        newton_dir(ny, hmax, E.F, d, [&](double sh, double* x) {
            if (att++) for (int i = 0, q = 0; i < ny; ++i) for (int k = i; k < ny; ++k, ++q) H_[i * NY + k] = H_[k * NY + i] = Hs[q];
            for (int i = 0; i < ny; ++i) H_[i * NY + i] += sh;
            return lu_solve(H_, ny, NY, x, 1, 1);
        });
        double slope = 0.0, F2 = 0.0;
        for (int i = 0; i < ny; ++i) { slope -= E.F[i] * d[i]; F2 += E.F[i] * E.F[i]; }
        const int nxt = 1 - cur;
        int nb = 0;
        // line search (ray_search, shared with tier 1): Dn integrate's count, phi''s accuracy the stop's ROWTOL on F.
        // shortcut: fail fast once the ray's maximum lies below 1e-3 (policy, not a noise floor): the junction Newton's
        // bad trial points (predictor starts) are left to its own step halving. Revisited with the event continuation: no
        // longer needed to converge, but without it the 158 set takes +45% time (inner Newton crawling over kinks); again
        // after the exact overshoot rule (01a823f): matched T2 time +35 %, t2batch +41 %, same convergence.
        const double al = ray_search(slope, E.D, E.Dn, F2, [&](double a, double* D, double* g, double* gt, double* f2, double* dn) {
            bool moved = false;
            for (int i = 0; i < ny; ++i) { yn[i] = y[i] + a * d[i]; moved |= yn[i] != y[i]; }
            if (!moved || !(a > 0)) return -1;
            if (!evaluate(yn, evals_[nxt], true)) return 0;
            const Evaluation& N = evals_[nxt];
            double gg = 0.0, gs = 0.0, nF2 = 0.0;
            for (int i = 0; i < ny; ++i) { gg -= N.F[i] * d[i]; gs += fabs(d[i]); nF2 += N.F[i] * N.F[i]; }
            *D = N.D; *g = gg; *gt = gs * (ROWTOL * N.scale); *f2 = nF2; *dn = N.Dn;
            return 1;
        }, &nb, 1e-3);
        const bool acc = al > 0;
        if (!acc) { strcpy(failure_text_, "line search failed"); if (cur) evals_[0] = evals_[1]; return false; }
        for (int i = 0; i < ny; ++i) y[i] = yn[i];
        cur = nxt;
    }
}

// chain j's scale in w units: the terms of w_j on [0, T] (c's coefficients, plus each Delta on j); sigma_j is a part of
// w_j, so the sign tests are relative to it (an absolute 1 made them depend on the units)
double StateSolver::w_scale(const double* c, const double* y, int j) const {
    const Solver& B = tier1_;
    double s = poly_scale(c + B.chain_offset_[j], B.problem_->orders[j], B.problem_->T);
    for (int q = 0; q < num_state_arcs_; ++q) if (state_arcs_[q].chain == j && !state_arcs_[q].from_start) s += fabs(y[B.n_ + q]);
    return s;
}

// dw_l/dy_i at time t (l the chain of unknown i), raw nu coordinates; tm: a time on the same piece
double StateSolver::dw_dy(int i, double t, double tm) const {
    const Solver& B = tier1_;
    if (i >= B.n_) { const StateArc& s = state_arcs_[i - B.n_]; return (!s.from_start && tm < s.t1) ? 1.0 : 0.0; }
    int l = 0;
    while (l + 1 < B.m_ && B.chain_offset_[l + 1] <= i) ++l;
    const int e = B.problem_->orders[l] - 1 - (i - B.chain_offset_[l]);
    return ipow(B.problem_->T - t, e) / factorial(e);
}

bool StateSolver::held_by_box(const double Pv[MAXM][MAXM], int j) const {
    const Solver& B = tier1_;
    double pj = 0.0, rj = 0.0;
    for (int l = 0; l < B.m_; ++l) {
        double r = 0.0;
        for (int kk = 0; kk < B.m_; ++kk) r += fabs(B.Lci_[kk][j] * B.Lci_[kk][l]);
        pj = fmax(pj, fabs(Pv[j][l])); rj = fmax(rj, r);
    }
    return pj <= 64 * EPS * rj;
}

bool StateSolver::holds_nonzero(const Evaluation& e, int a, int j, const double* c, const double* y, double t, double tol) const {
    double t0, t1, Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    return arc_kkt(e, a, c, y, Wc, Pv, Vv, phi, has, sig, &t0, &t1) && held_by_box(Pv, j) && fabs(poly_eval(Vv[j], 4, t)) > tol;
}

// jump junction residual at tj (v on both sides vv, tm their pieces' midpoints): dJ/dtj = phi(tj-) - phi(tj+),
// phi = 1/2 v'Rv - w'v (the dual integrand; the Hamiltonian's jump), a simple root where v jumps. In v units: divided by
// |R (v- - v+)| (*dn). *gt its time derivative (envelope theorem) -wdot . (v- - v+) / dn; its y derivative is -F_th / dn.
double StateSolver::jump_residual(const double* c, const double* y, const double (*vv)[MAXM], const double* tm, double tj,
                            double* gt, double* dn) const {
    const Solver& B = tier1_;
    const Problem& p = *B.problem_;
    const int n = B.n_;
    // raw w (Wc is Lc^-1 w) at t on the piece holding tm, and its time derivative (the Delta steps are constant)
    auto wraw = [&](double t, double tmm, double* w, double* wd) {
        for (int l = 0; l < B.m_; ++l) {
            double s = 0.0, d = 0.0, tp = 1.0;
            for (int r = 0; r < p.orders[l]; ++r) { s += c[B.chain_offset_[l] + r] * tp; if (r + 1 < p.orders[l]) d += (r + 1) * c[B.chain_offset_[l] + r + 1] * tp; tp *= t; }
            for (int q = 0; q < num_state_arcs_; ++q) if (state_arcs_[q].chain == l && !state_arcs_[q].from_start && tmm < state_arcs_[q].t1) s += y[n + q];
            w[l] = s; wd[l] = d;
        }
    };
    double w0[MAXM], w1[MAXM], wd[MAXM], dv[MAXM], ph = 0.0, d = 0.0, rn = 0.0;
    wraw(tj, tm[0], w0, wd);
    wraw(tj, tm[1], w1, wd);
    for (int l = 0; l < B.m_; ++l) dv[l] = vv[0][l] - vv[1][l];
    for (int l = 0; l < B.m_; ++l) {
        const double r0 = B.r_is_identity_ ? vv[0][l] : B.r_times(l, vv[0]), r1 = B.r_is_identity_ ? vv[1][l] : B.r_times(l, vv[1]);
        ph += 0.5 * (vv[0][l] * r0 - vv[1][l] * r1) - (w0[l] * vv[0][l] - w1[l] * vv[1][l]);
        d -= wd[l] * dv[l];
        rn = fmax(rn, fabs(B.r_is_identity_ ? dv[l] : B.r_times(l, dv)));
    }
    *dn = rn > 0.0 ? rn : 1.0;
    *gt = d / *dn;
    return ph / *dn;
}

// Touch junction at tc (chain j, free on both sides, the box the same): w jumps by the atom alpha e_j and nothing else
// changes, so with phi*(w) = min over the box of 1/2 v'Rv - w'v (gradient -v) the free-time condition is
// Delta phi = -alpha * integral of v_j over the segment w(s) = w(tc-) + s (w(tc+) - w(tc-)), s in [0, 1] (notes
// 2026-12-18, touch). Without the factor alpha (0 at a touch's birth): g = 2 * that integral, v_j(tc-) + v_j(tc+) while
// no row changes along the segment; where the atom's jump changes the thrust set (case ii), the exact piecewise
// integral over the segment's own walk. Wm, Wp: Wc of the pieces either side; pa, pb: dg/dw(tc-), dg/dw(tc+) (raw w,
// chain l), gt: dg/dtc (w moves by wdot on both sides); pa = nullptr: g only.
bool StateSolver::touch_residual(const double Wm[MAXM][4], const double Wp[MAXM][4], uint16_t pin, double tc, int j, uint16_t zv,
                           double* g, double* pa, double* pb, double* gt) const {
    const int m = tier1_.m_;
    double Ws[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], Vt[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    for (int i = 0; i < m; ++i) {
        const double w0 = poly_eval(Wm[i], 4, tc);
        Ws[i][0] = w0; Ws[i][1] = poly_eval(Wp[i], 4, tc) - w0; Ws[i][2] = Ws[i][3] = 0.0;
    }
    Evaluation sg;
    int ns = 0;
    if (!walk_segment(Ws, pin, 0.0, 1.0, 1.0, sg, ns, zv)) return false;
    *g = 0.0;
    if (pa) { *gt = 0.0; for (int l = 0; l < m; ++l) pa[l] = pb[l] = 0.0; }
    for (int a = 0; a < ns; ++a) {
        const double s0 = a ? sg.tau[a - 1] : 0.0, s1 = a + 1 < ns ? sg.tau[a] : 1.0;
        if (!kkt(sg.S[a], Ws, Pv, Vv, phi, has, sig)) return false;
        double p0 = s0, p1 = s1;
        for (int q = 0; q < 4; ++q) { *g += 2 * Vv[j][q] * (p1 - p0) / (q + 1); p0 *= s0; p1 *= s1; }
        if (!pa) continue;
        const double c1 = 0.5 * (s1 * s1 - s0 * s0), c0 = (s1 - s0) - c1;   // integrals of s and 1 - s
        for (int l = 0; l < m; ++l) { pa[l] += 2 * c0 * Pv[j][l]; pb[l] += 2 * c1 * Pv[j][l]; }
        if (!kkt(sg.S[a], Wm, nullptr, Vt, phi, has, sig)) return false;   // its t derivative: P_a wdot
        *gt += 2 * (s1 - s0) * poly_deriv(Vt[j], tc);
    }
    return true;
}

// junction residuals v_j(t1-) and v_j(t2+) of the plan in evals_[0] (y converged, H_ its Newton matrix).
// With J: their exact Jacobian in the free junction times (row-major, ng x ng), by the implicit function
// theorem through the inner KKT: dg/dth = g_th - g_y H^-1 F_th. For fixed y every piece is a fixed
// polynomial, so F_th is the jump of the integrand at th (thrust events inside a piece keep v continuous)
// and g_th = v_j'(th). J may point into H_ (written only after H_ is factored).
// junction_residuals: the touch junctions first (touch_residuals: touch_residual and its segment walk), then the rest (junction_residuals_from) with them in tq. Two frames
// side by side, not nested: junction_residuals_from's arrays are not on the stack under the segment walk
bool StateSolver::junction_residuals(const double* y, double* g, int* ng, double* vs, double* J, const double* zs, double* dgs, bool* jf) {
    TouchResidual tq[MAXSA];
    touch_residuals(y, J != nullptr, tq);
    return junction_residuals_from(y, g, ng, vs, J, zs, dgs, jf, tq);
}

// the touch junctions of the plan in evals_[0] (as junction_residuals_from finds them): touch_residual at each, with its derivatives if wantJ;
// ok false where a piece's KKT or touch_residual fails (junction_residuals_from: residual 0 without J, failure with it)
__attribute__((noinline)) void StateSolver::touch_residuals(const double* y, bool wantJ, TouchResidual* tq) const {
    const Evaluation& e = evals_[0];
    const double T = tier1_.problem_->T;
    double c[MAXN], Wm[MAXM][4], Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    poly_coeffs(y, c);
    auto arc = [&](int a, double (*W)[4]) { double t0, t1; return arc_kkt(e, a, c, y, W, Pv, Vv, phi, has, sig, &t0, &t1); };
    for (int q = 0; q < num_state_arcs_; ++q) {
        TouchResidual& t = tq[q];
        t.ok = false; t.g = 0.0;
        if (!state_arcs_[q].touch_point || state_arcs_[q].from_start || terminal_touch(state_arcs_[q])) continue;
        const double tj = state_arcs_[q].t1;
        int ab = -1;
        double bd = HUGE_VAL;
        for (int a = 0; a + 1 < e.narcs; ++a) if (fabs(e.tau[a] - tj) < bd) { bd = fabs(e.tau[a] - tj); ab = a; }
        if (ab < 0 || bd > TEPS * T) continue;
        if (!arc(ab, Wm)) continue;
        // the segment starts at w(tc-), whose rows are known only to the time walk's tolerance (first_event's at Ts = T):
        // a row zero at tc to it is zero at s = 0 by construction (as a walk event's), not a violation of the segment's
        // finer scale (r23_x4: 5e-12 against the segment's 5e-13, the walk's 5.3e-12)
        uint16_t zv = 0;
        for (int r = 0; r < 2 * tier1_.m_; ++r) {
            if (!has[r]) continue;
            double b[4];
            taylor_shift(phi[r], 4, tj, b);
            if (fabs(b[0]) <= row_tol(poly_scale(b, 4, T), tier1_.R_)) zv |= (uint16_t)(1u << r);
        }
        if (!arc(ab + 1, Wc)) continue;
        t.ok = touch_residual(Wm, Wc, e.S[ab] >> 8, tj, state_arcs_[q].chain, zv, &t.g, wantJ ? t.pa : nullptr, t.pb, &t.gt);
        if (!t.ok) t.g = 0.0;
    }
}

__attribute__((noinline)) bool StateSolver::junction_residuals_from(const double* y, double* g, int* ng, double* vs, double* J, const double* zs,
                                                  double* dgs, bool* jf, const TouchResidual* tq) {
    FLATMPC_PROF_SCOPE(S_JUNCTION_RESIDUALS);
    const Solver& B = tier1_;
    const Problem& p = *B.problem_;
    const Evaluation& e = evals_[0];
    const double T = p.T;
    const int n = B.n_, ny = n + num_state_arcs_;
    double c[MAXN], t0, t1, Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    poly_coeffs(y, c);
    auto arc = [&](int a) { return arc_kkt(e, a, c, y, Wc, Pv, Vv, phi, has, sig, &t0, &t1); };   // Vv, Pv of arc a (as v_on_arc)
    // Junction kinds, by the free side (before an entry, after an exit): v_j free there (w moves it) -> v continuous,
    // control continuity; v_j held by the thrust box (its projector row 0 to rounding) at 0 -> continuity holds
    // identically (the time is left to the certificate's touchdown); held at a value beyond v's precision (ROWTOL vs)
    // -> v jumps (a constraint-to-constraint junction): only the state is smooth, the jump junction.
    auto held = [&](int j, double vj) { return held_by_box(Pv, j) && fabs(vj) > ROWTOL * *vs; };
    auto jres = [&](const double (*vv)[MAXM], const double* tm, double tj, double* gt, double* dn) { return jump_residual(c, y, vv, tm, tj, gt, dn); };
    int k = 0;
    *vs = 0.0;                                   // v's rounding scale: the terms of v_j(t0) over the arcs
    for (int a = 0; a < e.narcs; ++a) {
        if (!arc(a)) for (int j = 0; j < MAXM; ++j) for (int p = 0; p < 4; ++p) Vv[j][p] = 0.0;
        for (int j = 0; j < B.m_; ++j) *vs = fmax(*vs, poly_scale(Vv[j], 4, t0));
    }
    double* const Fth = Z_;                      // becomes Z = H^-1 F_th (dy/dth = -Z)
    double pg[2 * MAXSA][MAXM], tjk[2 * MAXSA], tmk[2 * MAXSA], gtk[2 * MAXSA];   // g_y row k, compact
    double pgb[2 * MAXSA][MAXM], tmb[2 * MAXSA], tmL[2 * MAXSA];   // a touch's right side (its residual takes both)
    bool tpk[2 * MAXSA], jpk[2 * MAXSA];
    double jvv[2 * MAXSA][2][MAXM], jdn[2 * MAXSA];   // a jump junction's v on both sides and its scale
    int li[NY];
    for (int l = 0; l < B.m_; ++l)
        for (int r = 0; r < p.orders[l]; ++r) li[B.chain_offset_[l] + r] = l;
    for (int q = 0; q < num_state_arcs_; ++q) li[n + q] = state_arcs_[q].chain;
    for (int q = 0; q < num_state_arcs_; ++q) {
        const int j = state_arcs_[q].chain;
        for (int side = 0; side < 2; ++side) {
            if (side == 0 ? state_arcs_[q].from_start || terminal_touch(state_arcs_[q]) : state_arcs_[q].to_end || state_arcs_[q].touch_point) continue;
            const bool tp = state_arcs_[q].touch_point;   // touch: one junction, touch_residual
            const double tj = side == 0 ? state_arcs_[q].t1 : state_arcs_[q].t2;
            int ab = -1;                                 // arc ending at tj (ab + 1 starts there)
            double bd = HUGE_VAL;
            for (int a = 0; a + 1 < e.narcs; ++a) {
                const double dd = fabs(e.tau[a] - tj);
                if (dd < bd) { bd = dd; ab = a; }
            }
            if (ab < 0 || bd > TEPS * T) return false;
            // control continuity: v_j(t1-) = 0, v_j(t2+) = 0 (v_j = 0 on the arc). This is dJ/dtj = 0
            // when the thrust rows active at the junction do not change.
            if (!J) {
                if (jf) jf[k] = false;
                if (tp) { g[k++] = tq[q].g; continue; }   // (0 where it failed)
                if (!arc(side == 0 ? ab : ab + 1)) { g[k++] = 0.0; continue; }
                if (!held(j, poly_eval(Vv[j], 4, tj))) { g[k++] = poly_eval(Vv[j], 4, tj); continue; }
                double vv[2][MAXM], tm[2], gt, dn;
                bool ok = true;
                for (int s = 0; s < 2; ++s) {
                    ok = ok && arc(ab + s);
                    tm[s] = 0.5 * (t0 + t1);
                    for (int l = 0; l < B.m_; ++l) vv[s][l] = poly_eval(Vv[l], 4, tj);
                }
                if (jf) jf[k] = true;
                g[k++] = ok ? jres(vv, tm, tj, &gt, &dn) : 0.0;
                continue;
            }
            double vv[2][MAXM], tm[2], gtp = 0.0;
            bool hj = false;                             // a jump junction: v_j held on the free side
            for (int s = 0; s < 2; ++s) {                // s = 0: arc left of tj, 1: right
                if (!arc(ab + s)) return false;
                tm[s] = 0.5 * (t0 + t1);
                for (int l = 0; l < B.m_; ++l) vv[s][l] = poly_eval(Vv[l], 4, tj);
                const double gd = poly_deriv(Vv[j], tj);
                if (tp) {                                // touch: the segment between both sides (touch_residuals' touch_residual)
                    if (s) {
                        if (!tq[q].ok) return false;
                        for (int l = 0; l < B.m_; ++l) { pg[k][l] = tq[q].pa[l]; pgb[k][l] = tq[q].pb[l]; }
                        gtk[k] = tq[q].gt; gtp = tq[q].g;
                    }
                } else if (s == side) {
                    for (int l = 0; l < B.m_; ++l) pg[k][l] = Pv[j][l];
                    gtk[k] = gd;
                    hj = held(j, vv[s][j]);
                }
            }
            g[k] = tp ? gtp : vv[side][j];
            jpk[k] = hj && !tp;
            if (jf) jf[k] = jpk[k];
            if (jpk[k]) {
                g[k] = jres(vv, tm, tj, &gtk[k], &jdn[k]);
                for (int s = 0; s < 2; ++s) for (int l = 0; l < B.m_; ++l) jvv[k][s][l] = vv[s][l];
            }
            tjk[k] = tj;
            tmk[k] = tp ? tm[0] : tm[side];
            tpk[k] = tp;
            tmb[k] = tm[1];
            tmL[k] = tm[0];
            for (int i = 0; i < ny; ++i)                 // F_th (column k), raw nu coordinates
                Fth[i * ZC + k] = dw_dy(i, tj, tm[0]) * vv[0][li[i]] - dw_dy(i, tj, tm[1]) * vv[1][li[i]];
            ++k;
        }
    }
    if (J && k) {
        finish_hessian();
        if (B.has_terminal_cost_)                                       // y = mu: F_i = mu_i + (Cf F_raw)_i, nu = Cf^T mu
            for (int a = 0; a < k; ++a) B.cf_times(&Fth[a], ZC);
        if (!lu_solve(H_, ny, NY, Fth, k, ZC)) return false;   // H_ is rebuilt by the next evaluate
        for (int a = 0; a < k; ++a) {
            double gy[NY];                               // dv_j/dy at the junction: Pv[j][l] times the w basis
            for (int i = 0; i < ny; ++i)
                gy[i] = jpk[a] ? -(dw_dy(i, tjk[a], tmL[a]) * jvv[a][0][li[i]] - dw_dy(i, tjk[a], tmb[a]) * jvv[a][1][li[i]]) / jdn[a]
                               : pg[a][li[i]] * dw_dy(i, tjk[a], tmk[a]) + (tpk[a] ? pgb[a][li[i]] * dw_dy(i, tjk[a], tmb[a]) : 0.0);
            if (B.has_terminal_cost_) B.cf_times(gy);
            for (int b = 0; b < k; ++b) {
                double s = (a == b) ? gtk[a] : 0.0;
                for (int i = 0; i < ny; ++i) s -= gy[i] * Fth[i * ZC + b];
                J[a * k + b] = s;
            }
            if (dgs) {                                   // dg/ds at fixed junction times: -g_y zs
                double s = 0.0;
                for (int i = 0; i < ny; ++i) s -= gy[i] * zs[i];
                dgs[a] = s;
            }
        }
    }
    *ng = k;
    return true;
}

// Least squares J d = -g (J: ng x nu, row-major, unchanged) by Householder QR with column pivoting, on J itself (no
// normal equations: they square J's conditioning). A junction column whose remaining norm r satisfies r T <= rtol (moving
// it across the whole horizon changes the residual by less than the residual is known to) is invisible to the residual:
// it and the weaker ones stay put (d = 0). Newton when J is regular. W: ng (nu + 1) scratch (may be J itself: factored in place).
static bool least_squares(const double* J, const double* g, int ng, int nu, double rtol, double T, double* W, double* d) {
    double* A = W;                                       // A[i * nu + j]
    double* b = W + ng * nu;
    int perm[MAXJ_E > 2 * MAXSA ? MAXJ_E : 2 * MAXSA];
    for (int i = 0; i < ng * nu; ++i) A[i] = J[i];
    for (int i = 0; i < ng; ++i) b[i] = -g[i];
    for (int j = 0; j < nu; ++j) { perm[j] = j; d[j] = 0.0; }
    const int kmax = ng < nu ? ng : nu;
    int r = 0;
    for (; r < kmax; ++r) {
        int jp = r;
        double best = -1.0;
        for (int j = r; j < nu; ++j) {                   // remaining column norms, recomputed (nu <= 2 MAXSA)
            double s = 0.0;
            for (int i = r; i < ng; ++i) s += A[i * nu + j] * A[i * nu + j];
            if (s > best) { best = s; jp = j; }
        }
        const double nrm = sqrt(best);
        if (!(nrm * T > rtol)) break;                    // NaN stops too
        if (jp != r) {
            for (int i = 0; i < ng; ++i) { double t = A[i * nu + r]; A[i * nu + r] = A[i * nu + jp]; A[i * nu + jp] = t; }
            int t = perm[r]; perm[r] = perm[jp]; perm[jp] = t;
        }
        const double alpha = A[r * nu + r] > 0.0 ? -nrm : nrm;   // reflector v = x - alpha e1, no cancellation
        A[r * nu + r] -= alpha;
        const double vv = -A[r * nu + r] * alpha;        // v'v / 2 = nrm^2 - alpha x0 = -alpha v0
        for (int j = r + 1; j < nu; ++j) {
            double s = 0.0;
            for (int i = r; i < ng; ++i) s += A[i * nu + r] * A[i * nu + j];
            s /= vv;
            for (int i = r; i < ng; ++i) A[i * nu + j] -= s * A[i * nu + r];
        }
        double s = 0.0;
        for (int i = r; i < ng; ++i) s += A[i * nu + r] * b[i];
        s /= vv;
        for (int i = r; i < ng; ++i) b[i] -= s * A[i * nu + r];
        A[r * nu + r] = alpha;                           // R's diagonal (below it: v, dead)
    }
    double z[MAXJ_E > 2 * MAXSA ? MAXJ_E : 2 * MAXSA];
    for (int k = r - 1; k >= 0; --k) {
        double s = b[k];
        for (int j = k + 1; j < r; ++j) s -= A[k * nu + j] * z[j];
        z[k] = s / A[k * nu + k];
    }
    for (int k = 0; k < r; ++k) d[perm[k]] = z[k];
    for (int j = 0; j < nu; ++j) if (!isfinite(d[j])) return false;
    return true;
}

// Path tangent of the continuation at a converged point (y, junction times) for the current bounds b(s):
// dth = d(free junction times)/ds and dy = dy/ds by the implicit function theorem through the inner KKT
// (F(y, th, s) = 0) and the junction conditions (g(y, th) = 0): J dth = -dg/ds|th, dy = -H^-1 (F_s + F_th dth).
bool StateSolver::tangent(const double* y, double* dth, double* dy) {
    FLATMPC_PROF_SCOPE(S_TANGENT);
    const int n = tier1_.n_, ny = n + num_state_arcs_;
    double g[2 * MAXSA], dgs[2 * MAXSA], vs;
    int ng;
    // dy (first) = zs = H^-1 F_s; F_s: only the rows D_top(t1) - b(s) depend on s. junction_residuals factors H_ in place,
    // so H_ is built twice
    for (int i = 0; i < ny; ++i) dy[i] = (i >= n && !state_arcs_[i - n].from_start) ? -dbound_ds(state_arcs_[i - n]) : 0.0;
    if (!evaluate(y, evals_[0], true)) return false;
    finish_hessian();
    if (!lu_solve(H_, ny, NY, dy, 1, 1)) return false;
    if (!evaluate(y, evals_[0], true) || !junction_residuals(y, g, &ng, &vs, H_, dy, dgs)) return false;
    if (ng && !least_squares(H_, dgs, ng, ng, ROWTOL * vs, tier1_.problem_->T, H_ + 4 * MAXSA * MAXSA, dth)) return false;
    for (int i = 0; i < ny; ++i) {
        double s = dy[i];
        for (int k = 0; k < ng; ++k) s += Z_[i * ZC + k] * dth[k];
        dy[i] = -s;
    }
    return true;
}

// The main junction solver (saturation_mode_): Newton on the N free junction times, the N junction equations (junction_residuals: control continuity where a
// side is free, the Hamiltonian jump where v jumps), exact Jacobian, full steps. Fails when a step leaves the valid
// region (arc of length <= 0, overlap, outside (0, T)) or the inner solve fails: the homotopy then takes a shorter s step.
// The junction Newton (junction_newton) first; where it fails (also at an arc order event), the Euler-Poisson solve (euler_poisson) from the
// same start: it takes the kinks where a junction meets a thrust switch (c13), which the junction Newton cannot. Both
// failing: euler_poisson's arc order event goes to run, else the junction Newton's if it had one
bool StateSolver::solve_junctions_saturated(double* y, int max_its, int* outer) {
    const int ny = tier1_.n_ + num_state_arcs_;
    double ys[NY];
    StateArc ss[MAXSA];
    for (int i = 0; i < ny; ++i) ys[i] = y[i];
    for (int q = 0; q < num_state_arcs_; ++q) ss[q] = state_arcs_[q];
    if (junction_newton(y, max_its, outer)) return homotopy_s_ >= 1.0 || held_junctions(y, max_its, outer);
    if (collapsed_arc_ >= 0) return false;
    const int e0 = arc_event_[0], e1 = arc_event_[1], e2 = arc_event_[2];
    double yf[NY];
    StateArc sf[MAXSA];
    for (int i = 0; i < ny; ++i) yf[i] = y[i];
    for (int q = 0; q < num_state_arcs_; ++q) sf[q] = state_arcs_[q];
    if (e0 < 0) {                                        // not an arc-order event: euler_poisson from the start; after one, from the
        for (int i = 0; i < ny; ++i) y[i] = ys[i];       // iterate that reached the boundary (its progress kept)
        for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = ss[q];
    }
    // euler_poisson has no touch form (it would rerun the junction Newton from this same start); else evals_[0] is still the failed
    // trial's walk, which euler_poisson's first inner replaces
    bool tch = false;
    for (int q = 0; q < num_state_arcs_; ++q) tch |= state_arcs_[q].touch_point || terminal_touch(state_arcs_[q]);
    if (!tch && euler_poisson(y, max_its, outer)) return true;
    // euler_poisson's own event (a crossing its damped steps confirmed) wins over the junction Newton's undamped first hit, which
    // cannot tell an overshoot from a crossing (r23_x4: an arc collapsed at length 0.019, run cycling on it)
    if (arc_event_[0] < 0) {                                   // euler_poisson failed without an event of its own: back to the junction
        for (int i = 0; i < ny; ++i) y[i] = yf[i];       // Newton's state and event (if it had one), its
        for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = sf[q];   // plan evaluated again (euler_poisson leaves its own walk in evals_[0])
        arc_event_[0] = e0; arc_event_[1] = e1; arc_event_[2] = e2;
        num_pieces_ = 0;
        if (!dual_newton(y, max_its)) return false;
        if (e0 < 0) strcpy(failure_text_, "junction Newton and Euler-Poisson solve failed");
        else if (from_solved_ && !step_cannot_halve_) {
            // the junction Newton's undamped hit, not confirmed by Euler-Poisson's damped steps, on a continuation step from
            // a solved point: it may be an overshoot (fresh r05: x- driven to length 0, made a touch, its violation back,
            // saturated again, the cycle to the pass cap). A shorter step tells: the step is rejected. Where the step cannot
            // be halved the event is located to the step floor and applied; the direct solve (from s = 0) applies it
            arc_event_[0] = -1;
            strcpy(failure_text_, "unconfirmed arc order event");
        }
    } else {                                             // euler_poisson's own arc order event: its plan, evaluated
        num_pieces_ = 0;
        if (!dual_newton(y, max_its)) return false;
    }
    return false;
}

// After a converged junction Newton at a continuation point (s < 1; the target's plan is final): a junction whose free
// side the box holds at v_j = 0 (projector row j zero, v_j within ROWTOL vs on that piece: junction_residuals' held() is
// the jump case, held at a value) is degenerate. v_j = 0 on the whole held stretch, so continuity holds for any time in
// it: the junction Jacobian's column is 0 and the predictor dt/ds undefined, Newton leaves the time where it was, and a
// long step can land on another representative of the same optimum (the dual is not unique there: pin and box are both
// active), where the bound's free peak differs (r16_x1: y-'s exit frozen at 0.046 while the state stays on the bound to
// 0.126; two plans at one s with opposite peak signs). The regular representative is the stretch's end, the walk
// breakpoint where the holding row releases (exit) or engages (entry): there v_j leaves 0 with a nonzero slope. The
// junction moves there and the junction Newton solves again; if it cannot, the first plan stands (notes 2026-12-20).
bool StateSolver::held_junctions(double* y, int max_its, int* outer) {
    const Evaluation& e = evals_[0];
    const double T = tier1_.problem_->T;
    const int ny = tier1_.n_ + num_state_arcs_;
    double c[MAXN], vs = 0.0;
    poly_coeffs(y, c);
    for (int a = 0; a < e.narcs; ++a) {
        double Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4], t0, t1;
        bool has[2 * MAXM];
        if (arc_kkt(e, a, c, y, Wc, Pv, Vv, phi, has, sig, &t0, &t1)) for (int j = 0; j < tier1_.m_; ++j) vs = fmax(vs, poly_scale(Vv[j], 4, t0));
    }
    auto held = [&](int a, int j) {                      // piece a holds v_j at 0
        double Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4], t0, t1;
        bool has[2 * MAXM];
        if (!(a >= 0 && a < e.narcs && arc_kkt(e, a, c, y, Wc, Pv, Vv, phi, has, sig, &t0, &t1) && held_by_box(Pv, j))) return false;
        for (int k = 0; k <= 2; ++k) if (fabs(poly_eval(Vv[j], 4, t0 + 0.5 * k * (t1 - t0))) > ROWTOL * vs) return false;
        return true;
    };
    StateArc sn[MAXSA];
    bool moved = false;
    for (int q = 0; q < num_state_arcs_; ++q) {
        sn[q] = state_arcs_[q];
        if (sn[q].touch_point || terminal_touch(sn[q])) return true;   // a touch's junction is the touch residual, not continuity
    }
    for (int q = 0; q < num_state_arcs_; ++q) {
        StateArc& a = sn[q];
        if (!a.to_end) {                                 // exit: the held pieces after t2, to the first that frees v_j
            int k = 0, last = -1;
            while (k + 1 < e.narcs && e.tau[k] <= a.t2 + TEPS * T) ++k;
            while (k < e.narcs && held(k, a.chain)) last = k++;
            if (last >= 0 && last + 1 < e.narcs && e.tau[last] > a.t2 + TEPS * T) { a.t2 = e.tau[last]; moved = true; }
        }
        if (!a.from_start) {                             // entry: the held pieces before t1, back to the first that frees v_j
            int k = e.narcs - 1, first = -1;
            while (k > 0 && e.tau[k - 1] >= a.t1 - TEPS * T) --k;
            while (k >= 0 && held(k, a.chain)) first = k--;
            if (first > 0 && e.tau[first - 1] < a.t1 - TEPS * T) { a.t1 = e.tau[first - 1]; moved = true; }
        }
    }
    if (!moved) return true;
    double yk[NY];
    StateArc sk[MAXSA];
    for (int i = 0; i < ny; ++i) yk[i] = y[i];
    for (int q = 0; q < num_state_arcs_; ++q) { sk[q] = state_arcs_[q]; state_arcs_[q] = sn[q]; }
    if (dual_newton(y, max_its) && junction_newton(y, max_its, outer)) return true;
    for (int i = 0; i < ny; ++i) y[i] = yk[i];
    for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = sk[q];
    arc_event_[0] = -1; collapsed_arc_ = -1;
    return dual_newton(y, max_its);
}

// a prescribed set: valid thrust rows, at most m constraints with the pins
static bool valid_prescribed(uint16_t S, int m, const bool* finite) {
    if (!valid_set(S & 0xFFu, m, finite)) return false;
    int na = 0;
    for (int k = 0; k < 16; ++k) na += (S >> k) & 1u;
    return na <= m;                                      // kkt's limit (thrust rows act on the inputs, not on the chains)
}

// a prescribed set the KKT can take: valid_prescribed and its rows (with the pins) independent (kkt's QR; independent of w)
bool StateSolver::prescribed_ok(uint16_t S) const {
    if (!valid_prescribed(S, tier1_.m_, tier1_.bound_finite_)) return false;
    double Wc[MAXM][4] = {}, Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    return kkt(S, Wc, nullptr, Vv, phi, has, sig);
}

// the walk's plan as a classical structure: one change per breakpoint. A breakpoint where several change (coincident) is
// split: releases (keys held on its left) just before it, the pin change (with its forced swaps) at it, catches just
// after, h0 apart
bool StateSolver::classical_structure(const Evaluation& E0, double h0, int* pn, uint16_t* pS, double* ptau, int* pj) const {
    const double T = tier1_.problem_->T;
    Evaluation E = {};                                           // walk breakpoints that coincide (to rounding): one breakpoint
    E.narcs = 0;
    for (int a = 0; a < E0.narcs; ++a) {
        if (a && E.narcs > 1 && E0.tau[a - 1] - E.tau[E.narcs - 2] <= TEPS * T) { E.S[E.narcs - 1] = E0.S[a]; continue; }
        if (a) E.tau[E.narcs - 1] = E0.tau[a - 1];
        E.S[E.narcs++] = E0.S[a];
    }
    int n = 0;
    pS[n++] = E.S[0];
    for (int a = 1; a < E.narcs; ++a) {
        const double tb = E.tau[a - 1], lo = n > 1 ? ptau[n - 2] : 0.0, hi = a < E.narcs - 1 ? E.tau[a] : T;
        const uint16_t L = pS[n - 1], R = E.S[a];
        const unsigned ch = L ^ R, keys = ch & 0xFFu, pin = ch & ~0xFFu;
        if (!ch) continue;
        if (pin & (pin - 1)) return false;               // two pins at one instant
        // forced swaps: the multipliers may jump only along e_j (notes 2026-12-18), so the keys on the pin's free side
        // that together with the pin's side are dependent (e_j in the span of the kept rows and them) are replaced by
        // the pin at one instant, with its condition only: they stay in the pin's breakpoint. The forced ones are those
        // in the dependency (removing one restores independence); a dependency no single key resolves forces all of
        // them. Other keys have their own conditions and times
        unsigned fk = 0;
        if (pin) {
            const uint16_t P = (R & pin) ? R : L, F = (R & pin) ? L : R;
            const unsigned rel = keys & F;               // keys active on the free side only
            if (rel && !prescribed_ok((uint16_t)(P | rel))) {
                for (int k = 0; k < 8; ++k)
                    if ((rel >> k) & 1u && prescribed_ok((uint16_t)(P | (rel & ~(1u << k))))) fk |= 1u << k;
                if (!fk) fk = rel;
            }
        }
        const unsigned ks = keys & ~fk;
        int nr = 0, nc = 0;
        for (int k = 0; k < 8; ++k) if ((ks >> k) & 1u) { if ((L >> k) & 1u) ++nr; else ++nc; }
        const double hl = fmin(h0, (tb - lo) / (nr + 1)), hr = fmin(h0, (hi - tb) / (nc + 1));
        uint16_t cur = L;
        int ir = 0, ic = 0;
        for (int k = 0; k < 8; ++k)
            if (((ks >> k) & 1u) && ((L >> k) & 1u)) {
                if (n >= MAXARC_E) return false;
                cur = (uint16_t)(cur & ~(1u << k));
                ptau[n - 1] = (pin || nc) ? tb - hl * (nr - ir) : tb - hl * (nr - 1 - ir); pj[n - 1] = -1; ++ir;
                pS[n++] = cur;
            }
        if (pin) {
            if (n >= MAXARC_E) return false;
            cur = (uint16_t)(cur ^ pin ^ fk);
            ptau[n - 1] = tb; pj[n - 1] = -1;
            for (int q = 0; q < num_state_arcs_; ++q) {
                if (!state_arcs_[q].from_start && fabs(state_arcs_[q].t1 - tb) <= TEPS * T) pj[n - 1] = 2 * q;
                if (!state_arcs_[q].to_end && fabs(state_arcs_[q].t2 - tb) <= TEPS * T) pj[n - 1] = 2 * q + 1;
            }
            if (pj[n - 1] < 0) return false;
            pS[n++] = cur;
        }
        for (int k = 0; k < 8; ++k)
            if (((ks >> k) & 1u) && !((L >> k) & 1u)) {
                if (n >= MAXARC_E) return false;
                cur = (uint16_t)(cur | (1u << k));
                ptau[n - 1] = (pin || nr) ? tb + hr * (ic + 1) : tb + hr * ic; pj[n - 1] = -1; ++ic;
                pS[n++] = cur;
            }
        for (int i = 0; i < n; ++i) if (!prescribed_ok(pS[i])) return false;
    }
    *pn = n;
    return true;
}

// Converged euler_poisson structure: a forced swap (a pin breakpoint carrying keys) is admissible only with its keys' multipliers
// valid on the free side at the pin (phi_k <= BOXTOL R, the certificate's acceptance). The swap's keys form one dependency
// with the pin (the free side's rows are independent, so the null space of [e_j, a_keys] modulo the kept rows is at most
// one-dimensional): their multipliers jump along that one null vector, all or none. One invalid key makes it none: every
// key of the swap is then independent of the pin, with its own condition at its own breakpoint, h0 apart before the pin
// (entry: released) or after it (exit: caught), as classical_structure places independent keys. Returns the number of swaps split,
// -1 on a failed KKT (notes 2026-12-18, case i).
int StateSolver::split_forced_swaps(const double* y, double h0) {
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const double T = B.problem_->T;
    double c[MAXN], t0, t1, Wc[MAXM][4], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    poly_coeffs(y, c);
    int nsp = 0;
    for (int i = 0; i + 1 < num_pieces_; ++i) {
        const unsigned ch = piece_sets_[i] ^ piece_sets_[i + 1], pin = ch & ~0xFFu, keys = ch & 0xFFu;
        if (!pin || !keys) continue;
        const bool ent = (piece_sets_[i + 1] & pin) != 0;
        const int a = ent ? i : i + 1;                   // the free side's piece
        if (!arc_kkt(e, a, c, y, Wc, nullptr, Vv, phi, has, sig, &t0, &t1)) return -1;
        bool bad = false;
        int m = 0;
        for (int k = 0; k < 8; ++k)
            if ((keys >> k) & 1u) { ++m; bad |= has[k] && poly_eval(phi[k], 4, breakpoints_[i]) > BOXTOL * B.R_; }
        if (!bad) continue;
        if (num_pieces_ + m > MAXARC_E) return nsp;
        const double tb = breakpoints_[i], lo = i ? breakpoints_[i - 1] : 0.0, hi = i + 2 < num_pieces_ ? breakpoints_[i + 1] : T;
        const double h = fmin(h0, (ent ? tb - lo : hi - tb) / (m + 1));
        uint16_t nS[9], cur = ent ? piece_sets_[i] : (uint16_t)(piece_sets_[i] ^ pin);   // nS[r]: the set after inserted breakpoint r
        double nt[9];
        int nj[9], r = 0;
        bool ok = true;
        if (!ent) { nS[r] = cur; nt[r] = tb; nj[r++] = breakpoint_arc_[i]; ok = prescribed_ok(cur); }   // the pin at tau, then the catches
        for (int k = 0, q = 0; k < 8 && ok; ++k)
            if ((keys >> k) & 1u) {
                cur = (uint16_t)(cur ^ (1u << k)); ++q;
                nS[r] = cur; nt[r] = ent ? tb - h * (m + 1 - q) : tb + h * q; nj[r++] = -1;
                ok = prescribed_ok(cur);
            }
        if (!ok) continue;
        if (ent) { nS[r] = piece_sets_[i + 1]; nt[r] = tb; nj[r++] = breakpoint_arc_[i]; }   // the releases, then the pin at tau
        for (int q = num_pieces_ - 1; q > i; --q) piece_sets_[q + m] = piece_sets_[q];            // r = m + 1 breakpoints replace breakpoint i
        for (int q = num_pieces_ - 2; q > i; --q) { breakpoints_[q + m] = breakpoints_[q]; breakpoint_arc_[q + m] = breakpoint_arc_[q]; }
        for (int q = 0; q < r; ++q) { piece_sets_[i + 1 + q] = nS[q]; breakpoints_[i + q] = nt[q]; breakpoint_arc_[i + q] = nj[q]; }
        num_pieces_ += m;
        i += m;
        sync_breakpoints();
        ++nsp;
    }
    return nsp;
}

// Euler-Poisson solve: the walk proposes the structure; every breakpoint (junction, thrust event) is an unknown with its
// corner equation (breakpoint_residuals), Newton on all of them with y from the inner KKT; a piece Newton insists on collapsing is a
// structure change: the events are reordered by their new times (two toggles of one key that cross close their interval,
// an event past 0 / T joins the end set), a first crossing stopping the step half way and a repeated one taking effect;
// a junction past 0 / T or past its arc's other end is run's arc event. Converged: the walk must reproduce the structure,
// else its structure is solved next
bool StateSolver::euler_poisson(double* y, int max_its, int* outer) {
    const double T = tier1_.problem_->T;
    for (int q = 0; q < num_state_arcs_; ++q)                       // a touch: no Euler-Poisson form; the junction Newton from this
        if (state_arcs_[q].touch_point || terminal_touch(state_arcs_[q])) return dual_newton(y, max_its) && junction_newton(y, max_its, outer);   // iterate's own walk
    arc_event_[0] = -1; junction_tol_ = 0.0; collapsed_arc_ = -1;
    // a split breakpoint's events start one resolvable piece apart: 2 TEPS T is the shortest piece the walk does not merge
    // as collapsed (TEPS T), inside each event's own root accuracy ROWTOL vs / |g'| (the plan is unchanged to its
    // tolerance; notes 2026-12-18). Pieces within their ends' accuracy do not limit the step (see the crossings below)
    const double h0 = 2 * TEPS * T;
    for (int round = 0; round < 8; ++round) {
        num_pieces_ = 0;
        if (!dual_newton(y, max_its)) return false;
        if (!classical_structure(evals_[0], h0, &num_pieces_, piece_sets_, breakpoints_, breakpoint_arc_)) { num_pieces_ = 0; strcpy(failure_text_, "EP: structure not classical"); return false; }
        sync_breakpoints();
        int lev[2] = {-1, -1};                           // the arc event the last iteration's step stopped at
        bool lastx = false;                              // the last step stopped at a crossing
        bool conv = false;
        // step acceptance: a step must lower |g| (max norm, v units); else it is halved from the point it left, until no
        // event moves beyond its own accuracy uj (then there is no descent along it). The point left: s*
        static double ys[NY], dp[MAXJ_E], ujs[MAXJ_E], sptau[MAXJ_E];
        static uint16_t spS[MAXARC_E];
        static int spj[MAXJ_E];
        int spn = 0, slev[2] = {-1, -1};
        bool slastx = false, hp = false;
        double gp = HUGE_VAL;
        const int ny = tier1_.n_ + num_state_arcs_;
        // budget test (Newton-Kantorovich): between two full Newton steps on one structure the corrections contract at
        // theta = nu_k / nu_{k-1} (nu: the largest correction in its events' accuracies uj); the theory's quadratic model
        // (theta squares each step) is the fastest it can then converge. If even that cannot bring nu to 1 within the
        // iterations left, the call ends now. Not a proof (Newton far from a root): measured as a predictor, fired on 7 %
        // of the calls that converge, saved 16k of the failing calls' 60k iterations (batch + matched)
        double nuo = -1.0;
        int nuon = -1, hsince = 1;
        static uint16_t nuoS[MAXARC_E];
        for (int it = 0; it < 60; ++it) {                // shortcut: 60 iterations is policy
            if (!dual_newton(y, max_its)) { num_pieces_ = 0; return false; }
            int nb = num_pieces_ - 1;
            static double g[MAXJ_E], J[MAXJ_E * (MAXJ_E + 1)], d[MAXJ_E], uj[MAXJ_E];   // J: also least_squares' workspace (+ its rhs row)
            double vs;
            if (!breakpoint_residuals(y, g, J, &vs)) { num_pieces_ = 0; strcpy(failure_text_, "EP: residual"); return false; }
            double gn = 0.0;
            for (int i = 0; i < nb; ++i) gn = fmax(gn, fabs(g[i]));
            if (gn <= ROWTOL * vs) {
                // a forced swap is admissible only with the swapped key's multiplier valid on its free side up to the pin
                // (lambda_k(tau-) >= 0, to the certificate's BOXTOL R): else the key leaves on its own before the pin
                // (after, at an exit) with its own condition: split out one resolvable piece away (notes 2026-12-18, case i)
                const int sp = split_forced_swaps(y, h0);
                if (sp < 0) { num_pieces_ = 0; strcpy(failure_text_, "EP: residual"); return false; }
                if (sp > 0) { hp = false; continue; }
                conv = true; junction_tol_ = ROWTOL * vs; break;
            }
            if (hp && !(gn < gp)) {                      // no descent: back to the point left, half the step
                for (int i = 0; i < ny; ++i) y[i] = ys[i];
                num_pieces_ = spn; nb = num_pieces_ - 1;
                for (int i = 0; i < num_pieces_; ++i) piece_sets_[i] = spS[i];
                for (int i = 0; i < nb; ++i) { breakpoints_[i] = sptau[i]; breakpoint_arc_[i] = spj[i]; }
                sync_breakpoints();
                lev[0] = slev[0]; lev[1] = slev[1]; lastx = slastx;
                bool moves = false;
                for (int i = 0; i < nb; ++i) { d[i] = 0.5 * dp[i]; uj[i] = ujs[i]; moves |= fabs(d[i]) > uj[i]; }
                if (!moves) { num_pieces_ = 0; strcpy(failure_text_, "EP: no descent"); return false; }
                ++hsince;
            } else {
                ++*outer;
                // event i's time is known to its root's accuracy: ROWTOL vs over its residual's slope (as junctions' uj)
                for (int i = 0; i < nb; ++i) uj[i] = time_accuracy(T, ROWTOL * vs, J[i * nb + i]);
                // (as the junction Newton: an event that does not move the residual stays put); factored in place, J is dead after
                if (!least_squares(J, g, nb, nb, ROWTOL * vs, T, J, d)) { num_pieces_ = 0; strcpy(failure_text_, "EP: singular J"); return false; }
                {
                    double nuk = 0.0;
                    for (int i = 0; i < nb; ++i) nuk = fmax(nuk, fabs(d[i]) / uj[i]);
                    bool same = nuon == num_pieces_ && hsince == 0;
                    for (int a = 0; a < num_pieces_ && same; ++a) same = nuoS[a] == piece_sets_[a];
                    if (same && nuo > 0.0) {
                        int need = 0;
                        if (nuk >= nuo) need = 60;
                        else for (double nv = nuk, tq = nuk / nuo; nv > 1.0 && it + need < 60; tq *= tq) { nv *= tq; ++need; }
                        if (it + need >= 60) { num_pieces_ = 0; strcpy(failure_text_, "EP: cannot converge in its iterations"); return false; }
                    }
                    nuo = nuk; nuon = num_pieces_; hsince = 0;
                    for (int a = 0; a < num_pieces_; ++a) nuoS[a] = piece_sets_[a];
                }
                gp = gn; hp = true;
                for (int i = 0; i < ny; ++i) ys[i] = y[i];
                spn = num_pieces_;
                for (int i = 0; i < num_pieces_; ++i) spS[i] = piece_sets_[i];
                for (int i = 0; i < nb; ++i) { sptau[i] = breakpoints_[i]; spj[i] = breakpoint_arc_[i]; ujs[i] = uj[i]; }
                slev[0] = lev[0]; slev[1] = lev[1]; slastx = lastx;
            }
            // the full step with the events reordered by their new times (each breakpoint carries its change: a key toggle
            // or a pin): two toggles of one key that cross close their interval; a thrust event past 0 / T joins the end set;
            // a junction past 0 / T or an entry past its exit is run's event. An invalid set: the step is cut instead
            bool took = false, hw = false, cut = false;  // hw: the step was cut half way to a crossing (cut: just now)
            const int pl0 = lev[0], pl1 = lev[1];        // (per iteration: a retry below must not clear it)
            lev[0] = lev[1] = -1;
            for (int tr = 0; tr < 40 && !took; ++tr) {   // shortcut: 40 halvings is policy
                if (tr && !cut) for (int i = 0; i < nb; ++i) d[i] *= 0.5;    // the order this step implies is no structure: shorter
                cut = false;
                double nt[MAXJ_E];
                unsigned chg[MAXJ_E];
                bool rm[MAXJ_E];
                for (int i = 0; i < nb; ++i) { nt[i] = breakpoints_[i] + d[i]; chg[i] = piece_sets_[i] ^ piece_sets_[i + 1]; }
                auto pairs = [&] {                       // same-key toggles crossing: the next toggle of that key
                    for (int i = 0; i < nb; ++i) rm[i] = false;
                    for (int i = 0; i < nb; ++i) {
                        if (rm[i] || (chg[i] >> 8)) continue;
                        for (int k = i + 1; k < nb; ++k) if (!rm[k] && chg[k] == chg[i]) { if (nt[k] <= nt[i]) rm[i] = rm[k] = true; break; }
                    }
                };
                pairs();
                int ev = -1, eq = -1;
                for (int i = 0; i < nb && ev < 0; ++i) {
                    if (rm[i] || breakpoint_arc_[i] < 0) continue;
                    const bool ent = !(breakpoint_arc_[i] & 1);              // entry past 0 / exit past T: the arc reaches the end;
                    if (nt[i] <= 0.0) { ev = ent ? 0 : 2; eq = breakpoint_arc_[i] >> 1; }   // an exit past 0 / entry past T: it collapses
                    else if (nt[i] >= T) { ev = ent ? 2 : 1; eq = breakpoint_arc_[i] >> 1; }
                    else if (!(breakpoint_arc_[i] & 1))
                        for (int k = 0; k < nb; ++k) if (breakpoint_arc_[k] == breakpoint_arc_[i] + 1 && nt[k] <= nt[i]) { ev = 2; eq = breakpoint_arc_[i] >> 1; }
                }
                if (ev >= 0 && ev == pl0 && eq == pl1) { arc_event_[0] = ev; arc_event_[1] = eq; arc_event_[2] = -1; num_pieces_ = 0; strcpy(failure_text_, "Newton: arc order event"); return false; }
                if (ev >= 0) {                           // a first crossing: the step stops half way to that boundary
                    lev[0] = ev; lev[1] = eq;
                    double al = 1.0;
                    for (int i = 0; i < nb; ++i) {
                        if (breakpoint_arc_[i] < 0 || (breakpoint_arc_[i] >> 1) != eq) continue;
                        if (ev == 0 && d[i] < 0.0) al = fmin(al, 0.5 * breakpoints_[i] / -d[i]);
                        if (ev == 1 && d[i] > 0.0) al = fmin(al, 0.5 * (T - breakpoints_[i]) / d[i]);
                        if (ev == 2 && !(breakpoint_arc_[i] & 1))
                            for (int k = 0; k < nb; ++k) if (breakpoint_arc_[k] == breakpoint_arc_[i] + 1 && d[i] > d[k]) al = fmin(al, 0.5 * (breakpoints_[k] - breakpoints_[i]) / (d[i] - d[k]));
                    }
                    for (int i = 0; i < nb; ++i) { d[i] *= al; nt[i] = breakpoints_[i] + d[i]; }
                    pairs();
                }
                int ord[MAXJ_E], no = 0;
                uint16_t S0 = piece_sets_[0];
                for (int i = 0; i < nb; ++i) {
                    if (rm[i]) continue;
                    if (nt[i] <= 0.0) { S0 ^= (uint16_t)chg[i]; continue; }
                    if (nt[i] >= T) continue;
                    ord[no++] = i;
                }
                for (int i = 1; i < no; ++i) for (int k = i; k > 0 && nt[ord[k - 1]] > nt[ord[k]]; --k) { const int x = ord[k]; ord[k] = ord[k - 1]; ord[k - 1] = x; }
                uint16_t nS[MAXARC_E];
                double ntau[MAXJ_E];
                int npj[MAXJ_E];
                bool okS = prescribed_ok(S0);
                nS[0] = S0;
                for (int k = 0; k < no && okS; ++k) {
                    nS[k + 1] = (uint16_t)(nS[k] ^ chg[ord[k]]);
                    ntau[k] = nt[ord[k]]; npj[k] = breakpoint_arc_[ord[k]];
                    okS = prescribed_ok(nS[k + 1]) && (k == 0 || ntau[k] > ntau[k - 1]);
                }
                bool reord = no != nb;
                for (int k = 0; k < no && !reord; ++k) reord = ord[k] != k;
                // a piece no longer than its ends' accuracy is not resolved (the events of a split breakpoint): its ends
                // reorder freely; only a resolved piece's crossing is a boundary
                auto resolved = [&](int a, double L) { return L > (a ? uj[a - 1] : 0.0) + (a < nb ? uj[a] : 0.0); };
                bool xres = false;
                for (int a = 0; a <= nb && reord; ++a) {
                    const double L = (a < nb ? breakpoints_[a] : T) - (a ? breakpoints_[a - 1] : 0.0), rate = (a < nb ? d[a] : 0.0) - (a ? d[a - 1] : 0.0);
                    xres |= L + rate < 0.0 && resolved(a, L);
                }
                if (okS && xres && !lastx) {             // a first crossing: the step stops half way to it (fraction to the
                    double am = 1.0;                     // boundary on the piece lengths); a repeated one changes the structure
                    for (int a = 0; a <= nb; ++a) {
                        const double L = (a < nb ? breakpoints_[a] : T) - (a ? breakpoints_[a - 1] : 0.0), rate = (a < nb ? d[a] : 0.0) - (a ? d[a - 1] : 0.0);
                        if (rate < 0.0 && resolved(a, L)) am = fmin(am, L / -rate);
                    }
                    for (int i = 0; i < nb; ++i) d[i] *= 0.5 * am;   // unresolved pieces may still cross: reordered below
                    hw = cut = true;
                    continue;
                }
                if (okS) {
                    lastx = hw;
                    num_pieces_ = no + 1;
                    for (int k = 0; k <= no; ++k) piece_sets_[k] = nS[k];
                    for (int k = 0; k < no; ++k) { breakpoints_[k] = ntau[k]; breakpoint_arc_[k] = npj[k]; }
                    sync_breakpoints();
                    took = true;
                }
            }
            for (int i = 0; i < nb; ++i) dp[i] = d[i];   // the step taken (halved from s* if it does not descend)
            if (took) continue;
            num_pieces_ = 0;
            strcpy(failure_text_, "EP: no step to a valid structure");
            return false;
        }
        if (!conv) { num_pieces_ = 0; strcpy(failure_text_, "EP: iteration cap"); return false; }
        uint16_t PS[MAXARC_E];
        const int PN = num_pieces_;
        for (int a = 0; a < PN; ++a) PS[a] = piece_sets_[a];
        num_pieces_ = 0;
        if (!dual_newton(y, max_its)) return false;            // the walk on its own
        int wn, wj[MAXJ_E];
        uint16_t wS[MAXARC_E];
        double wt[MAXJ_E];
        bool same = classical_structure(evals_[0], h0, &wn, wS, wt, wj) && wn == PN;
        for (int a = 0; same && a < PN; ++a) same = wS[a] == PS[a];
        if (same) return true;
    }
    strcpy(failure_text_, "EP: structure rounds");
    return false;
}

void StateSolver::sync_breakpoints() {
    for (int i = 0; i + 1 < num_pieces_; ++i) if (breakpoint_arc_[i] >= 0) { StateArc& a = state_arcs_[breakpoint_arc_[i] >> 1]; (breakpoint_arc_[i] & 1 ? a.t2 : a.t1) = breakpoints_[i]; }
}

// all breakpoints of the prescribed structure: junction (pin change): v_j on the free side; thrust event (one key changes):
// the key's row function on its free side. J by the implicit function theorem through the inner KKT (as junction_residuals)
bool StateSolver::breakpoint_residuals(const double* y, double* g, double* J, double* vs) {
    const Solver& B = tier1_;
    const Problem& p = *B.problem_;
    const Evaluation& e = evals_[0];
    const int n = B.n_, ny = n + num_state_arcs_, nb = num_pieces_ - 1;
    double c[MAXN], t0, t1, Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
    bool has[2 * MAXM];
    poly_coeffs(y, c);
    auto arc = [&](int a) { return arc_kkt(e, a, c, y, Wc, Pv, Vv, phi, has, sig, &t0, &t1); };
    *vs = 0.0;
    for (int a = 0; a < e.narcs; ++a) { if (!arc(a)) return false; for (int j = 0; j < B.m_; ++j) *vs = fmax(*vs, poly_scale(Vv[j], 4, t0)); }
    int li[NY];
    for (int l = 0; l < B.m_; ++l) for (int r = 0; r < p.orders[l]; ++r) li[B.chain_offset_[l] + r] = l;
    for (int q = 0; q < num_state_arcs_; ++q) li[n + q] = state_arcs_[q].chain;
    // a jump is a pin breakpoint (at most 2 MAXSA of them): its v and piece midpoints in slot jx[i] (-1: none)
    // Fth on the stack: breakpoint_residuals' call path has the room (solve_warm's deepest is junction_newton's); the rest static (it has not)
    double Fth[NY][MAXJ_E];
    static double pg[MAXJ_E][MAXM], gtk[MAXJ_E], tmk[MAXJ_E], jv[2 * MAXSA][2][MAXM], jtm[2 * MAXSA][2], jdn[2 * MAXSA];
    static int jx[MAXJ_E];
    int njx = 0;
    for (int i = 0; i < nb; ++i) {
        const double tj = e.tau[i];
        const unsigned ch = e.S[i] ^ e.S[i + 1];
        double vv[2][MAXM], tm[2], P2[2][MAXM][MAXM], vd[2][MAXM];
        for (int s2 = 0; s2 < 2; ++s2) {
            if (!arc(i + s2)) return false;
            tm[s2] = 0.5 * (t0 + t1);
            for (int l = 0; l < B.m_; ++l) {
                vv[s2][l] = poly_eval(Vv[l], 4, tj);
                vd[s2][l] = poly_deriv(Vv[l], tj);
                for (int l2 = 0; l2 < B.m_; ++l2) P2[s2][l][l2] = Pv[l][l2];
            }
        }
        double ak[MAXM], rhs = 0.0;
        int fs;
        bool hj = false;                                 // a pin whose v_j the thrust box holds on its free side: v jumps
        if (ch >> 8) {                                   // junction of chain j: v_j on the side without the pin
            int j = 0;
            while (!((ch >> (8 + j)) & 1u)) ++j;
            fs = ((e.S[i] >> (8 + j)) & 1u) ? 1 : 0;
            for (int l = 0; l < B.m_; ++l) ak[l] = l == j;
            hj = held_by_box(P2[fs], j) && fabs(vv[fs][j]) > ROWTOL * *vs;   // (as junction_residuals' held)
        } else {                                         // thrust event: the one key's row function on the side it is free
            int kk = 0;
            while (!((ch >> kk) & 1u)) ++kk;
            if (ch & ~(1u << kk)) return false;          // two keys at one breakpoint: not a classical corner
            fs = ((e.S[i] >> kk) & 1u) ? 1 : 0;
            for (int l = 0; l < B.m_; ++l) { double s2 = B.r_is_identity_ ? B.rows_[kk][l] : 0.0; for (int i2 = 0; i2 <= l && !B.r_is_identity_; ++i2) s2 += B.rows_[kk][i2] * B.Lc_[l][i2]; ak[l] = s2; }
            rhs = B.rhs_[kk];
        }
        double gv = -rhs, gd = 0.0;
        for (int l = 0; l < B.m_; ++l) { gv += ak[l] * vv[fs][l]; gd += ak[l] * vd[fs][l]; }
        g[i] = gv; gtk[i] = gd; tmk[i] = tm[fs];
        jx[i] = -1;
        if (hj) {                                        // the jump form (notes 2026-12-18: a forced swap whose row held v_j)
            if (njx >= 2 * MAXSA) return false;
            const int x = jx[i] = njx++;
            g[i] = jump_residual(c, y, vv, tm, tj, &gtk[i], &jdn[x]);
            for (int s2 = 0; s2 < 2; ++s2) { jtm[x][s2] = tm[s2]; for (int l = 0; l < B.m_; ++l) jv[x][s2][l] = vv[s2][l]; }
        }
        for (int l2 = 0; l2 < B.m_; ++l2) { double s2 = 0.0; for (int l = 0; l < B.m_; ++l) s2 += ak[l] * P2[fs][l][l2]; pg[i][l2] = s2; }
        for (int i2 = 0; i2 < ny; ++i2) Fth[i2][i] = dw_dy(i2, tj, tm[0]) * vv[0][li[i2]] - dw_dy(i2, tj, tm[1]) * vv[1][li[i2]];
    }
    if (!J) return true;
    finish_hessian();
    if (B.has_terminal_cost_)
        for (int a = 0; a < nb; ++a) B.cf_times(&Fth[0][a], MAXJ_E);
    if (!lu_solve(H_, ny, NY, &Fth[0][0], nb, MAXJ_E)) return false;
    for (int a = 0; a < nb; ++a) {
        double gy[NY];
        for (int i2 = 0; i2 < ny; ++i2)
            gy[i2] = jx[a] >= 0 ? -(dw_dy(i2, e.tau[a], jtm[jx[a]][0]) * jv[jx[a]][0][li[i2]] - dw_dy(i2, e.tau[a], jtm[jx[a]][1]) * jv[jx[a]][1][li[i2]]) / jdn[jx[a]]
                           : pg[a][li[i2]] * dw_dy(i2, e.tau[a], tmk[a]);
        if (B.has_terminal_cost_) B.cf_times(gy);
        for (int b = 0; b < nb; ++b) {
            double s2 = (a == b) ? gtk[a] : 0.0;
            for (int i2 = 0; i2 < ny; ++i2) s2 -= gy[i2] * Fth[i2][b];
            J[a * nb + b] = s2;
        }
    }
    return true;
}

// junction_newton's step through the cells of the junction model (Katzenelson on its piecewise linearization; notes 2026-12-19
// "Derivation: junction_newton across a masked-release boundary"). g(th) = v_j(tj-) is continuous where a row of a junction's
// free piece switches at tj, and so are H, F_th and Z; only that junction's row of J changes (its v_j from the set with
// the row toggled). The Newton path g(s) = (1 - s) g0 is followed through the pieces: dth/ds = -J_piece^-1 g0, a
// boundary where a free-piece row (affine in y: h(a) = (1 - a) phi(P0) + a phi(P1) at tj + a dtj) reaches 0, J's row
// switched there. Where no boundary turns the path, the step is Newton's. Katzenelson's premise is coherent orientation
// (det J of one sign on every piece): at a fold (the sign flips) the piecewise model has no path through, and the step
// stays Newton's. Continuity junctions only (jump, touch: their residuals are not v_j). d: Newton's step in, the
// path's step out (the predictor stays -Z d: Z continuous).
void StateSolver::piecewise_step(const double* y, const double* g, double* J, double* Jr, int nu, const int* ix, int nr,
                          const bool* jfk, double* const* tv, double* d) const {
    const Solver& B = tier1_;
    const Evaluation& E = evals_[0];
    const double T = B.problem_->T;
    const int ny = B.n_ + num_state_arcs_;
    int kq[2 * MAXSA], kf[2 * MAXSA];
    uint16_t kS[2 * MAXSA];
    double ktm[2 * MAXSA], dir[2 * MAXSA], del[2 * MAXSA] = {}, sc = 0.0;
    int li[NY];
    for (int l = 0; l < B.m_; ++l) for (int r = 0; r < B.problem_->orders[l]; ++r) li[B.chain_offset_[l] + r] = l;
    for (int q = 0; q < num_state_arcs_; ++q) li[B.n_ + q] = state_arcs_[q].chain;
    for (int q = 0, k = 0; q < num_state_arcs_; ++q)
        for (int side = 0; side < 2; ++side) {
            if (side == 0 ? state_arcs_[q].from_start || terminal_touch(state_arcs_[q]) : state_arcs_[q].to_end || state_arcs_[q].touch_point) continue;
            kq[k] = q; kf[k] = -1;
            const double tj = side ? state_arcs_[q].t2 : state_arcs_[q].t1;
            int ab = -1;
            double bd = HUGE_VAL;
            for (int a = 0; a + 1 < E.narcs; ++a) if (fabs(E.tau[a] - tj) < bd) { bd = fabs(E.tau[a] - tj); ab = a; }
            if (!jfk[k] && !state_arcs_[q].touch_point && ab >= 0 && bd <= TEPS * T) {
                kf[k] = side ? ab + 1 : ab;
                double t0, t1;
                B.arc_span(E.tau, E.narcs, kf[k], &t0, &t1);
                ktm[k] = 0.5 * (t0 + t1);
                kS[k] = E.S[kf[k]];
            }
            ++k;
        }
    // the path point at offset del (theta) and its predicted y
    auto ypt = [&](const double* dl, double* yo) {
        for (int i = 0; i < ny; ++i) {
            double sz = 0.0;
            for (int k = 0; k < nu; ++k) sz += Z_[i * ZC + k] * dl[k];
            yo[i] = y[i] - sz;
        }
    };
    // the free-piece row functions of junction k with set Sx at the path point (dl): phi (absolute time), Pv, Vv
    auto rows = [&](int k, uint16_t Sx, const double* dl, double phi[2 * MAXM][4], bool* has, double Pv[MAXM][MAXM], double Vv[MAXM][4]) {
        double yp[NY], cp[MAXN], W[MAXM][4], sg[MAXM][4];
        ypt(dl, yp);
        poly_coeffs(yp, cp);
        w_on_piece(cp, yp, state_arcs_, num_state_arcs_, ktm[k], W, Sx >> 8);
        return kkt(Sx, W, Pv, Vv, phi, has, sg);
    };
    int sg0 = 0;
    for (int guard = 0; guard < 2 * MAXM * nu; ++guard) {   // termination guard only (each turn toggles one row)
        // Gaussian elimination with partial pivoting on the piece's reduced J: the direction, and det J's sign
        // (coherent orientation, Katzenelson's premise: a fold, where it flips, has no path through; Newton's step)
        double dr[2 * MAXSA];
        for (int a = 0; a < nr; ++a) {
            dr[a] = -g[ix[a]];
            for (int b = 0; b < nr; ++b) Jr[a * nr + b] = J[ix[a] * nu + ix[b]];
        }
        int sg = 1;
        for (int c = 0; c < nr && sg; ++c) {
            int pr = c;
            for (int r = c + 1; r < nr; ++r) if (fabs(Jr[r * nr + c]) > fabs(Jr[pr * nr + c])) pr = r;
            if (pr != c) {
                sg = -sg;
                for (int x = 0; x < nr; ++x) { const double t = Jr[c * nr + x]; Jr[c * nr + x] = Jr[pr * nr + x]; Jr[pr * nr + x] = t; }
                const double t = dr[c]; dr[c] = dr[pr]; dr[pr] = t;
            }
            const double pv = Jr[c * nr + c];
            if (pv == 0.0) sg = 0;
            else if (pv < 0.0) sg = -sg;
            for (int r = c + 1; r < nr && sg; ++r) {
                const double f = Jr[r * nr + c] / pv;
                for (int x = c; x < nr; ++x) Jr[r * nr + x] -= f * Jr[c * nr + x];
                dr[r] -= f * dr[c];
            }
        }
        if (!sg) break;
        if (guard == 0) sg0 = sg;
        else if (sg != sg0) return;
        for (int c = nr - 1; c >= 0; --c) {
            double t = dr[c];
            for (int x = c + 1; x < nr; ++x) t -= Jr[c * nr + x] * dr[x];
            dr[c] = t / Jr[c * nr + c];
        }
        for (int k = 0; k < nu; ++k) dir[k] = 0.0;
        for (int a = 0; a < nr; ++a) dir[ix[a]] = dr[a];
        const double L = 1.0 - sc;
        double sb = HUGE_VAL;
        int kb = -1, rb = -1;
        double e1[2 * MAXSA];
        for (int k = 0; k < nu; ++k) e1[k] = del[k] + dir[k];
        for (int k = 0; k < nu; ++k) {
            if (kf[k] < 0 || dir[k] == 0.0) continue;
            double ph0[2 * MAXM][4], ph1[2 * MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4];
            bool has[2 * MAXM];
            if (!rows(k, kS[k], del, ph0, has, Pv, Vv) || !rows(k, kS[k], e1, ph1, has, Pv, Vv)) continue;
            const double tj = *tv[k] + del[k];
            for (int r = 0; r < 2 * B.m_; ++r) {
                if (!has[r]) continue;
                double b0[4], b1[4], H[5] = {}, rt[8];
                taylor_shift(ph0[r], 4, tj, b0);
                taylor_shift(ph1[r], 4, tj, b1);
                if (!(b0[0] < -row_tol(poly_scale(b0, 4, T), B.R_))) continue;   // consistent at tj (zero: coincident)
                double rk = 1.0;
                for (int p = 0; p < 4; ++p) { H[p] += b0[p] * rk; H[p + 1] += (b1[p] - b0[p]) * rk; rk *= dir[k]; }
                if (poly_roots(H, 5, L, rt) && rt[0] < sb) { sb = rt[0]; kb = k; rb = r; }
            }
        }
        if (kb < 0) break;                               // the rest of the path stays in this piece
        for (int k = 0; k < nu; ++k) del[k] += sb * dir[k];
        sc += sb;
        const uint16_t Sn = (uint16_t)(kS[kb] ^ (1u << rb));
        double ph[2 * MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4];
        bool has[2 * MAXM];
        if (!valid_set(Sn, B.m_, B.bound_finite_) || !rows(kb, Sn, del, ph, has, Pv, Vv)) { sc -= sb; for (int k = 0; k < nu; ++k) del[k] -= sb * dir[k]; break; }
        kS[kb] = Sn;
        const int j = state_arcs_[kq[kb]].chain;
        const double tt = *tv[kb] + del[kb];
        const double gth = poly_deriv(Vv[j], tt);
        double gy[NY];                                   // dv_j/dy at the junction (as junction_residuals_from; with Qf, y = mu: Cf^T)
        for (int i = 0; i < ny; ++i) gy[i] = Pv[j][li[i]] * dw_dy(i, tt, ktm[kb]);
        if (B.has_terminal_cost_) B.cf_times(gy);
        for (int b = 0; b < nu; ++b) {
            double s2 = (b == kb) ? gth : 0.0;
            for (int i = 0; i < ny; ++i) s2 -= gy[i] * Z_[i * ZC + b];
            J[kb * nu + b] = s2;
        }
    }
    for (int k = 0; k < nu; ++k) d[k] = del[k] + (1.0 - sc) * dir[k];
}


bool StateSolver::junction_newton(double* y, int max_its, int* outer) {
    corner_fixed_ = false;
    const double T = tier1_.problem_->T;
    const int ny = tier1_.n_ + num_state_arcs_;
    junction_tol_ = 0.0;
    arc_event_[0] = -1;
    // a cycle proves non-convergence (as solve_junctions(): the iteration is a deterministic map of the junction times, y from
    // them by the inner solve; an iterate equal to an earlier one, each time to its accuracy uj, repeats from there):
    // measured, 179 of the 199 calls that ran to the cap were cycling (period 2-4 mostly, from iteration ~10). Brent's
    // detection, one saved iterate
    double cyt[2 * MAXSA];
    int cyn = -1, cypow = 1;
    for (int it = 0; it < 40; ++it) {                    // shortcut: 40 iterations is policy
        double* tv[2 * MAXSA];
        int nu = 0;
        for (int q = 0; q < num_state_arcs_; ++q) {
            if (!state_arcs_[q].from_start && !terminal_touch(state_arcs_[q])) tv[nu++] = &state_arcs_[q].t1;
            if (!state_arcs_[q].to_end && !state_arcs_[q].touch_point) tv[nu++] = &state_arcs_[q].t2;
        }
        double* const J = H_;
        double g[2 * MAXSA], d[2 * MAXSA], vs;
        int ng;
        bool jfk[2 * MAXSA] = {};
        if (!junction_residuals(y, g, &ng, &vs, J, nullptr, nullptr, jfk)) { strcpy(failure_text_, "junction not found in the walk"); return false; }
        if (ng != nu) { strcpy(failure_text_, "junction system not square"); return false; }
        double gn = 0.0;
        for (int i = 0; i < ng; ++i) gn = fmax(gn, fabs(g[i]));
        if (gn <= ROWTOL * vs) { junction_tol_ = ROWTOL * vs; return true; }
        {
            bool cyc = cyn == nu;
            for (int k = 0; k < nu && cyc; ++k)
                cyc = fabs(*tv[k] - cyt[k]) <= time_accuracy(T, ROWTOL * vs, J[k * nu + k]);
            if (cyc) {
                if (gn <= BOXTOL * vs) { junction_tol_ = BOXTOL * vs; return true; }
                strcpy(failure_text_, "junction Newton cycles");
                return false;
            }
            if (it + 1 == cypow) { cypow *= 2; cyn = nu; for (int k = 0; k < nu; ++k) cyt[k] = *tv[k]; }
        }
        ++*outer;
        // a junction whose equation holds identically (its row moves its residual by less than the residual's accuracy
        // ROWTOL vs over the whole horizon, and the residual is within it: v_j held there) has a free time: it is fixed and
        // its row and column leave the system (Newton on the N' informative junctions)
        int ix[2 * MAXSA], nr = 0;
        for (int k = 0; k < nu; ++k) {
            double rm = 0.0;
            for (int b = 0; b < nu; ++b) rm = fmax(rm, fabs(J[k * nu + b]));
            if (!(rm * T <= ROWTOL * vs && fabs(g[k]) <= ROWTOL * vs)) { ix[nr++] = k; continue; }
            // its equation holds identically, but a thrust key switches at the same instant: the time is that corner's
            // (its row's multiplier reaching 0), which this Newton has no equation for; noted (corner_fixed_) for run
            {
                const Evaluation& E = evals_[0];
                int ab = -1;
                double bd = HUGE_VAL;
                for (int a = 0; a + 1 < E.narcs; ++a) { const double dd = fabs(E.tau[a] - *tv[k]); if (dd < bd) { bd = dd; ab = a; } }
                if (ab >= 0 && bd <= TEPS * T && ((E.S[ab] ^ E.S[ab + 1]) & 0xFFu)) {
                    corner_fixed_ = true;                        // kept: the certificate judges; rejected, Euler-Poisson places it
                }
            }
        }
        double Jr[4 * MAXSA * MAXSA], dr[2 * MAXSA];
        for (int a = 0; a < nr; ++a) {
            dr[a] = -g[ix[a]];
            for (int b = 0; b < nr; ++b) Jr[a * nr + b] = J[ix[a] * nu + ix[b]];
        }
        if (!lu_solve(Jr, nr, nr, dr, 1, 1)) { strcpy(failure_text_, "singular junction Jacobian"); return false; }
        for (int k = 0; k < nu; ++k) d[k] = 0.0;
        for (int a = 0; a < nr; ++a) d[ix[a]] = dr[a];
        piecewise_step(y, g, J, Jr, nu, ix, nr, jfk, tv, d);   // J's rows change (its scratch: junction_residuals refills it)
        // the step keeps the arc order: one that reaches a boundary of it (an arc's length, an entry at 0, an exit at T,
        // two arcs of a chain meeting) is a structure question, handed on
        {
            double dd[MAXSA][2] = {}, amax = HUGE_VAL;
            for (int q = 0, k = 0; q < num_state_arcs_; ++q) {
                if (!state_arcs_[q].from_start && !terminal_touch(state_arcs_[q])) dd[q][0] = d[k++];
                if (!state_arcs_[q].to_end && !state_arcs_[q].touch_point) dd[q][1] = d[k++];
                if (state_arcs_[q].touch_point) dd[q][1] = dd[q][0];
            }
            int id[3] = {-1, -1, -1};                    // the limiting boundary: kind (0 entry at 0, 1 exit at T,
            auto lim = [&](double gap, double rate, int kd, int q, int o) {   // 2 arc length, 3 gap to arc o), arc q
                if (rate < 0.0 && gap / -rate < amax) { amax = gap / -rate; id[0] = kd; id[1] = q; id[2] = o; }
            };
            for (int q = 0; q < num_state_arcs_; ++q) {
                const StateArc& a = state_arcs_[q];
                if (!a.from_start && !terminal_touch(a)) lim(a.t1, dd[q][0], 0, q, -1);
                if (!a.to_end) lim(T - a.t2, -dd[q][1], 1, q, -1);
                if (!terminal_touch(a) && !a.touch_point) lim(a.t2 - a.t1, dd[q][1] - dd[q][0], 2, q, -1);
                for (int o = 0; o < num_state_arcs_; ++o)   // a gap closes only on one bound: the state cannot cross its range in no time
                    if (o != q && state_arcs_[o].chain == a.chain && state_arcs_[o].side == a.side && state_arcs_[o].t2 <= a.t1) lim(a.t1 - state_arcs_[o].t2, dd[q][0] - dd[o][1], 3, q, o);
            }
            if (amax >= 1.0) id[0] = -1;
            // a step that reaches a boundary of the arc order leaves the junction model's domain: the structure question
            // goes on from here (solve_junctions_saturated(): the Euler-Poisson solve from this iterate, else run_corrector() applies the event). Its
            // undamped steps cannot tell an overshoot from a real crossing (notes 2026-12-18: junction_newton vs euler_poisson)
            if (id[0] >= 0) {
                for (int k = 0; k < 3; ++k) arc_event_[k] = id[k];
                strcpy(failure_text_, "Newton: arc order event");
                return false;
            }
        }
        for (int i = 0; i < ny; ++i) {                   // first-order predictor dy = -Z dth (Z_ from junction_residuals)
            double sz = 0.0;
            for (int k = 0; k < nu; ++k) sz += Z_[i * ZC + k] * d[k];
            y[i] -= sz;
        }
        for (int k = 0; k < nu; ++k) *tv[k] += d[k];
        for (int q = 0; q < num_state_arcs_; ++q) {
            StateArc& a = state_arcs_[q];
            if (a.touch_point) a.t2 = a.t1;
            if (!a.from_start && !terminal_touch(a) && a.t1 <= TEPS * T) { strcpy(failure_text_, "Newton step: entry at 0"); return false; }
            if (!a.to_end && !a.touch_point && a.t2 >= T * (1 - TEPS)) { strcpy(failure_text_, "Newton step: exit at T"); return false; }
            if (!terminal_touch(a) && !a.touch_point && a.t2 - a.t1 <= TEPS * T) { collapsed_arc_ = q; strcpy(failure_text_, "Newton step: arc collapsed"); return false; }
            for (int o = 0; o < q; ++o)
                if (state_arcs_[o].chain == a.chain && a.t1 < state_arcs_[o].t2 && state_arcs_[o].t1 < a.t2) { strcpy(failure_text_, "Newton step overlapped arcs"); return false; }
        }
        if (!dual_newton(y, max_its)) return false;
    }
    strcpy(failure_text_, "junction Newton iteration cap");
    return false;
}

// Newton (exact Jacobian, junction_residuals) on the free junction times: dJ/dt = 0 at each (see junction_residuals).
// false with collapsed_arc_ = q: arc q collapsed (t2 <= t1).
// solve_junctions(): the end of each junction's linearisation piece in the iterate's walk (evals_[0], y0), as step limits klo / khi
// (see there). Its own frame (noinline): the KKT arrays are not on the stack while solve_junctions() calls junction_residuals
__attribute__((noinline)) void StateSolver::step_limits(const double* y0, const double* tau0, const double* d, const double* uj,
                                                  const int* kq, const int* ks, int nu, double* klo, double* khi) const {
    const double T = tier1_.problem_->T;
    const Evaluation& e0 = evals_[0];
    double c0[MAXN];
    poly_coeffs(y0, c0);
    auto prj = [&](int a, int j, double* r) {
        double t0, t1, Wc[MAXM][4], Pv[MAXM][MAXM], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4];
        bool has[2 * MAXM];
        tier1_.arc_span(e0.tau, e0.narcs, a, &t0, &t1);
        w_on_piece(c0, y0, state_arcs_, num_state_arcs_, 0.5 * (t0 + t1), Wc, e0.S[a] >> 8);
        if (!kkt(e0.S[a], Wc, Pv, Vv, phi, has, sig)) return false;
        for (int l = 0; l < tier1_.m_; ++l) r[l] = Pv[j][l];
        return true;
    };
    auto kink = [&](int a, int j) {              // Pv[j] differs between pieces a and a + 1
        double r0[MAXM], r1[MAXM], df = 0.0, rj = 0.0;
        if (!prj(a, j, r0) || !prj(a + 1, j, r1)) return false;
        for (int l = 0; l < tier1_.m_; ++l) {
            double r = 0.0;
            for (int kk = 0; kk < tier1_.m_; ++kk) r += fabs(tier1_.Lci_[kk][j] * tier1_.Lci_[kk][l]);
            df = fmax(df, fabs(r0[l] - r1[l])); rj = fmax(rj, r);
        }
        return df > 64 * EPS * rj;
    };
    for (int k = 0; k < nu; ++k) {
        klo[k] = -HUGE_VAL; khi[k] = HUGE_VAL;
        const StateArc& a = state_arcs_[kq[k]];
        const int j = a.chain;
        int ab = -1;
        double bd = HUGE_VAL;
        for (int b = 0; b + 1 < e0.narcs; ++b) if (fabs(e0.tau[b] - tau0[k]) < bd) { bd = fabs(e0.tau[b] - tau0[k]); ab = b; }
        if (ab < 0 || bd > TEPS * T) continue;
        const bool left = a.touch_point || ks[k] == 0, right = a.touch_point || ks[k] == 1;   // the free side(s)
        if (left && d[k] < 0.0 && ab >= 1 && e0.tau[ab - 1] < tau0[k] - uj[k] && kink(ab - 1, j))
            klo[k] = e0.tau[ab - 1] - tau0[k] - 2 * uj[k];
        if (right && d[k] > 0.0 && ab + 2 < e0.narcs && e0.tau[ab + 1] > tau0[k] + uj[k] && kink(ab + 1, j))
            khi[k] = e0.tau[ab + 1] - tau0[k] + 2 * uj[k];
    }
}

bool StateSolver::solve_junctions(double* y, int max_its, int* outer) {
    FLATMPC_PROF_SCOPE(S_SOLVE_JUNCTIONS);
    const double T = tier1_.problem_->T;
    const int ny = tier1_.n_ + num_state_arcs_;
    junction_tol_ = 0.0;
    bool onw[2 * MAXSA] = {};                            // junction saturated onto a wall by the last accepted step
    int nprev = -1;
    // a cycle: the iteration is a deterministic map of (junction times, wall flags), y following from the times by the
    // inner solve, so an iterate equal to an earlier one (each time to its own accuracy uj) repeats from there and reaches
    // no root: a proof of non-convergence, no threshold of its own. Brent's detection: one saved iterate, renewed at
    // powers of two (finds any cycle within twice its start plus its period)
    double cyt[2 * MAXSA];
    bool cyw[2 * MAXSA];
    int cyn = -1, cypow = 1;
    double nuo = -1.0;                                   // the last Newton correction, in its times' accuracies
    for (int it = 0; it < 40; ++it) {                    // shortcut: 40 iterations is policy, not derived
        double* tv[2 * MAXSA];
        int nu = 0, kq[2 * MAXSA], ks[2 * MAXSA];        // unknown k: arc kq, entry (ks 0) / exit (1)
        for (int q = 0; q < num_state_arcs_; ++q) {
            if (!state_arcs_[q].from_start && !terminal_touch(state_arcs_[q])) { kq[nu] = q; ks[nu] = 0; tv[nu++] = &state_arcs_[q].t1; }
            if (!state_arcs_[q].to_end && !state_arcs_[q].touch_point) { kq[nu] = q; ks[nu] = 1; tv[nu++] = &state_arcs_[q].t2; }
        }
        double* const J = H_;                            // J and N in H_ (dead until the next inner solve)
        double* const N = H_ + 4 * MAXSA * MAXSA;
        double g[2 * MAXSA], vs, y0[NY], tau0[2 * MAXSA], d[2 * MAXSA];
        int ng;
        bool jf0[2 * MAXSA], jft[2 * MAXSA];               // per junction: the jump form (else continuity)
        if (!junction_residuals(y, g, &ng, &vs, J, nullptr, nullptr, jf0)) { strcpy(failure_text_, "junction not found in the walk"); return false; }
        double gn = 0.0;
        for (int i = 0; i < ng; ++i) gn = fmax(gn, fabs(g[i]));
        if (gn <= ROWTOL * vs) { junction_tol_ = ROWTOL * vs; return true; }   // v is known to the inner solve's ROWTOL (relative)
        ++*outer;
        for (int i = 0; i < ny; ++i) y0[i] = y[i];
        for (int k = 0; k < nu; ++k) tau0[k] = *tv[k];
        if (!least_squares(J, g, ng, nu, ROWTOL * vs, T, N, d)) { strcpy(failure_text_, "singular junction Jacobian"); return false; }
        // Hard walls, read after the step: Newton does not change the structure. A junction's residual is one polynomial
        // model only inside its piece, so a junction that the step took past an event (a thrust switch or another
        // junction) of the trial's walk is saturated onto it, and the plan is evaluated again there (the events move with
        // the step: walls from the walk before it are stale). A junction on an event is within its own accuracy uj of it,
        // so the next iteration linearises from there.
        double uj[2 * MAXSA], Zc[NY][2 * MAXSA], dt[2 * MAXSA];
        // tj is known to its root's accuracy, ROWTOL vs over the residual's slope (as the walk's event times): an event
        // within it is the junction's own (a thrust switch it causes moves with it)
        for (int k = 0; k < nu; ++k) uj[k] = k < ng ? time_accuracy(T, ROWTOL * vs, J[k * nu + k]) : TEPS * T;
        if (nu != nprev) for (int k = 0; k < nu; ++k) onw[k] = false;   // other unknowns: no wall carried over
        bool cyc = cyn == nu;
        for (int k = 0; k < nu && cyc; ++k) cyc = fabs(tau0[k] - cyt[k]) <= uj[k] && cyw[k] == onw[k];
        if (cyc) {                                       // as a stall: this iterate is a solved plan, its residual not zero
            if (gn <= BOXTOL * vs) { junction_tol_ = BOXTOL * vs; return true; }
            collapsed_arc_ = -2;
            strcpy(failure_text_, "junction Newton cycles");
            return false;
        }
        if (it + 1 == cypow) { cypow *= 2; cyn = nu; for (int k = 0; k < nu; ++k) { cyt[k] = tau0[k]; cyw[k] = onw[k]; } }
        // contraction (Newton-Kantorovich): the corrections of a convergent Newton iteration shrink; one no smaller than the
        // last, both measured in the times' own accuracies uj (affine invariant in time), means the iteration does not
        // contract here: ends as a stall. The theory's boundary theta = 1 as it stands (no target). Not a proof: Newton far
        // from a root can grow and still converge (2-5 % of the converging calls; the corrector then tries elsewhere)
        double nuk = 0.0;
        for (int k = 0; k < nu; ++k) nuk = fmax(nuk, fabs(d[k]) / uj[k]);
        if (nuo > 0.0 && nu == nprev && !(nuk < nuo)) {
            if (gn <= BOXTOL * vs) { junction_tol_ = BOXTOL * vs; return true; }
            collapsed_arc_ = -2;
            strcpy(failure_text_, "junction Newton not contracting");
            return false;
        }
        nuo = nuk;
        nprev = nu;
        bool satk[2 * MAXSA];
        for (int i = 0; i < ny; ++i) for (int k = 0; k < nu; ++k) Zc[i][k] = Z_[i * ZC + k];   // Z_ is overwritten by inner
        bool acc = false, fix2s[MAXSA];
        for (int q = 0; q < num_state_arcs_; ++q) fix2s[q] = state_arcs_[q].to_end;
        // halving ends when no junction moves beyond its own accuracy uj (a shorter step is no step); at least 8
        // halvings. A collapse is declared at 8 halvings (a step that 1/256 of Newton's still collapses: the arc goes,
        // else the steps crawl geometrically towards it). shortcut: both 1/256 are policy (as the continuation's hmin)
        // the end of each junction's linearisation piece (the iterate's walk): J holds on the free-side piece the residual
        // was taken on; where that piece's far end reaches the junction, g_k keeps its value but its slope jumps if the
        // projector row Pv[j] changes there (beyond Pv's rounding, held_by_box's). Such an end is no event of the trial's walk
        // (past it the piece is gone), so the step stops just past it (2 uj: the next linearisation is on the new piece)
        double klo[2 * MAXSA], khi[2 * MAXSA];
        step_limits(y0, tau0, d, uj, kq, ks, nu, klo, khi);
        double afl = 1.0 / 256;
        for (int k = 0; k < nu; ++k) if (d[k] != 0.0) afl = fmin(afl, uj[k] / fabs(d[k]));
        for (double al = 1.0; al >= afl; al *= 0.5) {
            for (int k = 0; k < nu; ++k) dt[k] = al * d[k];
            bool bad = false, ok = true;
            for (int k = 0; k < nu; ++k) {
                satk[k] = dt[k] < klo[k] || dt[k] > khi[k];
                dt[k] = fmin(fmax(dt[k], klo[k]), khi[k]);
            }
            double gt[2 * MAXSA], vt;
            int nt = 0;
            // shortcut: 4 saturation passes is policy (each re-reads the walls the saturated plan's walk shows)
            for (int pass = 0; pass < 4; ++pass) {
                for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q].to_end = fix2s[q];
                for (int k = 0; k < nu; ++k) *tv[k] = tau0[k] + dt[k];
                for (int q = 0; q < num_state_arcs_; ++q) if (state_arcs_[q].touch_point) state_arcs_[q].t2 = state_arcs_[q].t1;
                for (int q = 0; q < num_state_arcs_; ++q) {
                    StateArc& s = state_arcs_[q];
                    if (!s.to_end && s.t2 >= T * (1 - TEPS)) { s.t2 = T; s.to_end = true; }
                    if (s.to_end && !s.from_start && s.t1 >= T * (1 - TEPS)) s.t1 = T;   // entry at T: terminal touch
                    if (!s.from_start && s.t1 <= TEPS * T) bad = true;
                    for (int o = 0; o < q; ++o)
                        if (state_arcs_[o].chain == s.chain && s.t1 < state_arcs_[o].t2 && state_arcs_[o].t1 < s.t2) bad = true;
                    if (!terminal_touch(s) && !s.touch_point && s.t2 - s.t1 <= TEPS * T) {   // collapse only if no shorter step avoids it
                        if (al <= 1.0 / 256) { collapsed_arc_ = q; return false; }
                        bad = true;
                    }
                }
                if (bad) break;
                for (int i = 0; i < ny; ++i) {           // first-order predictor dy = -Z dth
                    double s = 0.0;
                    for (int k = 0; k < nu; ++k) s += Zc[i][k] * dt[k];
                    y[i] = y0[i] - s;
                }
                if (!dual_newton(y, max_its) || !junction_residuals(y, gt, &nt, &vt, nullptr, nullptr, nullptr, jft)) { ok = false; break; }
                // walls of the trial's walk: the event nearest the junction's start between it and its new time (both
                // ends' own bands excluded)
                const Evaluation& e1 = evals_[0];
                bool sat = false;
                double cy[MAXN];
                poly_coeffs(y, cy);
                // a wall is an event that changes the junction's residual form: where the box starts / stops holding the
                // junction's v_j at a nonzero value (beyond v's accuracy ROWTOL vs: there v jumps, junction_residuals' jump junction).
                // Other events keep the form, v_j C0 there: another chain's junction, a hold at 0 (clamped onto its edge,
                // the residual is identically 0 there: a false root)
                auto wall = [&](int a, int j) {
                    const double ta = e1.tau[a], tl = ROWTOL * vs;
                    return holds_nonzero(e1, a, j, cy, y, ta, tl) != holds_nonzero(e1, a + 1, j, cy, y, ta, tl);
                };
                for (int k = 0; k < nu; ++k) {
                    if (dt[k] == 0.0) continue;
                    const double sg = dt[k] > 0.0 ? 1.0 : -1.0, t0k = tau0[k], t1k = tau0[k] + dt[k];
                    double w = t1k;
                    for (int a = 0; a + 1 < e1.narcs; ++a) {
                        const double ta = e1.tau[a];
                        if (sg * (ta - t0k) > uj[k] && sg * (t1k - ta) > uj[k] && sg * (ta - w) < 0.0 &&
                            wall(a, state_arcs_[kq[k]].chain)) w = ta;
                    }
                    if (w != t1k) { dt[k] = w - t0k; sat = satk[k] = true; }
                    // the residual's form flipped at the junction itself (its free side's hold at a nonzero value began /
                    // ended there: no event between to clamp onto): a wall without an event time, approached by halving
                    else if (nt == ng && jft[k] != jf0[k] && fabs(dt[k]) > uj[k]) { dt[k] *= 0.5; sat = satk[k] = true; }
                }
                if (!sat) break;
            }
            if (bad) continue;
            if (!ok) continue;                           // the trial's inner solve failed: a shorter step
            double tn = 0.0, t2 = 0.0, g2 = 0.0;
            for (int i = 0; i < nt; ++i) { tn = fmax(tn, fabs(gt[i])); t2 += gt[i] * gt[i]; }
            for (int i = 0; i < ng; ++i) g2 += g[i] * g[i];
            // a step that loses a junction (an exit riding to T) changes the structure: only when |g| still falls (else
            // Newton, not the homotopy, picked the structure: r03_T left its root that way).
            // the max-norm can't tell (its component held to the residual's accuracy ROWTOL vs, the stop: e.g. v_j at a
            // thrust bound on a saturated stretch): |g|_2 falls. (A lost junction is a collapse event.)
            // a junction leaving the wall it was saturated onto changes the structure: the residuals either side are
            // different models (discontinuous across the swap), not compared; the next iteration is the new one's Newton
            bool leave = false;
            for (int k = 0; k < nu; ++k) leave |= onw[k] && fabs(dt[k]) > uj[k];
            // below 8 halvings the search looks for a root behind a kink of the residual (Newton's step far beyond it):
            // such a step must lower |g| at least as the linear model promises at the 8th halving, (1 - 1/256) |g|; else
            // a stall at a nonzero minimum of |g| crawls on rounding-size decreases
            if (al < 1.0 / 256 && !(tn <= (1.0 - 1.0 / 256) * gn)) continue;
            if (leave || tn < gn || (nt == ng && tn <= gn + ROWTOL * vs && t2 < g2)) {
                acc = true;
                for (int k = 0; k < nu; ++k) onw[k] = satk[k];
                for (int q = 0; q < num_state_arcs_; ++q) if (state_arcs_[q].touch_point && terminal_touch(state_arcs_[q])) state_arcs_[q].touch_point = false;   // a touch saturated at T: terminal
                break;
            }
        }
        if (!acc) {                                     // back to the last iterate, so the plan left behind is its plan
            for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q].to_end = fix2s[q];
            for (int k = 0; k < nu; ++k) *tv[k] = tau0[k];
            for (int q = 0; q < num_state_arcs_; ++q) if (state_arcs_[q].touch_point) state_arcs_[q].t2 = state_arcs_[q].t1;
            for (int i = 0; i < ny; ++i) y[i] = y0[i];
            // no step lowers |g|: its rounding floor (inner y at its floor, amplified); accept if small
            const bool ok = dual_newton(y, max_its);
            if (ok && gn <= BOXTOL * vs) { junction_tol_ = BOXTOL * vs; return true; }   // the box acceptance, in input units as v
            if (ok) collapsed_arc_ = -2;                 // a solved plan, its junction residual not zero
            strcpy(failure_text_, "junction Newton stalled");
            return false;
        }
    }
    {   // the cap is policy: a plan within the box acceptance is taken as a stall's is (a junction whose column is at the
        // least_squares damping converges linearly towards a residual already far inside it)
        double g[2 * MAXSA], vs, gn = 0.0;
        int ng;
        if (junction_residuals(y, g, &ng, &vs)) {
            for (int i = 0; i < ng; ++i) gn = fmax(gn, fabs(g[i]));
            if (gn <= BOXTOL * vs) { junction_tol_ = BOXTOL * vs; return true; }
        }
    }
    strcpy(failure_text_, "junction Newton iteration cap");
    return false;
}

// Worst violation s*(D_top_j - b) on the non-pinned arcs of evals_[0] (exact: endpoints and the roots
// of v_j). With tw >= 0: the crossings of the bound around tw (entry ta, exit tb).
double StateSolver::worst_violation(const double* c, const double* y, int j, int side, double tw, double* twout,
                         double* ta, double* tb) const {
    FLATMPC_PROF_SCOPE(S_WORST_VIOLATION);
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const double T = B.problem_->T, b = bound_now(j, side);
    double top = B.x0_[B.chain_offset_[j] + B.problem_->orders[j] - 1], worst = -HUGE_VAL, V[MAXM][4];
    *ta = 0.0; *tb = T;
    dip_starts_at_exit_ = dip_ends_at_entry_ = false;
    bool pend = tw >= 0.0, prevpin = false;
    int tbp = -2;                                        // the piece whose last monotone part ended the violation
    // dip_: the run of f > 0 through tw has a local minimum below a peak on each side by more than the box acceptance
    // (shallower, the two are one violation to it). The current run: start r0, peak pk, deepest such minimum cand
    const double dtol = top_state_tol(j, b);
    double r0 = -1.0, pk = -HUGE_VAL, cand = HUGE_VAL;
    bool fd = false;
    dip_ = false;
    auto runend = [&](double t) {
        dip_ |= fd && r0 >= 0.0 && r0 <= tw && t >= tw;
        r0 = -1.0; pk = -HUGE_VAL; cand = HUGE_VAL; fd = false;
    };
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1, av[4], fp[5], red[4], pts[6];
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        const double L = t1 - t0;
        if (!(L > 0)) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        taylor_shift(V[j], 4, t0, av);
        fp[0] = side * (top - b);
        for (int p = 0; p < 4; ++p) fp[p + 1] = side * av[p] / (p + 1);
        const double topn = side * poly_eval(fp, 5, L) + b;   // top(t1)
        double dfp[4];                                // fp' (monotone between the crossings of av)
        for (int p = 0; p < 4; ++p) dfp[p] = (p + 1) * fp[p + 1];
        if (e.S[a] & (1u << (8 + j))) {                  // pinned: on the bound, so it bounds a violation next to it
            if (t1 <= tw) { *ta = t1; dip_starts_at_exit_ = true; }
            else if (pend && t0 >= tw) { *tb = t0; pend = false; dip_ends_at_entry_ = true; }
            else if (tbp == a - 1) dip_ends_at_entry_ = true;          // the violation ran up to this arc's entry
            prevpin = true;
            runend(t0);
            top = topn;
            continue;
        }
        int np = 0, k;
        pts[np++] = 0.0;
        // av = shift(V_j, t0): its terms sum to poly_scale(V_j, t1) (>= poly_scale(av, L)), in v units; v known to ROWTOL of them
        const double tol = ROWTOL * poly_scale(V[j], 4, t1);
        const int rl = strip_root(av, 4, L, tol, red, &k);
        if (rl > 0) {
            Cross cr;
            crossings(red, rl, k, L, tol, cr);
            for (int i = 0; i < cr.n; ++i) if (cr.root[i] > 0 && cr.root[i] < L) pts[np++] = cr.root[i];
        }
        pts[np++] = L;
        double fprev = poly_eval(fp, 5, 0.0);
        for (int i = 0; i < np; ++i) {
            const double f = poly_eval(fp, 5, pts[i]);
            if (f <= 0) runend(t0 + pts[i]);
            else {
                if (r0 < 0.0) r0 = t0 + pts[i];
                fd |= f - cand > dtol;
                pk = fmax(pk, f);
                if (pk - f > dtol) cand = fmin(cand, f);
            }
            if (f > worst) { worst = f; *twout = t0 + pts[i]; }
            if (i > 0 && (fprev > 0) != (f > 0)) {           // monotone piece: one crossing
                const double x = t0 + poly_zero(fp, dfp, 5, pts[i - 1], pts[i]);
                if (f > 0 && x <= tw) { *ta = x; dip_starts_at_exit_ = prevpin && i == 1; }   // the first monotone part after an arc: its exit
                // the last monotone piece to T staying within TOL_X of the bound: the state is on it up to T
                if (f <= 0 && pend && x >= tw) { *tb = (a + 1 == e.narcs && i + 1 == np && f >= -top_state_tol(j, b)) ? T : x; pend = false; if (i + 1 == np) tbp = a; }
            }
            fprev = f;
        }
        prevpin = false;
        top = topn;
    }
    runend(T);
    return worst;
}

// The exit atom side * sigma_j(t2-) is v's junction defect mapped through stationarity (R v = w - sigma_j e_j - ...): at a
// regular exit it is zero, and v_j(t2+) is known only to the stop solve_junctions() accepted (junction_tol_, v units). Its gradient
// d sigma_j / d v is row j of R, so the atom is resolved to junction_tol_ sum_l |R_jl| (w units) and no better.
double StateSolver::exit_tol(int j) const {
    const Solver& B = tier1_;
    double r = 0.0;
    for (int l = 0; l < B.m_; ++l) r += B.r_is_identity_ ? (l == j) : fabs(0.5 * (B.problem_->R[j][l] + B.problem_->R[l][j]));   // R's symmetric part
    return junction_tol_ * r;
}

// Upper bound of a polynomial a (len <= 8) on [0, L], L > 0 (*lb: lower bound), padded so that the computed Horner value
// poly_eval(a, len, s) at any s in [0, L] is within [*lb, ub]: Horner's error (Higham 5.3) and this sum's are each below
// 8 EPS sum |a_i| L^i for len <= 8, the pad is 32 EPS (twice that).
static double poly_bound(const double* a, int len, double L, double* lb) {
    double ub = a[0], lo = a[0], A = fabs(a[0]), lp = 1.0;
    for (int i = 1; i < len; ++i) { lp *= L; ub += fmax(0.0, a[i]) * lp; lo += fmin(0.0, a[i]) * lp; A += fabs(a[i]) * lp; }
    *lb = lo - 32 * EPS * A;
    return ub + 32 * EPS * A;
}

// scan(-1) of every bound at once (pk[2 j + (side > 0)], where: tk) with one kkt per arc: the same values where s (D_top_j - b)
// > 0, else a value <= 0 (an arc whose padded bound poly_bound shows f <= 0 is not searched). hi: also the exact
// extrema of the states of relative degree > 1 (only verified): high_order_violation_, high_order_state_; likewise skipped where poly_bound shows them
// inside their box.
void StateSolver::bound_peaks(const double* c, const double* y, double* pk, double* tk, bool hi) const {
    FLATMPC_PROF_SCOPE(S_WORST_VIOLATION);
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    double top[2 * MAXM], x[MAXN], V[MAXM][4], av[4];
    for (int i = 0; i < 2 * B.m_; ++i) { pk[i] = -HUGE_VAL; top[i] = B.x0_[B.chain_offset_[i / 2] + B.problem_->orders[i / 2] - 1]; }
    for (int i = 0; i < B.n_; ++i) x[i] = B.x0_[i];
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1;
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        const double L = t1 - t0;
        if (!(L > 0) && !hi) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        for (int j = 0; j < B.m_; ++j) {
            taylor_shift(V[j], 4, t0, av);
            for (int side = -1; side <= 1 && L > 0; side += 2) {   // scan's extremum
                const int i = 2 * j + (side > 0);
                const double b = bound_now(j, side);
                if (!isfinite(b)) continue;
                double fp[5], red[4], pts[6], lb;
                fp[0] = side * (top[i] - b);
                for (int p = 0; p < 4; ++p) fp[p + 1] = side * av[p] / (p + 1);
                const double topn = side * poly_eval(fp, 5, L) + b;
                if ((e.S[a] & (1u << (8 + j))) || poly_bound(fp, 5, L, &lb) <= 0.0) { top[i] = topn; continue; }
                int np = 0, k;
                pts[np++] = 0.0;
                const double tol = ROWTOL * poly_scale(V[j], 4, t1);   // as scan: the rounding scale of av = shift(V_j, t0)
                const int rl = strip_root(av, 4, L, tol, red, &k);
                if (rl > 0) {
                    Cross cr;
                    crossings(red, rl, k, L, tol, cr);
                    for (int r = 0; r < cr.n; ++r) if (cr.root[r] > 0 && cr.root[r] < L) pts[np++] = cr.root[r];
                }
                pts[np++] = L;
                for (int r = 0; r < np; ++r) {
                    const double f = poly_eval(fp, 5, pts[r]);
                    if (f > pk[i]) { pk[i] = f; tk[i] = t0 + pts[r]; }
                }
                top[i] = topn;
            }
            if (!hi) continue;
            // states of relative degree > 1 are not enforced, only verified (exact extrema per arc)
            const int k = B.problem_->orders[j], o = B.chain_offset_[j];
            const double h = L;
            double sn[MAXK];
            for (int rr = 0; rr < k; ++rr) {
                double P[8] = {0, 0, 0, 0, 0, 0, 0, 0};     // s_rr(t0 + h) as a polynomial in h
                const int mm = k - 1 - rr;
                for (int l = rr; l < k; ++l) P[l - rr] += x[o + l] / factorial(l - rr);
                for (int i = 0; i < 4; ++i) P[mm + i + 1] += av[i] * factorial(i) / factorial(mm + i + 1);
                sn[rr] = poly_eval(P, 8, h);
                if (rr == k - 1 || !(h > 0) || (!isfinite(state_lo_[o + rr]) && !isfinite(state_hi_[o + rr]))) continue;
                const double bm = fmax(isfinite(state_lo_[o + rr]) ? fabs(state_lo_[o + rr]) : 0.0, isfinite(state_hi_[o + rr]) ? fabs(state_hi_[o + rr]) : 0.0);
                double lo;
                const double up = poly_bound(P, 8, h, &lo);
                const double xs = fmax(bm, state_scale(o + rr));
                if (fmax(up - state_hi_[o + rr], state_lo_[o + rr] - lo) / xs <= TOL_X) continue;   // inside: vv <= TOL_X
                double d[8], rt[8];
                for (int i = 1; i < 8; ++i) d[i - 1] = i * P[i];
                const int nr = poly_roots(d, 7, h, rt);
                double mx = fmax(P[0], sn[rr]), mn = fmin(P[0], sn[rr]);
                for (int i = 0; i < nr; ++i) { const double f = poly_eval(P, 8, rt[i]); mx = fmax(mx, f); mn = fmin(mn, f); }
                const double vv = fmax(mx - state_hi_[o + rr], state_lo_[o + rr] - mn) / xs;
                if (vv > TOL_X && vv > high_order_violation_) { high_order_violation_ = vv; high_order_state_ = o + rr; }
            }
            for (int rr = 0; rr < k; ++rr) x[o + rr] = sn[rr];
        }
    }
}

double StateSolver::check_plan(const double* y, int* wc, int* ws, double* ta, double* tb, double* twout,
                          double* psign, double* ppmp, int* sq, double* st) const {
    FLATMPC_PROF_SCOPE(S_CHECK_PLAN);
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const double T = B.problem_->T;
    double c[MAXN], worst = 0.0, tw = 0.0, xx;
    poly_coeffs(y, c);
    *wc = -1;
    high_order_violation_ = 0.0;
    high_order_state_ = -1;
    wrong_sign_release_ = -1;
    for (int q = 0; q < MAXSA; ++q) exit_estimate_[q] = -1.0;
    double pk[2 * MAXM], tk[2 * MAXM];
    bound_peaks(c, y, pk, tk, true);
    for (int j = 0; j < B.m_; ++j)
        for (int side = -1; side <= 1; side += 2) {
            const double b = bound_now(j, side);
            if (!isfinite(b)) continue;
            const double v = pk[2 * j + (side > 0)] / fmax(fabs(b), state_scale(B.chain_offset_[j] + B.problem_->orders[j] - 1));
            if (v > worst) { worst = v; *wc = j; *ws = side; tw = tk[2 * j + (side > 0)]; }
        }
    if (*wc >= 0) worst_violation(c, y, *wc, *ws, tw, &xx, ta, tb);
    *twout = tw;
    // eta = -side * sig' >= 0 on boundary arcs; thrust rows feasible with mu >= 0 (Solver::verify).
    // Pinned pieces whose active rows are dependent (multipliers not unique): their multiplier signs go to psd / ppd /
    // reld, and multipliers_valid tests the whole multiplier set instead
    double ps = 0.0, pp = 0.0, psd = 0.0, ppd = 0.0;
    exit_sign_bad_ = exit_sign_bad_dependent_ = false;
    bad_dependent_pieces_ = 0;
    bad_exit_arc_ = -1;
    int nneg = 0, negq[4 * MAXARC_E];                    // where eta < 0 around the worst point (its piece)
    double neg[4 * MAXARC_E][2];
    struct Worst { double v, t; int q; double g0, g1; } wps = {0.0, 0.0, -1, 0.0, 0.0}, wpd = wps;   // where eta < 0 is worst (the cut); g0, g1: eta < 0 around it on its piece
    auto up = [](Worst& w, const Worst& o) { if (o.v > w.v) w = o; };
    uint32_t dall = 0, dbad = 0;                         // dependent pinned pieces; those whose computed signs fail
    uint16_t tchs[MAXARC_E];                             // per dependent piece: its touching rows
    int reld = -1;
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1, Wc[MAXM][4], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4], bb[4], d[3], cr[2];
        bool has[2 * MAXM];
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        const double L = t1 - t0, tm = 0.5 * (t0 + t1);
        if (!(L > 0)) continue;
        w_on_piece(c, y, state_arcs_, num_state_arcs_, tm, Wc, e.S[a] >> 8);   // thrust rows: without the pinned w (exact, less rounding)
        if (!kkt(e.S[a], Wc, nullptr, Vv, phi, has, sig)) { pp = HUGE_VAL; continue; }
        double ppa = 0.0;                                // the multipliers of S (gaps of the other rows go to pp)
        uint16_t tch = 0;                                // rows outside S at their bound on the whole piece
        for (int key = 0; key < 2 * B.m_; ++key) {
            if (!has[key]) continue;
            taylor_shift(phi[key], 4, t0, bb);
            if (a && ((e.S[a] ^ e.S[a - 1]) >> key & 1u)) bb[0] = fmin(bb[0], 0.0);   // row of the event at t0: zero there
            double& pk = (e.S[a] >> key & 1u) ? ppa : pp;
            pk = fmax(pk, fmax(bb[0], poly_eval(bb, 4, L)));
            for (int i = 1; i < 4; ++i) d[i - 1] = i * bb[i];
            const int nc = quadratic_roots(d, 3, cr);
            for (int i = 0; i < nc; ++i) if (cr[i] > 0.0 && cr[i] < L) pk = fmax(pk, poly_eval(bb, 4, cr[i]));
            if (!(e.S[a] >> key & 1u) && poly_scale(bb, 4, L) <= BOXTOL * tier1_.R_) tch |= (uint16_t)(1u << key);
        }
        // rank check: S plus the touching rows independent = unique multipliers (the common case: no LP)
        const bool dp = (e.S[a] >> 8) && tch && !kkt((uint16_t)(e.S[a] | tch), Wc, nullptr, Vv, phi, has, sig);
        if (!dp) pp = fmax(pp, ppa);
        if (e.S[a] >> 8) {                               // pin multipliers need the whole w
            w_on_piece(c, y, state_arcs_, num_state_arcs_, tm, Wc);
            kkt(e.S[a], Wc, nullptr, Vv, phi, has, sig);
        }
        double pz = 0.0;                                 // dp: this piece's sign test and release
        Worst wpz = {0.0, 0.0, -1, 0.0, 0.0};
        int rq = -1;
        for (int q = 0; q < num_state_arcs_; ++q) {
            const int j = state_arcs_[q].chain;
            if (!(e.S[a] & (1u << (8 + j))) || !(state_arcs_[q].t1 <= tm && tm < state_arcs_[q].t2)) continue;
            taylor_shift(sig[j], 4, t0, bb);
            const double nrm = (w_scale(c, y, j) + fmax(fabs(bb[0]), fabs(poly_eval(bb, 4, L)))) / T;
            const double dd[3] = {bb[1], 2 * bb[2], 3 * bb[3]};
            double mx = fmax(poly_eval(dd, 3, 0.0), poly_eval(dd, 3, L)), mn = fmin(poly_eval(dd, 3, 0.0), poly_eval(dd, 3, L));
            double tx = poly_eval(dd, 3, 0.0) >= poly_eval(dd, 3, L) ? 0.0 : L, tn = L - tx;
            if (dd[2] != 0.0) {
                const double xv = -dd[1] / (2 * dd[2]);
                if (xv > 0 && xv < L) {
                    if (poly_eval(dd, 3, xv) > mx) tx = xv;
                    if (poly_eval(dd, 3, xv) < mn) tn = xv;
                    mx = fmax(mx, poly_eval(dd, 3, xv)); mn = fmin(mn, poly_eval(dd, 3, xv));
                }
            }
            double& pq = dp ? pz : ps;
            const double pv = (state_arcs_[q].side > 0 ? mx : -mn) / nrm;
            pq = fmax(pq, pv);
            {                                            // where eta < 0 on this piece (side * dd > 0): its intervals
                real rr[4];
                double br[4] = {0.0};
                int nb = 1;
                const int nr = quadratic_roots(dd, 3, rr);
                for (int i = 0; i < nr; ++i) if (rr[i] > 0.0 && rr[i] < L) br[nb++] = rr[i];
                br[nb++] = L;
                for (int i = 1; i < nb; ++i) for (int k = i; k > 1 && br[k - 1] > br[k]; --k) { const double x = br[k]; br[k] = br[k - 1]; br[k - 1] = x; }
                for (int i = 0; i + 1 < nb; ++i)
                    if (state_arcs_[q].side * poly_eval(dd, 3, 0.5 * (br[i] + br[i + 1])) > 0.0 && nneg < 4 * MAXARC_E) {
                        negq[nneg] = q; neg[nneg][0] = t0 + br[i]; neg[nneg++][1] = t0 + br[i + 1];
                    }
            }
            up(dp ? wpz : wps, Worst{pv, t0 + (state_arcs_[q].side > 0 ? tx : tn), q, 0.0, 0.0});
            // arc riding to T: sigma_j(T) is the terminal atom of the multiplier, side * sigma_j(T) >= 0;
            // otherwise the arc must leave the bound before T
            if (state_arcs_[q].to_end && t1 >= T && state_arcs_[q].side * poly_eval(bb, 4, L) < -TOL_SIGN * nrm * T) (dp ? rq : wrong_sign_release_) = q;
            // an exit before T: side * sigma_j(t2-) is the exit atom (side * sigma = eta([t, T]), zero after the exit), >= 0.
            // Acted on at the target only (run): plans on the way pass through negative exit atoms
            if (!state_arcs_[q].to_end && t1 >= state_arcs_[q].t2 - TEPS * T && state_arcs_[q].side * poly_eval(bb, 4, L) < -fmax(TOL_SIGN * nrm * T, exit_tol(j)))
                { (dp ? exit_sign_bad_dependent_ : exit_sign_bad_) = true; if (dp) bad_dependent_pieces_ |= 1u << a; bad_exit_arc_ = q; }
            if (state_arcs_[q].side * bb[0] >= 0 && state_arcs_[q].side * poly_eval(bb, 4, L) < 0) {   // side * sigma falls through 0 here
                double rt[3];
                const int nr = poly_roots(bb, 4, L, rt);
                if (nr) exit_estimate_[q] = t0 + rt[nr - 1];
            }
        }
        if (dp) { dall |= 1u << a; tchs[a] = tch; }
        // a dependent piece whose computed multipliers fail: multipliers_valid looks for others
        if (dp && (pz > TOL_SIGN || ppa > BOXTOL * tier1_.R_ || rq >= 0)) {
            dbad |= 1u << a;
            psd = fmax(psd, pz); ppd = fmax(ppd, ppa);
            up(wpd, wpz);
            if (rq >= 0) reld = rq;
        } else if (dp) {
            ps = fmax(ps, pz); pp = fmax(pp, ppa);
            up(wps, wpz);
        }
    }
    if ((dbad || jump_junction_) && !multipliers_valid(c, y, dall, dbad, tchs)) {   // no valid multiplier set: the computed one decides
        ps = fmax(ps, psd);
        pp = fmax(pp, ppd);
        up(wps, wpd);
        if (reld >= 0) wrong_sign_release_ = reld;
        if (jump_junction_) ps = HUGE_VAL;
    }
    // terminal touch: its multiplier is the whole jump Delta, side * Delta <= 0 (as on every entry), to TOL_SIGN
    // relative as the terminal atom sigma_j(T) of an arc riding to T above
    for (int q = 0; q < num_state_arcs_; ++q)
        if (terminal_touch(state_arcs_[q]) && state_arcs_[q].side * y[B.n_ + q] > TOL_SIGN * (w_scale(c, y, state_arcs_[q].chain) + fabs(y[B.n_ + q]))) wrong_sign_release_ = q;
    // interior touch: its whole multiplier is the atom, -side Delta >= 0, to the entry atom's tolerance (v's junction
    // defect through R): a wrong sign releases it (death)
    for (int q = 0; q < num_state_arcs_; ++q)
        if (state_arcs_[q].touch_point && state_arcs_[q].side * y[B.n_ + q] > fmax(TOL_SIGN * (w_scale(c, y, state_arcs_[q].chain) + fabs(y[B.n_ + q])), exit_tol(state_arcs_[q].chain))) wrong_sign_release_ = q;
    // death: an arc's whole multiplier eta(arc) = -side Delta is unique (Delta is the inner dual), whatever sigma does on
    // dependent pieces; negative beyond the entry atom's tolerance, no multiplier exists with this arc (run drops it).
    // Only arcs with both junctions free: one riding to T leaves before T first (release, the terminal atom).
    // The most negative relative to its tolerance goes first.
    dying_arc_ = -1;
    for (int q = 0, wq = 0; q < num_state_arcs_; ++q) {
        if (terminal_touch(state_arcs_[q]) || state_arcs_[q].touch_point || state_arcs_[q].from_start || state_arcs_[q].to_end) continue;   // riding to T: the terminal atom releases it
        const double D = y[B.n_ + q], tl = fmax(TOL_SIGN * (w_scale(c, y, state_arcs_[q].chain) + fabs(D)), exit_tol(state_arcs_[q].chain));
        const double v = state_arcs_[q].side * D / tl;
        if (v > 1.0 && (dying_arc_ < 0 || v > wq)) { dying_arc_ = q; wq = (int)fmin(v, 1e9); }
    }
    dependent_pieces_ = dall;
    for (int a = 0; a < e.narcs; ++a) dependent_touches_[a] = (dall >> a & 1u) ? tchs[a] : 0;
    *psign = ps;
    *ppmp = pp / tier1_.R_;
    *sq = wps.q;
    neg_start_ = neg_end_ = wps.t;                                 // the connected eta < 0 stretch of arc sq around st
    for (bool grew = true; grew && wps.q >= 0;) {
        grew = false;
        for (int i = 0; i < nneg; ++i) {
            if (negq[i] != wps.q) continue;
            if (neg[i][0] <= neg_end_ + TEPS * T && neg[i][1] >= neg_start_ - TEPS * T &&
                (neg[i][0] < neg_start_ || neg[i][1] > neg_end_)) {
                neg_start_ = fmin(neg_start_, neg[i][0]); neg_end_ = fmax(neg_end_, neg[i][1]); grew = true;
            }
        }
    }
    *st = wps.t;
    return worst;
}

namespace {
// Latest u in [0, us) below which the cubic h (local time) exceeds tz, scanning back from us (us: just below us already);
// -1: h <= tz on [0, us). The events of the multiplier sweep: exact roots (poly_roots), one sign test per monotone piece.
double last_rise(const double* h, double us, double tz, int len = 4) {
    if (!(us > 0.0)) return -1.0;
    double b[8], rt[7];
    for (int p = 0; p < len; ++p) b[p] = h[p] - (p ? 0.0 : tz);
    const int nr = poly_roots(b, len, us, rt);
    double hi = us;
    for (int i = nr; i >= 0; --i) {
        const double lo = i ? rt[i - 1] : 0.0;
        if (poly_eval(b, len, 0.5 * (lo + hi)) > 0.0) return hi;
        hi = lo;
    }
    return -1.0;
}

// Smallest nonincreasing multiplier path through a dependent piece (multipliers_valid). Coordinates f_i = side_i sigma_i (np <= 2),
// bands be[r] . f <= M[r](u) + tol[r] on local time u in [0, L] (M: the thrust multipliers mu_K without pins, cubic).
// In: f(L) >= f (the later pieces' smallest path, or the exit atom); out: f(0), the smallest start. Backward from L, each
// phase is set by np lines (hold coordinate i at its value, or ride row r's boundary), so f is a cubic there; of the
// phases valid just below the current time (rows kept, moving coordinates growing backward) the least growth is taken,
// and it runs to the next exact event (a row reached, a moving coordinate turning). np = 1: the running envelope, exact.
// np = 2: the coordinates that continue into the previous piece are kept smallest first (ent: arcs entering at u = 0,
// which only need an upper bound there, take the rest). shortcut: when both continue, one of several smallest points is
// picked (weighted by ws), so a valid path can be missed; then false.
bool multiplier_sweep(int nr, const double (*be)[2], const double (*M)[4], const double* tol, int np, const double* ws, double T,
           double L, double* f, unsigned ent) {
    const double gam = 64 * EPS;                         // rounding of a few products / sums
    double us = L;
    // pt: first the smallest point at L above f (a vertex of the lines), then the phases from it
    for (int it = 0, pt = 1; it < 8 * (nr + np); it += !pt) {   // shortcut: event cap is policy (each event changes the phase)
        double best[4] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL}, F[2][4], BF[2][4];
        uint32_t bl = 0;                                 // the chosen phase's lines (bit l)
        const int nl = np + nr;                          // lines 0..np-1: hold coordinate; np..: row l - np
        for (int l0 = 0; l0 < nl; ++l0)
            for (int l1 = (np == 2 ? l0 + 1 : nl); l1 < (np == 2 ? nl : nl + 1); ++l1) {
                const int ln[2] = {l0, l1};
                double A[2][2], R[2][4];
                for (int s = 0; s < np; ++s) {
                    const int l = ln[s];
                    for (int i = 0; i < np; ++i) A[s][i] = l < np ? (double)(l == i) : be[l - np][i];
                    for (int p = 0; p < 4; ++p) R[s][p] = l < np ? (p ? 0.0 : f[l]) : M[l - np][p];   // a row ridden at its bound (tol: the others' test)
                }
                const double det = np == 1 ? A[0][0] : A[0][0] * A[1][1] - A[0][1] * A[1][0];
                const double da = np == 1 ? fabs(A[0][0]) : fabs(A[0][0] * A[1][1]) + fabs(A[0][1] * A[1][0]);
                if (!(fabs(det) > gam * da)) continue;
                for (int p = 0; p < 4; ++p) {
                    if (np == 1) { F[0][p] = R[0][p] / det; continue; }
                    F[0][p] = (R[0][p] * A[1][1] - R[1][p] * A[0][1]) / det;
                    F[1][p] = (R[1][p] * A[0][0] - R[0][p] * A[1][0]) / det;
                }
                uint32_t lines = 1u << l0;
                if (np == 2) lines |= 1u << l1;
                double score[2] = {0.0, 0.0}, rate[2] = {0.0, 0.0};   // [0]: continuing coordinates, [1]: entering
                bool ok = true;
                for (int i = 0; i < np && ok; ++i) {
                    const double v = poly_eval(F[i], 4, us), d[4] = {F[i][1], 2 * F[i][2], 3 * F[i][3], 0.0};
                    // first point: at or above the lower bound f; later: continuous (holds are exact, a row line starts
                    // where the event found that row's boundary)
                    if (pt) ok = v >= f[i] - gam * (fabs(f[i]) + ws[i]);
                    else ok = fabs(v - f[i]) <= TOL_SIGN * ws[i];
                    score[ent >> i & 1u] += (v - f[i]) / ws[i];
                    rate[ent >> i & 1u] -= poly_eval(d, 3, us) / ws[i];
                    if (ok && !pt && !(lines >> i & 1u)) ok = last_rise(d, us, TOL_SIGN * ws[i] / T) < us;   // grows backward
                }
                for (int r = 0; r < nr && ok; ++r) {
                    if (lines >> (np + r) & 1u) continue;
                    double g[4], ga = 0.0;
                    for (int p = 0; p < 4; ++p) {
                        g[p] = -M[r][p] - (p ? 0.0 : tol[r]);
                        for (int i = 0; i < np; ++i) g[p] += be[r][i] * F[i][p];
                    }
                    for (int i = 0; i < np; ++i) ga += fabs(be[r][i] * poly_eval(F[i], 4, us));
                    const double tz = gam * (ga + fabs(poly_eval(M[r], 4, us)));   // g's rounding
                    ok = poly_eval(g, 4, us) <= tz && (pt || last_rise(g, us, tz) < us);
                    if (!pt && poly_eval(g, 4, us) >= -2 * tol[r] - tz) {
                        // a row at its bound (to its tolerance) must not tighten going backward, to first order: the
                        // direction LP's feasibility (else phases that cross it at once alternate without advancing, at a
                        // vertex of more than np rows). Flat to rounding: the higher orders (rise above) decide
                        const double gd = poly_deriv(g, us);
                        double da = fabs(poly_deriv(M[r], us));
                        for (int i = 0; i < np; ++i) da += fabs(be[r][i] * poly_deriv(F[i], us));
                        if (fabs(gd) > gam * da) ok = poly_eval(g, 4, us) <= tz && gd > 0.0;
                    }
                }
                if (!ok) continue;
                const double* k = pt ? score : rate;     // lexicographic: continuing first (to rounding), then entering
                const double rk = gam * (fabs(k[0]) + fabs(best[0]));   // equal to rounding: a tie
                if (k[0] < best[0] - rk || (k[0] <= best[0] + rk && k[1] < best[1])) {
                    best[0] = k[0]; best[1] = k[1]; bl = lines;
                    for (int i = 0; i < np; ++i) for (int p = 0; p < 4; ++p) BF[i][p] = F[i][p];
                }
            }
        if (!bl) return false;                           // no valid phase: undecided
        if (pt) { for (int i = 0; i < np; ++i) f[i] = poly_eval(BF[i], 4, us); pt = 0; continue; }
        double ue = 0.0;                                 // next event below us
        for (int i = 0; i < np; ++i) {
            if (bl >> i & 1u) continue;
            const double d[4] = {BF[i][1], 2 * BF[i][2], 3 * BF[i][3], 0.0};
            ue = fmax(ue, last_rise(d, us, TOL_SIGN * ws[i] / T));
        }
        for (int r = 0; r < nr; ++r) {
            if (bl >> (np + r) & 1u) continue;
            double g[4], ga = 0.0;
            for (int p = 0; p < 4; ++p) {
                g[p] = -M[r][p] - (p ? 0.0 : tol[r]);
                for (int i = 0; i < np; ++i) g[p] += be[r][i] * BF[i][p];
            }
            for (int i = 0; i < np; ++i) ga += fabs(be[r][i] * poly_eval(BF[i], 4, us));
            ue = fmax(ue, last_rise(g, us, gam * (ga + fabs(poly_eval(M[r], 4, us)))));
        }
        for (int i = 0; i < np; ++i) f[i] = poly_eval(BF[i], 4, ue);
        if (!(ue > 0.0)) return true;
        us = ue;
    }
    return false;
}
}  // namespace

// Arc q's touchdown: the earliest time from which its state stays on the bound (to TOL_X, the state acceptance) up to
// its entry t1, over evals_[0]'s pieces before t1 (held there by the thrust box alone, the pin not yet imposed). Per piece
// top(t0 + u) - b = -side (acc + F(L) - F(u)) with F = int v_j and acc the integral over the later pieces up to t1; the
// last departure beyond TOL_X is an exact root (rise). No departure before 0 or another arc on the chain: t1 itself.
double StateSolver::touchdown(const double* c, const double* y, int q) const {
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const StateArc& s = state_arcs_[q];
    const int j = s.chain;
    const double T = B.problem_->T, tol = top_state_tol(j, s.b);
    double lim = 0.0, ta = s.t1, acc = 0.0;
    for (int o = 0; o < num_state_arcs_; ++o) if (o != q && state_arcs_[o].chain == j && state_arcs_[o].t2 <= s.t1) lim = fmax(lim, state_arcs_[o].t2);
    for (int a = e.narcs - 1; a >= 0; --a) {
        double t0, t1, V[MAXM][4], av[4], h[5];
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        if (t0 >= s.t1 - TEPS * T) continue;           // on or after the entry
        const double L = t1 - t0;
        if (!(L > 0)) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        taylor_shift(V[j], 4, t0, av);
        double FL = 0.0;
        for (int p = 0; p < 4; ++p) { FL += av[p] * ipow(L, p + 1) / (p + 1); h[p + 1] = -s.side * av[p] / (p + 1); }
        h[0] = s.side * (acc + FL) - tol;
        const double u = last_rise(h, L, 0.0, 5);
        if (u >= 0.0) return fmax(t0 + u, lim);          // leaves the bound inside this piece
        acc += FL;
        ta = t0;
        if (ta <= lim) return lim;
    }
    return ta;
}

// Arc q's liftoff, the mirror of touchdown: forward over evals_[0]'s pieces from its exit t2, the first time its state
// departs the bound beyond TOL_X (held there by the thrust box alone until then); at most the next arc on its chain, T.
double StateSolver::liftoff(const double* c, const double* y, int q) const {
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const StateArc& s = state_arcs_[q];
    const int j = s.chain;
    const double T = B.problem_->T, tol = top_state_tol(j, s.b);
    double lim = T, acc = 0.0;
    for (int o = 0; o < num_state_arcs_; ++o) if (o != q && state_arcs_[o].chain == j && state_arcs_[o].t1 >= s.t2) lim = fmin(lim, state_arcs_[o].t1);
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1, V[MAXM][4], av[4], h[5], rt[8];
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        if (t1 <= s.t2 + TEPS * T) continue;           // on or before the exit
        if (t0 < s.t2) t0 = s.t2;
        const double L = t1 - t0;
        if (!(L > 0)) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        taylor_shift(V[j], 4, t0, av);
        double FL = 0.0;                                 // h: -side (state - bound) - tol, the departure past tol
        for (int p = 0; p < 4; ++p) { FL += av[p] * ipow(L, p + 1) / (p + 1); h[p + 1] = -s.side * av[p] / (p + 1); }
        h[0] = -s.side * acc - tol;
        const int nr = poly_roots(h, 5, L, rt);
        for (int i = 0; i <= nr; ++i) {
            const double u0 = i ? rt[i - 1] : 0.0, u1 = i < nr ? rt[i] : L;
            if (poly_eval(h, 5, 0.5 * (u0 + u1)) > 0.0) return fmin(t0 + u0, lim);
        }
        acc += FL;
        if (t1 >= lim) return lim;
    }
    return fmin(T, lim);
}

// Sign check over the whole multiplier set. dall: pinned pieces of evals_[0] whose active rows are dependent, dbad: those
// where the computed multipliers fail; tch[a]: the rows at their bound outside S. With eta the state multiplier (a
// measure), f = side * sigma(t) = eta((t, T]) along each arc: nonincreasing, with atoms >= 0 at the entry -side (Delta +
// sigma(t1+)) (zero at a regular junction), between pieces, and at the exit side * sigma(t2-) (or at T). On a dependent
// piece the pins lie in the span of the active thrust rows K, so their multipliers are free; K's are then
// mu_K(t) - sum_j alpha_j sigma_j(t) >= 0 (mu_K: without pins, alpha_j: pin j in the rows of K). Arcs with a piece in
// dbad take part (every arc for a jump junction, jump_junction_), and every arc pinned on a dependent piece of theirs. Backward
// over the pieces the smallest valid f is carried: the exit (or terminal) atom starts it at 0, a unique piece fixes it
// (its sigma; the atom at its end >= 0), a dependent piece runs multiplier_sweep(), the entry atom bounds it from above.
// true: valid multipliers exist. shortcut: more than 2 of these arcs pinned on one dependent piece: false.
__attribute__((noinline)) bool StateSolver::multipliers_valid(const double* c, const double* y, uint32_t dall, uint32_t dbad,
                                                   const uint16_t* tch) const {
    const Solver& B = tier1_;
    const Evaluation& e = evals_[0];
    const int m = B.m_, n = B.n_;
    const double T = B.problem_->T;
    double Wc[MAXM][4], Vv[MAXM][4], phi[2 * MAXM][4], sig[MAXM][4], bb[4];
    bool has[2 * MAXM];
    auto tmid = [&](int a) { return 0.5 * ((a ? e.tau[a - 1] : 0.0) + (a + 1 < e.narcs ? e.tau[a] : T)); };
    auto on = [&](int q, int a) __attribute__((noinline)) {   // arc q pinned on piece a
        const double tm = tmid(a);
        return (e.S[a] >> (8 + state_arcs_[q].chain) & 1u) && state_arcs_[q].t1 <= tm && tm < state_arcs_[q].t2;
    };
    unsigned arcs = jump_junction_ ? (1u << num_state_arcs_) - 1 : 0u;   // jump junction: every arc (its atoms decide)
    uint32_t P = 0;                                  // dependent pieces of those arcs
    for (int a = 0; a < e.narcs; ++a)
        for (int q = 0; q < num_state_arcs_; ++q) if ((dbad >> a & 1u) && on(q, a)) arcs |= 1u << q;
    for (unsigned old = ~0u; old != arcs;) {         // closure: the arcs' dependent pieces, and the arcs pinned there
        old = arcs;
        for (int a = 0; a < e.narcs; ++a)
            for (int q = 0; q < num_state_arcs_; ++q) if ((dall >> a & 1u) && (arcs >> q & 1u) && on(q, a)) P |= 1u << a;
        for (int a = 0; a < e.narcs; ++a)
            for (int q = 0; q < num_state_arcs_; ++q) if ((P >> a & 1u) && on(q, a)) arcs |= 1u << q;
    }
    double f[MAXSA], ws[MAXSA];
    bool live[MAXSA] = {};
    for (int q = 0; q < num_state_arcs_; ++q) ws[q] = w_scale(c, y, state_arcs_[q].chain);   // sigma_j's scale (w units)
    for (int a = e.narcs - 1; a >= 0; --a) {
        double t0, t1;
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        const double L = t1 - t0;
        if (!(L > 0)) continue;
        int A[2], np = 0;
        for (int q = 0; q < num_state_arcs_; ++q) {
            if (!(arcs >> q & 1u) || !on(q, a)) continue;
            const StateArc& s = state_arcs_[q];
            const int j = s.chain;
            const double D = s.from_start ? 0.0 : y[n + q];
            if (!live[q]) {                              // exit (or terminal) atom side * sigma(t2-) >= 0
                live[q] = true;
                f[q] = -fmax(TOL_SIGN * (ws[q] + fabs(D)), s.to_end ? 0.0 : exit_tol(j));
            }
            if (P >> a & 1u) {
                if (np == 2) return false;
                A[np++] = q;
                continue;
            }
            w_on_piece(c, y, state_arcs_, num_state_arcs_, tmid(a), Wc);          // unique piece: its sigma (whole w)
            if (!kkt(e.S[a], Wc, nullptr, Vv, phi, has, sig)) return false;
            taylor_shift(sig[j], 4, t0, bb);
            const double ks = s.side * bb[0], ke = s.side * poly_eval(bb, 4, L);
            if (ke < f[q] - TOL_SIGN * (ws[q] + fabs(D) + fabs(ke) + fabs(f[q]))) return false;   // atom at its end
            f[q] = ks;
            if (bad_entry_arc_ < 0 && !s.from_start) {                   // sigma passes the entry bound -side Delta: there, t*, the entry
                const double Be = -s.side * D, tb = fmax(TOL_SIGN * (ws[q] + fabs(D) + fabs(ks)), exit_tol(j));
                if (ks > Be + tb) {
                    double h[4], rt[3];
                    for (int p = 0; p < 4; ++p) h[p] = s.side * bb[p] - (p ? 0.0 : Be);
                    const int nr = poly_roots(h, 4, L, rt);
                    bad_entry_arc_ = q; bad_entry_time_ = nr ? t0 + rt[nr - 1] : t1;
                }
            }
        }
        if (np) {                                        // dependent piece: the bands of K = S | touching rows
            double ar[MAXM][MAXM], z[MAXM], r[MAXM], be[MAXM + 2][2] = {}, M[MAXM + 2][4], tl[MAXM + 2], fv[2], wv[2];
            int W[MAXM], key[MAXM], nk = 0;
            const uint16_t K = (uint16_t)((e.S[a] | tch[a]) & 0xFFu);
            w_on_piece(c, y, state_arcs_, num_state_arcs_, tmid(a), Wc);
            if (!kkt(K, Wc, nullptr, Vv, phi, has, sig)) return false;
            for (int k = 0; k < 2 * m; ++k)
                if (K >> k & 1u) { for (int i = 0; i < m; ++i) ar[nk][i] = B.rows_[k][i]; W[nk] = nk; key[nk++] = k; }
            for (int i = 0; i < np; ++i) {
                const StateArc& s = state_arcs_[A[i]];
                double pr[MAXM];
                for (int l = 0; l < m; ++l) pr[l] = B.Lci_[l][s.chain];
                if (!split(m, ar, W, nk, pr, z, r) || dot(m, z, z) > DEP * DEP * dot(m, pr, pr)) return false;
                for (int k = 0; k < nk; ++k)             // a row without the pin (rounding): its own mu >= 0
                    if (fabs(r[k]) * sqrt(B.row_norm2_[key[k]]) > DEP * sqrt(dot(m, pr, pr))) be[k][i] = s.side * r[k];
                fv[i] = f[A[i]];
                wv[i] = ws[A[i]];
            }
            for (int k = 0; k < nk; ++k) {               // phi = -mu_K |row|^2
                taylor_shift(phi[key[k]], 4, t0, bb);
                for (int p = 0; p < 4; ++p) M[k][p] = -bb[p] / B.row_norm2_[key[k]];
                tl[k] = BOXTOL * tier1_.R_ / B.row_norm2_[key[k]];
            }
            // arcs entering at t0: their entry atom f(t0+) <= -side Delta bounds f on the whole piece (f is nonincreasing),
            // one more band row; they take the slack (ent), the continuing coordinates are kept smallest
            unsigned ent = 0;
            int nb = nk;
            for (int i = 0; i < np; ++i) {
                const StateArc& s = state_arcs_[A[i]];
                if (s.from_start || s.t1 < t0 - TEPS * T) continue;
                ent |= 1u << i;
                const double D = y[n + A[i]];
                be[nb][i] = 1.0;
                M[nb][0] = -s.side * D; M[nb][1] = M[nb][2] = M[nb][3] = 0.0;
                tl[nb++] = fmax(TOL_SIGN * (ws[A[i]] + 2 * fabs(D)), exit_tol(s.chain));
            }
            for (int i = 0; i < np; ++i) {               // an entering coordinate already past its entry band: at t1
                const int k = nk + (i && (ent & 1u) ? 1 : 0);
                if (bad_entry_arc_ < 0 && (ent >> i & 1u) && fv[i] > M[k][0] + tl[k]) { bad_entry_arc_ = A[i]; bad_entry_time_ = t1; }
            }
            if (!multiplier_sweep(nb, be, M, tl, np, wv, T, L, fv, ent)) return false;
            for (int i = 0; i < np; ++i) f[A[i]] = fv[i];
        }
        for (int q = 0; q < num_state_arcs_; ++q) {                 // entry at t0: atom -side (Delta + sigma(t1+)) >= 0
            if (!(arcs >> q & 1u) || !live[q] || t0 > state_arcs_[q].t1 + TEPS * T) continue;
            live[q] = false;
            const StateArc& s = state_arcs_[q];
            const double D = s.from_start ? 0.0 : y[n + q];
            // a free entry, as an exit: the atom is v's junction defect through R, known to exit_tol
            if (!s.from_start && f[q] + s.side * D > fmax(TOL_SIGN * (ws[q] + fabs(D) + fabs(f[q])), exit_tol(s.chain))) return false;
        }
    }
    return true;
}

const char* StateSolver::sequence(const uint16_t* S, int narcs, const StateArc* sa, int nsa, const double* tau,
                                  char* buf, int len) const {
    int k = 0;
    buf[0] = 0;
    uint16_t prev = 0xFFFFu;
    for (int a = 0; a < narcs && k < len - 24; ++a) {
        if (S[a] == prev) continue;
        prev = S[a];
        if (k) buf[k++] = ' ';
        bool any = false;
        for (int r = 0; r < tier1_.m_; ++r)
            for (int s = 0; s < 2; ++s)
                if (S[a] & (1u << (2 * r + s))) { k += snprintf(buf + k, len - k, "%d%c", r, s ? '-' : '+'); any = true; }
        const double tm = (a ? tau[a - 1] : 0.0);
        for (int j = 0; j < tier1_.m_; ++j)
            if (S[a] & (1u << (8 + j))) {
                int side = 1;
                for (int q = 0; q < nsa; ++q)
                    if (sa[q].chain == j && sa[q].t1 <= tm + TEPS * tier1_.problem_->T && tm < sa[q].t2) side = sa[q].side;
                k += snprintf(buf + k, len - k, "|%c%c", CH[j], side > 0 ? '+' : '-');
                any = true;
            }
        if (!any) buf[k++] = 'f';
        buf[k] = 0;
    }
    return buf;
}

void StateSolver::drop_arc(int q, double* y, unsigned* gone) {
    *gone |= 1u << state_arcs_[q].chain;
    for (; q + 1 < num_state_arcs_; ++q) { state_arcs_[q] = state_arcs_[q + 1]; y[tier1_.n_ + q] = y[tier1_.n_ + q + 1]; }
    --num_state_arcs_;
}

void StateSolver::fill_result(StateResult& r) const {
    FLATMPC_PROF_SCOPE(S_FILL_RESULT);
    const Evaluation& e = evals_[0];
    r.narcs = e.narcs;
    for (int a = 0; a < e.narcs; ++a) r.S[a] = e.S[a];
    for (int a = 0; a + 1 < e.narcs; ++a) r.tau[a] = e.tau[a];
    r.num_state_arcs = num_state_arcs_;
    for (int q = 0; q < num_state_arcs_; ++q) r.state_arcs[q] = state_arcs_[q];
    double Fn = 0.0;
    for (int i = 0; i < tier1_.n_ + num_state_arcs_; ++i) Fn = fmax(Fn, fabs(e.F[i]));
    r.residual = Fn;
}

// cold start: tier-1 solve, its dual as the first iterate (its own function: the tier-1 Result is not
// on the stack during the junction iterations)
__attribute__((noinline)) bool StateSolver::cold_solve(StateResult& r) {
    const Solver& B = tier1_;
    const int n = B.n_;
    double* const y = r.y;
    r.inserted = 0;
    Result r1;
    if (!tier1_.solve(r1)) {
        snprintf(failure_text_, sizeof failure_text_, "tier 1: %s", r1.failure ? r1.failure : "not converged");
        r.failure = failure_text_;
        r.iterations = r1.iterations;
        r.narcs = 0;
        return false;
    }
    num_state_arcs_ = 0;
    for (int i = 0; i < n; ++i) {
        double s = r1.mu[i];
        if (!B.has_terminal_cost_) { s = 0.0; for (int j = 0; j < n; ++j) s += B.Linv_[i * MAXN + j] * r1.c[j]; }
        y[i] = s;
    }
    iterations_ = r1.iterations;
    return true;
}

// Growth: a touch at tc is a corner arriving at the bound (side * v_j(tc-) >= 0, to junction_tol_). Arriving from the wrong side, the
// state crosses the bound there: the touch opens into an arc, its junctions seeded at v_j's first-order roots each side
// (tc - |v / v'| left, tc + |v / v'| right). true: an arc grew.
bool StateSolver::grow_touch(double* y) {
    const Evaluation& e = evals_[0];
    double c[MAXN], V[MAXM][4];
    poly_coeffs(y, c);
    for (int q = 0; q < num_state_arcs_; ++q) {
        if (!state_arcs_[q].touch_point) continue;
        const double tc = state_arcs_[q].t1;
        int ab = -1;
        double bd = HUGE_VAL;
        for (int a = 0; a + 1 < e.narcs; ++a) if (fabs(e.tau[a] - tc) < bd) { bd = fabs(e.tau[a] - tc); ab = a; }
        if (ab < 0) continue;
        double v[2], dv[2];
        const int j = state_arcs_[q].chain;
        for (int s = 0; s < 2; ++s) {
            v_on_arc(e.S, e.tau, e.narcs, ab + s, c, y, state_arcs_, num_state_arcs_, V);
            v[s] = poly_eval(V[j], 4, tc);
            dv[s] = poly_deriv(V[j], tc);
        }
        if (state_arcs_[q].side * v[0] >= -junction_tol_) continue;   // a valid corner, to v's accuracy (the junction stop accepted)
        // each seed within its side's piece (v's polynomial holds there only; v' ~ 0 puts the first-order root anywhere)
        double pa0, pa1, pb0, pb1;
        tier1_.arc_span(e.tau, e.narcs, ab, &pa0, &pa1);
        tier1_.arc_span(e.tau, e.narcs, ab + 1, &pb0, &pb1);
        const double dl = dv[0] != 0.0 ? fmin(fabs(v[0] / dv[0]), tc - pa0) : 0.0;
        const double dr = dv[1] != 0.0 ? fmin(fabs(v[1] / dv[1]), pb1 - tc) : 0.0;
        if (!(dl > 0.0 && dr > 0.0 && dl + dr > 2 * TEPS * tier1_.problem_->T)) continue;   // an arc below time rounding is still a touch
        state_arcs_[q].t1 = tc - dl; state_arcs_[q].t2 = tc + dr; state_arcs_[q].touch_point = false;
        return true;
    }
    return false;
}

// Junction solver from the arcs and dual iterate in r (the corrector of the continuation). Iterations count
// into iterations_ / r.outer; the inner solves stop at the call's total budget budget_.
bool StateSolver::run_corrector(StateResult& r) {
    FLATMPC_PROF_SCOPE(S_RUN_CORRECTOR);
    const Solver& B = tier1_;
    const int n = B.n_;
    const double T = B.problem_->T;
    const int cap = MAX_NEWTON;
    double* const y = r.y;
    r.converged = false;
    r.cost = HUGE_VAL;
    r.state_violation = r.pmp_violation = r.sign_violation = HUGE_VAL;
    num_state_arcs_ = (r.num_state_arcs >= 0 && r.num_state_arcs <= MAXSA) ? r.num_state_arcs : 0;
    for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = r.state_arcs[q];
    const char* why = nullptr;
    bool dipm = false;                                       // a violation with a dip (scan: dip_) was saturated as one
    int rgc = -1, rgs = 0;                                   // births_as_events_: a touch released here (its regrowth is no birth)
    double rgt = 0.0;
    bool conv = false;
    char seq[160], det[64];
    auto rejected = [&] {                                    // why: the rejected order and the failure behind it
        strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
        sequence(evals_[0].S, evals_[0].narcs, state_arcs_, num_state_arcs_, evals_[0].tau, seq, sizeof seq);
        snprintf(failure_text_, sizeof failure_text_, "arc order rejected: %s (%s)", seq, det);
        why = failure_text_;
    };
    unsigned gone = 0;                                       // chains whose boundary arc collapsed
    int cuts = 0, exits = 0;
    bool pend = true;                                        // saturation_mode_: arcs changed since the last Newton (saturate first)
    int cfr = 0;                                             // Euler-Poisson retries at a corner junction
    seq[0] = 0;
    if (!dual_newton(y, cap)) why = failure_text_;
    for (int pass = 0; !why && pass < 3 * MAXSA + 3; ++pass) {
        // gap death: two arcs on one bound whose gap is within time rounding are one arc (the second's entry and its
        // atom go; a shrink or a step can leave two arcs meeting at a point, whose two junctions there are degenerate)
        for (bool merged = true; merged;) {
            merged = false;
            for (int q = 0; q < num_state_arcs_ && !merged; ++q)
                for (int o = 0; o < num_state_arcs_ && !merged; ++o) {
                    if (o == q || state_arcs_[o].chain != state_arcs_[q].chain || state_arcs_[o].side != state_arcs_[q].side || terminal_touch(state_arcs_[q]) || terminal_touch(state_arcs_[o])) continue;
                    if (!(state_arcs_[o].t1 >= state_arcs_[q].t1 && state_arcs_[o].t1 - state_arcs_[q].t2 <= TEPS * T)) continue;   // o starts at q's end
                    state_arcs_[q].t2 = fmax(state_arcs_[q].t2, state_arcs_[o].t2); state_arcs_[q].to_end = state_arcs_[q].to_end || state_arcs_[o].to_end; state_arcs_[q].touch_point = false;
                    unsigned keep = gone;
                    drop_arc(o, y, &keep);
                    merged = true;
                }
        }
        if (saturation_mode_ && num_state_arcs_ && !pend) {
            collapsed_arc_ = -1;
            const bool nok = solve_junctions_saturated(y, cap, &r.outer);
            if (!nok && arc_event_[0] >= 0) {                    // an arc order event at the boundary Newton insists on crossing
                const int q = arc_event_[1];
                StateArc& a = state_arcs_[q];
                if (a.touch_point && arc_event_[0] <= 1) {                                     // a touch has no length: at T its atom is the mass
                    if (arc_event_[0] == 1) { a.touch_point = false; a.t1 = a.t2 = T; a.to_end = true; }   // at T (the terminal touch); at 0 it acts
                    else drop_arc(q, y, &gone);                                     // on the fixed x0 only: gone (as from 0 below)
                }
                else if (arc_event_[0] == 1) { a.t2 = T; a.to_end = true; }             // exit at T: the arc rides to T
                else if (arc_event_[0] == 0) {                                        // entry at 0: from the start, only with
                    const double top = tier1_.x0_[tier1_.chain_offset_[a.chain] + tier1_.problem_->orders[a.chain] - 1];   // x0 on the bound
                    if (fabs(top - a.b) <= top_state_tol(a.chain, a.b)) { a.t1 = 0.0; a.from_start = true; }
                    else drop_arc(q, y, &gone);                                     // (no entry condition): else the violation re-inserts it
                }
                else if (arc_event_[0] == 2) {                                        // length 0: a touch (the bound active
                    if (a.to_end) a.t1 = T;                                       // at one instant); riding to T: the
                    else if (a.from_start) drop_arc(q, y, &gone);                         // terminal touch; from 0: gone
                    else { a.t1 = a.t2 = 0.5 * (a.t1 + a.t2); a.touch_point = true; }
                }
                else {                                                          // gap closed: one arc
                    const int o = arc_event_[2];
                    state_arcs_[o].t2 = a.t2; state_arcs_[o].to_end = a.to_end; state_arcs_[o].touch_point = false;   // (o a touch: it becomes the arc's entry, its atom the entry's)
                    unsigned keep = gone;
                    drop_arc(q, y, &keep);
                }
                if (!dual_newton(y, cap)) { why = failure_text_; break; }
                pend = false;                               // Newton on the new order first
                continue;
            }
            if (!nok && collapsed_arc_ >= 0) {                  // death: the arc collapsed to a point, it goes (saturation
                drop_arc(collapsed_arc_, y, &gone);                 // brings it back if the violation returns)
                if (!dual_newton(y, cap)) { why = failure_text_; break; }
                pend = true;
                continue;
            }
            if (!nok) {
                rejected();
                break;
            }
        }
        if (num_state_arcs_ && !saturation_mode_) {
            collapsed_arc_ = -1;
            if (!solve_junctions(y, cap, &r.outer)) {
                if (collapsed_arc_ >= 0) {                       // collapsed arc: q = 1 touch = drop it
                    sequence(evals_[0].S, evals_[0].narcs, state_arcs_, num_state_arcs_, evals_[0].tau, seq, sizeof seq);
                    StateArc& ca = state_arcs_[collapsed_arc_];
                    if (ca.to_end) ca.t1 = T;                  // rode to T: becomes the terminal touch
                    else if (!ca.from_start) { ca.t1 = ca.t2 = 0.5 * (ca.t1 + ca.t2); ca.touch_point = true; }   // shrink: an interior touch
                    else drop_arc(collapsed_arc_, y, &gone);
                    if (!dual_newton(y, cap)) {
                        snprintf(failure_text_, sizeof failure_text_, "arc order rejected: %s (arc collapsed, re-solve failed)", seq);
                        why = failure_text_;
                    }
                    continue;
                }
                rejected();
                // stalled at a solved plan (collapsed_arc_ == -2): a junction where the control jumps cannot zero its
                // residual. That plan is still optimal if its multipliers, with atoms at the junctions, have valid
                // signs (KKT): the jump junction. multipliers_valid then takes every arc
                if (collapsed_arc_ != -2) break;
                jump_junction_ = true;
            }
        }
        if (!saturation_mode_ && !jump_junction_ && grow_touch(y)) {                         // growth: a touch became an arc
            if (!dual_newton(y, cap)) why = failure_text_;
            continue;
        }
        int wc, ws, sq;
        double ta, tb, tw, ps, pp, st;
        const double viol = check_plan(y, &wc, &ws, &ta, &tb, &tw, &ps, &pp, &sq, &st);
        r.state_violation = viol; r.sign_violation = ps; r.pmp_violation = pp;
        if (jump_junction_) {
            jump_junction_ = false;
            // the endpoint and entry rows of F are not in check_plan(): the plan must meet the inner 1e-12 stop
            double Fn = 0.0;
            for (int i = 0; i < n + num_state_arcs_; ++i) Fn = fmax(Fn, fabs(evals_[0].F[i]));
            if (!(viol <= TOL_X && ps <= TOL_SIGN && pp <= BOXTOL && wrong_sign_release_ < 0 && Fn <= ROWTOL * evals_[0].scale)) break;
            why = nullptr;
        }
        if (saturation_mode_ && (viol > TOL_X || pend)) ps = 0.0;       // saturation_mode_: saturate first, signs after Newton
        // saturation_mode_: the multiplier-sign events act on a solved, saturated plan (else its signs mean nothing yet). A death
        // re-saturates; a cut / release / exit move is a new start for Newton (the other root), solved before saturating
        const bool sev = !saturation_mode_ || (!pend && viol <= TOL_X);
        if (sev && dying_arc_ >= 0) {                                     // death: the arc goes; a violation re-inserts it
            pend = true;
            unsigned keep = gone;
            drop_arc(dying_arc_, y, &keep);
            if (!dual_newton(y, cap)) why = failure_text_;
            continue;
        }
        // side * sigma(t) = eta([t, T]): no crossing after the entry (side * sigma(t1) < 0, or one within TEPS T of it)
        // is a negative multiplier mass on the whole arc, which no exit inside it fixes: the bound is not active
        const bool nox = wrong_sign_release_ >= 0 && !(exit_estimate_[wrong_sign_release_] > state_arcs_[wrong_sign_release_].t1 + TEPS * T);
        if (sev && wrong_sign_release_ >= 0 && (terminal_touch(state_arcs_[wrong_sign_release_]) || state_arcs_[wrong_sign_release_].touch_point || nox)) {
            pend = true;         // touch with the wrong sign, or an arc without an exit root: the bound is not active
            if (births_as_events_ && state_arcs_[wrong_sign_release_].touch_point) { rgc = state_arcs_[wrong_sign_release_].chain; rgs = state_arcs_[wrong_sign_release_].side; rgt = state_arcs_[wrong_sign_release_].t1; }
            drop_arc(wrong_sign_release_, y, &gone);
            if (!dual_newton(y, cap)) why = failure_text_;
            continue;
        }
        if (sev && wrong_sign_release_ >= 0) {                          // exit before T: free t2
            pend = false;
            StateArc& s = state_arcs_[wrong_sign_release_];
            s.to_end = false;
            // first-order exit: where side * sigma falls through 0 (a smooth exit has no atom: sigma(t2-) = 0), at least
            // TEPS T before T (an exit at T to rounding is the arc riding to T)
            s.t2 = fmin(exit_estimate_[wrong_sign_release_], T * (1 - TEPS));
            if (!dual_newton(y, cap)) {
                strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
                snprintf(failure_text_, sizeof failure_text_, "arc order rejected: release before T on %c (%s)", CH[s.chain], det);
                why = failure_text_;
            }
            continue;
        }
        // eta < 0 on a stretch reaching an end of the arc: the bound is inactive there, that end moves to the stretch's
        // other end (eta's sign root, as the split below and the release); a stretch reaching neither end with no room
        // to split: shortcut: cut at the worst point on its nearer half (root steering, the old rule)
        const bool rx = sq >= 0 && neg_end_ >= state_arcs_[sq].t2 - TEPS * T, re = sq >= 0 && neg_start_ <= state_arcs_[sq].t1 + TEPS * T;
        const bool late = sq >= 0 && (rx != re ? rx : st >= 0.5 * (state_arcs_[sq].t1 + state_arcs_[sq].t2));
        if (sev && (saturation_mode_ || births_as_events_) && ps > TOL_SIGN && sq >= 0 && (late ? !state_arcs_[sq].to_end : !state_arcs_[sq].from_start) && cuts++ < 2 * MAXSA) {
            // eta < 0 at st: the arc holds the state on the bound where it would leave it.
            // Cut it there on that side and solve the junctions again: they have more than one root, and the cut
            // starts Newton next to the one with eta >= 0
            pend = false;                                // Newton from the cut (saturating first undoes it)
            // the arc came from a violation with a dip: two births the step joined (their arcs apart, a free arc between
            // them; split here, Newton closes that gap: the false root where both junctions hold trivially, r09 of the
            // TinyMPC-matched set). The continuation halves the step until they are born apart (at its shortest step
            // they are one violation to it: split as below)
            // the stretch bounded by another chain's entry (exit) where that chain's state already holds its bound over the
            // stretch to the state acceptance: the plan cannot tell it from that arc starting (ending) at the stretch's
            // other end, the pin set whose multipliers the sign test asks for (a forced swap at the entry made eta < 0
            // before it): that arc extends over the stretch; the certificate judges the new set
            {
                int ke = -1;
                bool kx = false;
                double c[MAXN];
                poly_coeffs(y, c);
                for (int k = 0; k < num_state_arcs_ && ke < 0; ++k) {
                    const StateArc& a = state_arcs_[k];
                    if (k == sq || a.chain == state_arcs_[sq].chain || terminal_touch(a) || a.touch_point) continue;
                    const bool en = !a.from_start && fabs(a.t1 - neg_end_) <= TEPS * T, ex = !a.to_end && fabs(a.t2 - neg_start_) <= TEPS * T;
                    if (!en && !ex) continue;
                    const double bb = bound_now(a.chain, a.side), dt = top_state_tol(a.chain, bb);
                    bool hold = true;
                    for (int m = 1; m < 16 && hold; ++m) hold = fabs(top_state_at(c, y, a.chain, neg_start_ + (neg_end_ - neg_start_) * m / 16.0) - bb) <= dt;
                    if (hold) { ke = k; kx = !en; }
                }
                if (ke >= 0) {
                    if (kx) state_arcs_[ke].t2 = neg_end_; else state_arcs_[ke].t1 = neg_start_;
                    if (!dual_newton(y, cap)) { why = failure_text_; break; }
                    continue;
                }
            }
            if (saturation_mode_ && dipm && !step_cannot_halve_ && neg_start_ > state_arcs_[sq].t1 + TEPS * T && neg_end_ < state_arcs_[sq].t2 - TEPS * T) {
                why = "multiplier sign inside an arc saturated over a dip (two births in one step)";
                break;
            }
            if (neg_start_ > state_arcs_[sq].t1 + TEPS * T && neg_end_ < state_arcs_[sq].t2 - TEPS * T && num_state_arcs_ < MAXSA) {
                // eta < 0 strictly inside the arc: the bound is inactive there, the arc splits; its gap starts as the
                // stretch where eta < 0
                StateArc nb = state_arcs_[sq];
                nb.t1 = neg_end_; nb.from_start = false;
                state_arcs_[sq].t2 = neg_start_; state_arcs_[sq].to_end = false;
                state_arcs_[num_state_arcs_] = nb;
                y[n + num_state_arcs_++] = 0.0;
                if (!dual_newton(y, cap)) { why = failure_text_; break; }
                continue;
            }
            StateArc& s = state_arcs_[sq];
            const double mid = 0.5 * (s.t1 + s.t2), eps = TEPS * T;
            if (rx != re && rx && neg_start_ > s.t1 + eps) s.t2 = neg_start_;
            else if (rx != re && re && neg_end_ < s.t2 - eps) s.t1 = neg_end_;
            else if (late) s.t2 = st < s.t2 - eps ? st : 0.5 * (mid + s.t2);
            else s.t1 = st > s.t1 + eps ? st : 0.5 * (mid + s.t1);
            if (!dual_newton(y, cap)) {
                strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
                snprintf(failure_text_, sizeof failure_text_, "arc order rejected: cut at the multiplier sign (%s)", det);
                why = failure_text_;
            }
            continue;
        }
        if (ps > TOL_SIGN) {
            sequence(evals_[0].S, evals_[0].narcs, state_arcs_, num_state_arcs_, evals_[0].tau, seq, sizeof seq);
            snprintf(failure_text_, sizeof failure_text_, "arc order rejected: %s (sign of the state multiplier)", seq);
            why = failure_text_;
            break;
        }
        if (viol > TOL_X) {
            dipm |= dip_;
            // a terminal touch on this chain grows into the arc; a violation that runs into an arc on the same bound
            // (its start / end is that arc's exit / entry: scan) extends that arc; one apart from it is a new arc (a birth)
            int qa = -1, qb = -1;                        // the arcs whose exit / entry bound the violation (the nearest)
            for (int q = 0; q < num_state_arcs_; ++q) {
                const StateArc& a = state_arcs_[q];
                if (a.chain != wc || a.side != ws || terminal_touch(a) || a.touch_point) continue;
                if (dip_starts_at_exit_ && (qa < 0 || fabs(a.t2 - ta) < fabs(state_arcs_[qa].t2 - ta))) qa = q;
                if (dip_ends_at_entry_ && (qb < 0 || fabs(a.t1 - tb) < fabs(state_arcs_[qb].t1 - tb))) qb = q;
            }
            // one violation with [ta, tb] unless a feasible stretch (f < -box acceptance at the gap's middle) separates them
            double c[MAXN];
            poly_coeffs(y, c);
            const double bb = bound_now(wc, ws), dt = top_state_tol(wc, bb);
            auto joined = [&](double g0, double g1) { return g1 <= g0 || ws * (top_state_at(c, y, wc, 0.5 * (g0 + g1)) - bb) >= -dt; };
            int k = num_state_arcs_;
            for (int q = 0; q < num_state_arcs_; ++q) {
                const StateArc& a = state_arcs_[q];
                if (a.chain != wc) continue;
                if (terminal_touch(a) && tb >= T) k = q;
                else if (a.touch_point && a.side == ws && (a.t1 < ta ? joined(a.t1, ta) : joined(tb, a.t1))) {
                    // a touch the violation reaches: it grows into the arc. Its crossing next to the touch is the touch to
                    // the junctions' accuracy (a lobe ending 1e-12 short of it is no feasible gap: r06's arc | touch | arc)
                    k = q;
                    ta = fmin(ta, a.t1);
                    tb = fmax(tb, a.t1);
                }
                else if (q == qa || q == qb) {
                    k = q;
                    ta = fmin(ta, a.t1);
                    tb = fmax(tb, a.t2);
                }
            }
            if (births_as_events_ && k == num_state_arcs_) {
                // a birth only if a feasible stretch (f < -box acceptance at the gap's middle) separates it from each arc
                // on this bound (else that arc's end moves: extension), and it is not the regrowth of a touch released here
                for (int q = 0; q < num_state_arcs_ && k == num_state_arcs_; ++q) {
                    const StateArc& a = state_arcs_[q];
                    if (a.chain != wc || a.side != ws || a.touch_point || terminal_touch(a)) continue;
                    if (a.t2 <= ta ? joined(a.t2, ta) : joined(tb, a.t1)) { k = q; ta = fmin(ta, a.t1); tb = fmax(tb, a.t2); }
                }
                if (k == num_state_arcs_ && !(rgc == wc && rgs == ws && ta <= rgt && rgt <= tb)) {
                    birth_chain_ = wc; birth_side_ = ws; birth_peak_ = free_peak(y, wc, ws, tw, &birth_time_);   // the lobe at the worst point
                    why = "birth";
                    break;
                }
            }
            if (k == MAXSA) { why = "state arc capacity FLATMPC_MAXSA exceeded"; break; }
            if (!saturation_mode_ && (gone & (1u << wc))) {             // the arc collapsed but the violation is back
                snprintf(failure_text_, sizeof failure_text_, "arc order rejected: %s (boundary arc on %c collapsed, violation remains)", seq, CH[wc]);
                why = failure_text_;
                break;
            }
            // the saturated set on one bound is the union: an arc on the same bound that the (extended) violation overlaps
            // is absorbed into it (two arcs growing together merge)
            for (bool ab = true; ab;) {
                ab = false;
                for (int q = 0; q < num_state_arcs_ && !ab; ++q) {
                    const StateArc& a = state_arcs_[q];
                    if (q == k || a.chain != wc || a.side != ws || a.touch_point || terminal_touch(a) || !(ta < a.t2 && tb > a.t1)) continue;
                    ta = fmin(ta, a.t1);
                    tb = fmax(tb, a.t2);
                    const bool knew = k == num_state_arcs_;
                    unsigned keep = gone;
                    drop_arc(q, y, &keep);
                    if (knew) k = num_state_arcs_; else if (q < k) --k;
                    ab = true;
                }
            }
            for (int q = 0; q < num_state_arcs_; ++q)
                if (q != k && state_arcs_[q].chain == wc && ta < state_arcs_[q].t2 && tb > state_arcs_[q].t1) why = "overlapping boundary arcs";
            if (why) break;
            // initial boundary arc: the violation interval [ta, tb]
            StateArc& s = state_arcs_[k];
            s.chain = (int8_t)wc; s.side = (int8_t)ws; s.b = bound_now(wc, ws);
            s.from_start = ta <= 0.0; s.to_end = tb >= T; s.touch_point = false;
            s.t1 = s.from_start ? 0.0 : ta;
            s.t2 = s.to_end ? T : tb;
            if (k == num_state_arcs_) y[n + num_state_arcs_++] = 0.0;
            ++r.inserted;
            pend = true;
            const bool ok = dual_newton(y, cap);
            if (!ok) {
                strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
                snprintf(failure_text_, sizeof failure_text_, "arc order rejected: insertion on %c (%s)", CH[wc], det);
                why = failure_text_;
            }
            continue;
        }
        if (saturation_mode_ && pend) { pend = false; continue; }     // saturated: now Newton on the times
        if (pp > BOXTOL) { why = "PMP verification failed"; break; }
        {                                                    // an arc from 0 has no entry condition: x0 must be on its bound
            bool bad0 = false;
            for (int q = 0; q < num_state_arcs_; ++q) {
                if (!state_arcs_[q].from_start) continue;
                const double top = tier1_.x0_[tier1_.chain_offset_[state_arcs_[q].chain] + tier1_.problem_->orders[state_arcs_[q].chain] - 1];
                bad0 |= fabs(top - state_arcs_[q].b) > top_state_tol(state_arcs_[q].chain, state_arcs_[q].b);
            }
            if (bad0) { why = "arc from 0 with x0 off its bound"; break; }
        }
        if (high_order_state_ >= 0 && homotopy_s_ >= 1.0) {                    // homotopy: only the target problem must hold
            snprintf(failure_text_, sizeof failure_text_, "unsupported constraint order: flat state %d violates its bound (relative degree > 1)", high_order_state_);
            why = failure_text_;
            break;
        }
        // exit atoms side * sigma(t2-) >= 0 (target only; on a dependent piece: some valid multiplier set, multipliers_valid). A
        // negative one: the arc is held past its exit, at a second root of the junction equations. The exit is where
        // eta((t, T]) = side * sigma reaches 0 (exit_estimate_): the junction Newton restarts there.
        double cx[MAXN];
        poly_coeffs(y, cx);
        // the target's certificate: valid multipliers over every arc (check_plan() sees neither the entry atoms nor the jumps
        // of a unique sigma between pieces); multipliers_valid with jump_junction_ takes every arc
        bool cert = true;
        bad_entry_arc_ = -1;
        if (homotopy_s_ >= 1.0 && num_state_arcs_) { jump_junction_ = true; cert = multipliers_valid(cx, y, dependent_pieces_, 0, dependent_touches_); jump_junction_ = false; }
        if (homotopy_s_ >= 1.0 && (exit_sign_bad_ || (exit_sign_bad_dependent_ && !multipliers_valid(cx, y, dependent_pieces_, bad_dependent_pieces_, dependent_touches_)))) {
            const double te = bad_exit_arc_ >= 0 ? exit_estimate_[bad_exit_arc_] : -1.0;
            // shortcut: no crossing of side * sigma inside the arc (or 2 MAXSA moves spent, policy): rejected
            if (te > state_arcs_[bad_exit_arc_].t1 + TEPS * T && te < state_arcs_[bad_exit_arc_].t2 - TEPS * T && exits++ < 2 * MAXSA) {
                state_arcs_[bad_exit_arc_].t2 = te;
                pend = false;
                if (!dual_newton(y, cap)) {
                    strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
                    snprintf(failure_text_, sizeof failure_text_, "arc order rejected: exit moved to the multiplier's zero (%s)", det);
                    why = failure_text_;
                }
                continue;
            }
            why = "multiplier atom at an arc exit has the wrong sign";
            break;
        }
        // entry: an arc whose state already sits on its bound before t1 (held by the thrust box alone) starts where it
        // touched down; the junctions cannot place it (v_j = 0 there anyway), the multiplier signs (the certificate) do.
        // Independent of how the arcs were found (saturated or born as events): the junction condition is degenerate there
        if (!cert && homotopy_s_ >= 1.0 && exits < 2 * MAXSA) {   // shortcut: 2 MAXSA moves per run is policy
            bool moved = false;
            for (int q = 0; q < num_state_arcs_; ++q) {
                if (state_arcs_[q].touch_point) {                         // a touch with the state on its bound about it opens to that span
                    const double ta = touchdown(cx, y, q), tb = liftoff(cx, y, q), tc = state_arcs_[q].t1;
                    if (ta > TEPS * T && tb < T * (1 - TEPS) && tb - ta > 2 * TEPS * T && (ta < tc - TEPS * T || tb > tc + TEPS * T)) {
                        state_arcs_[q].touch_point = false; state_arcs_[q].t1 = ta; state_arcs_[q].t2 = tb; moved = true;
                    }
                    continue;
                }
                if (q == bad_entry_arc_ && bad_entry_time_ > state_arcs_[q].t1 + TEPS * T && bad_entry_time_ < state_arcs_[q].t2 - TEPS * T) {   // entry to the certificate's t*
                    state_arcs_[q].t1 = bad_entry_time_; moved = true; bad_entry_arc_ = -1;
                    continue;
                }
                if (state_arcs_[q].from_start || terminal_touch(state_arcs_[q])) continue;
                const double ta = touchdown(cx, y, q);
                if (ta > TEPS * T && ta < state_arcs_[q].t1 - TEPS * T) { state_arcs_[q].t1 = ta; moved = true; }
            }
            if (moved) {
                ++exits;
                if (!dual_newton(y, cap)) {
                    strncpy(det, failure_text_, sizeof det - 1); det[sizeof det - 1] = 0;
                    snprintf(failure_text_, sizeof failure_text_, "arc order rejected: entry moved to the touchdown (%s)", det);
                    why = failure_text_;
                }
                continue;
            }
        }
        // a junction the junction Newton fixed sits on a thrust corner (its time is the corner's, not continuity's): the
        // Euler-Poisson solve, which has that corner's equation, places it
        if (!cert && saturation_mode_ && corner_fixed_ && cfr < 2) {          // shortcut: 2 tries per run is policy
            corner_fixed_ = false;
            ++cfr;
            if (euler_poisson(y, cap, &r.outer)) continue;
        }
        if (!cert) { why = "no valid state multiplier (atom or band sign)"; break; }
        conv = true;
        break;
    }
    if (!conv && !why) why = "outer iteration cap";
    if (!conv && iterations_ >= budget_) why = "iteration cap (total)";
    fill_result(r);
    r.iterations = iterations_;
    // cost: 1/2 int v'Rv (degree 6: 4-point Gauss is exact) + terminal
    double J = 0.0, c[MAXN], V[MAXM][4], v[MAXM];
    poly_coeffs(y, c);
    for (int a = 0; a < r.narcs; ++a) {
        double t0, t1;
        tier1_.arc_span(r.tau, r.narcs, a, &t0, &t1);
        v_on_arc(r.S, r.tau, r.narcs, a, c, y, r.state_arcs, r.num_state_arcs, V);
        const double hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            const double t = t0 + hw * (GL_X[g] + 1.0);
            for (int j = 0; j < B.m_; ++j) v[j] = poly_eval(V[j], 4, t);
            double s = 0.0;
            for (int j = 0; j < B.m_; ++j) s += v[j] * (B.r_is_identity_ ? v[j] : B.r_times(j, v));
            J += 0.5 * GL_W[g] * hw * s;
        }
    }
    if (B.has_terminal_cost_) {
        double x[MAXN];
        eval_x(r, T, x);
        for (int i = 0; i < n; ++i) {   // 1/2 |Cf e|^2 (as tier 1: e^T Qf e can cancel below 0)
            double s = 0.0;
            for (int k = i; k < n; ++k) s += B.Cf_[i * MAXN + k] * (x[k] - B.problem_->xf[k]);
            J += 0.5 * s * s;
        }
    }
    r.cost = J;
    r.converged = conv;
    r.failure = conv ? nullptr : why;
    return conv;
}

bool StateSolver::solve_warm(StateResult& r, int max_its, double dt) {
    FLATMPC_PROF_SCOPE(S_WARM);
    from_solved_ = false;
    saturation_mode_ = true;                                         // the math solver (saturation + square Newton)
    if (!isfinite(dt)) { r.converged = false; r.failure = "dt not finite"; return false; }
    const double T = tier1_.problem_->T;
    const int n = tier1_.n_;
    if (dt != 0.0) {                                     // dual polynomial c(t) -> c(t + dt), as tier 1
        double c[MAXN];
        poly_coeffs(r.y, c);
        tier1_.shift_dual(c, r.y, dt);
    }
    if (!relax_bounds(r)) return false;
    iterations_ = 0;
    budget_ = max_its;
    homotopy_s_ = 1.0;
    r.outer = 0;
    r.steps = 0;
    int k = 0;
    for (int q = 0; q < r.num_state_arcs && q < MAXSA; ++q) {
        StateArc a = r.state_arcs[q];
        if (!a.to_end) a.t2 -= dt;
        if (a.t2 <= TEPS * T) continue;                  // ended: drop
        if (!terminal_touch(a)) a.t1 -= dt;
        a.b = bound_now(a.chain, a.side);                      // the target (a stalled continuation leaves b(s < 1))
        double d = r.y[n + q];
        if (a.from_start || a.t1 <= TEPS * T) {
            // starts at 0: only valid with x0 on the bound (no entry condition); otherwise drop it and
            // let the violation check re-insert it with a free entry
            const double top = tier1_.x0_[tier1_.chain_offset_[a.chain] + tier1_.problem_->orders[a.chain] - 1];
            if (fabs(top - a.b) > top_state_tol(a.chain, a.b)) continue;
            a.t1 = 0.0; a.from_start = true; d = 0.0;
        }
        r.state_arcs[k] = a;
        r.y[n + k++] = d;
    }
    r.num_state_arcs = k;
    if (run_corrector(r) || iterations_ >= budget_) return r.converged;
    // the previous structure failed: continuation from the arc-free problem, inside the same budget
    r.num_state_arcs = num_state_arcs_ = 0;
    if (!dual_newton(r.y, MAX_NEWTON)) {
        fill_result(r);
        r.iterations = iterations_;
        r.failure = iterations_ >= budget_ ? "iteration cap (total)" : failure_text_;
        return false;
    }
    return homotopy(r);
}

// Excess of the tier-1 plan (dual y, no arcs) over each target bound: start_lo_ / start_hi_ become the bounds at s = 0
__attribute__((noinline)) void StateSolver::start_homotopy(const double* y) {
    double c[MAXN], pk[2 * MAXM], tk[2 * MAXM];
    num_state_arcs_ = 0;
    const bool ok = evaluate(y, evals_[0], false);
    poly_coeffs(y, c);
    if (ok) bound_peaks(c, y, pk, tk, false);
    for (int j = 0; j < tier1_.m_; ++j)
        for (int side = -1; side <= 1; side += 2) {
            double& b0 = side > 0 ? start_hi_[j] : start_lo_[j];
            b0 = target_bound(j, side);
            if (ok && isfinite(b0)) b0 += side * fmax(0.0, pk[2 * j + (side > 0)]);
        }
}

// IFT predictor from the accepted point in r (current s) to s + h. Leaves r unchanged if the predicted
// junction times leave the valid region (arc shorter than 0, overlap, entry at 0).
__attribute__((noinline)) void StateSolver::predict_step(StateResult& r, double h) {
    const double T = tier1_.problem_->T;
    const int n = tier1_.n_;
    double dth[2 * MAXSA], dy[NY];
    StateArc a[MAXSA];
    num_state_arcs_ = r.num_state_arcs;
    for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = a[q] = r.state_arcs[q];
    if (!num_state_arcs_ || !tangent(r.y, dth, dy)) return;
    for (int q = 0, k = 0; q < num_state_arcs_; ++q) {
        if (!a[q].from_start && !terminal_touch(a[q])) a[q].t1 += dth[k++] * h;
        if (!a[q].to_end && !a[q].touch_point) a[q].t2 += dth[k++] * h;
        if (a[q].touch_point) a[q].t2 = a[q].t1;
    }
    for (int q = 0; q < num_state_arcs_; ++q) {
        // an entry reaching T (a terminal touch) is a structure change the tangent does not know: no prediction
        if ((!a[q].from_start && a[q].t1 <= TEPS * T) || (!terminal_touch(a[q]) && !a[q].touch_point && a[q].t2 - a[q].t1 <= TEPS * T) ||
            (!a[q].to_end && a[q].t2 >= T * (1 - TEPS))) return;
        for (int o = 0; o < q; ++o)
            if (a[o].chain == a[q].chain && a[q].t1 < a[o].t2 && a[o].t1 < a[q].t2) return;
    }
    for (int q = 0; q < num_state_arcs_; ++q) r.state_arcs[q] = a[q];
    for (int i = 0; i < n + num_state_arcs_; ++i) r.y[i] += dy[i] * h;
}

__attribute__((noinline)) void StateSolver::report_stall(StateResult& r, double s) {   // own frame: det
    char det[200];
    strncpy(det, r.failure ? r.failure : "?", sizeof det - 1); det[sizeof det - 1] = 0;
    snprintf(failure_text_, sizeof failure_text_, "homotopy stalled at s = %.4g: %s", s, det);
    r.failure = failure_text_;
}

// Continuation client (continuation() above) for the bound homotopy: s = 0 is the arc-free (tier-1)
// solution in r.y, each violated bound starts at that plan's peak (start), b(s) = s target + (1 - s) peak.
// correct = the junction solver (run: Newton corrector, arc insertion at new violations = births, collapse /
// wrong sign = deaths) at b(s1); predict = the exact IFT tangent.
struct StateSolver::HomotopyClient {
    StateSolver& solver;
    StateResult& r;
    int accepted_num_arcs;                                          // last accepted point: accepted_num_arcs arcs accepted_arcs, dual accepted_y
    StateArc accepted_arcs[MAXSA];
    double accepted_y[NY];
    void back() {
        r.num_state_arcs = accepted_num_arcs;
        for (int q = 0; q < accepted_num_arcs; ++q) r.state_arcs[q] = accepted_arcs[q];
        for (int i = 0; i < solver.tier1_.n_ + accepted_num_arcs; ++i) r.y[i] = accepted_y[i];
    }
    void predict(double s, double s1) { solver.from_solved_ = s > 0.0; if (!solver.saturation_mode_) solver.predict_step(r, s1 - s); }
    bool correct(double s1, bool fine) {
        solver.homotopy_s_ = s1;
        solver.step_cannot_halve_ = fine;
        for (int q = 0; q < r.num_state_arcs; ++q) r.state_arcs[q].b = solver.bound_now(r.state_arcs[q].chain, r.state_arcs[q].side);
        ++r.steps;
        return solver.run_corrector(r);
    }
    void accept() {
        accepted_num_arcs = r.num_state_arcs;
        for (int q = 0; q < accepted_num_arcs; ++q) accepted_arcs[q] = r.state_arcs[q];
        for (int i = 0; i < solver.tier1_.n_ + accepted_num_arcs; ++i) accepted_y[i] = r.y[i];
    }
    bool spent() const { return solver.iterations_ >= solver.budget_; }
    void restart() { solver.start_homotopy(accepted_y); }                 // the direct solve failed: bounds at s = 0
};

// From the arc-free solution in r.y (iterations_, budget_ set by the caller). On a stall r holds the last accepted
// point (optimal for the bounds b(s), s < 1), not converged.
__attribute__((noinline)) bool StateSolver::homotopy(StateResult& r) {
    HomotopyClient h{*this, r, 0, {}, {}};
    for (int i = 0; i < tier1_.n_; ++i) h.accepted_y[i] = r.y[i];
    double y0[MAXN];
    for (int i = 0; i < tier1_.n_; ++i) y0[i] = r.y[i];
    const double s = continuation(h);
    if (s < 1.0 && iterations_ < budget_) {
        // stalled: the event homotopy from the last accepted point (optimal for b(s), the same bounds), else from the
        // arc-free plan
        h.back();
        if (s > 0.0 && (event_homotopy(r, s) || iterations_ >= budget_)) return r.converged;
        r.num_state_arcs = 0;
        for (int i = 0; i < tier1_.n_; ++i) r.y[i] = y0[i];
        return event_homotopy(r, 0.0);
    }
    if (s < 1.0) {
        report_stall(r, s);
        h.back();
        homotopy_s_ = s;
        num_state_arcs_ = r.num_state_arcs;
        for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = r.state_arcs[q];
        if (evaluate(r.y, evals_[0], false)) fill_result(r);
        r.converged = false;
    }
    homotopy_s_ = 1.0;
    step_cannot_halve_ = true;
    r.iterations = iterations_;
    return r.converged;
}

// Cold solve: tier 1, then the bound continuation. The first step is s = 0 -> 1, i.e. the direct solve.
//
// x0 with no admissible input keeping a state bound (MPC: a disturbance; x0 beyond it, or moving out faster than the
// thrust box can turn it): this solve uses the least bound an admissible input can meet. x_i(t) of chain j increases
// with v_j (the chain integrates it), so v_j at its least over the thrust box gives every state of the chain its pointwise
// least trajectory from x0, and that trajectory's peak over [0, T] is the least constant upper bound any input meets
// (the lower side mirrored). A bound beyond that peak (to the box acceptance TOL_X) stays; else it moves to the peak (x0
// beyond the bound, at rest or moving back: x0 itself, the arc may start there). Exact per bound; jointly (another
// state's braking, the endpoint) the relaxed problem need not be feasible, so convergence is not guaranteed. The given
// bounds return at every solve. false: M singular and x0 beyond a bound (no braking input known)
bool StateSolver::relax_bounds(StateResult& r) {
    const Solver& B = tier1_;
    const Problem& p = *B.problem_;
    const double T = p.T;
    r.x0_relaxed = false;
    for (int i = 0; i < B.n_; ++i) { state_lo_[i] = given_state_lo_[i]; state_hi_[i] = given_state_hi_[i]; }
    for (int j = 0; j < B.m_; ++j) {
        const int o = B.chain_offset_[j], k = p.orders[j];
        for (int rr = 0; rr < k; ++rr) {
            const int i = o + rr;
            const double x = B.x0_[i];
            for (int side = -1; side <= 1; side += 2) {
                double& b = side > 0 ? state_hi_[i] : state_lo_[i];
                if (!isfinite(b)) continue;
                double pk = x;                           // v unbounded: the peak tends to x0
                if (!v_range_ok_) {
                    if (side * (x - b) <= exit_tol(i, b)) continue;
                    r.converged = false; r.cost = HUGE_VAL; r.iterations = 0;
                    r.failure = "x0 outside the state box, M singular (no relaxation)";
                    return false;
                }
                const double v = side > 0 ? v_lo_[j] : v_hi_[j];   // braking towards the inside
                if (isfinite(v)) {
                    double P[MAXK + 1] = {}, d[MAXK], rt[MAXK + 1];
                    for (int l = rr; l < k; ++l) P[l - rr] = B.x0_[o + l] / factorial(l - rr);
                    P[k - rr] = v / factorial(k - rr);
                    for (int l = 1; l <= k - rr; ++l) d[l - 1] = l * P[l];
                    const int nr = poly_roots(d, k - rr, T, rt);
                    rt[nr] = T;                          // the peak: at 0 (x), a stationary point or T
                    for (int q = 0; q <= nr; ++q) { const double f = poly_eval(P, k - rr + 1, rt[q]); if (side * f > side * pk) pk = f; }
                }
                if (side * (pk - b) <= exit_tol(i, b)) continue;
                b = pk;
                r.x0_relaxed = true;
            }
        }
    }
    return true;
}

bool StateSolver::solve(StateResult& r) {
    FLATMPC_PROF_SCOPE(S_SOLVE);
    from_solved_ = false;
    saturation_mode_ = true;                                         // the math solver (saturation + square Newton)
    homotopy_s_ = 1.0;
    iterations_ = 0;
    budget_ = 1 << 30;
    r.steps = 0;
    r.outer = 0;
    r.converged = false;
    r.cost = HUGE_VAL;
    if (!relax_bounds(r) || !cold_solve(r)) return false;
    return homotopy(r);
}

double StateSolver::top_state_at(const double* c, const double* y, int j, double t) const {
    const Evaluation& e = evals_[0];
    double top = tier1_.x0_[tier1_.chain_offset_[j] + tier1_.problem_->orders[j] - 1], V[MAXM][4], av[4];
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1;
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        if (t0 >= t) break;
        const double L = fmin(t1, t) - t0;
        if (!(L > 0)) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        taylor_shift(V[j], 4, t0, av);
        top += (((av[3] * L / 4 + av[2] / 3) * L + av[1] / 2) * L + av[0]) * L;
    }
    return top;
}

// The free state's local maxima of side (top_j - b) (where an arc holds j, f = 0 by construction: no birth there):
// interior ones (side v_j falling through 0), a plateau's end (v_j zero to its accuracy at a breakpoint), and T if
// rising into it. near < 0: the largest; else the one nearest near (a birth's lobe, tracked in s)
double StateSolver::free_peak(const double* y, int j, int side, double near, double* tw) const {
    const Evaluation& e = evals_[0];
    const double b = bound_now(j, side);
    double c[MAXN], V[MAXM][4], av[4], fp[5], best = -HUGE_VAL, bd = HUGE_VAL;
    poly_coeffs(y, c);
    double top = tier1_.x0_[tier1_.chain_offset_[j] + tier1_.problem_->orders[j] - 1];
    *tw = -1.0;
    auto cand = [&](double t, double f) {
        if (near < 0.0 ? f > best : fabs(t - near) < bd) { best = f; bd = fabs(t - near); *tw = t; }
    };
    for (int a = 0; a < e.narcs; ++a) {
        double t0, t1;
        tier1_.arc_span(e.tau, e.narcs, a, &t0, &t1);
        const double L = t1 - t0;
        if (!(L > 0)) continue;
        v_on_arc(e.S, e.tau, e.narcs, a, c, y, state_arcs_, num_state_arcs_, V);
        taylor_shift(V[j], 4, t0, av);
        fp[0] = side * (top - b);
        for (int p = 0; p < 4; ++p) fp[p + 1] = side * av[p] / (p + 1);
        top = side * poly_eval(fp, 5, L) + b;
        if (e.S[a] & (1u << (8 + j))) continue;
        double red[4];
        int k;
        const double tol = ROWTOL * poly_scale(V[j], 4, t1);
        const int rl = strip_root(av, 4, L, tol, red, &k);
        if (rl > 0) {
            Cross cr;
            crossings(red, rl, k, L, tol, cr);
            for (int i = 0; i < cr.n; ++i) {
                const double x = cr.root[i];
                if (x > 0 && x < L && side * poly_deriv(av, x) < 0) cand(t0 + x, poly_eval(fp, 5, x));
            }
        }
        const double vL = side * poly_eval(av, 4, L);
        const bool pin1 = a + 1 < e.narcs && (e.S[a + 1] & (1u << (8 + j)));
        if (!pin1 && (fabs(vL) <= tol || (a + 1 == e.narcs && vL > 0))) cand(t1, poly_eval(fp, 5, L));
    }
    return best;
}

// Event homotopy from the arc-free plan in r (solve's fallback). Steps in s on the junction solver (no saturation: its
// touch / arc / death events); a new violation apart from the arcs (run: a birth) is located in s, where the bound's
// free maximum g(s) (peak) reaches 0 (Illinois to the box acceptance), and born there as an interior touch at the peak
// with atom 0 (the impulse: regular in s where a new arc of length 0 is not), which the corrector carries and grow_touch()
// widens into its arc.
bool StateSolver::event_homotopy(StateResult& r, double s0) {
    HomotopyClient h{*this, r, 0, {}, {}};
    const int n = tier1_.n_;
    h.accept();                                          // the start point: r (arc-free at s0 = 0)
    if (s0 <= 0.0) { homotopy_s_ = 1.0; start_homotopy(h.accepted_y); }           // s = 0: each bound at the arc-free plan's peak over its target
    saturation_mode_ = false;
    births_as_events_ = true;
    // step floor: s resolved to the box acceptance (the bound moves by TOL_X of its range): finer than the bound
    // homotopy's policy floor, the events it located too late (a gap closing past a merge, an arc dying in one step)
    const double hmin = TOL_X;
    double s = s0, ds = 1.0 - s0;
    int births = 0;
    bool done = false;
    while (iterations_ < budget_) {
        const double s1 = fmin(s + ds, 1.0);
        h.back(); h.predict(s, s1); birth_chain_ = -1;
        if (h.correct(s1, false)) {
            if (s1 >= 1.0) { done = true; break; }
            h.accept(); s = s1; ds = fmin(2 * ds, 1.0 - s);
            continue;
        }
        // a birth whose lobe lies on an arc of its bound at s: that arc died within the step (too long), no birth
        for (int q = 0; q < h.accepted_num_arcs && birth_chain_ >= 0; ++q)
            if (h.accepted_arcs[q].chain == birth_chain_ && h.accepted_arcs[q].side == birth_side_ && h.accepted_arcs[q].t1 <= birth_time_ && birth_time_ <= h.accepted_arcs[q].t2) birth_chain_ = -1;
        if (birth_chain_ < 0) {
            // two arcs on one bound growing together: the step may cross their merge (gap 0, no junction order there).
            // Retry it with the closest such pair as one arc (kept only if it converges)
            int mq = -1, mo = -1;
            for (int q = 0; q < h.accepted_num_arcs; ++q)
                for (int o = 0; o < h.accepted_num_arcs; ++o)
                    if (o != q && h.accepted_arcs[o].chain == h.accepted_arcs[q].chain && h.accepted_arcs[o].side == h.accepted_arcs[q].side && !h.accepted_arcs[q].touch_point && !h.accepted_arcs[o].touch_point &&
                        h.accepted_arcs[o].t1 >= h.accepted_arcs[q].t2 && (mq < 0 || h.accepted_arcs[o].t1 - h.accepted_arcs[q].t2 < h.accepted_arcs[mo].t1 - h.accepted_arcs[mq].t2)) { mq = q; mo = o; }
            if (mq >= 0) {
                h.back();
                r.state_arcs[mq].t2 = r.state_arcs[mo].t2; r.state_arcs[mq].to_end = r.state_arcs[mo].to_end;
                for (int i = mo; i + 1 < r.num_state_arcs; ++i) { r.state_arcs[i] = r.state_arcs[i + 1]; r.y[n + i] = r.y[n + i + 1]; }
                --r.num_state_arcs;
                birth_chain_ = -1;
                if (h.correct(s1, false)) {
                    if (s1 >= 1.0) { done = true; break; }
                    h.accept(); s = s1; ds = fmin(2 * ds, 1.0 - s);
                    continue;
                }
            }
            if ((ds *= 0.5) < hmin) break;
            continue;
        }
        // a birth in (s, s1]: g(lo) < 0, g(hi) > 0 (wl, wh: Illinois weights of the end kept twice)
        int j = birth_chain_, sd = birth_side_, last = 0;
        double lo = s, hi = s1, ghi = birth_peak_, glo = 0.0, wl = 0.0, wh = ghi, tw = -1.0, btw = birth_time_;   // btw: the lobe's time
        bool lost = false, relo = true;
        // Illinois has no worst-case rate: the bracket must halve at least every two steps (else this step bisects), so
        // hi - lo <= TEPS ends the search within 2 log2(1 / TEPS) steps (no cap)
        double wref = hi - lo;
        for (int it = 0; !lost; ++it) {
            if (relo) {                                  // g at lo for this bound (its plan is the accepted one)
                h.back(); birth_chain_ = -1;
                if (!h.correct(lo, false)) { lost = true; break; }
                glo = wl = free_peak(r.y, j, sd, btw, &tw);
                relo = false;
            }
            if (glo >= -top_state_tol(j, bound_now(j, sd))) break;
            if (hi - lo <= TEPS) { lost = true; break; }
            double sm = (lo * wh - hi * wl) / (wh - wl);
            if (!(sm > lo && sm < hi)) sm = 0.5 * (lo + hi);
            if (it & 1) { if (hi - lo > 0.5 * wref) sm = 0.5 * (lo + hi); wref = hi - lo; }
            h.back(); h.predict(s, sm); birth_chain_ = -1;
            if (h.correct(sm, false)) {
                h.accept(); s = lo = sm; glo = wl = free_peak(r.y, j, sd, btw, &tw);
                btw = tw;
                if (last == -1) wh *= 0.5;
                last = -1;
            } else if (birth_chain_ >= 0) {
                hi = sm; ghi = wh = birth_peak_; btw = birth_time_;
                if (birth_chain_ != j || birth_side_ != sd) { j = birth_chain_; sd = birth_side_; relo = true; last = 0; continue; }   // another bound's, earlier
                if (last == 1) wl *= 0.5;
                last = 1;
            } else lost = true;
        }
        if (lost || ++births > 4 * MAXSA || r.num_state_arcs >= MAXSA) break;
        StateArc a{};                                    // born at s: a touch at the peak, atom 0
        // a peak at T (the state still rising there) has no right side: the terminal touch (its multiplier the terminal
        // atom), not an interior one
        a.chain = (int8_t)j; a.side = (int8_t)sd; a.from_start = false; a.to_end = tw >= tier1_.problem_->T; a.touch_point = !a.to_end;
        a.t1 = a.t2 = a.to_end ? tier1_.problem_->T : tw; a.b = bound_now(j, sd);
        r.state_arcs[r.num_state_arcs] = a; r.y[n + r.num_state_arcs] = 0.0; ++r.num_state_arcs;
        birth_chain_ = -1;
        if (!h.correct(s, false)) break;
        h.accept();
        ds = fmax(hi - s, hmin);
    }
    if (!done) {
        report_stall(r, s);
        h.back();
        homotopy_s_ = s;
        num_state_arcs_ = r.num_state_arcs;
        for (int q = 0; q < num_state_arcs_; ++q) state_arcs_[q] = r.state_arcs[q];
        if (evaluate(r.y, evals_[0], false)) fill_result(r);
        r.converged = false;
    }
    saturation_mode_ = true;
    births_as_events_ = false;
    homotopy_s_ = 1.0;
    step_cannot_halve_ = true;
    r.iterations = iterations_;
    return r.converged;
}

void StateSolver::eval_u(const StateResult& r, double t, double u[MAXM]) const {
    const double T = tier1_.problem_->T;
    if (t < 0.0) t = 0.0;
    if (t > T) t = T;
    int a = 0;
    while (a < r.narcs - 1 && t >= r.tau[a]) ++a;
    double c[MAXN], V[MAXM][4];
    poly_coeffs(r.y, c);
    v_on_arc(r.S, r.tau, r.narcs, a, c, r.y, r.state_arcs, r.num_state_arcs, V);
    for (int j = 0; j < tier1_.m_; ++j) u[j] = poly_eval(V[j], 4, t);
}

// exact: per arc, the chain states are Taylor-shifted and the cubic v integrated in closed form
void StateSolver::eval_x(const StateResult& r, double t, double x[MAXN]) const {
    const Solver& B = tier1_;
    const double T = B.problem_->T;
    if (t < 0.0) t = 0.0;
    if (t > T) t = T;
    for (int i = 0; i < B.n_; ++i) x[i] = B.x0_[i];
    double c[MAXN], V[MAXM][4], av[4], s[MAXK];
    poly_coeffs(r.y, c);
    for (int a = 0; a < r.narcs; ++a) {
        double t0, t1;
        tier1_.arc_span(r.tau, r.narcs, a, &t0, &t1);
        if (t0 >= t) break;
        const double h = fmin(t1, t) - t0;
        v_on_arc(r.S, r.tau, r.narcs, a, c, r.y, r.state_arcs, r.num_state_arcs, V);
        for (int j = 0; j < B.m_; ++j) {
            const int k = B.problem_->orders[j], o = B.chain_offset_[j];
            taylor_shift(V[j], 4, t0, av);
            for (int rr = 0; rr < k; ++rr) {
                double acc = 0.0;
                for (int l = rr; l < k; ++l) acc += x[o + l] * ipow(h, l - rr) / factorial(l - rr);
                const int mm = k - 1 - rr;                   // int (t-s)^mm/mm! (s-t0)^i ds = i! h^(mm+i+1)/(mm+i+1)!
                for (int i = 0; i < 4; ++i) acc += av[i] * factorial(i) * ipow(h, mm + i + 1) / factorial(mm + i + 1);
                s[rr] = acc;
            }
            for (int rr = 0; rr < k; ++rr) x[o + rr] = s[rr];
        }
    }
}

bool StateSolver::mean_u(const StateResult& r, double t0, double t1, double u[MAXM]) const {
    FLATMPC_PROF_SCOPE(S_MEAN_U);
    if (r.narcs < 1 || !(t1 > t0)) return false;
    double c[MAXN], V[MAXM][4], av[4], acc[MAXM] = {0.0, 0.0, 0.0, 0.0};
    poly_coeffs(r.y, c);
    for (int a = 0; a < r.narcs; ++a) {
        double a0, a1;
        tier1_.arc_span(r.tau, r.narcs, a, &a0, &a1);
        const double lo = fmax(t0, a0), hi = fmin(t1, a1);
        if (!(hi > lo)) continue;
        v_on_arc(r.S, r.tau, r.narcs, a, c, r.y, r.state_arcs, r.num_state_arcs, V);
        const double h = hi - lo;
        for (int j = 0; j < tier1_.m_; ++j) {
            taylor_shift(V[j], 4, lo, av);
            acc[j] += (((av[3] * h / 4 + av[2] / 3) * h + av[1] / 2) * h + av[0]) * h;
        }
    }
    for (int j = 0; j < tier1_.m_; ++j) u[j] = acc[j] / (t1 - t0);
    return true;
}

}  // namespace flatmpc

#endif  // !FLATMPC_NO_STATE && !FLATMPC_FLOAT
