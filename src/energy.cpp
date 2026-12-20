// Tier 1: energy cost (Q = 0) with an input box. See include/flatmpc/energy.hpp.
#include "../include/flatmpc/flatmpc.hpp"
#include "internal.hpp"
#include "setup.hpp"

#include <math.h>
#include <string.h>

namespace flatmpc {
using namespace detail;

namespace {
const real TEPS_R = 4 * EPS;   // a time relative to T to rounding in working precision (tiers 2 and 3's TEPS in real)
}

bool Solver::setup(const Problem& p) {
    FLATMPC_PROF_SCOPE(E_SETUP);
    setup_error_ = detail::check_problem(p);
    return !setup_error_ && setup_tables(p);
}

bool Solver::setup_tables(const Problem& p) {
    problem_ = &p;
    m_ = p.m;
    n_ = 0;
    for (int j = 0; j < m_; ++j) {
        chain_offset_[j] = n_;
        n_ += p.orders[j];
    }
    // Q = 0: energy path (polynomial costate; any R, optional Qf); else general LQ cost
    has_state_cost_ = false;
    r_is_identity_ = true;
    has_terminal_cost_ = p.has_cost && p.has_Qf;
    if (p.has_cost) {
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j < n_; ++j)
                if (p.Q[i][j] != 0.0) has_state_cost_ = true;
        for (int i = 0; i < m_; ++i)
            for (int j = 0; j < m_; ++j)
                if (p.R[i][j] != ((i == j) ? 1.0 : 0.0)) r_is_identity_ = false;
    }
    if (has_state_cost_) return true;                      // general cost: use GeneralSolver
    // R = Lc Lc^T: with vt = Lc^T v the cost is |vt|^2 and the rows act on vt (M Lc^-T)
    if (r_is_identity_) {                                      // R = I: no factor (vt = v)
        for (int i = 0; i < m_; ++i)
            for (int j = 0; j < m_; ++j) { Lc_[i][j] = 0.0; Lci_[i][j] = (i == j) ? 1.0 : 0.0; }
    } else {
        if (!r_factor(p, m_, Lc_)) { setup_error_ = FLATMPC_STR("R not SPD"); return false; }
        for (int j = 0; j < m_; ++j)                 // Lci = Lc^-1, column j by forward substitution
            for (int i = 0; i < m_; ++i) {
                real s = (i == j) ? 1.0 : 0.0;
                for (int k = 0; k < i; ++k) s -= Lc_[i][k] * Lci_[k][j];
                Lci_[i][j] = s / Lc_[i][i];
            }
    }
    real Mrow[MAXM][MAXM];
    for (int r = 0; r < m_; ++r)
        for (int j = 0; j < m_; ++j) {
            real s = 0.0;
            for (int k = 0; k < m_; ++k) s += p.M[r][k] * Lci_[j][k];
            Mrow[r][j] = r_is_identity_ ? p.M[r][j] : s;
        }
    const auto ma = [&](int r, int j) -> real {        // Mrow's terms
        if (r_is_identity_) return fabs(p.M[r][j]);
        real sa = 0.0;
        for (int k = 0; k < m_; ++k) sa += fabs(p.M[r][k] * Lci_[j][k]);
        return sa;
    };
    // Qf = Cf^T Cf (scale-free semidefinite factor, psd_factor)
    for (int i = 0; i < MAXN * MAXN; ++i) Cf_[i] = 0.0;
    if (has_terminal_cost_ && !psd_factor(p.Qf, n_, Cf_)) { setup_error_ = FLATMPC_STR("Qf not PSD"); return false; }
    if ((setup_error_ = build_rows(p, Mrow, ma, rows_, rhs_, bound_finite_, row_norm2_, &R_, (real)0.0))) return false;
    // no finite bound, or all exactly 0 (e.g. only u >= 0): the box has no scale of its own (homogeneous problem), 1 in input units
    if (!(R_ > 0.0)) R_ = 1.0;
    // candidate active sets, sorted by size
    num_sets_ = 0;
    for_sets(m_, bound_finite_, [&](uint16_t S) { candidate_sets_[num_sets_++] = S; return false; });
    // max_running_cost_: 1/2 v^T R v is convex, so its max over the box {lo <= M v <= hi} is at a vertex v = M^-1 u
    max_running_cost_ = HUGE_VAL;
    for (int i = 0; i < n_; ++i) stop_scale_[i] = fabs((real)p.xf[i]);
    real V[MAXM * ((1 << MAXM) + MAXM)];
    if (box_vertices(p, rhs_, bound_finite_, V)) {
        const int nv = 1 << m_, ld = nv + m_;
        max_running_cost_ = 0.0;
        for (int k = 0; k < nv; ++k) {
            real v[MAXM], q = 0.0;
            for (int j = 0; j < m_; ++j) v[j] = V[j * ld + k];
            for (int j = 0; j < m_; ++j) q += 0.5 * v[j] * (r_is_identity_ ? v[j] : r_times(j, v));
            max_running_cost_ = fmax(max_running_cost_, q);
        }
        box_reach(p, V, stop_scale_);
    }
    box_is_identity_ = p.has_bounds != 0 && r_is_identity_;
    for (int r = 0; r < m_; ++r)
        for (int j = 0; j < m_; ++j)
            if (p.M[r][j] != ((r == j) ? 1.0 : 0.0)) box_is_identity_ = false;
    // c = Lm nu with w(t) = (e^{A(T-t)} B)^T nu
    for (int i = 0; i < MAXN * MAXN; ++i) { Lm_[i] = 0.0; Linv_[i] = 0.0; }
    for (int j = 0; j < m_; ++j) {
        const int k = p.orders[j], o = chain_offset_[j];
        for (int r = 0; r < k; ++r) {
            const int mm = k - 1 - r;
            for (int q = 0; q <= mm; ++q) {
                const real binom = factorial(mm) / (factorial(q) * factorial(mm - q));
                Lm_[(o + q) * MAXN + (o + r)] =
                    binom * ipow(p.T, mm - q) * ((q % 2) ? -1.0 : 1.0) / factorial(mm);
            }
        }
    }
    {
        real A[MAXN * MAXN];
        for (int i = 0; i < MAXN * MAXN; ++i) A[i] = Lm_[i];
        for (int i = 0; i < n_; ++i) Linv_[i * MAXN + i] = 1.0;
        if (!lu_solve(A, n_, MAXN, Linv_, n_, MAXN)) { setup_error_ = FLATMPC_STR("internal: Lm singular"); return false; }
    }
    return set_x0(p.x0);
}

bool Solver::set_x0(const double* x0) {
    for (int i = 0; i < n_; ++i) {
        if (!isfinite(x0[i])) return false;
        x0_[i] = x0[i];
    }
    free_response((real)problem_->T, free_response_);
    for (int i = 0; i < n_; ++i) {
        real s = 0.0;
        for (int j = i; j < n_; ++j) s += Cf_[i * MAXN + j] * ((real)problem_->xf[j] - free_response_[j]);
        g_[i] = s;
    }
    return true;
}

void Solver::w_at(const real* c, real t, real* w) const {
    for (int j = 0; j < m_; ++j) {
        real s = 0.0, tp = 1.0;
        for (int k = 0; k < problem_->orders[j]; ++k) { s += c[chain_offset_[j] + k] * tp; tp *= t; }
        w[j] = s;
    }
}

void Solver::input_response(real dt, real K[MAXN][MAXM]) const {
    for (int i = 0; i < n_; ++i)
        for (int j = 0; j < m_; ++j) K[i][j] = 0.0;
    for (int j = 0; j < m_; ++j) {
        int k = problem_->orders[j];
        for (int r = 0; r < k; ++r) K[chain_offset_[j] + r][j] = ipow(dt, k - 1 - r) / factorial(k - 1 - r);
    }
}

void Solver::free_response(real dt, real* s) const {
    for (int j = 0; j < m_; ++j) {
        int k = problem_->orders[j], o = chain_offset_[j];
        for (int r = 0; r < k; ++r) {
            real acc = 0.0;
            for (int l = r; l < k; ++l) acc += ipow(dt, l - r) / factorial(l - r) * x0_[o + l];
            s[o + r] = acc;
        }
    }
}

bool Solver::affine(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const {
    int idx[MAXM], na;
    real X[MAXM * (MAXM + 1)];
    return project(rows_, rhs_, m_, S, false, P, q, X, idx, &na);
}

bool Solver::projection(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const {
    if (!affine(S, P, q)) return false;
    if (r_is_identity_) return true;
    real Pt[MAXM][MAXM], qt[MAXM];               // back to v = Lc^-T vt
    for (int a = 0; a < m_; ++a) {
        qt[a] = q[a];
        for (int b = 0; b < m_; ++b) {
            real t = 0.0;
            for (int k = 0; k < m_; ++k) t += P[a][k] * Lci_[k][b];
            Pt[a][b] = t;
        }
    }
    for (int a = 0; a < m_; ++a) {
        real t = 0.0;
        for (int k = 0; k < m_; ++k) t += Lci_[k][a] * qt[k];
        q[a] = t;
        for (int b = 0; b < m_; ++b) {
            t = 0.0;
            for (int k = 0; k < m_; ++k) t += Lci_[k][a] * Pt[k][b];
            P[a][b] = t;
        }
    }
    return true;
}

bool Solver::valid_sequence(const uint16_t* S, int n) const {
    real P[MAXM][MAXM], q[MAXM];
    for (int i = 0; i < n; ++i)
        if (!affine(S[i], P, q)) return false;
    return true;
}

void Solver::v_at(const real P[MAXM][MAXM], const real* q, const real* c, real t, real* v) const {
    real w[MAXM];
    w_at(c, t, w);
    for (int i = 0; i < m_; ++i) {
        real s = q[i];
        for (int j = 0; j < m_; ++j) s += P[i][j] * w[j];
        v[i] = s;
    }
}

void Solver::assemble(const uint16_t* S, const real* tau, int n, real* G, real* h) const {
    FLATMPC_PROF_SCOPE(E_ASSEMBLE);
    // s(T) = G c + h ; G is also the exact Jacobian ds(T)/dc. Row i of e^{A(T-t)} B has one
    // nonzero, (T-t)^(k-1-r)/(k-1-r)! in column l (state i = entry r of chain l, order k).
    real P[MAXM][MAXM], q[MAXM], KP[MAXM], tp[MAXK];
    memset(G, 0, sizeof(real) * MAXN * MAXN);
    for (int i = 0; i < n_; ++i) h[i] = free_response_[i];
    for (int a = 0; a < n; ++a) {
        real t0, t1;
        arc_span(tau, n, a, &t0, &t1);
        if (!(t1 > t0)) continue;
        projection(S[a], P, q);
        const real hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            const real t = t0 + hw * (GL_X[g] + 1.0);
            const real wg = GL_W[g] * hw;
            tp[0] = 1.0;
            for (int k = 1; k < MAXK; ++k) tp[k] = tp[k - 1] * t;
            for (int l = 0; l < m_; ++l) {
                const int k = problem_->orders[l];
                for (int r = 0; r < k; ++r) {
                    const int i = chain_offset_[l] + r;
                    const real K = ipow((real)problem_->T - t, k - 1 - r) / factorial(k - 1 - r);
                    for (int j = 0; j < m_; ++j) KP[j] = wg * (K * P[l][j]);
                    h[i] += wg * (K * q[l]);
                    for (int j = 0; j < m_; ++j)
                        for (int kk = 0; kk < problem_->orders[j]; ++kk) G[i * MAXN + chain_offset_[j] + kk] += KP[j] * tp[kk];
                }
            }
        }
    }
}

// uses G_ and W_
bool Solver::solve_coeffs(const uint16_t* S, const real* tau, int n, real* c) const {
    FLATMPC_PROF_SCOPE(E_SOLVE_COEFFS);
    real h[MAXN];
    real* M = G_;
    assemble(S, tau, n, G_, h);
    for (int i = 0; i < n_; ++i) h[i] = (real)problem_->xf[i] - h[i];
    if (has_terminal_cost_) {
        real b[MAXN];
        for (int i = 0; i < n_; ++i) {
            b[i] = 0.0;
            for (int k = 0; k < n_; ++k) b[i] += (real)problem_->Qf[i][k] * h[k];
            for (int j = 0; j < n_; ++j) {
                real t = Linv_[i * MAXN + j];
                for (int k = 0; k < n_; ++k) t += (real)problem_->Qf[i][k] * G_[k * MAXN + j];
                W_[i * MAXN + j] = t;
            }
        }
        for (int i = 0; i < n_; ++i) h[i] = b[i];
        M = W_;
    }
    if (!lu_solve(M, n_, MAXN, h, 1, 1)) return false;
    for (int i = 0; i < n_; ++i) c[i] = h[i];
    return true;
}

real Solver::cost(const uint16_t* S, const real* tau, int n, const real* c) const {
    FLATMPC_PROF_SCOPE(E_COST);
    real J = 0.0, v[MAXM], P[MAXM][MAXM], q[MAXM];
    for (int a = 0; a < n; ++a) {
        real t0, t1;
        arc_span(tau, n, a, &t0, &t1);
        projection(S[a], P, q);
        const real hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            v_at(P, q, c, t0 + hw * (GL_X[g] + 1.0), v);
            real s = 0.0;
            for (int j = 0; j < m_; ++j) s += r_is_identity_ ? v[j] * v[j] : v[j] * r_times(j, v);
            J += 0.5 * GL_W[g] * hw * s;
        }
    }
    if (has_terminal_cost_) {
        real h[MAXN], e[MAXN];
        assemble(S, tau, n, G_, h);
        for (int i = 0; i < n_; ++i) {
            e[i] = h[i] - (real)problem_->xf[i];
            for (int j = 0; j < n_; ++j) e[i] += G_[i * MAXN + j] * c[j];
        }
        for (int i = 0; i < n_; ++i) {   // 1/2 |Cf e|^2: e^T Qf e cancels to below 0 for an ill-conditioned Qf
            real s = 0.0;
            for (int j = i; j < n_; ++j) s += Cf_[i * MAXN + j] * e[j];
            J += 0.5 * s * s;
        }
    }
    return J;
}

bool Solver::solve(Result& R) { return start(R, -1); }
bool Solver::solve_warm(Result& R, int max_its, double dt) {
    FLATMPC_PROF_SCOPE(E_WARM);
    if (!isfinite(dt)) { R.converged = false; R.failure = FLATMPC_STR("dt not finite"); return false; }
    if (dt != 0.0 && !has_state_cost_) shift_warm(R, (real)dt);
    return start(R, max_its);
}

bool Solver::start(Result& R, int warm_its) {
    FLATMPC_PROF_SCOPE(E_SOLVE);
    R.converged = false;
    R.failure = FLATMPC_STR("general cost: use GeneralSolver");
    if (has_state_cost_) return false;                       // general cost: use GeneralSolver
    R.backtracks = 0;
    R.degenerate_events = 0;
    R.box_fast_path = false;
    R.reduced = false;
    capacity_exceeded_ = false;
    return solve_newton(R, warm_its);
}

void Solver::eval_u(const Result& R, double t, double u[MAXM]) const {
    if (t < 0.0) t = 0.0;
    if (t > (real)problem_->T) t = (real)problem_->T;
    int a = 0;
    while (a < R.narcs - 1 && t >= R.tau[a]) ++a;
    real P[MAXM][MAXM], q[MAXM];
    projection(R.S[a], P, q);
    real v[MAXM];
    v_at(P, q, R.c, (real)t, v);
    for (int j = 0; j < m_; ++j) u[j] = v[j];
}

void Solver::eval_x(const Result& R, double td, double xd[MAXN]) const {
    real t = (real)td, x[MAXN];
    if (t < 0.0) t = 0.0;
    if (t > (real)problem_->T) t = (real)problem_->T;
    free_response(t, x);
    real K[MAXN][MAXM], v[MAXM], P[MAXM][MAXM], q[MAXM];
    for (int a = 0; a < R.narcs; ++a) {
        real t0, t1;
        arc_span(R.tau, R.narcs, a, &t0, &t1);
        if (t0 >= t) break;
        if (t1 > t) t1 = t;
        projection(R.S[a], P, q);
        const real hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            const real tt = t0 + hw * (GL_X[g] + 1.0);
            v_at(P, q, R.c, tt, v);
            input_response(t - tt, K);
            for (int i = 0; i < n_; ++i) {
                real s = 0.0;
                for (int j = 0; j < m_; ++j) s += K[i][j] * v[j];
                x[i] += GL_W[g] * hw * s;
            }
        }
    }
    for (int i = 0; i < n_; ++i) xd[i] = x[i];
}

bool Solver::mean_u(const Result& R, double t0d, double t1d, double u[MAXM]) const {
    FLATMPC_PROF_SCOPE(E_MEAN_U);
    const real t0 = (real)t0d, t1 = (real)t1d;
    if (R.narcs < 1 || !(t1 > t0)) return false;
    real acc[MAXM] = {0.0, 0.0, 0.0, 0.0}, v[MAXM], P[MAXM][MAXM], q[MAXM];
    for (int a = 0; a < R.narcs; ++a) {             // v is a cubic per arc: 4-point Gauss is exact
        real a0, a1;
        arc_span(R.tau, R.narcs, a, &a0, &a1);
        const real lo = fmax(t0, a0), hi = fmin(t1, a1);
        if (!(hi > lo)) continue;
        projection(R.S[a], P, q);
        const real hw = 0.5 * (hi - lo);
        for (int g = 0; g < 4; ++g) {
            v_at(P, q, R.c, lo + hw * (GL_X[g] + 1.0), v);
            for (int j = 0; j < m_; ++j) acc[j] += GL_W[g] * hw * v[j];
        }
    }
    for (int j = 0; j < m_; ++j) u[j] = acc[j] / (t1 - t0);
    return true;
}

int Solver::switch_times(const Result& R, double* out, int maxout) const {
    int k = 0;
    for (int a = 0; a + 1 < R.narcs && k < maxout; ++a) out[k++] = R.tau[a];
    return k;
}


void Solver::row_polys(uint16_t S, const real* c, real phi[2 * MAXM][4],
                       bool has[2 * MAXM]) const {
    real Wc[MAXM][4];
    for (int j = 0; j < m_; ++j)
        for (int p = 0; p < 4; ++p) {
            real s = 0.0;
            for (int k = 0; k <= j; ++k) s += Lci_[j][k] * ((p < problem_->orders[k]) ? c[chain_offset_[k] + p] : 0.0);
            Wc[j][p] = s;
        }
    int idx[MAXM], na = 0;
    {                                                 // own scope: stack shared with the block below
        real P[MAXM][MAXM], q[MAXM], V[MAXM][4];
        affine(S, P, q);
        for (int i = 0; i < m_; ++i)
            for (int p = 0; p < 4; ++p) {
                real s = (p == 0) ? q[i] : 0.0;
                for (int j = 0; j < m_; ++j) s += P[i][j] * Wc[j][p];
                V[i][p] = s;
            }
        for (int key = 0; key < 2 * m_; ++key) {
            has[key] = false;
            if (!bound_finite_[key]) continue;
            has[key] = true;
            if (S & (1u << key)) { idx[na++] = key; continue; }
            for (int p = 0; p < 4; ++p) {
                real s = 0.0;
                for (int j = 0; j < m_; ++j) s += rows_[key][j] * V[j][p];
                phi[key][p] = s - ((p == 0) ? rhs_[key] : 0.0);
            }
        }
    }
    if (na > 0) {
        real G[MAXM * MAXM], X[MAXM * 4];
        for (int a = 0; a < na; ++a) {
            for (int b = 0; b < na; ++b) {
                real g = 0.0;
                for (int j = 0; j < m_; ++j) g += rows_[idx[a]][j] * rows_[idx[b]][j];
                G[a * MAXM + b] = g;
            }
            for (int p = 0; p < 4; ++p) {
                real s = 0.0;
                for (int j = 0; j < m_; ++j) s += rows_[idx[a]][j] * Wc[j][p];
                X[a * 4 + p] = s - ((p == 0) ? rhs_[idx[a]] : 0.0);
            }
        }
        if (!lu_solve(G, na, MAXM, X, 4, 4)) {
            for (int a = 0; a < na; ++a) has[idx[a]] = false;
            return;
        }
        for (int a = 0; a < na; ++a)
            for (int p = 0; p < 4; ++p) phi[idx[a]][p] = -X[a * 4 + p] * row_norm2_[idx[a]];
    }
}

// ev: rows of a walk event, zero at t by construction (as in the tier-2 walk): their sign is that of the derivatives
bool Solver::lex_valid(uint16_t S, const real* c, real t, uint16_t ev, real phi[2 * MAXM][4], bool has[2 * MAXM]) const {
    real b[4];
    row_polys(S, c, phi, has);
    const real T = (real)problem_->T;
    for (int key = 0; key < 2 * m_; ++key) {
        if (!has[key]) continue;
        taylor_shift(phi[key], 4, t, b);
        if ((ev >> key) & 1u) b[0] = 0.0;
        const real tol = event_tol(poly_scale(b, 4, T));
        for (int i = 0; i < 4; ++i) {
            if (fabs(b[i]) * ipow(T, i) > tol) {
                if (b[i] > 0) return false;
                break;
            }
        }
    }
    return true;
}

bool Solver::lex_active_set(const real* c, real t, uint16_t ev, uint16_t guess, uint16_t* out, real phi[2 * MAXM][4],
                     bool has[2 * MAXM]) const {
    if (guess != 0xFFFFu && valid_set(guess, m_, bound_finite_) && lex_valid(guess, c, t, ev, phi, has)) { *out = guess; return true; }
    for (int i = 0; i < num_sets_; ++i)
        if (lex_valid(candidate_sets_[i], c, t, ev, phi, has)) { *out = candidate_sets_[i]; return true; }
    return false;
}

bool Solver::walk(const real* c, Evaluation& e) {
    FLATMPC_PROF_SCOPE(E_WALK);
    e.ndeg = 0;
    if (box_is_identity_) return walk_box(c, e);
    const real T = (real)problem_->T;
    // G_ is free during the walk (evaluate refills it after); phi is also lex_active_set's scratch (dead there)
    real (*const phi)[4] = reinterpret_cast<real (*)[4]>(G_);
    bool has[2 * MAXM];
    uint16_t S;
    if (!lex_active_set(c, 0.0, 0, 0, &S, phi, has)) return false;   // (a) initial set: one-sided KKT at 0+
    int ns = 0, stall = 0;
    e.S[ns++] = S;
    real t = 0.0;
    uint16_t zev = 0;                                // rows of the last event: zero at t by construction
    for (;;) {
        const real L = T - t;
        row_polys(S, c, phi, has);
        real rootk[2 * MAXM];
        bool simplek[2 * MAXM], evk[2 * MAXM];
        uint16_t imm;                                // rows already beyond tolerance at t: not zero there
        const real s1 = first_event(phi, has, 2 * m_, zev, t, L, T, R_, rootk, simplek, evk, &imm);
        if (s1 == (real)HUGE_VAL || t + s1 >= T * (1 - TEPS_R)) break;
        t += s1;
        if (!walk_next(
                2 * m_,
                [&](int q, int* key, real* root, bool* simple) {
                    if (!evk[q]) return false;
                    *key = q; *root = rootk[q]; *simple = simplek[q];
                    return true;
                },
                s1, TEPS_R * T, imm, [&](uint16_t cand) { return valid_set(cand, m_, bound_finite_); },
                [&](uint16_t guess, uint16_t zv, uint16_t* out) {   // (b) degenerate event
                    ++e.ndeg;
                    return lex_active_set(c, t, zv, valid_set(guess, m_, bound_finite_) ? guess : 0xFFFFu, out, phi, has);
                },
                &zev, S, e.S, e.tau, t, ns, MAXARC_E, &capacity_exceeded_, stall, true))
            return false;
    }
    e.narcs = ns;
    return valid_sequence(e.S, ns);
}

bool Solver::walk_box(const real* c, Evaluation& e) {
    FLATMPC_PROF_SCOPE(E_WALK_BOX);
    // Umap = identity: v_j = clip(w_j, lo_j, hi_j) per chain, events = roots of w_j - bound.
    const real T = (real)problem_->T;
    real times[MAXARC_E];
    int nt = 0;
    for (int j = 0; j < m_; ++j) {
        for (int side = 0; side < 2; ++side) {
            const int key = 2 * j + side;
            if (!bound_finite_[key]) continue;
            const real sgn = side ? -1.0 : 1.0;
            real b[4], red[4];
            for (int p = 0; p < 4; ++p) b[p] = (p < problem_->orders[j]) ? sgn * c[chain_offset_[j] + p] : 0.0;
            b[0] -= rhs_[key];                       // rhs_ = hi (upper) or -lo (lower)
            const real tol = event_tol(poly_scale(b, 4, T));
            int k;
            const int rl = strip_root(b, 4, T, tol, red, &k);
            if (rl == 0) continue;
            Cross cr;
            crossings(red, rl, k, T, tol, cr);
            for (int i = 0; i < cr.n; ++i) {
                if (cr.root[i] >= T * (1 - TEPS_R)) continue;
                bool dup = false;
                for (int q = 0; q < nt; ++q) if (times[q] == cr.root[i]) dup = true;
                if (!dup) { if (nt >= MAXARC_E) { capacity_exceeded_ = true; return false; } times[nt++] = cr.root[i]; }
            }
        }
    }
    for (int i = 1; i < nt; ++i) {                   // insertion sort
        real x = times[i];
        int q = i - 1;
        while (q >= 0 && times[q] > x) { times[q + 1] = times[q]; --q; }
        times[q + 1] = x;
    }
    int ns = 0;
    real w[MAXM];
    for (int i = 0; i <= nt; ++i) {
        const real a = (i == 0) ? 0.0 : times[i - 1], b = (i == nt) ? T : times[i];
        w_at(c, 0.5 * (a + b), w);                   // no root inside: any interior point
        uint16_t S = 0;
        for (int j = 0; j < m_; ++j) {
            if (bound_finite_[2 * j] && w[j] > (real)problem_->hi[j]) S |= (uint16_t)(1u << (2 * j));
            else if (bound_finite_[2 * j + 1] && w[j] < (real)problem_->lo[j]) S |= (uint16_t)(1u << (2 * j + 1));
        }
        if (ns == 0 || S != e.S[ns - 1]) {
            if (ns >= MAXARC_E) { capacity_exceeded_ = true; return false; }
            if (ns > 0) e.tau[ns - 1] = a;
            e.S[ns++] = S;
        }
    }
    e.narcs = ns;
    return valid_sequence(e.S, ns);
}

real Solver::dual(const uint16_t* S, const real* tau, int n, const real* c, const real* mu, real* dabs) const {
    FLATMPC_PROF_SCOPE(E_DUAL);
    real val = 0.0, ab = 0.0;
    for (int i = 0; i < n_ && has_terminal_cost_; ++i) val += mu[i] * (g_[i] - 0.5 * mu[i]);
    for (int i = 0; i < n_ && !has_terminal_cost_; ++i) {
        real nu = 0.0, na = 0.0;
        for (int j = 0; j < n_; ++j) { nu += Linv_[i * MAXN + j] * c[j]; na += fabs(Linv_[i * MAXN + j] * c[j]); }
        val += nu * ((real)problem_->xf[i] - free_response_[i]);
        ab += na * fabs((real)problem_->xf[i] - free_response_[i]);
    }
    real w[MAXM], v[MAXM], P[MAXM][MAXM], q[MAXM];
    for (int a = 0; a < n; ++a) {
        real t0, t1;
        arc_span(tau, n, a, &t0, &t1);
        projection(S[a], P, q);
        const real hw = 0.5 * (t1 - t0);
        for (int g = 0; g < 4; ++g) {
            const real t = t0 + hw * (GL_X[g] + 1.0);
            w_at(c, t, w);
            v_at(P, q, c, t, v);
            real s = 0.0, sa = 0.0;
            for (int j = 0; j < m_; ++j) {
                const real e = 0.5 * v[j] * (r_is_identity_ ? v[j] : r_times(j, v));
                s += e - w[j] * v[j];
                sa += fabs(e) + fabs(w[j] * v[j]);
            }
            val += GL_W[g] * hw * s;
            ab += GL_W[g] * hw * sa;
        }
    }
    if (dabs) *dabs = ab;
    return val;
}

// Weak duality: a feasible problem has D <= J* <= T max_running_cost_. D above that by more than its rounding (a sum of
// n_ + 4 narcs (2 m_ + 1) terms of total size Dabs) proves that no feasible input exists (exact, no threshold).
bool Solver::infeasible(real D, real Dabs, int narcs) const {
    FLATMPC_PROF_SCOPE(E_INFEASIBLE);
    const real J = (real)problem_->T * max_running_cost_;
    return D - J > (n_ + 4 * narcs * (2 * m_ + 1) + 2) * EPS * (Dabs + J);
}

bool Solver::evaluate(const real* c, const real* mu, Evaluation& e) {
    FLATMPC_PROF_SCOPE(E_EVALUATE);
    if (!walk(c, e)) return false;
    real h[MAXN];
    assemble(e.S, e.tau, e.narcs, G_, h);
    real sc = 0.0, si[MAXN];                         // F's scale: its terms (0 only if F = 0 exactly)
    for (int i = 0; i < n_; ++i) {
        real gc = 0.0, s = 0.0;
        for (int j = 0; j < n_; ++j) { gc += G_[i * MAXN + j] * c[j]; s += fabs(G_[i * MAXN + j] * c[j]); }
        e.F[i] = gc + h[i] - (real)problem_->xf[i];
        si[i] = fmax(fabs((real)problem_->xf[i]), fmax(fabs(free_response_[i]), s + fabs(h[i] - free_response_[i])));
        sc = fmax(sc, si[i]);
    }
    if (has_terminal_cost_) {                                       // transversality: F = Cf (s(T) - xf) + mu
        // stop per row, |F_i| <= rtol a_i with a_i its own terms (state i's scale): a global max would let rows in
        // small units (per-chain scaling) stop early. e.scale = Fn / max_i |F_i| / a_i makes solve_newton's test that
        real r[MAXN], Fn = 0.0, rel = 0.0;
        for (int i = 0; i < n_; ++i) r[i] = e.F[i];
        for (int i = 0; i < n_; ++i) {
            real f = mu[i], a = fabs(mu[i]);
            for (int j = i; j < n_; ++j) { f += Cf_[i * MAXN + j] * r[j]; a += fabs(Cf_[i * MAXN + j]) * si[j]; }
            e.F[i] = f;
            Fn = fmax(Fn, fabs(f));
            if (a > 0.0) rel = fmax(rel, fabs(f) / a);
        }
        sc = rel > 0.0 ? Fn / rel : 0.0;             // rel = 0: F = 0
    }
    e.scale = sc;
    e.D = dual(e.S, e.tau, e.narcs, c, mu, &e.Dabs);
    return true;
}

real Solver::verify(const uint16_t* S, const real* tau, int n, const real* c, real* amp) const {
    FLATMPC_PROF_SCOPE(E_VERIFY);
    real worst = 0.0, box = 0.0, a_max = 0.0, phi[2 * MAXM][4], b[4], d[3], cr[2];
    bool has[2 * MAXM];
    for (int a = 0; a < n; ++a) {
        real t0, t1;
        arc_span(tau, n, a, &t0, &t1);
        const real L = t1 - t0;
        row_polys(S[a], c, phi, has);
        for (int key = 0; key < 2 * m_; ++key) {
            if (!has[key]) continue;
            a_max = fmax(a_max, poly_scale(phi[key], 4, (real)problem_->T));
            taylor_shift(phi[key], 4, t0, b);
            // row of the event at t0: zero there for the PMP test (its value is the root's rounding, taken off the
            // arc), but a box row's value is the plan's input: the box limit sees it back (off)
            const real off = a && ((S[a] ^ S[a - 1]) >> key & 1u) ? fmax(b[0], (real)0.0) : 0.0;
            b[0] -= off;
            real w = fmax(b[0], poly_eval(b, 4, L));
            for (int i = 1; i < 4; ++i) d[i - 1] = i * b[i];
            const int nc = quadratic_roots(d, 3, cr);
            for (int i = 0; i < nc; ++i)
                if (cr[i] > 0.0 && cr[i] < L) w = fmax(w, poly_eval(b, 4, cr[i]));
            worst = fmax(worst, w);
            if (!(S[a] & (1u << key))) box = fmax(box, w + off);
        }
    }
    if (amp) *amp = a_max;
    // a box row's value is in input units: its violation may not grow with amp (cancelling huge polynomial terms,
    // e.g. tiny R: 1e-5 accepted); above 1e-7 R_ (float 1e-4 R_) the plan is rejected whatever event_tol(amp) is.
    // Double: the plan's input is known only to EPS amp (one rounding of its largest term), charged to the box too;
    // this bounds amp by the box acceptance. Float: not charged, its 1e-4 R_ is below
    // FLT_EPS amp for amp > 840 R_ (would reject 27% of the fscan float accepts)
    const real rnd = sizeof(real) == 4 ? 0.0 : EPS * a_max;
    return box + rnd > BOXTOL * R_ ? HUGE_VAL : worst;
}

// c(t) -> c(t + dt) per chain (exact Taylor shift); y = Lm^-1 c (nu), with Qf the mu of nu = Cf^T mu (Cf upper
// triangular; a zero pivot of a semidefinite Qf leaves that mu at 0: only a starting guess)
void Solver::shift_dual(real* c, real* y, real dt) const {
    real b[MAXK], nu[MAXN];
    for (int j = 0; j < m_; ++j) {
        taylor_shift(c + chain_offset_[j], problem_->orders[j], dt, b);
        for (int k = 0; k < problem_->orders[j]; ++k) c[chain_offset_[j] + k] = b[k];
    }
    for (int i = 0; i < n_; ++i) {
        real s = 0.0;
        for (int j = 0; j < n_; ++j) s += Linv_[i * MAXN + j] * c[j];
        nu[i] = s;
    }
    for (int i = 0; i < n_; ++i) {
        if (!has_terminal_cost_) { y[i] = nu[i]; continue; }
        real s = nu[i];
        for (int j = 0; j < i; ++j) s -= Cf_[j * MAXN + i] * y[j];
        y[i] = Cf_[i * MAXN + i] > 0.0 ? s / Cf_[i * MAXN + i] : 0.0;
    }
}

// Time shift of a warm start (solve_warm): the pattern loses the arcs that ended by dt, its switch times move
// by -dt (the last arc reaches T), and c / mu are Taylor-shifted (natural extension of w on [T - dt, T]).
void Solver::shift_warm(Result& R, real dt) {
    FLATMPC_PROF_SCOPE(E_SHIFT);
    real nu[MAXN];
    shift_dual(R.c, has_terminal_cost_ ? R.mu : nu, dt);
    int k0 = 0;
    while (k0 + 1 < R.narcs && R.tau[k0] - dt <= TEPS_R * (real)problem_->T) ++k0;
    R.narcs -= k0;
    for (int a = 0; a < R.narcs; ++a) R.S[a] = R.S[a + k0];
    for (int a = 0; a + 1 < R.narcs; ++a) R.tau[a] = R.tau[a + k0] - dt;
}

// warm_its < 0: cold start (unconstrained solution; mu = 0 with Qf), else from R.c / R.mu.
bool Solver::solve_newton(Result& R, int warm_its) {
    FLATMPC_PROF_SCOPE(E_NEWTON);
    R.iterations = 0;                             // warm: first the previous pattern
    if (warm_its >= 0 && try_reduced(R, warm_its)) return true;   // stops on its own when it no longer converges
    R.newton_iterations = R.outer_iterations = 0;
    R.residual = HUGE_VAL;
    R.pmp_violation = HUGE_VAL;
    R.box_fast_path = box_is_identity_;
    R.narcs = 0;
    R.failure = FLATMPC_STR("unconstrained start failed");
    real* const c = R.c;                          // the iterate lives in R
    real* const mu = R.mu;
    const int max_its = warm_its < 0 ? MAX_NEWTON : warm_its - R.iterations;   // the warm budget less the reduced steps
    if (!(warm_its >= 0 && has_terminal_cost_))
        for (int i = 0; i < n_; ++i) mu[i] = 0.0;
    if (has_terminal_cost_) {                                      // c = Lm Cf^T mu
        real* const nu = W_;                      // workspace (free here)
        for (int i = 0; i < n_; ++i) {
            real s = 0.0;
            for (int j = 0; j <= i; ++j) s += Cf_[j * MAXN + i] * mu[j];
            nu[i] = s;
        }
        for (int i = 0; i < n_; ++i) {
            real s = 0.0;
            for (int j = 0; j < n_; ++j) s += Lm_[i * MAXN + j] * nu[j];
            c[i] = s;
        }
    } else if (warm_its >= 0) {
        // warm: c = R.c
    } else {
        const uint16_t S0 = 0;                      // unconstrained start
        if (!solve_coeffs(&S0, nullptr, 1, c)) return false;
    }
    const char* why = FLATMPC_STR("event walk failed");
    int cur = 0;
    bool ok = evaluate(c, mu, energy_work_.ev[cur]);
    bool conv = false;
    // float: stop at the round-off level of F's terms (scale); double: 1e-12 of it
    const real rtol = sizeof(real) == 4 ? EPS : ROWTOL;
    int its = 0;
    real pv = HUGE_VAL, amp = 0.0, Fst = HUGE_VAL;
    while (ok) {
        Evaluation& E = energy_work_.ev[cur];
        real Fn = 0.0, F2 = 0.0;
        for (int i = 0; i < n_; ++i) { Fn = fmax(Fn, fabs(E.F[i])); F2 += E.F[i] * E.F[i]; }
        // dual unbounded (infeasible problem): the iterates c diverge. Tested before the stop: E.scale
        // grows with |c|, so a diverging iterate can meet the relative stop with an O(1) endpoint miss.
        if (!has_terminal_cost_ && infeasible(E.D, E.Dabs, E.narcs)) { why = INFEAS; break; }
        bool st = true;
        if (sizeof(real) == 4 || has_terminal_cost_) {
            st = Fn <= rtol * E.scale;
        } else {   // double, fixed endpoint: per state, relative to its scale sigma_i or its rounding floor
            for (int i = 0; i < n_ && st; ++i) {
                real gc = 0.0, a = 0.0;   // a = sum |terms of F_i| (G c, the constant part, xf): F_i's rounding is (n+2) EPS a
                for (int j = 0; j < n_; ++j) { gc += G_[i * MAXN + j] * c[j]; a += fabs(G_[i * MAXN + j] * c[j]); }
                a += fabs(E.F[i] - gc + (real)problem_->xf[i]) + fabs((real)problem_->xf[i]);
                st = fabs(E.F[i]) <= fmax(rtol * fmax(stop_scale_[i], fabs(free_response_[i])), (n_ + 2) * EPS * a);
            }
        }
        if (st) {   // verify's box limit can need a plan beyond the stop: Newton goes on while |F| still falls
            pv = verify(E.S, E.tau, E.narcs, c, &amp);
            if (pv <= event_tol(amp) || !(Fn < Fst) || its >= max_its) { conv = true; break; }
            Fst = Fn;
        }
        if (its >= max_its) { why = FLATMPC_STR("iteration cap"); break; }
        ++its;
        // (J Lm) d_nu = -F, J Lm = int K P K^T dt symmetric PSD; d_c = Lm d_nu
        // workspace: E's ds(T)/dc in G_ -> H in W_; X and A reuse G_ (evaluate refills it)
        real* const H = W_;
        real dnu[MAXN];
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j < n_; ++j) {
                real s = 0.0;
                for (int k = 0; k < n_; ++k) s += G_[i * MAXN + k] * Lm_[k * MAXN + j];
                H[i * MAXN + j] = s;
            }
        for (int i = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j) {
                const real s = 0.5 * (H[i * MAXN + j] + H[j * MAXN + i]);
                H[i * MAXN + j] = H[j * MAXN + i] = s;
            }
        if (has_terminal_cost_) {   // -Hess D(mu) = Cf H Cf^T + I (uniformly positive definite)
            real* const X = G_;
            for (int i = 0; i < n_; ++i)
                for (int j = 0; j < n_; ++j) {
                    real s = 0.0;
                    for (int k = i; k < n_; ++k) s += Cf_[i * MAXN + k] * H[k * MAXN + j];
                    X[i * MAXN + j] = s;
                }
            for (int i = 0; i < n_; ++i)
                for (int j = i; j < n_; ++j) {
                    real s = (i == j) ? 1.0 : 0.0;
                    for (int k = j; k < n_; ++k) s += X[i * MAXN + k] * Cf_[j * MAXN + k];
                    H[i * MAXN + j] = H[j * MAXN + i] = s;
                }
        }
        real hmax = 0.0;
        for (int i = 0; i < n_ * MAXN; ++i) hmax = fmax(hmax, fabs(H[i]));
        newton_dir(n_, hmax, E.F, dnu, [&](real sh, real* x) {   // H stays in W_: each solve factors a copy
            real* const A = G_;
            for (int i = 0; i < MAXN * MAXN; ++i) A[i] = H[i];
            for (int i = 0; i < n_; ++i) A[i * MAXN + i] += sh;
            return lu_solve(A, n_, MAXN, x, 1, 1);
        });
        // H is dead: the step and the trial point live in W_
        real* const dmu = W_, * const d = W_ + MAXN, * const cn = W_ + 2 * MAXN, * const mun = W_ + 3 * MAXN;
        real slope = 0.0;
        for (int i = 0; i < n_; ++i) slope -= E.F[i] * dnu[i];
        if (has_terminal_cost_) {                                  // solved for d_mu; d_nu = Cf^T d_mu
            for (int i = 0; i < n_; ++i) dmu[i] = dnu[i];
            for (int i = 0; i < n_; ++i) {
                real s = 0.0;
                for (int j = 0; j <= i; ++j) s += Cf_[j * MAXN + i] * dmu[j];
                dnu[i] = s;
            }
        }
        for (int i = 0; i < n_; ++i) {
            real s = 0.0;
            for (int j = 0; j < n_; ++j) s += Lm_[i * MAXN + j] * dnu[j];
            d[i] = s;
        }
        // line search (ray_search): Dn as infeasible()'s count, phi''s accuracy the Newton stop's rtol on F times |dir|
        const real Dn = (n_ + 4 * E.narcs * (2 * m_ + 1) + 2) * EPS * E.Dabs;
        const real* const dir = has_terminal_cost_ ? dmu : dnu;
        const int nxt = 1 - cur;
        const real alpha = ray_search(slope, E.D, Dn, F2, [&](real a, real* D, real* g, real* gt, real* f2, real* dn) {
            bool moved = false;   // stop once the step no longer changes the iterate in working precision
            for (int i = 0; i < n_; ++i) { cn[i] = c[i] + a * d[i]; moved |= cn[i] != c[i]; }
            for (int i = 0; i < n_ && has_terminal_cost_; ++i) { mun[i] = mu[i] + a * dmu[i]; moved |= mun[i] != mu[i]; }
            if (!moved || !(a > 0)) return -1;
            if (!evaluate(cn, mun, energy_work_.ev[nxt])) return 0;
            const Evaluation& N = energy_work_.ev[nxt];
            real gg = 0.0, gs = 0.0, nF2 = 0.0;
            for (int i = 0; i < n_; ++i) { gg -= N.F[i] * dir[i]; gs += fabs(dir[i]); }
            for (int i = 0; i < n_; ++i) nF2 += N.F[i] * N.F[i];
            *D = N.D; *g = gg; *gt = gs * (rtol * N.scale); *f2 = nF2; *dn = (n_ + 4 * N.narcs * (2 * m_ + 1) + 2) * EPS * N.Dabs;
            return 1;
        }, &R.backtracks);
        const bool accepted = alpha > 0;
        if (!accepted) { why = FLATMPC_STR("line search failed"); break; }
        for (int i = 0; i < n_; ++i) { c[i] = cn[i]; if (has_terminal_cost_) mu[i] = mun[i]; }
        cur = nxt;
    }
    R.newton_iterations = its;
    R.iterations += its;                          // plus a failed reduced attempt's iterations
    if (!conv && !has_terminal_cost_ && !capacity_exceeded_ && ok && infeasible(energy_work_.ev[cur].D, energy_work_.ev[cur].Dabs, energy_work_.ev[cur].narcs))
        why = INFEAS;                                 // walk / line search failed on a diverging dual
    if (!ok) { R.failure = capacity_exceeded_ ? CAPFAIL : why; return false; }
    const Evaluation& E = energy_work_.ev[cur];
    R.narcs = E.narcs;
    for (int i = 0; i < E.narcs; ++i) R.S[i] = E.S[i];
    for (int i = 0; i + 1 < E.narcs; ++i) R.tau[i] = E.tau[i];
    real Fn = 0.0;
    for (int i = 0; i < n_; ++i) Fn = fmax(Fn, fabs(E.F[i]));
    R.residual = Fn;
    R.degenerate_events = E.ndeg;
    R.pmp_violation = conv ? pv : verify(R.S, R.tau, R.narcs, R.c, &amp);   // conv: verified at the stop
    if (conv && !(R.pmp_violation <= event_tol(amp))) { conv = false; why = FLATMPC_STR("PMP verification failed"); }   // NaN fails
    R.cost = cost(R.S, R.tau, R.narcs, R.c);
    R.converged = conv;
    R.failure = conv ? nullptr : capacity_exceeded_ ? CAPFAIL : why;
    return conv;
}

// the walk's own event tolerance (the Newton stop's relative accuracy times the row amplitude): the walk ignores
// sign changes below it, so it is the accuracy the plan's rows have. Box rows are also held to 1e-7 R_ in verify.
real Solver::event_tol(real amp) const { return row_tol(amp, R_); }

// Switch between arcs SL and SR (one row toggles): the row's gap on the side where it is
// inactive, g(t) = e^T w(t) + g0. Control continuity at the switch <=> g = 0. gd = dg/dt,
// gs = magnitude of g's terms (tolerance scale).
real Solver::switch_gap(uint16_t SL, uint16_t SR, real t, const real* c, real* e, real* gd, real* gs) const {
    FLATMPC_PROF_SCOPE(E_SWITCH_GAP);
    const uint16_t X = (uint16_t)(SL ^ SR);
    int key = 0;
    while (!(X & (1u << key))) ++key;
    real P[MAXM][MAXM], q[MAXM], rho[MAXM], w[MAXM];
    projection((SR & X) ? SL : SR, P, q);
    for (int i = 0; i < m_; ++i) {                  // rows act on vt = Lc^T v
        real s = r_is_identity_ ? rows_[key][i] : 0.0;
        if (!r_is_identity_) for (int j = 0; j <= i; ++j) s += Lc_[i][j] * rows_[key][j];
        rho[i] = s;
    }
    w_at(c, t, w);
    real g = -rhs_[key], a = fabs(rhs_[key]), d = 0.0;
    for (int i = 0; i < m_; ++i) { g += rho[i] * q[i]; a += fabs(rho[i] * q[i]); }
    for (int j = 0; j < m_; ++j) {
        real ej = 0.0, wd = 0.0, tp = 1.0;
        for (int i = 0; i < m_; ++i) ej += rho[i] * P[i][j];
        for (int p = 1; p < problem_->orders[j]; ++p) { wd += p * c[chain_offset_[j] + p] * tp; tp *= t; }
        e[j] = ej;
        g += ej * w[j];
        a += fabs(ej * w[j]);
        d += ej * wd;
    }
    *gd = d;
    *gs = a;
    return g;
}

// Warm step on the previous pattern: accepted if the reduced Newton converges and verify passes
// (then R is the solution); else R.iterations = the reduced iterations spent, R otherwise unchanged.
bool Solver::try_reduced(Result& R, int max_its) {
    FLATMPC_PROF_SCOPE(E_REDUCED);
    if (!solve_reduced(R, max_its, &R.iterations)) return false;
    real amp;
    const real viol = verify(R.S, energy_work_.ev[1].tau, R.narcs, energy_work_.ev[1].F, &amp);
    if (!(viol <= event_tol(amp))) return false;
    if (!has_terminal_cost_) {                                   // verified: the arcs are v(c), so D is the dual value (as solve_newton)
        real Dabs;
        const real D = dual(R.S, energy_work_.ev[1].tau, R.narcs, energy_work_.ev[1].F, nullptr, &Dabs);
        if (infeasible(D, Dabs, R.narcs)) return false;
    }
    for (int i = 0; i < n_; ++i) { R.c[i] = energy_work_.ev[1].F[i]; if (has_terminal_cost_) R.mu[i] = energy_work_.ev[0].F[i]; }
    for (int k = 0; k + 1 < R.narcs; ++k) R.tau[k] = energy_work_.ev[1].tau[k];
    R.newton_iterations = R.outer_iterations = R.degenerate_events = 0;
    R.box_fast_path = box_is_identity_;
    R.residual = energy_work_.ev[1].D;
    R.pmp_violation = viol;
    R.cost = cost(R.S, R.tau, R.narcs, R.c);
    R.converged = R.reduced = true;
    R.failure = nullptr;
    return true;
}

// Switch at t between arcs SL and SR: its tau-elimination term in the reduced Newton system,
// W_ -= qk a^T and d += qk g, with qk = Qh ds(T)/dtau / gd, ds(T)/dtau = K(T - t)(v_SL - v_SR) and
// a = dg/dc (entries e_j t^p).
void Solver::switch_jacobian(uint16_t SL, uint16_t SR, real t, const real* c, real g, real gd, const real* e,
                   real* d) const {
    FLATMPC_PROF_SCOPE(E_SWITCH_JACOBIAN);
    real dv[MAXM];
    {                                                 // own scope: stack shared with qk
        real P[MAXM][MAXM], q[MAXM], vr[MAXM];
        projection(SL, P, q);
        v_at(P, q, c, t, dv);
        projection(SR, P, q);
        v_at(P, q, c, t, vr);
        for (int l = 0; l < m_; ++l) dv[l] -= vr[l];
    }
    const real T = (real)problem_->T;
    real qk[MAXN];
    for (int i = 0; i < n_; ++i) qk[i] = 0.0;
    for (int l = 0; l < m_; ++l) {
        const int ko = problem_->orders[l];
        for (int r = 0; r < ko; ++r) {
            const real ks = ipow(T - t, ko - 1 - r) / factorial(ko - 1 - r) * dv[l];
            const int col = chain_offset_[l] + r;
            if (!has_terminal_cost_) qk[col] += ks;
            else for (int i = 0; i < n_; ++i) qk[i] += (real)problem_->Qf[i][col] * ks;
        }
    }
    for (int i = 0; i < n_; ++i) { qk[i] /= gd; d[i] += qk[i] * g; }
    for (int j = 0; j < m_; ++j) {
        real tp = 1.0;
        for (int p = 0; p < problem_->orders[j]; ++p, tp *= t)
            for (int i = 0; i < n_; ++i) W_[i * MAXN + chain_offset_[j] + p] -= qk[i] * e[j] * tp;
    }
}

// MPC warm step on the previous plan's pattern R.S (arXiv 2211.05251 style): the unknowns are the
// switch times; the conditions are the terminal conditions (linear in c) and control continuity
// at each switch (gap of the toggled row = 0). Newton on (c, tau) with tau eliminated per switch:
//   [L0 + Qh G - sum_k Qh ks_k a_k^T / gd_k] dc = -E1 + sum_k Qh ks_k g_k / gd_k,
//   dtau_k = -(g_k + a_k^T dc) / gd_k,
// with E1 = L0 c + Qh (s(T) - xf) (L0 = Lm^-1, Qh = Qf; fixed endpoint: L0 = 0, Qh = I),
// ks_k = ds(T)/dtau_k, a_k = dg_k/dc. No walk. On convergence returns true with the candidate in
// scratch (c: ev[1].F, tau: ev[1].tau, mu: ev[0].F, residual: ev[1].D); the caller accepts it only
// if verify passes (exact row maxima per arc: gaps <= 0, multipliers >= 0). R is not modified.
bool Solver::solve_reduced(Result& R, int max_its, int* its) {
    const int n = R.narcs, nj = n - 1;
    *its = 0;
    if (n < 1 || max_its < 1) return false;
    for (int k = 0; k < nj; ++k) {
        const uint16_t X = (uint16_t)(R.S[k] ^ R.S[k + 1]);
        if (!X || (X & (X - 1))) return false;         // a simultaneous switch: walk it
    }
    const real T = (real)problem_->T, gap = TEPS_R * T;   // an arc shorter than rounding has collapsed: the pattern changed
    const real rtol = sizeof(real) == 4 ? EPS : ROWTOL;
    // scratch: trial c and tau in ev[1]; h in ev[0].F; per switch g_k/gd_k in ev[0].tau and
    // e_k/gd_k in G_ (free once the Newton matrix is built)
    real* const tau = energy_work_.ev[1].tau, * const c = energy_work_.ev[1].F, * const h = energy_work_.ev[0].F;
    real* const sk = energy_work_.ev[0].tau, * const ek = G_;
    for (int k = 0; k < nj; ++k) tau[k] = R.tau[k];
    for (int i = 0; i < n_; ++i) c[i] = R.c[i];
    real d[MAXN], E1[MAXN], e[MAXM], gd, gs;
    bool fresh = false;                               // G_ and h hold ds(T)/dc and s(T) - G c at tau
    real mprev = HUGE_VAL;
    for (;;) {
        if (!fresh) assemble(R.S, tau, n, G_, h);
        fresh = nj == 0;                              // tau fixed and G_ kept only without switches
        real sc = 0.0, sc1 = 0.0, En = 0.0, Gn = 0.0;   // scales: the terms (no absolute floor)
        for (int i = 0; i < n_; ++i) {                // d = xf - s(T)
            real gc = 0.0, a = 0.0;
            for (int j = 0; j < n_; ++j) { gc += G_[i * MAXN + j] * c[j]; a += fabs(G_[i * MAXN + j] * c[j]); }
            d[i] = (real)problem_->xf[i] - gc - h[i];
            sc = fmax(sc, fmax(fabs((real)problem_->xf[i]), fabs(free_response_[i])));
            sc = fmax(sc, a + fabs(h[i] - free_response_[i]));
        }
        for (int i = 0; i < n_; ++i) {
            real f = has_terminal_cost_ ? 0.0 : -d[i], a = has_terminal_cost_ ? 0.0 : sc;
            for (int j = 0; j < n_ && has_terminal_cost_; ++j) {
                f += Linv_[i * MAXN + j] * c[j] - (real)problem_->Qf[i][j] * d[j];
                a += fabs(Linv_[i * MAXN + j] * c[j]) + fabs((real)problem_->Qf[i][j]) * sc;
            }
            E1[i] = f;
            En = fmax(En, fabs(f));
            sc1 = fmax(sc1, a);
        }
        bool conv = En <= rtol * sc1;
        real mr = sc1 > 0.0 ? En / sc1 : 0.0;          // the residual relative to its stop
        for (int k = 0; k < nj; ++k) {
            const real g = switch_gap(R.S[k], R.S[k + 1], tau[k], c, e, &gd, &gs);
            Gn = fmax(Gn, fabs(g));
            conv = conv && fabs(g) <= event_tol(gs);
            mr = fmax(mr, fabs(g) / (gs + R_));
        }
        if (conv) {
            for (int i = 0; i < n_ && has_terminal_cost_; ++i) {       // dual iterate mu = Cf (xf - s(T)) (h is dead)
                real m = 0.0;
                for (int j = i; j < n_; ++j) m += Cf_[i * MAXN + j] * d[j];
                h[i] = m;
            }
            energy_work_.ev[1].D = fmax(En, Gn);
            return true;
        }
        // Newton on a pattern that still holds converges: a residual that does not fall means the pattern changed
        if (*its >= max_its || !(mr < mprev)) return false;
        mprev = mr;
        ++*its;
        for (int i = 0; i < n_; ++i) {                // Newton matrix L0 + Qh G in W_ (then G_ is free)
            for (int j = 0; j < n_; ++j) {
                real t = has_terminal_cost_ ? Linv_[i * MAXN + j] : G_[i * MAXN + j];
                for (int k = 0; k < n_ && has_terminal_cost_; ++k) t += (real)problem_->Qf[i][k] * G_[k * MAXN + j];
                W_[i * MAXN + j] = t;
            }
            d[i] = -E1[i];
        }
        for (int k = 0; k < nj; ++k) {
            const real g = switch_gap(R.S[k], R.S[k + 1], tau[k], c, e, &gd, &gs);
            if (!(fabs(gd) * T > event_tol(gs))) return false;   // tangential switch
            switch_jacobian(R.S[k], R.S[k + 1], tau[k], c, g, gd, e, d);
            for (int j = 0; j < m_; ++j) ek[k * MAXM + j] = e[j] / gd;
            sk[k] = g / gd;
        }
        if (!lu_solve(W_, n_, MAXN, d, 1, 1)) return false;
        for (int k = 0; k < nj; ++k) {
            real ad = 0.0;
            for (int j = 0; j < m_; ++j) {
                real tp = 1.0, wj = 0.0;
                for (int p = 0; p < problem_->orders[j]; ++p, tp *= tau[k]) wj += d[chain_offset_[j] + p] * tp;
                ad += ek[k * MAXM + j] * wj;
            }
            tau[k] -= sk[k] + ad;
        }
        for (int k = 0; k <= nj; ++k) {                // arcs keep a positive length: else the pattern changed
            const real lo = k ? tau[k - 1] : 0.0, hi = k < nj ? tau[k] : T;
            if (!(hi - lo > gap)) return false;
        }
        for (int i = 0; i < n_; ++i) c[i] += d[i];
    }
}

}  // namespace flatmpc
