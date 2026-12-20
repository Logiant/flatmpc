// Tier 1: energy cost (Q = 0, optional Qf) with an input box: Solver, Result.
#ifndef FLATMPC_ENERGY_HPP
#define FLATMPC_ENERGY_HPP

#include "core.hpp"

namespace flatmpc {

// Energy-cost plan: v(t) on arc a is the projection of w(t) (from c) on the face of set S[a]
// (v = P w + q with P, q = affine(S), recomputed when needed).
struct Result {
    int narcs;
    uint16_t S[MAXARC_E];            // active signed rows: bit 2r = upper of row r, 2r+1 = lower
    real tau[MAXJ_E];              // switch times: arc a is [tau[a-1], tau[a]] (0 and T at the ends)
    real c[MAXN];                  // energy: coefficients of the switching polynomial w(t)
    real mu[MAXN];                 // energy with Qf: dual iterate, nu = Cf^T mu, c = Lm nu
    real cost;
    int iterations;                  // Newton iterations (warm: switch-time + dual Newton iterations)
    int newton_iterations;           // dual Newton iterations
    int outer_iterations;
    real residual;                 // |F|_inf / terminal residual
    real pmp_violation;            // max violation of the optimality conditions found
    int backtracks;
    int degenerate_events;
    bool box_fast_path;
    bool converged;
    bool reduced;                    // warm step solved on the previous pattern (switch-time Newton)
    const char* failure;             // short reason when not converged (else nullptr)
};

class Solver {
public:
    // p must stay alive (it is referenced, not copied; it may live in flash). Problem.x0 is copied.
    // p is frozen after setup: only x0 may change between solves (set_x0). Editing p, or attaching other bases,
    // needs a new setup (factors and warm caches are taken from p at setup).
    bool setup(const Problem& p);
    const char* setup_failure() const { return setup_error_; }   // why setup returned false
    // Returns r.converged. A general cost returns false (use GeneralSolver).
    bool solve(Result& r);
    // MPC warm start from the previous result r, converged or not, computed dt earlier (the time the
    // horizon has moved; update x0 with set_x0 first). r is first shifted by dt: switch times -dt, ended arcs
    // dropped, the last arc stretched to T, the costate polynomial c (and mu) Taylor-shifted exactly; on
    // [T - dt, T] the guess is the natural extension of the costate polynomial. Then Newton on the switch
    // times of that pattern r.S (until its residual stops falling: the pattern changed; accepted only if verified;
    // r.reduced), else the dual Newton from the shifted r.c / r.mu; max_its bounds both together (then r is the
    // current iterate; its v = Proj(w) is feasible). dt = 0: no shift. MPC policy: see MpcPlan.
    bool solve_warm(Result& r, int max_its, double dt);
    bool solve_warm(Result&, double, double) = delete;   // a swapped (r, dt, max_its) call: a compile error
    bool set_x0(const double* x0);   // false if x0 is not finite
    // mean u on [t0, t1] (what a zero-order hold should apply); false: no plan
    bool mean_u(const Result& r, double t0, double t1, double u[MAXM]) const;
    void eval_u(const Result& r, double t, double u[MAXM]) const;
    void eval_x(const Result& r, double t, double x[MAXN]) const;
    int switch_times(const Result& r, double* out, int maxout) const;
    bool is_general() const { return has_state_cost_; }
    double horizon() const { return problem_->T; }

private:
    friend class StateSolver;        // tier 2 (state.hpp) reuses the setup data
    struct Evaluation {                    // energy newton: evaluation of one iterate c (its ds(T)/dc is in G_)
        int narcs;
        uint16_t S[MAXARC_E];
        real tau[MAXJ_E];
        real F[MAXN];
        real scale, D, Dabs;         // Dabs: the size of D's terms (its rounding)
        int ndeg;
    };
    struct EnergyWork {
        Evaluation ev[2];
    };
    const Problem* problem_;
    real x0_[MAXN];
    const char* setup_error_ = nullptr;
    bool setup_tables(const Problem& p);
    int n_, m_, chain_offset_[MAXM];
    real rows_[2 * MAXM][MAXM], rhs_[2 * MAXM], row_norm2_[2 * MAXM];
    bool bound_finite_[2 * MAXM];
    uint16_t candidate_sets_[MAXSETS];
    int num_sets_;
    real free_response_[MAXN];
    real R_;
    real max_running_cost_;                      // max of 1/2 v^T R v over the thrust box (HUGE_VAL: unbounded): T max_running_cost_ >= any J
    real stop_scale_[MAXN];                 // fixed-endpoint stop scale per state: max(|xf_i|, box reach); |free_i| added at the stop
    bool box_is_identity_;
    bool has_state_cost_;
    bool r_is_identity_, has_terminal_cost_;                   // R = I; terminal cost (else fixed endpoint)
    real Lc_[MAXM][MAXM], Lci_[MAXM][MAXM];       // R = Lc Lc^T; projection in vt = Lc^T v
    real Lm_[MAXN * MAXN], Linv_[MAXN * MAXN];   // energy: c = Lm nu
    real Cf_[MAXN * MAXN], g_[MAXN];             // Qf = Cf^T Cf; g = Cf (xf - e^{AT} x0)
    void cf_times(real* v, int st = 1) const {      // v <- Cf v in place, stride st (row i reads rows >= i: ascending)
        for (int i = 0; i < n_; ++i) { real s = 0.0; for (int j = i; j < n_; ++j) s += Cf_[i * MAXN + j] * v[j * st]; v[i * st] = s; }
    }
    // scratch sizes in doubles: tier-1 solve; tier 2 (state.hpp: H (NY x NY) and Z (NY x 2 MAXSA))
    static constexpr int XS_T1 = (sizeof(EnergyWork) + 2 * MAXN * MAXN * sizeof(real)) / sizeof(double);
    static constexpr int XS_NY = MAXN + FLATMPC_MAXSA;
#ifdef FLATMPC_NO_STATE                // build without StateSolver: no tier-2 scratch (state.hpp's static_assert then fails)
    static constexpr int XS_T2 = 0;
#else
    static constexpr int XS_T2 = XS_NY * XS_NY + (XS_NY * (XS_NY + 1) / 2 > XS_NY * 2 * FLATMPC_MAXSA ? XS_NY * (XS_NY + 1) / 2 : XS_NY * 2 * FLATMPC_MAXSA);
#endif
    union {                          // tier-1 solve scratch; StateSolver reuses it as scratch_ after the tier-1 solve
        struct {
            EnergyWork energy_work_;
            mutable real G_[MAXN * MAXN], W_[MAXN * MAXN];  // workspace: ds(T)/dc of ev[cur]; Newton matrix
        };
        double scratch_[XS_T1 > XS_T2 ? XS_T1 : XS_T2];
    };
    bool capacity_exceeded_;                   // MAXARC_E was exceeded during this solve

    // shared / energy (an arc sequence is S[0..n-1] with switch times tau[0..n-2])
    void w_at(const real* c, real t, real* w) const;
    void input_response(real dt, real K[MAXN][MAXM]) const;
    void free_response(real dt, real* s) const;
    bool affine(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const;
    bool projection(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const;   // v = P w + q on set S
    void arc_span(const real* tau, int n, int a, real* t0, real* t1) const {
        *t0 = a ? tau[a - 1] : 0.0;
        *t1 = (a + 1 < n) ? tau[a] : (real)problem_->T;
    }
    bool valid_sequence(const uint16_t* S, int n) const;
    void assemble(const uint16_t* S, const real* tau, int n, real* G, real* h) const;
    bool solve_coeffs(const uint16_t* S, const real* tau, int n, real* c) const;
    real cost(const uint16_t* S, const real* tau, int n, const real* c) const;
    real r_times(int j, const real* v) const {        // (R v)_j
        real s = 0.0;
        for (int k = 0; k < m_; ++k) s += (real)problem_->R[j][k] * v[k];
        return s;
    }
    void v_at(const real P[MAXM][MAXM], const real* q, const real* c, real t, real* v) const;
    bool start(Result& r, int warm_its);
    void shift_warm(Result& r, real dt);
    void shift_dual(real* c, real* y, real dt) const;   // c(t) -> c(t + dt); y: its nu (or mu with Qf)
    bool solve_newton(Result& r, int warm_its);
    __attribute__((noinline)) bool try_reduced(Result& r, int max_its);
    __attribute__((noinline)) bool solve_reduced(Result& r, int max_its, int* its);
    __attribute__((noinline)) real switch_gap(uint16_t SL, uint16_t SR, real t, const real* c, real* e, real* gd,
                                        real* gs) const;
    __attribute__((noinline)) void switch_jacobian(uint16_t SL, uint16_t SR, real t, const real* c, real g, real gd,
                                         const real* e, real* d) const;
    real event_tol(real amp) const;
    void row_polys(uint16_t S, const real* c, real phi[2 * MAXM][4], bool has[2 * MAXM]) const;
    bool lex_valid(uint16_t S, const real* c, real t, uint16_t ev, real phi[2 * MAXM][4], bool has[2 * MAXM]) const;
    bool lex_active_set(const real* c, real t, uint16_t ev, uint16_t guess, uint16_t* out, real phi[2 * MAXM][4],
                 bool has[2 * MAXM]) const;
    bool walk(const real* c, Evaluation& e);
    bool walk_box(const real* c, Evaluation& e);
    bool evaluate(const real* c, const real* mu, Evaluation& e);
    real dual(const uint16_t* S, const real* tau, int n, const real* c, const real* mu, real* dabs = nullptr) const;
    bool infeasible(real D, real Dabs, int narcs) const;
    real verify(const uint16_t* S, const real* tau, int n, const real* c, real* amp = nullptr) const;
};

}  // namespace flatmpc

#endif
