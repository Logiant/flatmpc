// Tier 2: energy cost (Q = 0, optional Qf), thrust box AND a box on first-order (relative degree 1)
// states: the top state of each chain (x/y jerk = pitch/roll rate, z speed, yaw rate).
//
// A boundary arc [t1, t2] of chain j pins v_j = 0 (the top state stays at the bound b). Junction
// conditions on states and controls: D_top_j(t1) = b, v_j(t1-) = 0, v_j(t2+) = 0 (control
// continuous). For fixed junction times the problem is tier 1 plus the pin and the interior point
// condition D_top_j(t1) = b; its concave dual adds one unknown per arc (the step Delta of w_j
// before t1). The junction times come from Newton on the two control-continuity conditions.
// Same embedded rules as flatmpc.hpp: fixed sizes, no heap, no exceptions.
#ifndef FLATMPC_STATE_HPP
#define FLATMPC_STATE_HPP

#include <math.h>

#include "energy.hpp"

namespace flatmpc {

static_assert(sizeof(real) == sizeof(double), "tier 2 (StateSolver) is double-only: build without FLATMPC_FLOAT");
constexpr int MAXSA = FLATMPC_MAXSA;   // max boundary (state) arcs
constexpr int NY = MAXN + MAXSA;     // dual unknowns: nu (or mu with Qf), then one Delta per arc

struct StateArc {
    int8_t chain, side;              // side +1: upper bound, -1: lower bound
    bool from_start, to_end;         // t1 = 0 (x0 already at the bound) / t2 = T (rides to the end)
                                     // to_end with t1 = T: terminal touch, D_top(T) = b only
    double b, t1, t2;
    bool touch_point = false;        // interior touch: t1 = t2 = tc, a corner at the bound with the atom Delta;
                                     // unknowns (tc, Delta), equations x(tc) = b and v_j(tc-) + v_j(tc+) = 0
    int8_t tied_chain = -1;          // merged junction: t1 is the exit t2 of chain tied_chain's arc (one time, the jump residual)
};

struct StateResult {
    int narcs;                       // plan: arc a is [tau[a-1], tau[a]], set S[a]; bits 8+j: chain j pinned
    uint16_t S[MAXARC_E];
    double tau[MAXJ_E];
    double y[NY];                    // dual iterate (nu or mu, then Delta)
    int num_state_arcs;
    StateArc state_arcs[MAXSA];
    double cost;
    int iterations;                  // inner Newton iterations (all solves)
    int outer;                       // junction-time Newton iterations
    int inserted;                    // boundary arcs inserted
    int steps;                       // homotopy steps (solve: 1 = the direct solve at the target bounds)
    double residual, state_violation, pmp_violation, sign_violation;
    bool converged;
    bool x0_relaxed;                 // x0 was beyond a state bound: this plan is for the relaxed box (see relax)
    const char* failure;
};

class StateSolver {
public:
    // slo/shi: bounds on the flat states (+-HUGE_VAL: none). Only the top state of a chain
    // (relative degree 1) is enforced; bounds on lower states are verified exactly on the result,
    // which fails with "unsupported constraint order" if one is violated. p must stay alive.
    bool setup(const Problem& p, const double* slo, const double* shi);
    const char* setup_failure() const { return setup_error_; }
    // cold solve by continuation in the state bounds. x0 beyond a state bound: the bound is relaxed for this solve to
    // the least one an admissible input can meet (r.x0_relaxed; solve_warm the same), not reported infeasible
    bool solve(StateResult& r);
    // MPC: from the previous arcs and dual iterate, at most max_its inner Newton iterations in total. If that
    // structure fails (not by the cap), the bound continuation from the arc-free problem, in the same budget.
    // When the budget is spent r holds the best plan so far (failure "iteration cap ...").
    // dt: time the horizon moved since r was computed (r converged or not). Arcs move left by dt (an arc that
    // now starts at or before 0 starts at 0 if x0 is on its bound, else it is dropped; one that ended is
    // dropped); the dual polynomial is Taylor-shifted exactly (as Solver::solve_warm; the Deltas move with
    // their entries). Update x0 with set_x0 first. MPC policy: see MpcPlan (core.hpp).
    bool solve_warm(StateResult& r, int max_its, double dt);
    bool solve_warm(StateResult&, double, double) = delete;   // a swapped (r, dt, max_its) call: a compile error
    bool set_x0(const double* x0) { return tier1_.set_x0(x0); }
    double horizon() const { return tier1_.horizon(); }
    bool mean_u(const StateResult& r, double t0, double t1, double u[MAXM]) const;
    void eval_u(const StateResult& r, double t, double u[MAXM]) const;
    void eval_x(const StateResult& r, double t, double x[MAXN]) const;
    // observed arc sequence: per arc the active thrust rows ("2+": row 2 at its upper bound) and
    // pinned chains ("|y+": y's top state at its upper bound); "f": free
    const char* sequence(const uint16_t* S, int narcs, const StateArc* sa, int nsa, const double* tau,
                         char* buf, int len) const;

private:
    struct Evaluation {
        int narcs;
        uint16_t S[MAXARC_E];
        double tau[MAXJ_E];
        double F[NY];
        double scale, D, Dn;         // Dn: D's rounding bound
    };
    Solver tier1_;                    // tier 1 and the setup data
    mutable bool exit_sign_bad_ = false, exit_sign_bad_dependent_ = false;   // check_plan(): an exit atom side * sigma(t2-) < 0 on a unique / dependent piece
    mutable int bad_exit_arc_ = -1;                        // check_plan(): the arc of that exit (run releases it at its crossing)
    mutable uint32_t dependent_pieces_ = 0, bad_dependent_pieces_ = 0;      // bad_dependent_pieces_: dependent pieces where an exit atom failed; dependent_pieces_: check_plan()'s dependent pieces
    mutable uint16_t dependent_touches_[MAXARC_E] = {};
    const char* setup_error_ = nullptr;
    double start_lo_[MAXM], start_hi_[MAXM];     // bound on the top state of chain j at s = 0 (start; target until the first solve)
    double state_lo_[MAXN], state_hi_[MAXN];   // all flat-state bounds (relative degree > 1: verified only), relaxed for x0
    double given_state_lo_[MAXN], given_state_hi_[MAXN]; // the bounds as given
    double v_lo_[MAXM], v_hi_[MAXM];   // v's range over the thrust box (relax); v_range_ok_ false: M singular
    bool v_range_ok_;
    mutable double high_order_violation_;
    mutable int high_order_state_, wrong_sign_release_;    // wrong_sign_release_: to_end arc whose terminal multiplier has the wrong sign
    mutable int dying_arc_ = -1;         // check_plan(): arc whose whole multiplier -side Delta < 0 (run drops it)
    mutable double exit_estimate_[MAXSA];     // per arc: where side * sigma last falls through 0 (its exit estimate), -1: none
    double homotopy_s_ = 1.0;                // homotopy parameter s: bound(s) = s target + (1 - s) start_lo_ / start_hi_
    bool step_cannot_halve_ = true;               // the continuation's step cannot be halved (or no continuation): run splits a dip's arc
    int num_state_arcs_;                        // working arcs (copied to / from StateResult)
    StateArc state_arcs_[MAXSA];
    int hessian_pending_ny_ = 0;                    // > 0: H_ (ny = hessian_pending_ny_) still needs finish_hessian's Qf congruence
    bool keep_hessian_ = false;               // finish_hessian: keep the finished H_ in hessian_cache_ (one arc, no boundary arc), key cache_set_next_
    uint16_t cache_set_ = 0xFFFFu, cache_set_next_ = 0; // hessian_cache_'s key: the arc's set (0xFFFF: none) and T
    double cache_T_ = 0.0;
    double hessian_cache_[MAXN * MAXN];
    int iterations_, budget_;                  // Newton iterations of this solve call / its total budget
    Evaluation evals_[2];
    // Newton matrix (-Hess D) and Z = H^-1 dF/dth (junction Jacobian; in inner: a packed copy of H) live
    // in the tier-1 solve scratch, which is dead once the tier-1 solve is done
    double* const H_ = tier1_.scratch_;
    double* const Z_ = tier1_.scratch_ + NY * NY;
    static_assert(sizeof(Solver::scratch_) >= (NY * NY + (NY * (NY + 1) / 2 > NY * 2 * MAXSA ? NY * (NY + 1) / 2 : NY * 2 * MAXSA)) * sizeof(double), "tier-1 scratch too small");
    char failure_text_[256];
    double junction_tol_ = 0.0;              // solve_junctions(): the stop it accepted |v_j| at (ROWTOL vs, stalled: BOXTOL vs); 0: none
    double exit_tol(int j) const;        // exit-atom tolerance: junction_tol_ times d sigma_j / d v (row j of R)
    int collapsed_arc_;                  // junctions: arc that collapsed; -2: stalled at a solved plan
    int tie_entry_arc_ = -1, tie_exit_chain_ = -1;      // junctions (collapsed_arc_ == -3): entry arc tie_entry_arc_ met chain tie_exit_chain_'s exit
    void sync_ties(StateArc* a, int n) const;
    bool held_by_box(const double Pv[MAXM][MAXM], int j) const;   // projector row j zero to rounding: the thrust box holds v_j
    // arc a of e holds v_j at a nonzero value at t (held_by_box, |v_j(t)| > tol)
    bool holds_nonzero(const Evaluation& e, int a, int j, const double* c, const double* y, double t, double tol) const;   // tied entries onto their exits (a tie whose exit is gone is dropped)
    mutable bool jump_junction_ = false;
    mutable double neg_start_ = 0.0, neg_end_ = 0.0;
    // multipliers_valid: the first free entry whose multiplier passes its entry bound -side Delta (bad_entry_arc_, -1 none) and where (bad_entry_time_)
    mutable int bad_entry_arc_ = -1;
    mutable double bad_entry_time_ = 0.0;
    // scan: the violation has a local minimum over the bound (dip_); its start / end is an arc's exit / entry (dip_starts_at_exit_, dip_ends_at_entry_)
    mutable bool dip_ = false, dip_starts_at_exit_ = false, dip_ends_at_entry_ = false;
    int arc_event_[3] = {-1, -1, -1};      // solve_junctions_saturated(): arc order event (kind, arc, other arc)
    bool corner_fixed_ = false;              // junction_newton fixed a junction whose time is a coincident thrust corner's
    bool saturation_mode_ = false;               // experiment (env SAT): saturation arcs + square Newton on the junction times only
    bool solve_junctions_saturated(double* y, int max_its, int* outer);      // check: multipliers_valid takes every arc (a stalled junction Newton: jump junction?)
    bool junction_newton(double* y, int max_its, int* outer);     // the junction Newton (newton: it, then euler_poisson where it fails)
    // Euler-Poisson solve (euler_poisson): a prescribed structure (pieces piece_sets_, breakpoints breakpoints_), every breakpoint an unknown
    int num_pieces_ = 0;
    uint16_t piece_sets_[MAXARC_E];
    double breakpoints_[MAXJ_E];
    int breakpoint_arc_[MAXJ_E];                 // breakpoint i: -1 thrust event, else 2 q + side of the state arc it is
    void sync_breakpoints();
    bool breakpoint_residuals(const double* y, double* g, double* J, double* vs);
    int split_forced_swaps(const double* y, double h0);   // euler_poisson: split the forced swaps with an invalid key multiplier (all their keys)
    double jump_residual(const double* c, const double* y, const double (*vv)[MAXM], const double* tm, double tj, double* gt,
                   double* dn) const;   // the jump junction residual (junction_residuals, breakpoint_residuals)
    bool euler_poisson(double* y, int max_its, int* outer);
    bool prescribed_ok(uint16_t S) const;
    bool classical_structure(const Evaluation& E, double h0, int* pn, uint16_t* pS, double* ptau, int* pj) const;

    struct HomotopyClient;                      // continuation client (continuation() in state.cpp)
    bool run_corrector(StateResult& r);
    bool homotopy(StateResult& r);
    bool event_homotopy(StateResult& r, double s0);   // event homotopy (homotopy's fallback) from s0: births located in s, born as touches
    // max of side (top_j - b) off the arcs of j (near >= 0: the local maximum nearest that time; *tw: where)
    double free_peak(const double* y, int j, int side, double near, double* tw) const;
    double top_state_at(const double* c, const double* y, int j, double t) const;   // top state of chain j at t (plan evals_[0])
    bool births_as_events_ = false;               // run: a new violation apart from the arcs is a birth (birth_chain_, birth_side_; peak birth_peak_ at birth_time_)
    int birth_chain_ = -1, birth_side_ = 0;
    double birth_peak_ = 0.0, birth_time_ = 0.0;
    bool cold_solve(StateResult& r);
    bool relax_bounds(StateResult& r);
    void w_on_piece(const double* c, const double* y, const StateArc* sa, int nsa, double tm, double Wc[MAXM][4],
               uint16_t zero = 0) const;
    bool kkt(uint16_t S, const double Wc[MAXM][4], double Pv[MAXM][MAXM], double Vv[MAXM][4],
             double phi[2 * MAXM][4], bool has[2 * MAXM], double sig[MAXM][4]) const;
    bool thrust_set_after(const double Wc[MAXM][4], uint16_t pin, double t, double L, uint16_t ev, uint16_t* out) const;
    bool walk(const double* c, const double* y, Evaluation& e) const;
    bool walk_segment(const double Wc[MAXM][4], uint16_t pin, double ta, double tb, double Ts, Evaluation& e, int& ns, uint16_t zv0 = 0) const;
    bool touch_residual(const double Wm[MAXM][4], const double Wp[MAXM][4], uint16_t pin, double tc, int j, uint16_t zv, double* g,
                  double* pa, double* pb, double* gt) const;   // touch junction: v_j over the atom's segment
    void poly_coeffs(const double* y, double* c) const;
    bool evaluate(const double* y, Evaluation& e, bool wantH);
    bool integrate(const double* c, const double* y, Evaluation& e, bool wantH);
    void finish_hessian();
    bool dual_newton(double* y, int max_its);
    void piecewise_step(const double* y, const double* g, double* J, double* Jr, int nu, const int* ix, int nr, const bool* jfk,
                 double* const* tv, double* d) const;
    double dw_dy(int i, double t, double tm) const;
    // state i's own scale (state units): its finite bounds and its data x0, xf (the reference of TOL_X)
    double state_scale(int i) const {
        double s = fmax(fabs(tier1_.x0_[i]), fabs(tier1_.problem_->xf[i]));
        if (isfinite(state_lo_[i])) s = fmax(s, fabs(state_lo_[i]));
        return isfinite(state_hi_[i]) ? fmax(s, fabs(state_hi_[i])) : s;
    }
    double exit_tol(int i, double b) const;   // the state acceptance TOL_X at bound b of state i (relative to max(|b|, state_scale))
    double top_state_tol(int j, double b) const;   // the same for chain j's constrained (top) state
    double w_scale(const double* c, const double* y, int j) const;
    bool junction_residuals(const double* y, double* g, int* ng, double* vs, double* J = nullptr, const double* zs = nullptr,
              double* dgs = nullptr, bool* jf = nullptr);
    struct TouchResidual { double g, gt, pa[MAXM], pb[MAXM]; bool ok; };   // a touch junction's residual (touch_residual), for junction_residuals_from
    void touch_residuals(const double* y, bool wantJ, TouchResidual* tq) const;
    bool junction_residuals_from(const double* y, double* g, int* ng, double* vs, double* J, const double* zs, double* dgs, bool* jf,
               const TouchResidual* tq);
    bool tangent(const double* y, double* dth, double* dy);
    bool terminal_touch(const StateArc& s) const { return s.to_end && s.t1 >= tier1_.problem_->T; }
    double target_bound(int j, int side) const { const int i = tier1_.chain_offset_[j] + tier1_.problem_->orders[j] - 1; return side > 0 ? state_hi_[i] : state_lo_[i]; }
    double bound_now(int j, int side) const {             // bound at the current s
        const double t = target_bound(j, side);
        return (homotopy_s_ >= 1.0 || !isfinite(t)) ? t : t + (1.0 - homotopy_s_) * ((side > 0 ? start_hi_[j] : start_lo_[j]) - t);
    }
    double dbound_ds(const StateArc& s) const { return target_bound(s.chain, s.side) - (s.side > 0 ? start_hi_[s.chain] : start_lo_[s.chain]); }
    void start_homotopy(const double* y);
    void predict_step(StateResult& r, double h);
    void report_stall(StateResult& r, double s);
    void drop_arc(int q, double* y, unsigned* gone);
    bool solve_junctions(double* y, int max_its, int* outer);
    void step_limits(const double* y0, const double* tau0, const double* d, const double* uj, const int* kq, const int* ks, int nu,
               double* klo, double* khi) const;   // junctions: step limits at the ends of the linearisation pieces
    double worst_violation(const double* c, const double* y, int j, int side, double tw, double* twout, double* ta, double* tb) const;
    double touchdown(const double* c, const double* y, int q) const;
    double liftoff(const double* c, const double* y, int q) const;
    bool grow_touch(double* y);                        // a touch arriving from the wrong side opens into an arc   // where arc q's state reached its bound
    void bound_peaks(const double* c, const double* y, double* pk, double* tk, bool hi) const;
    double check_plan(const double* y, int* wc, int* ws, double* ta, double* tb, double* tw, double* psign, double* ppmp,
                 int* sq, double* st) const;
    bool multipliers_valid(const double* c, const double* y, uint32_t dall, uint32_t dbad, const uint16_t* tch) const;
    void fill_result(StateResult& r) const;
    void v_on_arc(const uint16_t* S, const double* tau, int n, int a, const double* c, const double* y,
               const StateArc* sa, int nsa, double V[MAXM][4]) const;
    // the same on a working plan e (arcs state_arcs_), with every kkt output; t0, t1: the arc's span
    bool arc_kkt(const Evaluation& e, int a, const double* c, const double* y, double Wc[MAXM][4], double Pv[MAXM][MAXM], double Vv[MAXM][4],
              double phi[2 * MAXM][4], bool has[2 * MAXM], double sig[MAXM][4], double* t0, double* t1) const;
};

}  // namespace flatmpc

#endif
