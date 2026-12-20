// Indirect motion-primitive solver for fixed-time transfers of integrator chains with a
// polytopic input constraint lo <= M v <= hi.
//
// Costs:
//   energy  : Q = 0: J = 1/2 int v'Rv [+ 1/2 |Cf (s(T)-xf)|^2, Qf = Cf'Cf], else fixed endpoint
//             (polynomial costate)
//   general : J = 1/2 int (s'Qs + v'Rv) + 1/2 (s(T)-xf)'Qf(s(T)-xf)  (or fixed endpoint)
// Method: energy -> Newton on the 12 polynomial coefficients, exact cubic events, line search
//   on the concave dual; general -> stable-basis motion primitives, Newton on the junction times
//   with exact derivatives, exact collapse events and a merit line search (crossing switches
//   re-sorted), event-driven bound-scale homotopy; closed-form walk/cost, a verification gate
//   (GeneralSolver::finish) on every result and the MPC warm start GeneralSolver::solve_warm.
//
// Embedded-friendly core: fixed-size arrays only, no heap allocation, no exceptions, no STL.
// Declare Solver/Result static/global on a microcontroller.
#ifndef FLATMPC_CORE_HPP
#define FLATMPC_CORE_HPP

#include <stdint.h>
#include "prof.hpp"

namespace flatmpc {

// Scalar type (-DFLATMPC_FLOAT: float) of the energy-cost solver (tier 1) and of the general-cost
// solver's junction Jacobian and sensitivities. The general-cost arithmetic, relations and arc
// coefficients are always double: TINY's R (cond 2e6) amplifies float round-off in the costate
// beyond the junction tolerance.
#ifdef FLATMPC_FLOAT
typedef float real;
#else
typedef double real;
#endif

#ifndef FLATMPC_MAXSA
#define FLATMPC_MAXSA 6                // tier 2: max boundary (state) arcs; sizes the shared scratch below
#endif
constexpr int MAXM = 4;              // inputs / chains
constexpr int MAXN = 12;             // states = sum of chain orders
constexpr int MAXK = 4;              // max chain order (energy cost: 4-pt Gauss-Legendre is exact, |v|^2 has degree 2K-2)
constexpr int MAXARC = 64;           // max switch times printed by the CLI
constexpr int MAXJ = MAXARC - 1;     // max junctions (switch times)
#ifndef FLATMPC_MAXARC_E
#define FLATMPC_MAXARC_E 32
#endif
constexpr int MAXARC_E = FLATMPC_MAXARC_E;   // energy cost: max arcs (overflow -> Result.failure)
constexpr int MAXJ_E = MAXARC_E - 1;
static_assert(MAXARC_E >= 2, "FLATMPC_MAXARC_E must be >= 2");
constexpr int MAXSETS = 81;          // 3^MAXM candidate active sets
constexpr int MAX_OUTER = 50;
constexpr int MAX_NEWTON = 50;
constexpr int N2 = 2 * MAXN;         // Hamiltonian state (s, lambda)
constexpr int GN = 24;               // Taylor order of the sign tests at an event (general cost)
// shortcut: policy (8 fresh / 16 chord steps per corrector): fewer give up a homotopy step sooner (shorter steps, more
// of them), more spend the budget on a step that a shorter one would make easy; no tolerance behind it
constexpr int MAX_TAU_NEWTON = 8;    // Newton iterations on the junction times per corrector
// shortcut: policy: a larger value tries the one-step jump on worse violations (fast when it works, a wasted corrector when not)
constexpr double KAP_PLAIN = 3.0;    // violation ratio up to which kappa0 -> 1 is tried in one step
// shortcut: policy: the worst-case cold solve time (and time to report a failure) vs the cases that need a long path
constexpr int MAX_GEN_ITS = 1000;    // total Newton iterations, general cost (all homotopy steps)
constexpr int NPOLY = 2 * MAXK + 1;  // terms of an arc's centre polynomial: nilpotency index + 1
#ifndef FLATMPC_NSD
#define FLATMPC_NSD 8
#endif
constexpr int NSD = FLATMPC_NSD;       // max slow modal dimensions coupled into the centre (general cost;
                                     // TINY at T = 0.45 needs 4, R1 8; 2 x 4 x 10 doubles of stack each)

struct Problem {
    int m;                           // number of chains / inputs
    int orders[MAXM];                // chain orders (contiguous Brunovsky ordering)
    double T;
    double x0[MAXN], xf[MAXN];
    int has_bounds;                  // 0: unconstrained
    double M[MAXM][MAXM];            // u = M v
    double lo[MAXM], hi[MAXM];       // +-HUGE_VAL disables a side
    int has_cost;                    // 0: energy cost (Q = 0, R = I, fixed endpoint); Q = 0 is always energy
    double Q[MAXN][MAXN];
    double R[MAXM][MAXM];
    int has_Qf;                      // 0: fixed endpoint s(T) = xf
    double Qf[MAXN][MAXN];
};

// MPC step policy for any tier (SolverT = Solver / StateSolver / GeneralSolver, ResultT = its result):
//   iterate : the newest iterate. Each warm step continues from it, shifted by dt, converged or not, so N
//          iterations per step over M steps act like M x N.
//   plan : the last verified (converged) solution, and age the time since it was verified. The input applied
//          is the plan on [age, age + dt] (the verified plan shifted by dt per failed step) until a solve
//          verifies again.
// The iterate is applied before the first verified solve and once the plan is used up (age + dt > T, after
// T/dt failures in a row): nothing verified is left, and the iterate is the only input that still reacts to x0.
// RAM: one extra ResultT.
template <class SolverT, class ResultT> struct MpcPlan {
    ResultT iterate, plan;
    double age = -1.0;                               // < 0: no verified plan
    bool keep(bool ok, double dt) {
        FLATMPC_PROF_SCOPE(M_KEEP);
        if (ok) plan = iterate, age = 0.0;
        else if (age >= 0.0) age += dt;
        return ok;
    }
    bool cold(SolverT& s) { age = -1.0; return keep(s.solve(iterate), 0.0); }   // starts afresh
    bool warm(SolverT& s, int max_its, double dt) { return keep(s.solve_warm(iterate, max_its, dt), dt); }
    bool use_iterate(const SolverT& s, double dt) const { return age < 0.0 || age + dt > s.horizon() * (1.0 + 1e-12); }   // apply iterate
    // mean input over the next dt (what a zero-order hold applies)
    bool mean_u(const SolverT& s, double dt, double u[MAXM]) const {
        FLATMPC_PROF_SCOPE(M_MEAN_U);
        return use_iterate(s, dt) ? s.mean_u(iterate, 0.0, dt, u) : s.mean_u(plan, age, age + dt, u);
    }
};

}  // namespace flatmpc

#endif
