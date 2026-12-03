// Indirect motion-primitive solver for fixed-time transfers of integrator chains with a
// polytopic input constraint lo <= M v <= hi. Port of develop/python/lqocp.py.
//
// Costs:
//   energy  : Q = 0: J = 1/2 int v'Rv [+ 1/2 |Cf (s(T)-xf)|^2, Qf = Cf'Cf], else fixed endpoint
//             (polynomial costate)
//   general : J = 1/2 int (s'Qs + v'Rv) + 1/2 (s(T)-xf)'Qf(s(T)-xf)  (or fixed endpoint)
// Method: energy -> Newton on the 12 polynomial coefficients, exact cubic events, line search
//   on the concave dual; general -> stable-basis motion primitives, Newton on the junction times
//   with exact derivatives, exact collapse events and a merit line search (crossing switches
//   re-sorted), event-driven bound-scale homotopy; closed-form walk/cost, a verification gate
//   (GSolver::finish) on every result and the MPC warm start GSolver::solve_warm.
//
// Embedded-friendly core: fixed-size arrays only, no heap allocation, no exceptions, no STL.
// Declare Solver/Result static/global on a microcontroller.
#ifndef LQOCP_HPP
#define LQOCP_HPP

#include <stdint.h>
#include "lqocp_prof.hpp"

namespace lqocp {

// Scalar type (-DLQOCP_FLOAT: float) of the energy-cost solver (tier 1) and of the general-cost
// solver's junction Jacobian and sensitivities. The general-cost arithmetic, relations and arc
// coefficients are always double: TINY's R (cond 2e6) amplifies float round-off in the costate
// beyond the junction tolerance.
#ifdef LQOCP_FLOAT
typedef float real;
#else
typedef double real;
#endif

#ifndef LQOCP_MAXSA
#define LQOCP_MAXSA 6                // tier 2: max boundary (state) arcs; sizes the shared scratch below
#endif
constexpr int MAXM = 4;              // inputs / chains
constexpr int MAXN = 12;             // states = sum of chain orders
constexpr int MAXK = 4;              // max chain order (energy cost: 4-pt Gauss-Legendre is exact, |v|^2 has degree 2K-2)
constexpr int MAXARC = 64;           // max switch times printed by the CLI
constexpr int MAXJ = MAXARC - 1;     // max junctions (switch times)
#ifndef LQOCP_MAXARC_E
#define LQOCP_MAXARC_E 32
#endif
constexpr int MAXARC_E = LQOCP_MAXARC_E;   // energy cost: max arcs (overflow -> Result.failure)
constexpr int MAXJ_E = MAXARC_E - 1;
static_assert(MAXARC_E >= 2, "LQOCP_MAXARC_E must be >= 2");
constexpr int MAXSETS = 81;          // 3^MAXM candidate active sets
constexpr int MAX_OUTER = 50;
constexpr int MAX_NEWTON = 50;
constexpr int N2 = 2 * MAXN;         // Hamiltonian state (s, lambda)
constexpr int GN = 24;               // Taylor order of the sign tests at an event (general cost)
constexpr int MAX_TAU_NEWTON = 8;    // Newton iterations on the junction times per corrector
constexpr double KAP_PLAIN = 3.0;    // violation ratio up to which kappa0 -> 1 is tried in one step
constexpr int MAX_GEN_ITS = 1000;    // total Newton iterations, general cost (all homotopy steps)
constexpr double DL_MIN = 1e-3;      // homotopy stall: a step in log kappa below this ends the cold solve
constexpr int NPOLY = 2 * MAXK + 1;  // terms of an arc's centre polynomial: nilpotency index + 1
#ifndef LQOCP_NSD
#define LQOCP_NSD 8
#endif
constexpr int NSD = LQOCP_NSD;       // max slow modal dimensions coupled into the centre (general cost;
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
    const char* setup_failure() const { return sfail_; }   // why setup returned false
    // Returns r.converged. A general cost returns false (use GSolver).
    bool solve(Result& r);
    // MPC warm start from the previous result r, converged or not, computed dt earlier (the time the
    // horizon has moved; update x0 with set_x0 first). r is first shifted by dt: switch times -dt, ended arcs
    // dropped, the last arc stretched to T, the costate polynomial c (and mu) Taylor-shifted exactly; on
    // [T - dt, T] the guess is the natural extension of the costate polynomial. Then Newton on the switch
    // times of that pattern r.S (at most min(max_its, 4) iterations, accepted only if verified; r.reduced),
    // else the dual Newton from the shifted r.c / r.mu with at most max_its iterations (then r is the
    // current iterate; its v = Proj(w) is feasible). dt = 0: no shift. MPC policy: see MpcPlan.
    bool solve_warm(Result& r, int max_its, double dt);
    bool solve_warm(Result&, double, double) = delete;   // a swapped (r, dt, max_its) call: a compile error
    bool set_x0(const double* x0);   // false if x0 is not finite
    // mean u on [t0, t1] (what a zero-order hold should apply); false: no plan
    bool mean_u(const Result& r, double t0, double t1, double u[MAXM]) const;
    void eval_u(const Result& r, double t, double u[MAXM]) const;
    void eval_x(const Result& r, double t, double x[MAXN]) const;
    int switch_times(const Result& r, double* out, int maxout) const;
    bool is_general() const { return general_; }
    double horizon() const { return p_->T; }

private:
    friend class StateSolver;        // tier 2 (lqocp_state.hpp) reuses the setup data
    struct Eval {                    // energy newton: evaluation of one iterate c (its ds(T)/dc is in G_)
        int narcs;
        uint16_t S[MAXARC_E];
        real tau[MAXJ_E];
        real F[MAXN];
        real scale, D, Dabs;         // Dabs: the size of D's terms (its rounding)
        int ndeg;
    };
    struct EnergyWork {
        Eval ev[2];
    };
    const Problem* p_;
    real x0_[MAXN];
    const char* sfail_ = nullptr;
    bool setup_(const Problem& p);
    int n_, m_, off_[MAXM];
    real rows_[2 * MAXM][MAXM], rhs_[2 * MAXM], rownorm2_[2 * MAXM];
    bool finite_[2 * MAXM];
    uint16_t sets_[MAXSETS];
    int nsets_;
    real free_[MAXN];
    real R_;
    real jmax_;                      // max of 1/2 v^T R v over the thrust box (HUGE_VAL: unbounded): T jmax_ >= any J
    real sig_[MAXN];                 // fixed-endpoint stop scale per state: max(|xf_i|, box reach); |free_i| added at the stop
    bool identity_;
    bool general_;
    bool rI_, qf_;                   // R = I; terminal cost (else fixed endpoint)
    real Lc_[MAXM][MAXM], Lci_[MAXM][MAXM];       // R = Lc Lc^T; projection in vt = Lc^T v
    real Lm_[MAXN * MAXN], Linv_[MAXN * MAXN];   // energy: c = Lm nu
    real Cf_[MAXN * MAXN], g_[MAXN];             // Qf = Cf^T Cf; g = Cf (xf - e^{AT} x0)
    // scratch sizes in doubles: tier-1 solve; tier 2 (lqocp_state.hpp: H (NY x NY) and Z (NY x 2 MAXSA))
    static constexpr int XS_T1 = (sizeof(EnergyWork) + 2 * MAXN * MAXN * sizeof(real)) / sizeof(double);
    static constexpr int XS_NY = MAXN + LQOCP_MAXSA;
#ifdef LQOCP_NO_STATE                // build without StateSolver: no tier-2 scratch (lqocp_state.hpp's static_assert then fails)
    static constexpr int XS_T2 = 0;
#else
    static constexpr int XS_T2 = XS_NY * XS_NY + (XS_NY * (XS_NY + 1) / 2 > XS_NY * 2 * LQOCP_MAXSA ? XS_NY * (XS_NY + 1) / 2 : XS_NY * 2 * LQOCP_MAXSA);
#endif
    union {                          // tier-1 solve scratch; StateSolver reuses it as xs_ after the tier-1 solve
        struct {
            EnergyWork ew_;
            mutable real G_[MAXN * MAXN], W_[MAXN * MAXN];  // workspace: ds(T)/dc of ev[cur]; Newton matrix
        };
        double xs_[XS_T1 > XS_T2 ? XS_T1 : XS_T2];
    };
    bool capfail_;                   // MAXARC_E was exceeded during this solve

    // shared / energy (an arc sequence is S[0..n-1] with switch times tau[0..n-2])
    void w_of(const real* c, real t, real* w) const;
    void phib(real dt, real K[MAXN][MAXM]) const;
    void phi_x0(real dt, real* s) const;
    bool affine(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const;
    bool pq(uint16_t S, real P[MAXM][MAXM], real q[MAXM]) const;   // v = P w + q on set S
    void span(const real* tau, int n, int a, real* t0, real* t1) const {
        *t0 = a ? tau[a - 1] : 0.0;
        *t1 = (a + 1 < n) ? tau[a] : (real)p_->T;
    }
    bool sets_ok(const uint16_t* S, int n) const;
    void assemble(const uint16_t* S, const real* tau, int n, real* G, real* h) const;
    bool solve_c(const uint16_t* S, const real* tau, int n, real* c) const;
    real cost(const uint16_t* S, const real* tau, int n, const real* c) const;
    real vR(int j, const real* v) const {        // (R v)_j
        real s = 0.0;
        for (int k = 0; k < m_; ++k) s += (real)p_->R[j][k] * v[k];
        return s;
    }
    void v_on(const real P[MAXM][MAXM], const real* q, const real* c, real t, real* v) const;
    bool start(Result& r, int warm_its);
    void shift_warm(Result& r, real dt);
    void shift_dual(real* c, real* y, real dt) const;   // c(t) -> c(t + dt); y: its nu (or mu with Qf)
    bool solve_newton(Result& r, int warm_its);
    __attribute__((noinline)) bool try_reduced(Result& r, int max_its);
    __attribute__((noinline)) bool solve_reduced(Result& r, int max_its, int* its);
    __attribute__((noinline)) real gapk(uint16_t SL, uint16_t SR, real t, const real* c, real* e, real* gd,
                                        real* gs) const;
    __attribute__((noinline)) void swjac(uint16_t SL, uint16_t SR, real t, const real* c, real g, real gd,
                                         const real* e, real* d) const;
    real vtol(real amp) const;
    void row_polys(uint16_t S, const real* c, real phi[2 * MAXM][4], bool has[2 * MAXM]) const;
    bool lex_ok(uint16_t S, const real* c, real t, uint16_t ev, real phi[2 * MAXM][4], bool has[2 * MAXM]) const;
    bool lex_set(const real* c, real t, uint16_t ev, uint16_t guess, uint16_t* out, real phi[2 * MAXM][4],
                 bool has[2 * MAXM]) const;
    bool valid_set(uint16_t S) const;
    bool walk(const real* c, Eval& e);
    bool walk_box(const real* c, Eval& e);
    bool evaluate(const real* c, const real* mu, Eval& e);
    real dual(const uint16_t* S, const real* tau, int n, const real* c, const real* mu, real* dabs = nullptr) const;
    bool infeasible(real D, real Dabs, int narcs) const;
    real verify(const uint16_t* S, const real* tau, int n, const real* c, real* amp = nullptr) const;
};

// =====================================================================================
// General LQ cost: stable-basis motion primitives, Newton on the
// junction times, bound-scale homotopy. Memory is sized by compile-time constants:
//   LQOCP_NA  max arcs; LQOCP_NCK stored forward relations (fewer -> recomputed, O(N^2) time);
//   LQOCP_NB  junction-sensitivity columns per sweep (fewer -> more sweeps).
// The per-active-set bases come from a BasisFn: a table made offline by gen_basis_table (embedded;
// in flash with LQOCP_FLASH=PROGMEM, else in RAM) or BasisBuilder (lqocp_basis.cpp, on demand; host).
// =====================================================================================
#ifndef LQOCP_NA
#define LQOCP_NA 48
#endif
#ifndef LQOCP_NCK
#define LQOCP_NCK (LQOCP_NA + 1)
#endif
#ifndef LQOCP_NB
#define LQOCP_NB (LQOCP_NA - 1)
#endif
constexpr int NA = LQOCP_NA;         // max arcs of a general-cost trajectory
constexpr int NJ = NA - 1;
constexpr int NR = NA;               // max junction residual rows
constexpr int NCK = LQOCP_NCK;
constexpr int NB = LQOCP_NB;
constexpr int NCOL = N2 + 1 + NB;    // relation row: z | rhs | sensitivities
static_assert(NA >= 1 && NA <= 127, "LQOCP_NA: 1..127 (junction indices are int8_t)");
static_assert(NB >= 1 && NCK >= 1, "LQOCP_NB and LQOCP_NCK must be >= 1");

// Bound-independent primitive of one active set S: H_S = W diag(Ls, Tc, Lu) W^-1, where the
// stable/unstable parts are modal (1x1 real or 2x2 [[re, im], [-im, re]] blocks) and Tc is the
// centre block Tc = [[N, X], [0, Ls]]: N (nz x nz) holds the zero eigenvalues of the saturated
// channels, exactly nilpotent (staircase form, strictly block upper triangular, N^ni = 0); Ls holds
// the slow modal blocks whose eigenvectors are too close to N's subspace to split off (re/im of
// their columns are set), coupled to N by X. e^{Tc L} is then exact in closed form: a polynomial
// in N plus the phi-functions of the slow eigenvalues. H_S depends only on WHICH rows are
// active, not on the side, so one basis serves S and its mirror: key basis_key(S). Arrays may
// live in flash.
// W^-1 is not stored: W^-1 = Om^-1 W^T J with Om = W^T J W (H_S is Hamiltonian, J = [[0, I], [-I, 0]]
// on z = (s, lambda)). W is built so that Om pairs each column with one partner, Om(x, y) = 1: Om^-1
// is then a signed partner map, eta_i = pj-sign * (W^T J z)_partner, except on the group (pj[i] = 0:
// the centre when it holds slow modes, columns whose mirror is a slow mode), where Gi = (Om_gg)^-1.
// A set whose Om the builder cannot make J-structured to round-off keeps its W with every column in the
// group (dense fallback: Gi = Om^-1, 2n x 2n).
inline uint16_t basis_key(uint16_t S) { return (uint16_t)((S | (S >> 1)) & 0x5555u); }
struct SetBasis {
    uint16_t S;                      // basis_key of the sets it serves
    uint8_t ns, nc, nz, ni;          // nu = 2n - ns - nc; nz: size of N; ni: index of N (<= 2 MAXK)
    double tcn;                      // ||Tc||_inf
    const double* W;                 // 2n x 2n, row-major
    const int8_t* pj;                // J-partner of each column: +-(p + 1) (eta_i = +-(W^T J z)_p), 0: group
    const double* Gi;                // ng x ng (ng: columns with pj = 0, in order): inverse of Om on the group
    const double* re;                // 2n modal real parts (stable / unstable columns)
    const double* im;                // +b, -b on the two columns of a complex pair, else 0
    const double* Tc;                // nc x nc
    const double* cs;                // column norms of W (GResult.x stores x * cs)
    uint32_t hash;                   // GSolver::phash() of the problem it was built for (setup data H_S depends on)
};
typedef const SetBasis* (*BasisFn)(void* ctx, uint16_t S);

struct GResult {
    int narcs;
    uint16_t S[NA];                  // active set of each arc
    double t1[NA];                   // arc end times (t1[narcs-1] = T)
    double x[NA][N2];                // arc coefficients (a, c, b) in the set's basis, times cs
    double cost;
    double residual;                 // terminal condition residual relative to its terms (converged: <= 1e-12)
    double pmp_violation;
    int iterations;                  // Newton iterations on the junction times (all homotopy steps)
    int outer_iterations;            // homotopy steps
    int degenerate_events;
    bool converged;
    const char* failure;             // short reason when not converged (else nullptr)
};

class GSolver {
public:
    // p must stay alive (it is referenced, not copied). R = Lc Lc^T must be SPD.
    // p is frozen after setup: only x0 may change between solves (set_x0). Editing p, or attaching other bases,
    // needs a new setup (factors and warm caches are taken from p at setup).
    // On false, setup_failure says why (the checks of tier 1: dimensions, finiteness, lo <= hi, R, Q, Qf symmetric;
    // Q, Qf PSD, R SPD).
    bool setup(const Problem& p, BasisFn fn, void* ctx);
    const char* setup_failure = nullptr;
    bool solve(GResult& r);
    // MPC warm start from the previous result r, converged or not, computed dt earlier (x0 updated with
    // set_x0): junction times -dt, ended arcs dropped, the last arc stretched to T (the BVP recomputes the
    // costate); at most max_its Newton iterations (then r is the current iterate). MPC policy: see MpcPlan.
    bool solve_warm(GResult& r, int max_its, double dt);
    bool solve_warm(GResult&, double, double) = delete;   // a swapped (r, dt, max_its) call: a compile error
    // (setup copies p.x0) false if x0 is not finite: the next solve then fails
    bool set_x0(const double* x0);
    // eval_u and mean_u (mean u on [t0, t1], what a zero-order hold should apply) saturate u to the
    // bounds lo <= M u <= hi (a capped warm step's iterate can leave them); false: no plan (hold u)
    bool eval_u(const GResult& r, double t, double u[MAXM]) const;
    void eval_x(const GResult& r, double t, double x[MAXN]) const;
    bool mean_u(const GResult& r, double t0, double t1, double u[MAXM]) const;
    int switch_times(const GResult& r, double* out, int maxout) const;
    // for basis builders
    int n2() const { return 2 * n_; }
    int nsets() const { return nsets_; }
    uint16_t set(int i) const;
    bool hmat(uint16_t S, double* H) const;   // homogeneous H_S (2n x 2n, row-major)
    uint32_t phash() const { return ph_; }    // hash of what H_S depends on (orders, Q, R, M); a basis must carry it
    double horizon() const { return p_->T; }

private:
    struct Arc {                     // per-arc data derived on the fly
        const SetBasis* b;
        uint16_t S;
        double t0, L;
        double P[MAXM][MAXM], q[MAXM];
        double yp[N2];               // particular part (modal); centre entries: forcing
        const double* x;
    };
    struct ArcFn {                   // wt on one arc as exponential-polynomials
        const SetBasis* b;
        double L;
        int m;                       // channels (rows j >= m are not filled)
        int np;                      // centre polynomial terms
        int nsb, sk, nz;             // slow blocks, phi terms per block (ni + 2), size of N
        int sc[NSD];                 // first centre column of each slow block
        double amp[MAXM][N2];        // modal amplitudes (a pair: P, Q of A = P - iQ)
        double poly[MAXM][NPOLY];
        double sl[MAXM][NSD][NPOLY + 1];      // slow block q: sum_k Re[A_k g_k(sig)], A_k = (P, -Q)
                                              // in the slots of its columns sc[q] - nz (+1: pair)
        double c[MAXM];
    };
    struct RowFn {                   // one switching row g0 + G wt on the arc of F
        const ArcFn* F;
        double G[MAXM], c0, scale;
        double u(int i) const { double s = 0.0; for (int j = 0; j < F->m; ++j) s += G[j] * F->amp[j][i]; return s; }
        double p(int k) const { double s = 0.0; for (int j = 0; j < F->m; ++j) s += G[j] * F->poly[j][k]; return s; }
        double s(int q, int k, int c) const {
            if (c && F->b->im[F->b->ns + F->sc[q]] == 0.0) return 0.0;
            double t = 0.0;
            for (int j = 0; j < F->m; ++j) t += G[j] * F->sl[j][F->sc[q] - F->nz + c][k];
            return t;
        }
    };
    const Problem* p_;
    BasisFn bfn_;
    void* bctx_;
    int n_, m_, off_[MAXM], end_[MAXM];
    double x0_[MAXN];
    bool x0ok_;
    double rows_[2 * MAXM][MAXM], rhs_[2 * MAXM], rhs0_[2 * MAXM], rownorm2_[2 * MAXM];
    bool finite_[2 * MAXM];
    int nsets_;
    uint32_t ph_;
    double R_;
    double sig_[MAXN];               // terminal check scale per state: max(|xf_i|, box reach); |free_i|, |s_i(T)| added there
    double LiT_[MAXM][MAXM];         // Lc^-T: B~ = B Lc^-T has row end_[j] = LiT_[j]
    double Lc_[MAXM][MAXM];
    double Cf_[MAXN * MAXN];         // Qf = Cf^T Cf (psd_factor; gterm)
    bool capfail_;                   // an arc/row capacity (NA, NR) was exceeded
    int budget_;                     // Newton iterations left (iteration cap)
    bool cert_;                      // the BVP solution in place was certified by the walk
    bool infeas_;                    // diverged(): the weak-duality certificate proved the endpoint unreachable
    double jbnd_;                    // diverged(): bound on |lambda(T)|^2 at a PMP point (Qf, 0 in the box), < 0: none, NaN: not computed yet
    double wthr_;                    // largest switching-row level the walk certified
    double wrat_;                    // largest ratio of such a level to the row's verification tolerance (no noise)
    bool mreg_;                      // M regular to rounding (clampu inverts it)
    bool hom_ = false;              // refine()'s sweep: plan defects injected, particular parts off
    bool hx_ = false;               // bvp1()'s map columns: x0 = a unit vector, no forcing, xf = 0
    bool warm_ = false;             // solve_warm's corrector: one-arc BVPs through bvp1()
    // one-arc BVP map (bvp1): R_out->x[0] = wc_[0] + wM_[0] x0, zT_ = wc_[1] + wM_[1] x0 for set wS_ at bounds wrhs_
    bool wok_ = false;
    uint16_t wS_;
    double wT_, wrhs_[2 * MAXM], wc_[2][N2], wM_[2][N2][MAXN];
    mutable uint16_t bkey_;          // basis key whose BasisFn lookup failed (0xFFFF: none)
    char why_[40];                   // failure text of bfail()
    GResult* R_out;
    // homotopy / structure
    int an_, hn_, wn_;
    uint16_t aseq_[NA], hseq_[NA], wseq_[NA];
    double atau_[NJ], htau_[NJ], wtau_[NA];
    double hkap_;
    double zT_[N2];
    int events_;
    // junction residual rows
    int nr_;
    int8_t jq_[NR], jk_[NR];
    // linear algebra work
    double rel_[MAXN][NCOL];         // carried relation (12 rows)
    // stored relations at checkpoints 1..NCK-1 (checkpoint 0 is the initial relation s = x0)
    double ck_[NCK > 1 ? NCK - 1 : 1][NCK > 1 ? MAXN : 1][NCK > 1 ? N2 + 1 + NB : 1];
    real Z_[N2][NB];                 // backward sensitivities
    double Dj_[NB][MAXM];            // jumps of the sensitivity block (chain-end entries)
    mutable Arc ac_;                 // scratch arc (sweep step, walk, zstart)
    // modal factors at one point of one arc, shared by all switching rows evaluated there (walk):
    // e = e^{Re lam (sig - anc)}, cs = (cos, sin)(Im lam (sig - anc)) of a pair, bnd = the bound
    // factor of lead() (kind 1) or node() (kind 2) at half-width h (and, kind 2: the node [lo, hi]). One slot per kind,
    // kept across solves (a pure function of its key: a warm step's walk of an unchanged arc finds its points there);
    // mc_ = the slot of the last mtab() call
    struct MTab { const SetBasis* b; uint16_t S; double L, sig, h, lo, hi; double e[N2], cs[N2], bnd[N2]; };
    mutable MTab mt_[3];
    mutable const MTab* mc_;
    // xgap()'s one-arc bound for the set eb_ (key eS_, length eL_): per stored coefficient its factor, and the yp term
    const SetBasis* eb_ = nullptr;
    uint16_t eS_;
    double eL_, kap_[N2], ey_;
    void mtab(const ArcFn& F, double sig, double h, int kind, double lo = 0.0, double hi = 0.0) const;
    real J_[NR][NJ + 1];             // junction Jacobian | residual

    void wt_of(const double* lam, double* wt) const;
    void hmul(const double P[MAXM][MAXM], const double* q, const double* z, double* out) const;
    bool affine(uint16_t S, double P[MAXM][MAXM], double q[MAXM]) const;
    bool valid_set(uint16_t S) const;
    template <class F> bool for_sets(F f) const;
    int gphi(uint16_t S, int keys[2 * MAXM], double G[2 * MAXM][MAXM], double g0[2 * MAXM]) const;
    bool rowphi(const uint16_t* seq, int q, double G[MAXM], double* g0) const;
    bool arc(int k, const uint16_t* seq, int N, const double* tau, Arc& a) const;
    __attribute__((noinline)) void zat(const Arc& a, double sig, double* z, double* za = nullptr) const;
    void zstart(const uint16_t* seq, int N, const double* tau, int k, double* z) const;
    void cexp(const Arc& a, double L, double* y, bool row, bool aff) const;
    bool chan(const Arc& a, ArcFn& F) const;
    void rowfn(const ArcFn& F, const double* G, double g0, RowFn& f) const;
    void feval(const RowFn& f, double sig, int nd, double* d) const;
    void scoef(const RowFn& f, int q, int nder, double (*A)[2]) const;
    double sbound(const RowFn& f, int nder, double t, bool full) const;
    void sadd(const RowFn& f, double sig, int nd, double* d) const;
    __attribute__((noinline)) void ptaylor(const RowFn& f, double sig, int nd, double* d) const;
    double node(const RowFn& f, double lo, double hi, double* d, double* M2) const;
    double froot(const RowFn& f, double lo, double hi) const;
    double pbb(const RowFn& f, double a, double b, double thr, bool first, double* root, bool* simple) const;
    double bb(const RowFn& f, double a, double b, double thr, double atol, bool first, double* root,
              bool* simple) const;
    double hloc(const SetBasis& b) const;
    void wint(const ArcFn& F, double sa, double sb, double* I) const;
    void wmom(const ArcFn& F, double I[MAXM][MAXK]) const;
    double xgap(const GResult& R);
    void rtaylor(const ArcFn& F, const double* G, double g0, double sig, double* cs) const;
    void gscale(double kap);
    void clampu(double* u) const;
    bool glex_ok(uint16_t S, const ArcFn& F, double sig, double h, double* tol, uint16_t ev) const;
    bool glex_set(const ArcFn& F, double sig, double h, uint16_t guess, uint16_t* out, double* tol,
                  uint16_t ev) const;
    __attribute__((noinline)) double lead(const ArcFn& F, const double* G, double g0, double sig, double h,
                                          double* tol, int* ilead, bool ev) const;
    __attribute__((noinline)) int events(const ArcFn& F, uint16_t S, double sig, double h, double* rootk,
                                         bool* simplek, int* keyk, double* s1, const double* lexed, uint16_t ev,
                                         uint16_t* imm);
    bool gwalk(const uint16_t* seq, int N, const double* tau, int* ndeg);
    double jbound(const uint16_t* seq, int N, const double* tau) const;
    double gverify(const uint16_t* seq, int N, const double* tau, double D, double* worst);
    __attribute__((noinline)) double gends(const uint16_t* seq, int N, const double* tau) const;
    double gcost(const uint16_t* seq, int N, const double* tau, double ends);
    __attribute__((noinline)) double gterm(double* jf) const;
    double gmax_ratio(const uint16_t* seq, int N, const double* tau);
    void init_rel();
    bool fstep(const Arc& a, int nb);
    void vstep(const Arc& a);
    bool ortho(int c1);
    void jump(const uint16_t* seq, int N, const double* tau, int j, double* D) const;
    void inject(int k, int b0, int nb);
    bool advance(const uint16_t* seq, int N, const double* tau, int k, int b0, int nb);
    bool forward(const uint16_t* seq, int N, const double* tau, int b0, int nb, int* stride);
    bool load(const uint16_t* seq, int N, const double* tau, int k, int stride, int b0, int nb);
    __attribute__((noinline)) bool terminal(int nb, double* zT, const double* zp = nullptr);
    bool defect(const uint16_t* seq, int N, const double* tau, int k, double* d) const;
    bool hjump(const uint16_t* seq, int N, const double* tau, int k);
    void unforce(Arc& a) const;
    void zrows(const Arc& a, const double* eta);
    bool refine(const uint16_t* seq, int N, const double* tau);
    __attribute__((noinline)) bool recover(const Arc& a, int nb, bool aff, double* xout, double* zb);
    bool bvp(const uint16_t* seq, int N, const double* tau);
    bool bvp1(const uint16_t* seq, const double* tau);
    int jrows(const uint16_t* seq, int N);
    double resid(const uint16_t* seq, int N, const double* tau, double* r) const;
    bool sens(const uint16_t* seq, int N, const double* tau);
    __attribute__((noinline)) double explicit_term(const uint16_t* seq, int N, const double* tau, int q) const;
    uint16_t swapset(const uint16_t* seq, int N, int j) const;
    void collapse(uint16_t* seq, int* N, double* tau, int j) const;
    bool cross(const uint16_t* seq, int N, const double* tn, uint16_t* sq, double* t) const;
    bool newton_tau(uint16_t* seq, int* N, double* tau, int* its);
    bool propose(const uint16_t* seq, int N, const double* tau, int* ndeg);
    bool correct(int* its, int* outer, int* ndeg, int rounds);
    void begin(GResult& R, int max_its);
    const char* bfail();
    bool cold(GResult& R, int max_its);
    bool finish(GResult& R, bool conv, const char* why, int its, int nsteps, int ndeg);
    bool infeasible() const;
    bool diverged(bool pmp);
    void free_bound();
};

// Host helper: computes SetBasis data on demand (staircase + sign function + modal blocks).
// A key whose build failed is remembered and not rebuilt.
class BasisBuilder {
public:
    void attach(const GSolver* g) { g_ = g; n_ = nbad_ = 0; }
    static const SetBasis* fn(void* ctx, uint16_t S) { return static_cast<BasisBuilder*>(ctx)->get(S); }
    const SetBasis* get(uint16_t S);
    int count() const { return n_; }
    const SetBasis& at(int i) const { return sb_[i]; }

private:
    const GSolver* g_ = nullptr;
    int n_ = 0, nbad_ = 0;
    uint16_t bad_[MAXSETS];
    SetBasis sb_[MAXSETS];
    double W_[MAXSETS][N2 * N2], Gi_[MAXSETS][N2 * N2], re_[MAXSETS][N2], im_[MAXSETS][N2],
        Tc_[MAXSETS][N2 * N2], cs_[MAXSETS][N2];
    int8_t pj_[MAXSETS][N2];
    bool build(uint16_t S, int slot);
};

// MPC step policy for any tier (S = Solver / StateSolver / GSolver, R = its result):
//   it   : the newest iterate. Each warm step continues from it, shifted by dt, converged or not, so N
//          iterations per step over M steps act like M x N.
//   plan : the last verified (converged) solution, and age the time since it was verified. The input applied
//          is the plan on [age, age + dt] (the verified plan shifted by dt per failed step) until a solve
//          verifies again.
// The iterate is applied before the first verified solve and once the plan is used up (age + dt > T, after
// T/dt failures in a row): nothing verified is left, and the iterate is the only input that still reacts to x0.
// RAM: one extra R.
template <class S, class R> struct MpcPlan {
    R it, plan;
    double age = -1.0;                               // < 0: no verified plan
    bool keep(bool ok, double dt) {
        LQOCP_PROF_SCOPE(M_KEEP);
        if (ok) plan = it, age = 0.0;
        else if (age >= 0.0) age += dt;
        return ok;
    }
    bool cold(S& s) { age = -1.0; return keep(s.solve(it), 0.0); }   // starts afresh
    bool warm(S& s, int max_its, double dt) { return keep(s.solve_warm(it, max_its, dt), dt); }
    bool use_it(const S& s, double dt) const { return age < 0.0 || age + dt > s.horizon() * (1.0 + 1e-12); }   // apply it
    // mean input over the next dt (what a zero-order hold applies)
    bool mean_u(const S& s, double dt, double u[MAXM]) const {
        LQOCP_PROF_SCOPE(M_MEANU);
        return use_it(s, dt) ? s.mean_u(it, 0.0, dt, u) : s.mean_u(plan, age, age + dt, u);
    }
};

}  // namespace lqocp

#endif
