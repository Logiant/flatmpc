// Tier 3: general LQ cost (Q, R, Qf): GeneralSolver, GeneralResult, SetBasis, BasisBuilder.
#ifndef FLATMPC_GENERAL_HPP
#define FLATMPC_GENERAL_HPP

#include "core.hpp"

namespace flatmpc {

// =====================================================================================
// General LQ cost: stable-basis motion primitives, Newton on the
// junction times, bound-scale homotopy. Memory is sized by compile-time constants:
//   FLATMPC_NA  max arcs; FLATMPC_NCK stored forward relations (fewer -> recomputed, O(N^2) time);
//   FLATMPC_NB  junction-sensitivity columns per sweep (fewer -> more sweeps).
// The per-active-set bases come from a BasisLookup: a table made offline by gen_basis_table (embedded;
// in flash with FLATMPC_FLASH=PROGMEM, else in RAM) or BasisBuilder (general_basis.cpp, on demand; host).
// =====================================================================================
#ifndef FLATMPC_NA
#define FLATMPC_NA 48
#endif
#ifndef FLATMPC_NCK
#define FLATMPC_NCK (FLATMPC_NA + 1)
#endif
#ifndef FLATMPC_NB
#define FLATMPC_NB (FLATMPC_NA - 1)
#endif
constexpr int NA = FLATMPC_NA;         // max arcs of a general-cost trajectory
constexpr int NJ = NA - 1;
constexpr int NR = NA;               // max junction residual rows
constexpr int NCK = FLATMPC_NCK;
constexpr int NB = FLATMPC_NB;
constexpr int NCOL = N2 + 1 + NB;    // relation row: z | rhs | sensitivities
static_assert(NA >= 1 && NA <= 127, "FLATMPC_NA: 1..127 (junction indices are int8_t)");
static_assert(NB >= 1 && NCK >= 1, "FLATMPC_NB and FLATMPC_NCK must be >= 1");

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
    uint8_t ref;                     // 1: W^-1 by the Om form is unstable on this basis; take one refinement step
    double tcn;                      // ||Tc||_inf
    double cerr;                     // costate rows' error over the horizon relative to their size (builder's check)
    const double* W;                 // 2n x 2n, row-major
    const int8_t* pj;                // J-partner of each column: +-(p + 1) (eta_i = +-(W^T J z)_p), 0: group
    const double* Gi;                // ng x ng (ng: columns with pj = 0, in order): inverse of Om on the group
    const double* re;                // 2n modal real parts (stable / unstable columns)
    const double* im;                // +b, -b on the two columns of a complex pair, else 0
    const double* Tc;                // nc x nc
    const double* cs;                // column norms of W (GeneralResult.x stores x * cs)
    uint32_t hash;                   // GeneralSolver::phash() of the problem it was built for (setup data H_S depends on)
};
typedef const SetBasis* (*BasisLookup)(void* ctx, uint16_t S);

struct GeneralResult {
    int narcs;
    uint16_t S[NA];                  // active set of each arc
    double t1[NA];                   // arc end times (t1[narcs-1] = T)
    double x[NA][N2];                // arc coefficients (a, c, b) in the set's basis, times cs
    double cost;
    double residual;                 // terminal condition residual relative to its terms (converged: <= 1e-12 or its rounding)
    double pmp_violation;
    int iterations;                  // Newton iterations on the junction times (all homotopy steps)
    int outer_iterations;            // homotopy steps
    int degenerate_events;
    bool converged;
    const char* failure;             // short reason when not converged (else nullptr)
};

class GeneralSolver {
public:
    // p must stay alive (it is referenced, not copied). R = Lc Lc^T must be SPD.
    // p is frozen after setup: only x0 may change between solves (set_x0). Editing p, or attaching other bases,
    // needs a new setup (factors and warm caches are taken from p at setup).
    // On false, setup_failure says why (the checks of tier 1: dimensions, finiteness, lo <= hi, R, Q, Qf symmetric;
    // Q, Qf PSD, R SPD).
    bool setup(const Problem& p, BasisLookup fn, void* ctx);
    const char* setup_failure = nullptr;
    bool solve(GeneralResult& r);
    // MPC warm start from the previous result r, converged or not, computed dt earlier (x0 updated with
    // set_x0): junction times -dt, ended arcs dropped, the last arc stretched to T (the BVP recomputes the
    // costate); at most max_its Newton iterations (then r is the current iterate). MPC policy: see MpcPlan.
    bool solve_warm(GeneralResult& r, int max_its, double dt);
    bool solve_warm(GeneralResult&, double, double) = delete;   // a swapped (r, dt, max_its) call: a compile error
    // (setup copies p.x0) false if x0 is not finite: the next solve then fails
    bool set_x0(const double* x0);
    // eval_u and mean_u (mean u on [t0, t1], what a zero-order hold should apply) saturate u to the
    // bounds lo <= M u <= hi (a capped warm step's iterate can leave them); false: no plan (hold u)
    bool eval_u(const GeneralResult& r, double t, double u[MAXM]) const;
    void eval_x(const GeneralResult& r, double t, double x[MAXN]) const;
    bool mean_u(const GeneralResult& r, double t0, double t1, double u[MAXM]) const;
    int switch_times(const GeneralResult& r, double* out, int maxout) const;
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
    struct ArcFunction {                   // wt on one arc as exponential-polynomials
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
    struct RowFunction {                   // one switching row g0 + G wt on the arc of F
        const ArcFunction* F;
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
    BasisLookup bfn_;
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
    double Cf_[MAXN * MAXN];         // Qf = Cf^T Cf (psd_factor; terminal_defect)
    bool capfail_;                   // an arc/row capacity (NA, NR) was exceeded
    int budget_;                     // Newton iterations left (iteration cap)
    bool cert_;                      // the BVP solution in place was certified by the walk
    bool infeas_;                    // diverged(): the weak-duality certificate proved the endpoint unreachable
    double jbnd_;                    // diverged(): bound on |lambda(T)|^2 at a PMP point (Qf, 0 in the box), < 0: none, NaN: not computed yet
    double wthr_;                    // largest switching-row level the walk certified
    double wrat_;                    // largest ratio of such a level to the row's verification tolerance (no noise)
    bool mreg_;                      // M regular to rounding (clamp_u inverts it)
    bool hom_ = false;              // refine()'s sweep: plan defects injected, particular parts off
    bool hx_ = false;               // solve_bvp_one_arc()'s map columns: x0 = a unit vector, no forcing, xf = 0
    bool warm_ = false;             // solve_warm's corrector: one-arc BVPs through solve_bvp_one_arc()
    double bkap_ = 1.0;             // bound scale of rhs_ (scale_bounds)
    // one-arc BVP map (solve_bvp_one_arc): R_out->x[0] = wc_[0] + wM_[0] x0, zT_ = wc_[1] + wM_[1] x0 for set wS_ at bounds wrhs_
    bool wok_ = false;
    uint16_t wS_;
    double wT_, wrhs_[2 * MAXM], wc_[2][N2], wM_[2][N2][MAXN];
    mutable uint16_t bkey_;          // basis key whose BasisLookup lookup failed (0xFFFF: none)
    char why_[40];                   // failure text of basis_failure()
    GeneralResult* R_out;
    // homotopy / structure
    int an_, hn_, wn_;
    uint16_t aseq_[NA], hseq_[NA], wseq_[NA];
    double atau_[NJ], htau_[NJ], wtau_[NA];
    double wdt_[NA];                 // walked junction time's uncertainty (leave_time of its event rows; correct() compares)
    double rres_;                    // junction_newton's junction residual max at its tau (0 before the first)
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
    mutable Arc ac_;                 // scratch arc (sweep step, walk, z_start)
    // modal factors at one point of one arc, shared by all switching rows evaluated there (walk):
    // e = e^{Re lam (sig - anc)}, cs = (cos, sin)(Im lam (sig - anc)) of a pair, bnd = the bound
    // factor of lead() (kind 1) or node() (kind 2) at half-width h (and, kind 2: the node [lo, hi]). One slot per kind,
    // kept across solves (a pure function of its key: a warm step's walk of an unchanged arc finds its points there);
    // mc_ = the slot of the last modal_table() call
    struct ModalTable { const SetBasis* b; uint16_t S; double L, sig, h, lo, hi; double e[N2], cs[N2], bnd[N2]; };
    mutable ModalTable mt_[3];
    mutable const ModalTable* mc_;
    // state_gap()'s one-arc bound for the set eb_ (key eS_, length eL_): per stored coefficient its factor, and the yp term
    const SetBasis* eb_ = nullptr;
    uint16_t eS_;
    double eL_, kap_[N2], ey_;
    void modal_table(const ArcFunction& F, double sig, double h, int kind, double lo = 0.0, double hi = 0.0) const;
    real J_[NR][NJ + 1];             // junction Jacobian | residual

    void wt_at(const double* lam, double* wt) const;
    void h_times(const double P[MAXM][MAXM], const double* q, const double* z, double* out) const;
    bool affine(uint16_t S, double P[MAXM][MAXM], double q[MAXM]) const;
    int switching_rows(uint16_t S, int keys[2 * MAXM], double G[2 * MAXM][MAXM], double g0[2 * MAXM]) const;
    bool junction_row(const uint16_t* seq, int q, double G[MAXM], double* g0) const;
    bool arc(int k, const uint16_t* seq, int N, const double* tau, Arc& a) const;
    __attribute__((noinline)) void z_at(const Arc& a, double sig, double* z, double* za = nullptr) const;
    void z_start(const uint16_t* seq, int N, const double* tau, int k, double* z) const;
    void exp_apply(const Arc& a, double L, double* y, bool row, bool aff) const;
    bool channels(const Arc& a, ArcFunction& F, const double (*Bx)[N2] = nullptr, int mx = 0) const;   // Bx: other rows (mx <= MAXM)
    double costate_gap(const GeneralResult& R);
    void row_fn(const ArcFunction& F, const double* G, double g0, RowFunction& f) const;
    void row_derivs(const RowFunction& f, double sig, int nd, double* d) const;
    void slow_coeffs(const RowFunction& f, int q, int nder, double (*A)[2]) const;
    double slow_bound(const RowFunction& f, int nder, double t, bool full) const;
    void add_slow(const RowFunction& f, double sig, int nd, double* d) const;
    __attribute__((noinline)) void add_poly(const RowFunction& f, double sig, int nd, double* d) const;
    double node(const RowFunction& f, double lo, double hi, double* d, double* M2) const;
    double row_root(const RowFunction& f, double lo, double hi) const;
    double poly_branch_bound(const RowFunction& f, double a, double b, double thr, bool first, double* root, bool* simple) const;
    double branch_bound(const RowFunction& f, double a, double b, double thr, double atol, bool first, double* root,
              bool* simple) const;
    double taylor_scale(const SetBasis& b) const;
    void w_integral(const ArcFunction& F, double sa, double sb, double* I) const;
    void w_moments(const ArcFunction& F, double I[MAXM][MAXK]) const;
    double state_gap(const GeneralResult& R);
    void row_taylor(const ArcFunction& F, const double* G, double g0, double sig, double* cs) const;
    void scale_bounds(double kap);
    void clamp_u(double* u) const;
    bool lex_valid(uint16_t S, const ArcFunction& F, double sig, double h, double* tol, uint16_t ev) const;
    bool lex_active_set(const ArcFunction& F, double sig, double h, uint16_t guess, uint16_t* out, double* tol,
                  uint16_t ev) const;
    __attribute__((noinline)) double lead(const ArcFunction& F, const double* G, double g0, double sig, double h,
                                          double* tol, int* ilead, bool ev) const;
    __attribute__((noinline)) int events(const ArcFunction& F, uint16_t S, double sig, double h, double* rootk,
                                         bool* simplek, int* keyk, double* thrk, double* s1, const double* lexed,
                                         uint16_t ev, uint16_t* imm);
    double leave_time(const ArcFunction& F, const double* G, double g0, double sig, double h, double E) const;
    double majorant(const ArcFunction& F, const RowFunction& f, double sig, double h) const;
    bool event_walk(const uint16_t* seq, int N, const double* tau, double jd, int* ndeg);
    double junction_accuracy(const uint16_t* seq, int N, const double* tau) const;
    double verify(const uint16_t* seq, int N, const double* tau, double D, double* worst);
    __attribute__((noinline)) double end_terms(const uint16_t* seq, int N, const double* tau) const;
    double cost(const uint16_t* seq, int N, const double* tau, double ends);
    double junction_defect(const uint16_t* seq, int N, const double* tau) const;
    __attribute__((noinline)) double terminal_defect(const uint16_t* seq, int N, const double* tau, double* jf, double tol, double* q) const;
    double max_bound_ratio(const uint16_t* seq, int N, const double* tau);
    void init_relation();
    bool sweep_arc(const Arc& a, int nb);
    void sweep_vertex_arc(const Arc& a);
    bool reorthonormalize(int c1);
    void jump(const uint16_t* seq, int N, const double* tau, int j, double* D) const;
    void inject(int k, int b0, int nb);
    bool advance(const uint16_t* seq, int N, const double* tau, int k, int b0, int nb);
    bool forward(const uint16_t* seq, int N, const double* tau, int b0, int nb, int* stride);
    bool load_relation(const uint16_t* seq, int N, const double* tau, int k, int stride, int b0, int nb);
    __attribute__((noinline)) bool terminal(int nb, double* zT, const double* zp = nullptr);
    bool plan_defect(const uint16_t* seq, int N, const double* tau, int k, double* d) const;
    bool defect_jump(const uint16_t* seq, int N, const double* tau, int k);
    void make_homogeneous(Arc& a) const;
    void end_rows(const Arc& a, const double* eta);
    bool refine(const uint16_t* seq, int N, const double* tau);
    __attribute__((noinline)) bool recover(const Arc& a, int nb, bool aff, double* xout, double* zb);
    bool solve_bvp(const uint16_t* seq, int N, const double* tau);
    bool solve_bvp_one_arc(const uint16_t* seq, const double* tau);
    int junction_rows(const uint16_t* seq, int N);
    double junction_residual(const uint16_t* seq, int N, const double* tau, double* r) const;
    bool sensitivities(const uint16_t* seq, int N, const double* tau);
    __attribute__((noinline)) double explicit_term(const uint16_t* seq, int N, const double* tau, int q) const;
    uint16_t swapped_set(const uint16_t* seq, int N, int j) const;
    void collapse(uint16_t* seq, int* N, double* tau, int j) const;
    bool cross(const uint16_t* seq, int N, const double* tn, uint16_t* sq, double* t) const;
    bool junction_newton(uint16_t* seq, int* N, double* tau, int* its);
    bool propose(const uint16_t* seq, int N, const double* tau, int* ndeg);
    bool correct(int* its, int* outer, int* ndeg, int rounds);
    void begin(GeneralResult& R, int max_its);
    const char* basis_failure();
    bool cold(GeneralResult& R, int max_its);
    bool finish(GeneralResult& R, bool conv, const char* why, int its, int nsteps, int ndeg);
    bool infeasible() const;
    bool diverged(bool pmp);
    void free_bound();
};

// Host helper: computes SetBasis data on demand (staircase + sign function + modal blocks).
// A key whose build failed is remembered and not rebuilt.
class BasisBuilder {
public:
    void attach(const GeneralSolver* g) { g_ = g; n_ = nbad_ = 0; }
    static const SetBasis* fn(void* ctx, uint16_t S) { return static_cast<BasisBuilder*>(ctx)->get(S); }
    const SetBasis* get(uint16_t S);
    int count() const { return n_; }
    const SetBasis& at(int i) const { return sb_[i]; }

private:
    const GeneralSolver* g_ = nullptr;
    int n_ = 0, nbad_ = 0;
    uint16_t bad_[MAXSETS];
    SetBasis sb_[MAXSETS];
    double W_[MAXSETS][N2 * N2], Gi_[MAXSETS][N2 * N2], re_[MAXSETS][N2], im_[MAXSETS][N2],
        Tc_[MAXSETS][N2 * N2], cs_[MAXSETS][N2];
    int8_t pj_[MAXSETS][N2];
    bool build(uint16_t S, int slot, bool slow);
};

}  // namespace flatmpc

#endif
