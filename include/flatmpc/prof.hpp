// Profiling scopes (measurement only, -DFLATMPC_PROF). Without the flag every macro is empty and the object code is
// unchanged. Clock: ARM DWT cycle counter on the Teensy (extended to 64 bits; each scope reads it, so the gap between
// reads stays far below its 7.2 s wrap), steady_clock ns on the host. Per id: calls, inclusive (outermost activation
// only, so recursion is not double counted) and exclusive time; per (parent, id) pair: calls and inclusive time.
#ifndef FLATMPC_PROF_HPP
#define FLATMPC_PROF_HPP

#ifdef FLATMPC_PROF
#include <stdint.h>

#define FLATMPC_PROF_IDS(X)                                                                                            \
    X(G_SETUP) X(G_COLD) X(G_WARM) X(G_SHIFT) X(G_CORRECT) X(G_JUNCTION_NEWTON) X(G_SOLVE_BVP)                         \
    X(G_SOLVE_BVP_ONE_ARC) X(G_FORWARD) X(G_SWEEP_ARC) X(G_SWEEP_VERTEX_ARC) X(G_REORTHONORMALIZE) X(G_TERMINAL)       \
    X(G_LOAD_RELATION) X(G_RECOVER) X(G_ARC) X(G_EXP_APPLY) X(G_Z_AT) X(G_SENSITIVITIES) X(G_JUMP)                     \
    X(G_JUNCTION_RESIDUAL) X(G_JUNCTION_ROWS) X(G_EXPLICIT_TERM) X(G_REFINE) X(G_DIVERGED) X(G_INFEASIBLE)             \
    X(G_PROPOSE) X(G_EVENT_WALK) X(G_CHANNELS) X(G_EVENTS) X(G_LEAD) X(G_LEX_ACTIVE_SET) X(G_BRANCH_BOUND)             \
    X(G_POLY_BRANCH_BOUND) X(G_NODE) X(G_ROW_ROOT) X(G_ROW_DERIVS) X(G_MODAL_TABLE) X(G_FINISH) X(G_TERMINAL_DEFECT)   \
    X(G_JUNCTION_ACCURACY) X(G_VERIFY) X(G_STATE_GAP) X(G_COST) X(G_END_TERMS) X(G_MAX_BOUND_RATIO)                    \
    X(G_SCALE_BOUNDS) X(G_MEAN_U) X(G_CLAMP_U)                                                                         \
    X(N_SENS_QR) X(N_QR) X(N_CHORD) X(N_SOLVE) X(N_COLLAPSE) X(N_LINE_SEARCH)                                          \
    X(M_KEEP) X(M_MEAN_U)                                                                                              \
    X(E_SETUP) X(E_SOLVE) X(E_WARM) X(E_SHIFT) X(E_REDUCED) X(E_NEWTON) X(E_EVALUATE) X(E_ASSEMBLE)                    \
    X(E_SOLVE_COEFFS) X(E_WALK) X(E_WALK_BOX) X(E_DUAL) X(E_VERIFY) X(E_COST) X(E_INFEASIBLE) X(E_SWITCH_JACOBIAN)     \
    X(E_SWITCH_GAP) X(E_MEAN_U)                                                                                        \
    X(S_SETUP) X(S_SOLVE) X(S_WARM) X(S_RUN_CORRECTOR) X(S_DUAL_NEWTON) X(S_EVALUATE) X(S_KKT) X(S_WALK)               \
    X(S_JUNCTION_RESIDUALS) X(S_TANGENT) X(S_SOLVE_JUNCTIONS) X(S_CHECK_PLAN) X(S_WORST_VIOLATION) X(S_FILL_RESULT)    \
    X(S_MEAN_U) X(S_INTEGRATE)

namespace flatmpc {
namespace prof {
#define FLATMPC_PROF_ENUM(x) x,
enum Id { NONE = 0, FLATMPC_PROF_IDS(FLATMPC_PROF_ENUM) NID };
#undef FLATMPC_PROF_ENUM
extern const char* const name[NID];
extern uint64_t incl[NID], excl[NID], pincl[NID][NID];
extern uint32_t calls[NID], pcalls[NID][NID], depth[NID];
extern int cur;                                    // innermost open scope (NONE at top level)
extern uint64_t* cur_child;                        // child time of the innermost open scope

#if defined(__arm__)
extern uint32_t cycle_lo, cycle_hi;
inline uint64_t now() {
    const uint32_t c = *(volatile uint32_t*)0xE0001004;   // ARM_DWT_CYCCNT
    if (c < cycle_lo) ++cycle_hi;
    cycle_lo = c;
    return ((uint64_t)cycle_hi << 32) | c;
}
#else
uint64_t now();
#endif

struct Scope {
    int id, parent;
    uint64_t t0, child = 0, *pchild;
    bool open = true;
    explicit Scope(int i) : id(i), parent(cur), pchild(cur_child) {
        cur = i;
        cur_child = &child;
        ++depth[i];
        t0 = now();
    }
    void stop() {
        if (!open) return;
        const uint64_t dt = now() - t0;
        open = false;
        excl[id] += dt - child;
        if (depth[id] == 1) incl[id] += dt;
        --depth[id];
        ++calls[id];
        ++pcalls[parent][id];
        if (parent != id) pincl[parent][id] += dt;
        if (pchild) *pchild += dt;
        cur = parent;
        cur_child = pchild;
    }
    ~Scope() { stop(); }
};
void reset();
}  // namespace prof
}  // namespace flatmpc

#define FLATMPC_PROF_SCOPE(id) flatmpc::prof::Scope flatmpc_prof_##id(flatmpc::prof::id)
#define FLATMPC_PROF_END(id) flatmpc_prof_##id.stop()
#else
#define FLATMPC_PROF_SCOPE(id)
#define FLATMPC_PROF_END(id)
#endif

#endif
