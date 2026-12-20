// flatmpc bench on Teensy 4.1: solves TINY (general cost) or A and B (energy cost) and prints
// cost, iterations and solve time (setup + solve) over serial. With BENCH_TINY it also runs the
// closed loop of the tinympc_* envs: 100 MPC steps at dt = 0.05 on the exact ZOH model, warm
// started (solve_warm, shifted by dt), applying the mean of the last verified plan over the step
// (flatmpc::MpcPlan). With BENCH_ENERGY the same cold solve and loop run on TINY with Q = 0 (energy
// path: terminal cost Qf, TINY's R).
// See platformio.ini.
#include <Arduino.h>
#include <algorithm>
#if defined(BENCH_TINY) || defined(BENCH_ENERGY) || defined(BENCH_TIER2)
#include "bench_data.h"
#endif

#ifdef BENCH_TINY
static flatmpc::GeneralSolver gs;
static flatmpc::MpcPlan<flatmpc::GeneralSolver, flatmpc::GeneralResult> gm;
static flatmpc::GeneralResult& gr = gm.iterate;
static const flatmpc::SetBasis* lookup(void*, uint16_t S) {
    for (int i = 0; i < TINY_NBASES; ++i)
        if (TINY_BASES[i].S == S) return &TINY_BASES[i];
    return nullptr;
}
#endif
#ifdef BENCH_ENERGY
static flatmpc::Solver es;
static flatmpc::MpcPlan<flatmpc::Solver, flatmpc::Result> em;
static flatmpc::Result& er = em.iterate;
#include "qf_q0.h"                                    // TQ0: TINY with Q = 0, in flash
#endif
#ifdef BENCH_TIER2
#include "flatmpc/state.hpp"
static flatmpc::StateSolver ts;
static flatmpc::MpcPlan<flatmpc::StateSolver, flatmpc::StateResult> tm;
static flatmpc::StateResult& tr = tm.iterate;
#include "qf_q0.h"                                    // TQ0: TINY with Q = 0, in flash
// |x_phys| <= 5 on every physical state, in flat coordinates (quad_problem.Tf2p, one nonzero per row);
// only the roll/pitch/yaw rates and z speed are enforced, the rest is verified on the result
static double SLO[12], SHI[12];
static bool tier2_setup() {
    static const double G2 = 19.619999999999997, H = 0.49999999999999994;
    static const int F[12] = {0, 4, 8, 6, 2, 10, 1, 5, 9, 7, 3, 11};
    static const double A[12] = {1, 1, 1, -1 / G2, 1 / G2, 1, 1, 1, 1, -1 / (G2 * H), 1 / (G2 * H), 1 / H};
    for (int i = 0; i < 12; ++i) { SLO[F[i]] = -5.0 / fabs(A[i]); SHI[F[i]] = 5.0 / fabs(A[i]); }
    return ts.setup(TQ0, SLO, SHI);
}
#endif

#if defined(BENCH_TINY) || defined(BENCH_ENERGY) || defined(BENCH_TIER2)
#ifdef BENCH_TINY
static const flatmpc::Problem& loop_prob() { return BENCH_PROB[2]; }
static bool loop_setup() { return gs.setup(BENCH_PROB[2], lookup, nullptr); }
static void loop_x0(const double* x) { gs.set_x0(x); }
static bool loop_solve(int k, double dt, int cap) { return (k == 0) ? gm.cold(gs) : gm.warm(gs, cap, dt); }
static int loop_u(double dt, double* u) {
    gm.mean_u(gs, dt, u);                             // saturated to the bounds; false: holds u
    return gr.iterations;
}
#elif defined(BENCH_TIER2)
static const flatmpc::Problem& loop_prob() { return TQ0; }
static bool loop_setup() { return tier2_setup(); }
static void loop_x0(const double* x) { ts.set_x0(x); }
static bool loop_solve(int k, double dt, int cap) {
    if (k == 0) return tm.cold(ts);
    bool ok = ts.solve_warm(tr, cap, dt);
    if (!ok && !(tr.failure && strstr(tr.failure, "iteration cap"))) ok = ts.solve(tr);   // cold fallback
    return tm.keep(ok, dt);
}
static int loop_u(double dt, double* u) {
    tm.mean_u(ts, dt, u);
    return tr.iterations;
}
#else
static const flatmpc::Problem& loop_prob() { return TQ0; }
static bool loop_setup() { return es.setup(TQ0); }
static void loop_x0(const double* x) { es.set_x0(x); }
static bool loop_solve(int k, double dt, int cap) { return (k == 0) ? em.cold(es) : em.warm(es, cap, dt); }
static int loop_u(double dt, double* u) {
    em.mean_u(es, dt, u);
    return er.iterations;
}
#endif

static float cyc_us(uint32_t c) { return c / (F_CPU_ACTUAL / 1e6f); }

#ifdef FLATMPC_PROF
// cumulative profile counters (cycles; host: ns), nonzero entries: P label id calls incl excl, Q label parent id calls incl
static void prof_dump(const char* label) {
    using namespace flatmpc::prof;
    for (int i = 1; i < NID; ++i)
        if (calls[i]) Serial.printf("P %s %s %lu %.0f %.0f\n", label, name[i], (unsigned long)calls[i], (double)incl[i], (double)excl[i]);
    for (int i = 0; i < NID; ++i)
        for (int j = 1; j < NID; ++j)
            if (pcalls[i][j]) Serial.printf("Q %s %s %s %lu %.0f\n", label, name[i], name[j], (unsigned long)pcalls[i][j], (double)pincl[i][j]);
}
#endif

// x+ = Ad x + Bd u: exact zero-order hold of the integrator chains (dt^k / k!)
static void zoh_step(const flatmpc::Problem& p, double dt, const double* u, double* x) {
    double y[flatmpc::MAXN], f[5] = {1, dt, dt * dt / 2, dt * dt * dt / 6, dt * dt * dt * dt / 24};
    int off = 0;
    for (int j = 0; j < p.m; ++j) {
        const int k = p.orders[j];
        for (int r = 0; r < k; ++r) {
            double s = f[k - r] * u[j];
            for (int c = r; c < k; ++c) s += f[c - r] * x[off + c];
            y[off + r] = s;
        }
        off += k;
    }
    for (int i = 0; i < off; ++i) x[i] = y[i];
}

#ifdef FLATMPC_PROF
// sel: steps whose profile to print (before and after the step), -1 ends; also after step 0 and at the end
static void closed_loop(int cap, const int* sel, int* order) {
#else
static void closed_loop(int cap) {
#endif
    const int STEPS = 100;
    const double dt = 0.05;
    const flatmpc::Problem& p = loop_prob();
    double x[flatmpc::MAXN], u[flatmpc::MAXM] = {0.0, 0.0, 0.0, 0.0}, J = 0.0;
    float t[STEPS];
    int itot = 0, itmax = 0, nconv = 0;
    for (int i = 0; i < 12; ++i) x[i] = p.x0[i];
    loop_setup();
#ifdef FLATMPC_PROF
    char lab[32];
    flatmpc::prof::reset();
#endif
    for (int k = 0; k < STEPS; ++k) {
#ifdef FLATMPC_PROF
        bool pk = false;
        for (int i = 0; sel && sel[i] >= 0; ++i) pk = pk || sel[i] == k;
        if (pk) { snprintf(lab, sizeof lab, "c%d_pre%d", cap, k); prof_dump(lab); }
#endif
        loop_x0(x);
        const uint32_t c0 = ARM_DWT_CYCCNT, m0 = micros();
        const bool ok = loop_solve(k, dt, cap);
        const uint32_t c1 = ARM_DWT_CYCCNT, m1 = micros();
        t[k] = (m1 - m0 > 1000000u) ? (float)(m1 - m0) : cyc_us(c1 - c0);   // the cycle counter wraps after 7.2 s
        const int its = loop_u(dt, u);
        itot += its;
        itmax = std::max(itmax, its);
        nconv += ok;
        double sq = 0.0, ur = 0.0;                    // stage cost 1/2 (x'Qx + u'Ru) dt
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 12; ++j) sq += x[i] * p.Q[i][j] * x[j];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) ur += u[i] * p.R[i][j] * u[j];
        J += 0.5 * (sq + ur) * dt;
        zoh_step(p, dt, u, x);
#ifdef FLATMPC_PROF
        if (pk) { snprintf(lab, sizeof lab, "c%d_post%d", cap, k); prof_dump(lab); Serial.printf("S c%d %d %.1f\n", cap, k, t[k]); }
        if (k == 0 && sel) { snprintf(lab, sizeof lab, "c%d_post0", cap); prof_dump(lab); }
#endif
    }
#ifdef FLATMPC_PROF
    if (sel) { snprintf(lab, sizeof lab, "c%d_end", cap); prof_dump(lab); }
    if (order) {                                       // warm steps by time: order[0] fastest .. order[98] slowest
        for (int k = 0; k < STEPS - 1; ++k) order[k] = k + 1;
        std::sort(order, order + STEPS - 1, [&](int a, int b) { return t[a] < t[b]; });
    }
#endif
    double xn = 0.0, tsum = 0.0;
    for (int i = 0; i < 12; ++i) xn += x[i] * x[i];
    const float cold = t[0];
    std::sort(t + 1, t + STEPS);                       // warm steps 1..99
    for (int k = 1; k < STEPS; ++k) tsum += t[k];
    Serial.printf("loop cap=%d cold_us=%.1f warm(99) mean=%.1f median=%.1f max=%.1f min=%.1f us "
                  "total_iter=%d max_iter=%d converged=%d/%d J_cl=%.9f |x_end|=%.3g\n",
                  cap, cold, tsum / (STEPS - 1), t[50], t[STEPS - 1], t[1], itot, itmax, nconv, STEPS, J,
                  sqrt(xn));
}
#endif

// measured peak stack (DTCM painted from above the 32-byte MPU guard at _ebss to the stack top) and heap (bytes malloc got from sbrk)
#ifdef __arm__
#include <malloc.h>
extern "C" char _ebss, _estack;
static void stack_paint() {
    char* sp = (char*)__builtin_frame_address(0) - 256;
    for (uint32_t* p = (uint32_t*)((uintptr_t)&_ebss + 32); (char*)p < sp; ++p) *p = 0xA5A5A5A5u;
}
static void mem_report() {
    const uint32_t* p = (const uint32_t*)((uintptr_t)&_ebss + 32);
    while (*p == 0xA5A5A5A5u) ++p;
    Serial.printf("mem stack_peak=%u heap_arena=%u heap_inuse=%u\n", (unsigned)(&_estack - (const char*)p),
                  (unsigned)mallinfo().arena, (unsigned)mallinfo().uordblks);
}
#else                                // x86 run (host/): no Teensy linker symbols, no memory report
static void stack_paint() {}
static void mem_report() {}
#endif

static void report(const char* name, double J, int its, uint32_t us, int conv, int nsw) {
    Serial.printf("%s J=%.12f its=%d t=%lu us conv=%d switches=%d\n", name, J, its, (unsigned long)us, conv, nsw);
}

#ifdef FLATMPC_PROF
#define PROF_RESET() flatmpc::prof::reset()
#define PROF_DUMP(l) prof_dump(l)
// pass 1 orders the warm steps by time; pass 2 (the same deterministic loop) prints the median and the slowest step
#define PROF_LOOP(cap) do { static int o[99]; closed_loop(cap, nullptr, o); const int sel[3] = {o[49], o[98], -1}; \
                            closed_loop(cap, sel, nullptr); } while (0)
#else
#define PROF_RESET()
#define PROF_DUMP(l)
#define PROF_LOOP(cap) closed_loop(cap)
#endif

void setup() {
    Serial.begin(115200);
    ARM_DEMCR |= ARM_DEMCR_TRCENA;                     // DWT cycle counter
    ARM_DWT_CTRL |= ARM_DWT_CTRL_CYCCNTENA;
    while (!Serial && millis() < 3000) {}
    stack_paint();
}

void loop() {
#ifdef BENCH_TINY
    {
        PROF_RESET();
        const uint32_t t0 = micros();
        bool ok = gs.setup(BENCH_PROB[2], lookup, nullptr) && gs.solve(gr);
        const uint32_t t1 = micros();
        report("TINY", gr.cost, gr.iterations, t1 - t0, ok, gr.narcs - 1);
        if (!ok) Serial.printf("  failure: %s\n", gr.failure ? gr.failure : "setup");
        PROF_DUMP("cold");
        PROF_LOOP(100);
        PROF_LOOP(5);
    }
#elif defined(BENCH_ENERGY)
    for (int k = 0; k < 2; ++k) {
        const uint32_t t0 = micros();
        bool ok = es.setup(BENCH_PROB[k]) && es.solve(er);
        const uint32_t t1 = micros();
        report(k ? "B" : "A", er.cost, er.iterations, t1 - t0, ok, er.narcs - 1);
    }
    {
        PROF_RESET();
        const uint32_t t0 = micros();
        bool ok = es.setup(TQ0) && es.solve(er);   // TinyMPC's own Q=0 terminal weight
        const uint32_t t1 = micros();
        report("TINY_Q0", er.cost, er.iterations, t1 - t0, ok, er.narcs - 1);
        PROF_DUMP("cold");
        PROF_LOOP(100);
        PROF_LOOP(5);
    }
#elif defined(BENCH_TIER2)
    {
        PROF_RESET();
        const uint32_t t0 = micros();
        bool ok = tier2_setup() && ts.solve(tr);
        const uint32_t t1 = micros();
        report("TINY_Q0_X5", tr.cost, tr.iterations, t1 - t0, ok, tr.narcs - 1);
        if (!ok) Serial.printf("  failure: %s\n", tr.failure ? tr.failure : "setup");
        Serial.printf("  sizeof(StateSolver)=%u sizeof(StateResult)=%u\n", (unsigned)sizeof(ts), (unsigned)sizeof(tr));
        PROF_DUMP("cold");
        PROF_LOOP(100);
        PROF_LOOP(5);
    }
#else
    const uint32_t t0 = micros();
    const uint32_t t1 = micros();
    report("none", 0.0, 0, t1 - t0, 0, 0);
#endif
    mem_report();
    delay(2000);
}
