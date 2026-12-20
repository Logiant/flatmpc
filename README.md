# flatmpc

Indirect optimal control for embedded MPC, based on

- L. E. Beaver and A. A. Malikopoulos, "Optimal Control of Differentially Flat Systems is Surprisingly Easy," _Automatica_ 159 (2024).
- L. E. Beaver, "LQ-OCP: Energy-Optimal Control for LQ Problems," _American Control Conference_ pp. 821--826, 2024.
- L. E. Beaver, R. Tron and C. G. Cassandras, "A Graph-Based Approach to Generate Energy-Optimal Robot Trajectories in Polygonal Environments," _IFAC PapersOnLine_ pp. 7000--7005, 2023.
- F. N. Tzortzoglou, L. E. Beaver and A. A. Malikopoulos, "Closed-Form Characterization of Constrained Double-Integrator Optimal Control," _2026 Conference on Decision and Control_ (to appear), 2026.

For a differentially flat system (here a quadrotor, as integrator chains of orders 4, 4, 2, 2), the optimal trajectory is a
sequence of closed-form arcs joined at junctions. The solver finds the junctions with Newton's method and exact
(grid-free) event detection. It does not discretize the problem in time. The goal is a solver that is smaller and faster than
[TinyMPC](https://github.com/TinyMPC/TinyMPC) on microcontrollers. The first target is the Teensy 4.1 (Cortex-M7).

## Solver tiers
| Tier | Problem | C++ class | Status |
|---|---|---|---|
| 1 | Energy cost + input box (Q = 0, terminal cost or fixed endpoint) | `flatmpc::Solver` | Done. Dual Newton (cold) plus Newton on the switch times (warm MPC steps); double and float |
| 2 | Tier 1 + first-order state box (rates, z speed) | `flatmpc::StateSolver` | Works when it converges (bound homotopy + junction Newton); MPC needs a warm cap of about 100 iterations |
| 3 | General LQ cost (Q ≠ 0) | `flatmpc::GeneralSolver` | Works; every result passes a verification gate or is reported as a failure. Cold solve slower than TinyMPC, warm MPC step faster. On TINY the cold homotopy stalls (a reported failure) for Q ≤ 1e-6 to 1e-8 × TINY's Q and at Q = 0 (a fixed endpoint at Q = 0 is reported as "linear BVP singular"); tier 1 solves Q = 0 |

Tier selection (`flatmpc_cli`): a state box selects tier 2, else Q ≠ 0 selects tier 3, else tier 1. The diagrams below
show the pipeline; the second one is the tier-3 solver in detail.

```mermaid
flowchart TD
    P["Problem: chains, x0, T,<br/>thrust box, cost"] --> SB{"State box?"}
    SB -- "yes (Q = 0)" --> T2["Tier 2: StateSolver"]
    SB -- no --> QZ{"Q = 0?"}
    QZ -- yes --> T1["Tier 1: Solver"]
    QZ -- no --> T3["Tier 3: GeneralSolver<br/>(detail below)"]
    T1 --> T1C["Cold: dual Newton on the<br/>costate polynomial, exact events"]
    T1 --> T1W["Warm: Newton on switch times,<br/>else dual Newton"]
    T2 --> T2C["Bound homotopy +<br/>junction Newton"]
    T1C --> V{"Verified?"}
    T1W --> V
    T2C --> V
    T3 --> V
    V -- yes --> OK["converged: MpcPlan keeps it as the plan"]
    V -- no --> NO["failure text; MpcPlan applies<br/>the last verified plan"]
```

```mermaid
flowchart TD
    C0["cold solve"] --> B0["BVP with no active rows"]
    B0 --> IN{"Inside the box?"}
    IN -- yes --> G
    IN -- no --> H["Homotopy: box scaled by kappa > 1,<br/>step kappa toward 1"]
    H --> N["Newton on junction times"]
    N --> LS["Merit line search;<br/>crossing switches re-sorted"]
    LS --> WK{"Event walk agrees<br/>with Newton?"}
    N -- "stalls at the BVP's noise" --> WK
    WK -- "no, retry" --> N
    WK -- yes --> K1{"kappa = 1?"}
    K1 -- no --> H
    K1 -- yes --> G
    N -- "fails" --> RJ["Reject: halve the step"]
    WK -- "more than NA arcs<br/>(capacity reject)" --> RJ
    RJ --> ST{"Step below DL_MIN?"}
    ST -- no --> H
    ST -- yes --> SX["Stall exit: failure names<br/>the last rejection"]
    N -. "each arc" .-> BL["Basis lookup by<br/>active-row pattern"]
    BL --> JS{"J-structured?"}
    JS -- yes --> PM["W^-1 = Om^-1 W^T J:<br/>partner map + small Gi"]
    JS -- no --> DF["Dense fallback:<br/>Gi = Om^-1"]
    BL -. "table" .-> TB["flash: tiny_fast, tiny_lowram<br/>RAM: tiny_double, tiny_speed<br/>host: BasisBuilder"]
    W0["warm step"] --> SH["Shift junction times by dt"]
    W0 -- "stale unconverged plan" --> C0
    SH --> WC["Newton + walk at the true box<br/>(no homotopy)"]
    WC -- ok --> G
    WC -- "fails, iterations left" --> C0
    G{"Verify gate: residual,<br/>optimality within junction_accuracy,<br/>plan state, finite cost"}
    G -- pass --> ACC["accept"]
    G -- fail --> REJ["reject"]
```

## Tier 1 on a Teensy 4.1 (matched problem, 100-step MPC closed loop)
Both solvers solve the same problem: TinyMPC's hover model with Q = 0, TinyMPC's own terminal weight, |u| ≤ 0.5 and
no state bounds.

| | Cold solve | Median step | Mean step | RAM static | RAM dynamic | RAM total | Code |
|---|---|---|---|---|---|---|---|
| Ours, double | 26.6 ms | 0.2456 ms | 1.10 ms | 9.1 kB | 3.3 kB | 12.4 kB | 25.0 kB |
| TinyMPC 0.0.8, double (max_iter 1000) | 351 ms | 1.95 ms | 37 ms | 6.8 kB | 50.0 kB | 56.8 kB | 88.6 kB |
| Ours, float | 15.1 ms | 0.147 ms | 0.65 ms | 4.8 kB | 2.3 kB | 7.1 kB | 25.3 kB |
| TinyMPC 0.0.8, float | 188 ms | 1.10 ms | 21 ms | 5.8 kB | 28.4 kB | 34.2 kB | 87.8 kB |

RAM, measured on the board (all RAM tables here, kB = 1000 B): static = RAM1 + RAM2 variables minus those of the empty
bench (env `ours_baseline`); dynamic = painted peak stack of the whole run + solver heap (sbrk high-water; ours
allocates none, so the bench's 3,968 B printf heap is left out; TinyMPC reaches its full heap in its first setup + solve).
Code = FLASH code minus that of the empty bench.

Our closed loop converges at all 100 steps. TinyMPC converges at 84 and lets the applied input exceed the box slightly.
Fairness: with Q = 0, TinyMPC's discrete problem is exactly ours restricted to zero-order-hold inputs, and its cold
solution matches the exact discrete optimum. Both closed loops use the same exact plant, initial state and cost scoring.

## Tier 2 on a Teensy 4.1
TINY with Q = 0 plus |x_phys| ≤ 5: cold solve 109 ms (env `ours_tier2`; TinyMPC 0.0.8, env `tinympc_double_q0`: 189 ms, with the box at its knots only; ours
holds it at every instant), warm median 0.36 ms (TinyMPC 2.53 ms). The MPC loop converges at every step with a warm cap of 100
iterations, and at 75 of 100 steps with a cap of 5.
RAM static + dynamic = total (method as tier 1): ours 14,624 + 6,928 = 21,552 B, TinyMPC 6,816 + 49,992 = 56,808 B.

## Tier 3 on a Teensy 4.1 (TINY: TinyMPC's hover problem with its Q, 100-step MPC closed loop)
Ours solves the continuous problem; TinyMPC (env `tinympc_double_nox`) solves its 10-knot discretization of it.

| | Cold solve | Warm median | RAM static | RAM dynamic | RAM total |
|---|---|---|---|---|---|
| Ours `tiny_speed` (all relations, one sensitivity sweep, table in RAM) | 1.68 s | 0.35 ms | 209.6 kB | 7.2 kB | 216.8 kB |
| Ours `tiny_double` (all relations, table in RAM) | 1.91 s | 0.35 ms | 189.2 kB | 7.0 kB | 196.2 kB |
| Ours `tiny_fast` (4 stored relations, table in flash) | 3.65 s | 0.35 ms | 32.2 kB | 7.0 kB | 39.2 kB |
| Ours `tiny_lowram` (no stored relation, table in flash) | 8.70 s | 0.35 ms | 23.8 kB | 7.0 kB | 30.8 kB |
| TinyMPC 0.0.8, double (max_iter 10000 cold, 100 warm) | 0.93 s | 0.42 ms | 8.9 kB | 50.2 kB | 59.1 kB |

RAM: method as tier 1 (static includes each bench's own data: ours the problem, TinyMPC the exact ZOH plant and trace).
Ours: 96 Newton iterations, J = 122.332754153165 in every env. Our closed loop converges at all 100 steps (85 at a warm cap of 5).
TinyMPC's own flag says 94/100, but only 12 of its plans are within 1e-6 of its own QP optimum, and on the continuous
problem its cost error never drops below 2.2e-3 (relative). In host validation with an independent optimality
certificate, every plan our tier 3 accepted was within 1e-6 (relative) of the optimum: 23 of a 52-case suite, 217 of 720
random draws and 153 of 640 adversarial draws were accepted; the others were reported as failures.

## Layout
| Folder | Contents |
|---|---|
| `include/flatmpc/` | Public headers: `flatmpc.hpp` (all tiers), `energy.hpp` (tier 1), `state.hpp` (tier 2), `general.hpp` (tier 3) |
| `src/` | Solver sources (C++14, no heap, no exceptions, fixed-size arrays): one file per tier plus `common.cpp` |
| `cli/` | Host command-line solver |
| `examples/` | The paper's board suite (one PlatformIO project): envs `ours_*` (ours; `ours_energy`, `ours_energy_float`, `ours_tier2`, `ours_tiny_*`), `tinympc_*` (TinyMPC 0.0.8; matched envs `tinympc_double_q0_nox`, `tinympc_float_q0_nox` for tier 1, `tinympc_double_nox`, `tinympc_float_nox` for tier 3), `mpc_*` (ideal-model closed loop and TinyMPC knot sweep), `tinympc_size_*`, `xmcu_*` (size-only builds for Cortex-M0+/M4F); `gen/` data generators, `host/` x86 builds of the benches; results and commands in `examples/README.md` |

## How to run
You need a C++14 compiler and `make`. The Teensy steps also need [PlatformIO](https://platformio.org/install/cli) and a Teensy 4.1 on USB.

**1. Build and solve a problem on your PC**
```sh
make                                        # bin/libflatmpc_{energy,state,general}.a and bin/flatmpc_cli
bin/flatmpc_cli TINY out.csv                # built-in cases: A, B, TINY
bin/flatmpc_cli examples/problems/tiny_q0_box.txt out.csv   # a problem file (tier 2); edit it for your own
```
Without `make`, the same with `g++` (link only the tiers you use; tier 2 also needs tier 1):
```sh
g++ -O2 -std=c++14 -fno-exceptions -Iinclude -o flatmpc_cli cli/flatmpc_cli.cpp src/*.cpp
g++ -O2 -std=c++14 -fno-exceptions -Iinclude -o my_app my_app.cpp src/common.cpp src/energy.cpp   # tier 1 only
```
In your code, `#include "flatmpc/flatmpc.hpp"` (or `<flatmpc.h>` as a PlatformIO or Arduino library: this repository is
one, via `library.json` and `library.properties`). Build flags: `-DFLATMPC_FLOAT` (tier 1 in single precision), `-DFLATMPC_NO_STATE` (tier 1
without tier 2's scratch), `-DFLATMPC_FLASH=PROGMEM` (constant tables in flash). The CLI needs all tiers, so build it
without `-DFLATMPC_FLOAT` and `-DFLATMPC_NO_STATE` (with them, build just the library you need, e.g.
`make bin/libflatmpc_energy.a CXXFLAGS="-O2 -std=c++14 -DFLATMPC_FLOAT -DFLATMPC_NO_STATE"`).

The CLI prints one JSON line: cost, switch times, iterations, solve time, converged. `out.csv` holds the trajectory
(t, state, input). A problem file is plain whitespace-separated numbers:
- `T`, `x0` (12), `xf` (12), then `has_bounds` with the thrust box;
- optionally the cost block (Q, R, Qf);
- optionally a physical state box, which selects tier 2.

The exact layout is at the top of `cli/flatmpc_cli.cpp`; `examples/problems/` has commented examples (`tiny.txt` is the
built-in TINY, `tiny_q0_box.txt` adds a state box).

**2. Run the benchmark on a Teensy 4.1**
```sh
cd examples
pio run -e ours_energy -t upload   # tier 1 (also: ours_energy_float, ours_tier2, ours_tiny_speed, ours_tiny_double, ...)
pio device monitor -b 115200       # prints cold-solve and 100-step MPC loop timings
python3 run_suite.py               # or: every paper env in turn, then the table (needs pyserial)
```
For the matching TinyMPC numbers use env `tinympc_double_q0_nox` or `tinympc_float_q0_nox` (tier 1) or
`tinympc_double_nox` (tier 3). TinyMPC is fetched from its git repository at build time and patched for the board
(`examples/patches/`). `examples/platformio.ini` lists every env and its memory layout.

## Citation
Please cite this work if you use it. GitHub's "Cite this repository" button uses `CITATION.cff`.

## License
This repository is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see `LICENSE`).
TinyMPC 0.0.8 and its bundled Eigen are not included: the board suite fetches them from TinyMPC's repository and
patches them at build time; they keep their own licenses.
