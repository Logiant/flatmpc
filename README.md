# flatmpc

Model predictive control for embedded targets by indirect optimal control. For a differentially flat system (here a
quadrotor: four integrator chains of orders 4, 4, 2, 2), the optimal trajectory is a sequence of closed-form arcs joined
at junctions. The solver finds the junction times with Newton's method and exact event detection, with no time grid.
The goal is to be smaller and faster than [TinyMPC](https://github.com/TinyMPC/TinyMPC) on microcontrollers, starting
with the Teensy 4.1 (Cortex-M7). Based on:

- L. E. Beaver and A. A. Malikopoulos, "Optimal Control of Differentially Flat Systems is Surprisingly Easy," _Automatica_ 159 (2024).
- L. E. Beaver, "LQ-OCP: Energy-Optimal Control for LQ Problems," _American Control Conference_ pp. 821--826, 2024.
- L. E. Beaver, R. Tron and C. G. Cassandras, "A Graph-Based Approach to Generate Energy-Optimal Robot Trajectories in Polygonal Environments," _IFAC PapersOnLine_ pp. 7000--7005, 2023.
- F. N. Tzortzoglou, L. E. Beaver and A. A. Malikopoulos, "Closed-Form Characterization of Constrained Double-Integrator Optimal Control," _2026 Conference on Decision and Control_ (to appear), 2026.

## Solver tiers

| Tier | Problem | Class | Header / source |
|---|---|---|---|
| 1 | Energy cost (Q = 0) + input box; terminal cost or fixed endpoint | `flatmpc::Solver` | `energy.hpp` / `energy.cpp` |
| 2 | Tier 1 + a box on each chain's top state (rates, z speed) | `flatmpc::StateSolver` | `state.hpp` / `state.cpp` |
| 3 | General LQ cost (Q ≠ 0) + input box | `flatmpc::GeneralSolver` | `general.hpp` / `general.cpp`, `general_basis.cpp` |

The CLI picks the tier: a state box selects tier 2, else Q ≠ 0 selects tier 3, else tier 1. Every tier verifies its result
(residual, optimality conditions, cost) and reports a failure rather than return an unverified plan. `MpcPlan`
(`core.hpp`) wraps any tier for MPC: warm steps from the previous iterate, and the last verified plan when a step fails.

## Quick start

You need a C++14 compiler and `make`.
```sh
make                                                       # bin/libflatmpc_{energy,state,general}.a and bin/flatmpc_cli
bin/flatmpc_cli TINY out.csv                               # built-in cases: A, B, TINY
bin/flatmpc_cli examples/problems/tiny_q0_box.txt out.csv  # a problem file (this one has a state box: tier 2)
```
The CLI prints one JSON line (cost, switch times, iterations, solve time, converged) and writes the trajectory to the
CSV. Problem files are whitespace-separated numbers (T, x0, xf, thrust box, then optional cost and state box); the
layout is documented at the top of `cli/flatmpc_cli.cpp`.

To use it as a library: `#include "flatmpc/flatmpc.hpp"`, and link only the tiers you use (tier 2 also needs tier 1).
The repository is also a PlatformIO / Arduino library (`library.json`, `library.properties`). Build flags:
`-DFLATMPC_FLOAT` (tier 1 in single precision), `-DFLATMPC_NO_STATE` (tier 1 without tier 2's scratch),
`-DFLATMPC_FLASH=PROGMEM` (constant tables in flash).

The board benchmarks (Teensy 4.1 against TinyMPC 0.0.8) are one PlatformIO project in `examples/`; see
`examples/README.md` for how to run them, the measured results and how RAM is counted.

## Layout

| Path | Contents |
|---|---|
| `include/flatmpc/` | Public headers. `core.hpp`: sizes, `Problem`, `MpcPlan`; one header per tier; `prof.hpp`: optional profiler |
| `src/common.cpp`, `internal.hpp` | Shared helpers: polynomials, LU, root finding, tolerances (`ROWTOL`, `BOXTOL`, `TEPS`), the event walk's tail |
| `src/setup.hpp` | Problem setup shared by tiers 1 and 3 (thrust rows, factorizations) |
| `src/energy.cpp` | Tier 1: dual Newton (cold), Newton on the switch times (warm) |
| `src/state.cpp` | Tier 2: bound homotopy, junction Newton, Euler-Poisson solve, event homotopy |
| `src/general.cpp`, `general_basis.cpp` | Tier 3: modal arc bases, linear BVP sweep, Newton on junction times, homotopy in the box |
| `cli/` | Host command-line solver |
| `examples/` | Board suite: envs `ours_*` (flatmpc), `tinympc_*` (TinyMPC), size-only builds, data generators, host builds |

## How it works (enough to find your way)

- **Plan.** A sequence of arcs. On each arc a fixed set of thrust rows is active, and the input is a closed-form function
  of the costate polynomial w(t). Arcs meet at switch times (tiers 1 and 3) or junctions (tier 2: where a state arc on a
  bound begins or ends).
- **Event walk.** Given w(t), the walk finds where the active set must change, exactly (root isolation, no sampling).
- **Tier 1.** Newton on the concave dual. The walk supplies the arcs; a warm step does Newton on the switch times instead.
- **Tier 2.** A *state arc* pins a top state to its bound; its entry and exit times are the unknowns.
  - `junction_newton` solves control continuity at the junctions.
  - `euler_poisson` handles corners, where a junction meets a thrust switch.
  - `held_junctions` places junctions whose condition is degenerate (the thrust box already holds the state there).
  - A homotopy in the bound (s from 0 to 1) carries the solution; `event_homotopy` is its fallback, locating births of
    new arcs in s.
- **Tier 3.** Exponential arcs from precomputed modal bases (one per active-row pattern; host-built or a flash table),
  a linear BVP per Newton step, and a homotopy that shrinks the box.

<details><summary>Tier 3 flow</summary>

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
</details>

## Contributing

**Code rules** (the target is a microcontroller):
- C++14, no heap, no exceptions, fixed-size arrays (sizes in `core.hpp`).
- Tier 2 is double only.
- Watch stack depth: the board builds report the worst call chain (`examples/scripts/stack_depth.py`).

**No hand-tuned thresholds.** Every tolerance is derived from the rounding scales in `internal.hpp` (`ROWTOL`, `BOXTOL`,
`TEPS`) and the problem's own scales. A constant that is policy, not derived (an iteration cap, say), carries a comment
`// shortcut: <what it limits>, <when to revisit>`.

**Names say what a thing is.** Function and member names are plain words (`junction_newton`, `state_arcs_`). Single
letters are kept only where they are the math (`n_`, `R_`, `Cf_`, `tau`, `S`).

**Comments explain why.** A comment states the condition or derivation behind a rule. Commits that change the math are
tagged `[math]` and give the derivation and the measured effect (convergence, iterations, max cost change).

**Checking a change.**
- `make` must build without warnings.
- The CLI results (cost, iterations, converged) on the built-in cases and `examples/problems/` should not get worse; a
  refactor should leave them bit-identical.
- Timing and RAM claims need the board suite (`examples/run_suite.py`).

## Citation
Please cite this work if you use it. GitHub's "Cite this repository" button uses `CITATION.cff`.

## License
This repository is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see `LICENSE`).
TinyMPC 0.0.8 and its bundled Eigen are not included: the board suite fetches them from TinyMPC's repository and
patches them at build time; they keep their own licenses.
