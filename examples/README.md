# Board suite

Everything needed to reproduce the paper's board results: one PlatformIO project (`platformio.ini`) with the benches as
envs, the data generators (`gen/`), x86 builds of the benches (`host/`) and the scripts that print the tables
(`run_suite.py`, `scripts/`). Platforms and toolchains are pinned in `platformio.ini`; TinyMPC 0.0.8 is fetched from its
git repository and patched at build time (`patches/`, applied by `scripts/apply_tinympc_patch.py`), so nothing else
needs installing.

| envs | what | was |
|---|---|---|
| `ours_*` | flatmpc cold solves and the 100-step MPC closed loop on a Teensy 4.1 | `teensy/lqocp_bench` |
| `tinympc_*` | TinyMPC 0.0.8 on the same problems | `teensy/tinympc_bench` |
| `mpc_*` | ideal-model closed loop and TinyMPC's knot sweep | `teensy/mpc_bench` |
| `tinympc_size_*` | TinyMPC memory, build only | `teensy/tinympc_size` |
| `xmcu_*` | size on Cortex-M0+/M4F, build only | `teensy/size_xmcu` |
| `ours_energy_lib` | `ours_energy` with flatmpc as a PlatformIO library (not a paper number) | |

The paper envs compile the solver from `../src` as one translation unit (`src/ours/flatmpc_core.cpp`), as the paper's
numbers were measured; an application would use the library instead (`lib_deps`, see `ours_energy_lib`).

## Run
```sh
python3 run_suite.py                    # build, flash and read every paper env on the Teensy, then print the table
python3 run_suite.py --envs ours_energy # one env
python3 run_suite.py --summary logs     # the table again from the saved logs
pio run -e xmcu_g0_ours_d ...           # size builds (no board); then: python3 scripts/sizes_xmcu.py
python3 scripts/summarise_mpc.py        # mpc_both's CSV (from host/mpc's x86 run) as the knot-sweep tables
```
The table has the top-level README's columns and units (kB = 1000 B; RAM static and code are increments over
`ours_baseline`, which the suite runs first). `run_suite.py` needs pyserial (PlatformIO's own Python has it). A Teensy upload that fails with "error writing to Teensy"
is retried. Regenerate the data headers with `make -C gen teensy_table` (bases and problems for `ours_*`),
`python3 gen/gen_mpc_data.py` (`mpc_*`).

# Board results (Teensy 4.1, 600 MHz)

RAM and code columns: see the tier 1 notes below. `run_suite.py` prints these tables from the board logs.

### Tier 1 on a Teensy 4.1 (matched problem, 100-step MPC closed loop)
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

### Tier 2 on a Teensy 4.1
TINY with Q = 0 plus |x_phys| ≤ 5 (env `ours_tier2`; TinyMPC 0.0.8 env `tinympc_double_q0`, which holds the box at its knots
only; ours holds it at every instant):

| | Cold solve | Median step | Converged (cap 100) | J_cl | RAM static | RAM dynamic | RAM total |
|---|---|---|---|---|---|---|---|
| Ours | 91.2 ms | 0.535 ms | 100/100 | 0.814525 | 29.2 kB | 11.5 kB | 40.8 kB |
| TinyMPC 0.0.8, double | 189 ms | 2.53 ms | 91/100 | 0.817730 | 6.8 kB | 50.0 kB | 56.8 kB |

Measured at commit 42b664a (method as tier 1). Later commits change the cold-solve path only on problems that need the
fallback homotopy; this closed loop is identical through b867d7c (host bench). With a warm cap of 5, 73 of 100 steps converge.

### Tier 3 on a Teensy 4.1 (TINY: TinyMPC's hover problem with its Q, 100-step MPC closed loop)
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

## TinyMPC 0.0.8 solve time on the Teensy 4.1 (`tinympc_double`, `tinympc_float`)

Problem: `src/tinympc/quad.h`: quad hover, nx=12, nu=4, N=10, rho=5, |u|<=0.5, |x|<=5,
x0 = [0,1,-2,0.2,0,0,0.1,0,...] in deviation coordinates, tol 1e-3/1e-3, adaptive rho off.
Single-rho cache: after `tiny_setup`, the cache is rebuilt with `tiny_precompute_and_set_cache` from the ORIGINAL Q, R
(rho added once, as Crazyflie firmware / PR #84). Library = the no-iostream 0.0.8 port (dynamic Eigen, heap temporaries).
Teensy 4.1 @ 600 MHz, gcc -O2, -DNDEBUG -DTINY_NO_IO. Time = DWT cycle counter around `tiny_solve` only.
The matched envs (`tinympc_double_q0_nox`, `tinympc_float_q0_nox`: Q = 0, tiers 1/2; `tinympc_double_nox`,
`tinympc_float_nox`: tier 3, the exact ZOH plant of the `ours_*` loop, per-step trace) are in the top-level README.
Cold solves repeated 3x, spread < 0.01 %. The table was measured on 2026-11-27 and not rerun; TinyMPC's code is unchanged
since, but its times move by about ±4 % with the binary's layout (`tinympc_double_nox`: 929.5 ms cold, 161.6 µs per
iteration, the same 5754 iterations).

| | double | float |
|---|---:|---:|
| 1. cold, max_iter 10000: iterations | 5754 | 5750 |
| 1. cold: time | 964.8 ms | 551.6 ms |
| 1. cold: u0 (projected, `solution->u`) | [0.5, 0.478170, 0.5, 0.5] | [0.5, 0.478172, 0.5, 0.5] |
| 2. cold, max_iter 100: iterations / time | 100 (not solved) / 16.78 ms | 100 / 9.60 ms |
| 2. u0 | [0.5, 0.5, 0.5, 0.5] | same |
| 3. closed loop 100 steps, cap 100: total iter (mean / max), converged | 1143 (11.43 / 100), 94/100 | 1144 (11.44 / 100), 94/100 |
| 3. per-step time mean / median / max | 1854 / 433 / 16812 µs | 1061 / 249 / 9597 µs |
| 3. closed loop, cap 5: total iter (mean), converged | 308 (3.08), 61/100 | 308 (3.08), 61/100 |
| 3. per-step time mean / median / max | 476 / 433 / 844 µs | 273 / 249 / 482 µs |
| 4. time per ADMM iteration (cold, long run) | 167.7 µs | 95.9 µs |

Per-iteration cost in the closed loop is a little lower (154 to 162 µs double, 89 to 93 µs float) because of the
fixed per-solve overhead spread over few iterations; a 1-iteration step costs ~97 µs (double) / ~57 µs (float).
PC cross-check (x86 double, same problem in deviation coordinates): cold 5754 iterations (Teensy double: identical),
cap 100 closed loop 1137 total, cap 5 closed loop 305 total (Teensy: 1143 / 308, small drift from different
floating-point rounding on ARM). The upstream example's 882 (closed loop) and ~5.4k (cold, 5402) iteration figures are in
absolute coordinates and, for 882, without the rho fix; the rho fix in absolute coordinates gives 1167 (closed loop), and
deviation coordinates give 881 without the fix.

## TinyMPC 0.0.8 memory on the Teensy 4.1 (`tinympc_size_*`, build only)

Problem: quadrotor hover, nx=12, nu=4, N=10, rho=5, Q/R from `gen/quad_problem.py`, |u|<=0.5, |x|<=5, max_iter=100.
Setup: `tiny_setup()` + `tiny_set_bound_constraints()` (0.0.8 uses only dynamic `Eigen::Matrix<.., Dynamic, Dynamic>`,
so a Crazyflie-style static precomputed cache is not possible without rewriting the library). Eigen = the copy bundled with
TinyMPC 0.0.8. Toolchain: PlatformIO teensy 6.0.0, arm-none-eabi-g++ 15.2, default -O2, plus -DNDEBUG.
Envs: `tinympc_size_baseline` (same Serial/micros boilerplate, no solver), `tinympc_size_double`, `tinympc_size_float`
(TinyMPC as shipped, which pulls in `<iostream>` for `std::cout` diagnostics), `*_noio` (`std::cout` swapped for a no-op
sink by the patch's `tiny_io.h`, as an embedded port would do). The float build only changes `typedef tinytype`.

Increment over baseline (teensy_size):

| build | FLASH code | FLASH data | RAM1 code (ITCM) | RAM1 variables (DTCM data+bss) | RAM1 lost incl. 32 KB ITCM padding |
|---|---:|---:|---:|---:|---:|
| double, as shipped | +354,332 | +52,224 | +354,308 | +57,792 | +385,472 |
| float, as shipped  | +353,756 | +51,200 | +353,732 | +56,768 | +384,448 |
| double, no iostream | +82,792 | +6,144 | +82,784 | +6,816 | +72,352 |
| float, no iostream  | +81,896 | +5,120 | +81,888 | +5,792 | +71,328 |

Baseline: FLASH code 37,452 / data 6,088; RAM1 vars 6,944, code 34,904; RAM2 (OCRAM, USB buffers) 12,416 in all builds.
Teensy 4 runs code from ITCM, so code also costs RAM1. The no-iostream DTCM increment includes ~1.7 KB (double) of
problem constants (A, B, Q, x0 are placed in DTCM by default) and ~2.5 KB of newlib malloc/locale state the baseline never
pulled in.

Structs (sizeof on ARM, from main.cpp.o) and heap:

| | double | float |
|---|---:|---:|
| TinySolver / Solution / Settings / Cache / Workspace | 16 / 32 / 80 / 144 / 576 = 848 B | 16 / 32 / 56 / 140 / 556 = 800 B |
| Eigen heap live after setup (46 blocks; requested incl. Eigen's +16 B align pad) | 26,720 B (~27,088 B newlib chunks) | 13,728 B (~14,096 B) |
| Total live heap after setup (Eigen + the 5 `new`ed structs) | ~27.9 KB | ~14.9 KB |
| Peak heap during tiny_setup (Eigen requested + structs) | ~39.9 KB | ~20.9 KB |
| Extra transient heap during tiny_solve | +1,376 B | +720 B |
| malloc calls per tiny_solve (100 iters) | 1,802 | 1,802 |

Heap was tallied on the host (`host/tinysize/heap_count.cpp`, malloc/new interposed) running the same
`quad_setup()`/`tiny_solve()`, built with `EIGEN_MALLOC_ALREADY_ALIGNED=0`, `EIGEN_MAX_ALIGN_BYTES=16`, which matches what
the ARM build reports (align 16, malloc not already aligned, so Eigen requests n+16). Eigen buffer sizes depend only on
scalar size, so these match ARM; the newlib chunk column assumes 4 B header + 8 B rounding. Most of the workspace heap is
buffers for the cone and linear constraints, which this problem does not use. The solve allocates about 18 temporaries
per ADMM iteration. On the board (`tinympc_*` envs, Q = 0 problem), the sbrk high-water is 44,928 B (double) /
24,448 B (float), reached during the first setup + solve.

Stack (static worst case from -fcallgraph-info=su, `scripts/stack_depth.py`):

| | double | float |
|---|---:|---:|
| tiny_solve, adaptive rho off (path taken here) | 1,112 B | 960 B |
| tiny_solve, any branch (incl. adaptive-rho code) | 1,120 B | 1,000 B |
| tiny_setup (Riccati precompute) | ~3.8 KB | ~3.6 KB |

Approximate: prebuilt newlib functions (malloc, called on every Eigen temporary) count as 0 B, so add roughly 50 to 100 B.

## Size on other cores: energy path vs TinyMPC 0.0.8 (`xmcu_*`, build only, not run)

Each program does setup + one cold solve + one warm closed-loop step and writes the result to a volatile sink
(`src/xmcu/main.cpp`). Ours: TINY with Q = 0 and TinyMPC's Qf (`TQ0`). TinyMPC: matched problem (Q = 0, input bounds only,
N = 10, rho fix), as env `tinympc_double_q0_nox`. Toolchain: the official Arm GNU package of PlatformIO,
`toolchain-gccarmnoneeabi@1.140201.0` (GCC 14.2), platform ststm32 20.0.0 + STM32Cube (startup and CMSIS only, no HAL
calls), newlib-nano.

- flash = text + data; static RAM = data + bss (`scripts/sizes_xmcu.py`; the linker script's reserved heap/stack block is
  not counted). Base = empty main.
- stack: static worst case from `-fcallgraph-info=su` (`scripts/stack_depth.py`). "main" covers setup + both solves.
  Prebuilt libc and libgcc functions count as 0 B.
- TinyMPC heap is not measured on these cores: it is data-size driven (Eigen dynamic matrices), so the table uses the sbrk
  high-water of the same problem on the Teensy 4.1 (newlib chunks included). Ours uses no heap.
- g4 is built hard-float (`-mfpu=fpv4-sp-d16 -mfloat-abi=hard`, `scripts/hardfloat.py`; PlatformIO's default for this
  board is soft-float). Ours float still links soft-double helpers: the Problem and the public API (x0, mean_u) are
  double, converted in setup/set_x0/mean_u; the Newton loop is float.

| core | program | flash -Os | flash -O2 | RAM static | RAM dynamic (stack + heap) | RAM total |
|---|---|---:|---:|---:|---:|---:|
| M0+ (nucleo_g071rb) | base | 548 | 552 | (40) | 0 | |
| M0+ | ours double | 40,774 | 48,347 | 8,888 | 2,608 + 0 | 11,496 |
| M0+ | ours float | 41,114 | 48,511 | 4,856 | 1,704 + 0 | 6,560 |
| M0+ | TinyMPC double | 76,392 | 103,180 | 632 | 4,912 + 44,928* | 50,472 |
| M0+ | TinyMPC float | 66,864 | 94,760 | 632 | 3,920 + 24,448* | 29,000 |
| M4F (nucleo_g431kb) | base | 840 | 840 | (40) | 0 | |
| M4F | ours double | 33,450 | 40,275 | 8,888 | 2,624 + 0 | 11,512 |
| M4F | ours float | 28,050 | 32,703 | 4,856 | 1,652 + 0 | 6,508 |
| M4F | TinyMPC double | 66,120 | 88,676 | 632 | 4,816 + 44,928* | 50,376 |
| M4F | TinyMPC float | 55,216 | 77,340 | 632 | 3,800 + 24,448* | 28,880 |

RAM (-Os builds): static = data + bss minus base's 40 B; dynamic = static worst-case stack of `main` (setup + both
solves) + heap; total = static + dynamic.

\* TinyMPC heap: sbrk high-water of the same problem measured on the Teensy 4.1 (envs `tinympc_double_q0_nox`,
`tinympc_float_q0_nox`), not measured on these cores.

Ours static RAM is `Solver` + `Result` plus newlib state. -O2 stacks differ from -Os by up to 25 % (`sizes_xmcu.py`
prints all). The builds set `-DFLATMPC_NO_STATE` (tier 1 only: no tier-2 scratch in `Solver`), as `ours_energy` does.
