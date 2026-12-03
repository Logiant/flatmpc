# Size on other cores: energy path vs TinyMPC 0.0.8 (build-only, not run)

Each program does setup + one cold solve + one warm closed-loop step and writes the result to a
volatile sink (`src/main.cpp`). Ours: TINY with Q = 0 and TinyMPC's Qf (`TQ0`).
TinyMPC: matched problem (Q = 0, input bounds only, N = 10, rho fix), as
`teensy/tinympc_bench` env `double_q0_nox`. Toolchain Arm GNU 15.2 (as on the Teensy), PlatformIO
ststm32 + STM32Cube (startup and CMSIS only, no HAL calls), newlib-nano.

- flash = text + data; static RAM = data + bss (`sizes.py`; the linker script's reserved heap/stack
  block is not counted). Base = empty main.
- stack: static worst case from `-fcallgraph-info=su` (`../tinympc_size/stack_depth.py`). "main"
  covers setup + both solves; "solve" is `Solver::solve_warm` / `tiny_solve`. Prebuilt libc and
  libgcc functions count as 0 B.
- TinyMPC heap is not measured on these cores: it is data-size driven (Eigen dynamic matrices), so the table uses
  the sbrk high-water of the same problem on the Teensy 4.1 (newlib chunks included). The host tally of
  `../tinympc_size/RESULTS.md` (requested bytes: ~39.9 KB / ~20.9 KB peak during setup) is consistent with it.
  Ours uses no heap.
- g4 is built hard-float (`-mfpu=fpv4-sp-d16 -mfloat-abi=hard`, `hardfloat.py`; PlatformIO's
  default for this board is soft-float). Ours float still links soft-double helpers: the Problem
  and the public API (x0, mean_u) are double, converted in setup/set_x0/mean_u; the Newton loop is float.

| core | program | flash -Os | flash -O2 | RAM static | RAM dynamic (stack + heap) | RAM total |
|---|---|---:|---:|---:|---:|---:|
| M0+ (nucleo_g071rb) | base | 548 | 552 | (40) | 0 | |
| M0+ | ours double | 39,694 | 46,695 | 8,888 | 2,624 + 0 | 11,512 |
| M0+ | ours float | 40,530 | 47,311 | 4,856 | 1,704 + 0 | 6,560 |
| M0+ | TinyMPC double | 74,892 | 105,464 | 632 | 4,856 + 44,928* | 50,416 |
| M0+ | TinyMPC float | 66,348 | 96,832 | 632 | 4,240 + 24,448* | 29,320 |
| M4F (nucleo_g431kb) | base | 840 | 840 | (40) | 0 | |
| M4F | ours double | 33,130 | 39,859 | 8,888 | 2,632 + 0 | 11,520 |
| M4F | ours float | 27,726 | 32,675 | 4,856 | 1,636 + 0 | 6,492 |
| M4F | TinyMPC double | 66,732 | 95,092 | 632 | 4,800 + 44,928* | 50,360 |
| M4F | TinyMPC float | 55,524 | 84,036 | 632 | 4,144 + 24,448* | 29,224 |

RAM (-Os builds): static = data + bss minus base's 40 B; dynamic = static worst-case stack of `main` (setup + both
solves, `-fcallgraph-info`) + heap; total = static + dynamic.

\* TinyMPC heap: sbrk high-water of the same problem measured on the Teensy 4.1 (`../tinympc_bench` envs `double_q0_nox`,
`float_q0_nox`), not measured on these cores.

Ours static RAM is `Solver` + `Result` plus newlib state. -O2 stacks differ from -Os by up to 20 %
(`python3 sizes.py` prints all). The builds set `-DLQOCP_NO_STATE` (tier 1 only: no tier-2 scratch in `Solver`),
as the Teensy `energy` env does.
TinyMPC's sources are read from `compare/third_party/TinyMPC-0.0.8` (not in the repository; see `compare/README.md`).
Rebuild: `pio run -d teensy/size_xmcu && python3 teensy/size_xmcu/sizes.py`. The toolchain is the
Teensy package symlinked as `$HOME/.platformio/packages/toolchain-gccarmnoneeabi-15.2-sym` (a
package.json renamed to `toolchain-gccarmnoneeabi`); without it, drop `platform_packages` to use
ststm32's gcc 7.2, which has no `-fcallgraph-info`.
