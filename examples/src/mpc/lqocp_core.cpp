// Our tier-1 core for the Teensy build (the host Makefile compiles src/ directly).
#if defined(ARDUINO) && defined(BENCH_OURS)
#include "../../../src/common.cpp"
#include "../../../src/energy.cpp"
#include "../../../src/general.cpp"
#endif
