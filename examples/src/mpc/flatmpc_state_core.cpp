// Our tier-2 core for the Teensy build (the host Makefile compiles src/ directly).
#if defined(ARDUINO) && defined(BENCH_OURS)
#include "../../../src/state.cpp"
#endif
