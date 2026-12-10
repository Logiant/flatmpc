#!/bin/sh
# x86 run of the Teensy bench in the tiny_double configuration (NA 16, all relations stored, NB 4).
# Usage: run.sh [out-binary] [extra g++ flags...]
set -e
cd "$(dirname "$0")"
out=${1:-./bench_host}; [ $# -gt 0 ] && shift
g++ -O2 -std=c++14 -fno-exceptions -I. -I../../../include -I../../../src -DNDEBUG -DFLATMPC_NSD=4 -DBENCH_TINY \
    -DFLATMPC_NA=16 -DFLATMPC_NB=4 "$@" -o "$out" host_main.cpp ../../../src/common.cpp ../../../src/energy.cpp ../../../src/general.cpp
"$out"
