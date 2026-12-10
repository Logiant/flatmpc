# Generators for the board benches (run from examples/gen).
#   make teensy_table  TINY's stable bases (one per set of active rows) + the A/B/TINY problems -> bench_data.h
#   make case_data     ../../cli/case_data.h from problem/quad_problem.py (the committed copy is used by default)
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++14 -Wall -Wextra -fno-exceptions
R := ../..
BENCH_DATA ?= $(R)/teensy/lqocp_bench/src/bench_data.h
CORE := $(R)/src/common.cpp $(R)/src/energy.cpp $(R)/src/general.cpp $(R)/src/general_basis.cpp

teensy_table: gen_basis_table.cpp $(CORE) $(R)/cli/case_data.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -DLQOCP_NSD=4 -I$(R)/include -I$(R)/cli -o build/gen_basis_table gen_basis_table.cpp $(CORE)
	build/gen_basis_table $(BENCH_DATA)

case_data:
	python3 gen_case_data.py $(R)/cli/case_data.h

clean:
	rm -rf build

.PHONY: teensy_table case_data clean
