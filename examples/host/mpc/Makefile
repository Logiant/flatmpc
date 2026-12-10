# x86 build of ../../src/mpc/main.cpp (both solvers). Same flags for ours and TinyMPC: -O3 -DNDEBUG, no -march=native.
# TinyMPC: the copy PlatformIO fetched and patched for env mpc_both (run `pio run -e mpc_both` in examples/ first)
TP ?= ../../.pio/libdeps/mpc_both/TinyMPC
R := ../../..
CXXFLAGS := -O3 -DNDEBUG -std=c++17 -w -DBENCH_OURS -DBENCH_TINY -I../../src/mpc -I$(R)/include -I$(R)/src -I$(TP)/include/Eigen -I$(TP)/src/tinympc
SRCS := ../../src/mpc/main.cpp $(R)/src/common.cpp $(R)/src/energy.cpp $(R)/src/general.cpp $(R)/src/state.cpp $(TP)/src/tinympc/admm.cpp $(TP)/src/tinympc/tiny_api.cpp $(TP)/src/tinympc/rho_benchmark.cpp

build/mpc_bench: $(SRCS) ../../src/mpc/mpc_data.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@
