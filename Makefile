# flatmpc: three solver libraries and the host CLI, into bin/.
#   make            bin/libflatmpc_energy.a  tier 1 (energy cost + input box)
#                   bin/libflatmpc_state.a   tier 2 (adds a first-order state box; link with libflatmpc_energy.a)
#                   bin/libflatmpc_general.a tier 3 (general LQ cost)
#                   bin/flatmpc_cli          host CLI, all tiers
# Each library carries the shared helpers it needs (common.o is in energy and general).
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++14 -Wall -Wextra -fno-exceptions
AR ?= ar
B := bin
O := $(B)/obj
HDR := $(wildcard include/flatmpc/*.hpp) src/internal.hpp src/setup.hpp

all: $(B)/libflatmpc_energy.a $(B)/libflatmpc_state.a $(B)/libflatmpc_general.a $(B)/flatmpc_cli

# Objects depend on the compiler and flags: a build with other CXXFLAGS (e.g. -DFLATMPC_FLOAT) recompiles.
$(O)/flags: FORCE | $(O)
	@echo '$(CXX) $(CXXFLAGS)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS)' > $@

$(O)/%.o: src/%.cpp $(HDR) $(O)/flags | $(O)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(B)/libflatmpc_energy.a: $(O)/common.o $(O)/energy.o
	$(AR) rcs $@ $^
$(B)/libflatmpc_state.a: $(O)/state.o
	$(AR) rcs $@ $^
$(B)/libflatmpc_general.a: $(O)/common.o $(O)/general.o $(O)/general_basis.o
	$(AR) rcs $@ $^

$(B)/flatmpc_cli: cli/flatmpc_cli.cpp cli/case_data.h $(HDR) $(B)/libflatmpc_state.a $(B)/libflatmpc_energy.a $(B)/libflatmpc_general.a
	$(CXX) $(CXXFLAGS) -Iinclude -o $@ cli/flatmpc_cli.cpp $(B)/libflatmpc_state.a $(B)/libflatmpc_general.a $(B)/libflatmpc_energy.a

$(O):
	mkdir -p $(O)

clean:
	rm -rf $(B)

.PHONY: all clean FORCE
FORCE:
