// flatmpc: fixed-time optimal control of integrator chains with box constraints, for embedded MPC.
// Tier 1 Solver (energy.hpp), tier 2 StateSolver (state.hpp), tier 3 GeneralSolver (general.hpp); MpcPlan (core.hpp).
#ifndef FLATMPC_FLATMPC_HPP
#define FLATMPC_FLATMPC_HPP

#include "core.hpp"
#include "energy.hpp"
#include "general.hpp"
#if !defined(FLATMPC_NO_STATE) && !defined(FLATMPC_FLOAT)   // tier 2 is double-only
#include "state.hpp"
#endif

#endif
