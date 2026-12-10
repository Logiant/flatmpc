// flatmpc: fixed-time optimal control of integrator chains with box constraints, for embedded MPC.
// Tier 1 Solver (energy.hpp), tier 2 StateSolver (state.hpp), tier 3 GSolver (general.hpp); MpcPlan (core.hpp).
#ifndef LQOCP_FLATMPC_HPP
#define LQOCP_FLATMPC_HPP

#include "core.hpp"
#include "energy.hpp"
#include "general.hpp"
#if !defined(LQOCP_NO_STATE) && !defined(LQOCP_FLOAT)   // tier 2 is double-only
#include "state.hpp"
#endif

#endif
