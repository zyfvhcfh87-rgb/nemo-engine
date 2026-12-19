# Arena replacement policy round (REPORT-perf-arena-slru.md; sub-Makefile, the root Makefile is left alone).
#   make -f tests/arena_policy.mk arena-sim          # build build/arena_sim/arena_policy_sim
#   make -f tests/arena_policy.mk arena-sim-check    # synthetic trace -> file -> replay == in-memory; invariants
#   make -f tests/arena_policy.mk arena-sim-report   # LRU vs SLRU tables (build/arena_sim/report.md)
#   make -f tests/arena_policy.mk arena-sim-replay TRACE=FILE [SLOTS=7067,7710,8995,10280]
#                                                    # a parent-captured `--arena-trace` file, offline
# The arena unit tests (incl. SLRU and trace record->replay fidelity) are in `make test-router`.
# SYNTHETIC / offline only: never opens weights/**, never runs nemo.
# Parent wiring at merge:  arena-sim arena-sim-check arena-sim-report: ; $(MAKE) -f tests/arena_policy.mk $@
AP_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
CXX ?= clang++
AP_BUILD = $(AP_ROOT)/build/arena_sim
AP_SIM = $(AP_BUILD)/arena_policy_sim
AP_FLAGS = -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Werror -pthread -I$(AP_ROOT)/src -I$(AP_ROOT)/tools
AP_SRC = $(AP_ROOT)/src/core/arena.cpp $(AP_ROOT)/tools/arena_policy_sim.cpp
AP_HDR = $(AP_ROOT)/src/core/arena.hpp $(AP_ROOT)/src/core/weights.hpp $(AP_ROOT)/tools/arena_trace_replay.hpp
SLOTS ?= 7067,7710,8352,8995,10000,10280,12000
POLICIES ?= lru,slru:0.5,slru:0.67,slru:0.8

.PHONY: arena-sim arena-sim-check arena-sim-report arena-sim-replay

arena-sim: $(AP_SIM)

$(AP_SIM): $(AP_SRC) $(AP_HDR)
	@mkdir -p $(AP_BUILD)
	$(CXX) $(AP_FLAGS) $(AP_SRC) -o $@

# The file round trip (save_trace -> load_trace -> replay) must give the in-memory tables.
arena-sim-check: $(AP_SIM)
	$(AP_SIM) --synth agentic --preset cal-a --slots 7067,10000 --policies $(POLICIES) \
	  --emit-trace $(AP_BUILD)/check.trace | grep '^|' | sed 's/| [a-z0-9.]* | total |/| X | total |/' > $(AP_BUILD)/check.mem
	$(AP_SIM) --trace $(AP_BUILD)/check.trace --slots 7067,10000 --policies $(POLICIES) \
	  | grep '^|' | sed 's/| [a-z0-9.]* | total |/| X | total |/' > $(AP_BUILD)/check.file
	cmp $(AP_BUILD)/check.mem $(AP_BUILD)/check.file
	@echo "arena-sim-check: trace file replay == in-memory replay ($$(wc -l < $(AP_BUILD)/check.file) rows)"

arena-sim-report: $(AP_SIM)
	@rm -f $(AP_BUILD)/report.md
	@for preset in cal-a cal-b zipf; do for w in prefill decode agentic; do \
	  echo "### $$w / $$preset" >> $(AP_BUILD)/report.md; \
	  $(AP_SIM) --synth $$w --preset $$preset --slots $(SLOTS) --policies $(POLICIES) >> $(AP_BUILD)/report.md || exit 1; \
	  echo >> $(AP_BUILD)/report.md; done; done
	@echo "### demand-only (no prefetch) vs Belady MIN bound, prefill / cal-a" >> $(AP_BUILD)/report.md
	@$(AP_SIM) --synth prefill --preset cal-a --slots 7067,10000,12000 --policies $(POLICIES) --no-prefetch --opt >> $(AP_BUILD)/report.md
	@echo "### seed spread, prefill / cal-a @7067" >> $(AP_BUILD)/report.md
	@for seed in 2 3 4; do $(AP_SIM) --synth prefill --preset cal-a --seed $$seed --slots 7067 --policies $(POLICIES) \
	  | grep '^| 7067' >> $(AP_BUILD)/report.md; done
	@echo "wrote $(AP_BUILD)/report.md"

arena-sim-replay: $(AP_SIM)
	@test -n "$(TRACE)" || (echo "TRACE=FILE required (captured with --arena-trace)"; exit 2)
	$(AP_SIM) --trace $(TRACE) --slots $(SLOTS) --policies $(POLICIES) --opt
