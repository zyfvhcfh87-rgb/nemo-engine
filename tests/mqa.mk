# Split-K sparse MQA round (REPORT-mqa.md; sub-Makefile, the root Makefile is left alone). From any dir:
#   make -f tests/mqa.mk test-mqa         # -O2 build + run (op tests vs fp64, chunk invariance, mini-model)
#   make -f tests/mqa.mk test-mqa-san     # ASan + UBSan build + run (--quick shapes)
#   make -f tests/mqa.mk mqa-bench        # microbench: split off vs split-K, every nsplit (build/mqa/bench.md)
#   make -f tests/mqa.mk mqa-bench-quick  # the same at <= 32K keys, T in {1, 64}
# SYNTHETIC tensors / mini-models only (scratch: build/mqa/); never opens weights/**.
# Parent wiring at merge:  test-mqa test-mqa-san mqa-bench: ; $(MAKE) -f tests/mqa.mk $@
MQ_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
CXX ?= clang++
MQ_BUILD = $(MQ_ROOT)/build

MQ_CORE = src/core/weights.cpp src/core/router.cpp src/core/arena.cpp src/core/kvcache.cpp \
          src/core/sampler.cpp src/core/mtp.cpp src/core/cpu_ops.cpp src/core/schedule.cpp \
          src/core/model.cpp src/core/backend_cpu.cpp src/core/backend_metal.mm \
          src/core/vision.cpp src/core/image_io.cpp src/core/image_io.mm
MQ_CORE_SRC = $(addprefix $(MQ_ROOT)/,$(MQ_CORE))
MQ_HDR = $(wildcard $(MQ_ROOT)/src/core/*.hpp) $(addprefix $(MQ_ROOT)/tests/,mqa_common.hpp orch_synth.hpp)
# -ffp-contract=off: same CPU rounding as the orchestrator / metal / longctx suites.
MQ_FLAGS = -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread -fobjc-arc \
           -DNEMO_METAL '-DNEMO_SOURCE_ROOT="$(MQ_ROOT)"' -I$(MQ_ROOT)/src -I$(MQ_ROOT)/tests \
           -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics
MQ_RUN_ENV = ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
             NEMO_MQA_SPLIT_KEYS= NEMO_MQA_SPLIT_MIN=

.PHONY: test-mqa test-mqa-san mqa-bench mqa-bench-quick

$(MQ_BUILD)/test_mqa: $(MQ_CORE_SRC) $(MQ_ROOT)/tests/test_mqa.cpp $(MQ_HDR) $(MQ_ROOT)/kernels/dsa/dsa_kernels.metal
	@mkdir -p $(MQ_BUILD)/mqa
	$(CXX) $(MQ_FLAGS) -O2 $(MQ_CORE_SRC) $(MQ_ROOT)/tests/test_mqa.cpp -o $@

$(MQ_BUILD)/test_mqa_san: $(MQ_CORE_SRC) $(MQ_ROOT)/tests/test_mqa.cpp $(MQ_HDR) $(MQ_ROOT)/kernels/dsa/dsa_kernels.metal
	@mkdir -p $(MQ_BUILD)/mqa
	$(CXX) $(MQ_FLAGS) -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all $(MQ_CORE_SRC) $(MQ_ROOT)/tests/test_mqa.cpp -o $@

$(MQ_BUILD)/mqa_bench: $(MQ_CORE_SRC) $(MQ_ROOT)/tests/mqa_bench.cpp $(MQ_HDR)
	@mkdir -p $(MQ_BUILD)/mqa
	$(CXX) $(MQ_FLAGS) -O2 $(MQ_CORE_SRC) $(MQ_ROOT)/tests/mqa_bench.cpp -o $@

test-mqa: $(MQ_BUILD)/test_mqa
	$(MQ_RUN_ENV) $< $(MQ_BUILD)/mqa

test-mqa-san: $(MQ_BUILD)/test_mqa_san
	$(MQ_RUN_ENV) $< $(MQ_BUILD)/mqa --quick

mqa-bench: $(MQ_BUILD)/mqa_bench
	$< --md $(MQ_BUILD)/mqa/bench.md

mqa-bench-quick: $(MQ_BUILD)/mqa_bench
	$< --quick --reps 5 --md $(MQ_BUILD)/mqa/bench_quick.md
