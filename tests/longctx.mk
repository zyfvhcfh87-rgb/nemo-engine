# Long-context validation (issue #2; sub-Makefile, the root Makefile is left alone). From any dir:
#   make -f tests/longctx.mk test-longctx       # -O2 build + run (CPU + Metal)
#   make -f tests/longctx.mk test-longctx-san   # ASan + UBSan build + run (--quick shapes)
#   make -f tests/longctx.mk quant-study        # idx_k int8 drift study (docs/research/longctx-quant-study.md)
#   make -f tests/longctx.mk quant-study-quick  # the same at N <= 8K (smoke)
# SYNTHETIC tensors / mini-models only (scratch: build/longctx/); never opens weights/**.
# Parent wiring at merge:  test-longctx test-longctx-san quant-study: ; $(MAKE) -f tests/longctx.mk $@
LC_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
CXX ?= clang++
LC_BUILD = $(LC_ROOT)/build

LC_CORE = src/core/weights.cpp src/core/router.cpp src/core/arena.cpp src/core/kvcache.cpp \
          src/core/sampler.cpp src/core/mtp.cpp src/core/cpu_ops.cpp src/core/schedule.cpp \
          src/core/model.cpp src/core/backend_cpu.cpp src/core/backend_metal.mm \
          src/core/vision.cpp src/core/image_io.cpp src/core/image_io.mm
LC_SRC = $(addprefix $(LC_ROOT)/,$(LC_CORE) tests/test_longctx.cpp)
LC_HDR = $(wildcard $(LC_ROOT)/src/core/*.hpp) $(addprefix $(LC_ROOT)/tests/,orch_ref.hpp orch_synth.hpp)
# -ffp-contract=off: same CPU rounding as the orchestrator / metal suites (the RefModel check is bitwise).
LC_FLAGS = -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread -fobjc-arc \
           -DNEMO_METAL '-DNEMO_SOURCE_ROOT="$(LC_ROOT)"' -I$(LC_ROOT)/src -I$(LC_ROOT)/tests \
           -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics
LC_RUN_ENV = ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

QS_SRC = $(addprefix $(LC_ROOT)/,tools/longctx_quant_study.cpp src/core/cpu_ops.cpp src/core/sampler.cpp)

.PHONY: test-longctx test-longctx-san quant-study quant-study-quick

$(LC_BUILD)/test_longctx: $(LC_SRC) $(LC_HDR)
	@mkdir -p $(LC_BUILD)/longctx
	$(CXX) $(LC_FLAGS) -O2 $(LC_SRC) -o $@

$(LC_BUILD)/test_longctx_san: $(LC_SRC) $(LC_HDR)
	@mkdir -p $(LC_BUILD)/longctx
	$(CXX) $(LC_FLAGS) -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all $(LC_SRC) -o $@

$(LC_BUILD)/longctx_quant_study: $(QS_SRC) $(LC_ROOT)/src/core/cpu_ops.hpp
	@mkdir -p $(LC_BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread -I$(LC_ROOT)/src $(QS_SRC) -o $@

test-longctx: $(LC_BUILD)/test_longctx
	$(LC_RUN_ENV) $< $(LC_BUILD)/longctx

test-longctx-san: $(LC_BUILD)/test_longctx_san
	$(LC_RUN_ENV) $< $(LC_BUILD)/longctx --quick

quant-study: $(LC_BUILD)/longctx_quant_study
	$<

quant-study-quick: $(LC_BUILD)/longctx_quant_study
	$< --quick
