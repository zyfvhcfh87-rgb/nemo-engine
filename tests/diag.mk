# nemo CLI + diagnostics (sub-Makefile; the root Makefile is left alone). From any dir:
#   make -f tests/diag.mk nemo          # build/nemo      (-O2, CPU + Metal backends)
#   make -f tests/diag.mk nemo-san      # build/nemo_san  (ASan + UBSan)
#   make -f tests/diag.mk test-diag     # tests/run_diag.sh all
# Parent wiring at merge:  nemo test-diag: ; $(MAKE) -f tests/diag.mk $@
DIAG_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
CXX ?= clang++
DIAG_BUILD = $(DIAG_ROOT)/build
DIAG_GIT := $(shell git -C $(DIAG_ROOT) rev-parse --short HEAD 2>/dev/null || echo unknown)
DIAG_VERSION := $(shell tr -d '[:space:]' < $(DIAG_ROOT)/VERSION 2>/dev/null || echo 0.0.0)

DIAG_CORE = src/core/weights.cpp src/core/router.cpp src/core/arena.cpp src/core/kvcache.cpp \
            src/core/sampler.cpp src/core/mtp.cpp src/core/cpu_ops.cpp src/core/schedule.cpp \
            src/core/model.cpp src/core/prefix_state.cpp src/core/backend_cpu.cpp src/core/chat_template.cpp \
            src/core/vision.cpp src/core/image_io.cpp \
            src/tokenizer/nemo_tokenizer.cpp src/diag/log.cpp src/diag/tracer.cpp \
            src/app/engine_host.cpp src/app/eval.cpp $(SERVE_CORE) src/main.cpp
# nemo serve (docs/design-gui-app.md P1): HTTP core, JSON, SSE, OpenAI + admin APIs.
SERVE_CORE = src/server/json.cpp src/server/http.cpp src/server/sse.cpp src/server/textstream.cpp \
             src/server/pyjson.cpp src/server/api_openai.cpp src/server/api_anthropic.cpp src/server/config.cpp \
             src/server/session.cpp src/server/locks.cpp src/server/core.cpp src/server/serve.cpp
DIAG_SRC = $(addprefix $(DIAG_ROOT)/,$(DIAG_CORE)) $(DIAG_ROOT)/src/core/backend_metal.mm $(DIAG_ROOT)/src/core/image_io.mm
DIAG_HDR = $(wildcard $(DIAG_ROOT)/src/core/*.hpp $(DIAG_ROOT)/src/diag/*.hpp $(DIAG_ROOT)/src/tokenizer/*.hpp \
                      $(DIAG_ROOT)/src/app/*.hpp $(DIAG_ROOT)/src/server/*.hpp)
# -ffp-contract=off: same CPU rounding as the orchestrator / metal suites.
# NEMO_SOURCE_ROOT: default kernel source root for the Metal backend (--kernels-dir overrides).
DIAG_FLAGS = -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread -fobjc-arc \
             -DNEMO_METAL '-DNEMO_SOURCE_ROOT="$(DIAG_ROOT)"' '-DNEMO_BUILD_ID="$(DIAG_GIT)"' '-DNEMO_VERSION="$(DIAG_VERSION)"' \
             -I$(DIAG_ROOT)/src -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics

.PHONY: nemo nemo-san diag-synth test-diag

nemo: $(DIAG_BUILD)/nemo
nemo-san: $(DIAG_BUILD)/nemo_san
diag-synth: $(DIAG_BUILD)/diag_synth

$(DIAG_BUILD)/nemo: $(DIAG_SRC) $(DIAG_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -O2 $(DIAG_SRC) -o $@

$(DIAG_BUILD)/nemo_san: $(DIAG_SRC) $(DIAG_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all $(DIAG_SRC) -o $@

$(DIAG_BUILD)/diag_synth: $(DIAG_ROOT)/tests/diag_synth.cpp $(DIAG_ROOT)/tests/orch_synth.hpp $(DIAG_ROOT)/src/core/sampler.cpp $(DIAG_ROOT)/src/core/cpu_ops.cpp
	@mkdir -p $(DIAG_BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -I$(DIAG_ROOT)/src -I$(DIAG_ROOT)/tests \
	  $(DIAG_ROOT)/tests/diag_synth.cpp $(DIAG_ROOT)/src/core/sampler.cpp $(DIAG_ROOT)/src/core/cpu_ops.cpp -o $@

test-diag:
	$(DIAG_ROOT)/tests/run_diag.sh all
