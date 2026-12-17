# KV cache + sampler + MTP verify tests (synthetic data only; never touches weights/).
# Sub-Makefile: the root Makefile is left alone. Works from any directory:
#   make -f tests/kvsam.mk test-kvsam        # -O2 build + run
#   make -f tests/kvsam.mk test-kvsam-san    # ASan + UBSan build + run
# Parent wiring at merge:  test-kvsam test-kvsam-san: ; $(MAKE) -f tests/kvsam.mk $@
KVSAM_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
CXX ?= clang++

KVSAM_SRC = $(addprefix $(KVSAM_ROOT)/,src/core/kvcache.cpp src/core/sampler.cpp src/core/mtp.cpp tests/test_kvsam.cpp)
KVSAM_HDR = $(addprefix $(KVSAM_ROOT)/,src/core/kvcache.hpp src/core/sampler.hpp src/core/mtp.hpp)
KVSAM_FLAGS = -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -I$(KVSAM_ROOT)/src
KVSAM_BUILD = $(KVSAM_ROOT)/build

.PHONY: test-kvsam test-kvsam-san

$(KVSAM_BUILD)/test_kvsam: $(KVSAM_SRC) $(KVSAM_HDR)
	@mkdir -p $(KVSAM_BUILD)
	$(CXX) $(KVSAM_FLAGS) -O2 $(KVSAM_SRC) -o $@

$(KVSAM_BUILD)/test_kvsam_san: $(KVSAM_SRC) $(KVSAM_HDR)
	@mkdir -p $(KVSAM_BUILD)
	$(CXX) $(KVSAM_FLAGS) -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all \
	  $(KVSAM_SRC) -o $@

test-kvsam: $(KVSAM_BUILD)/test_kvsam
	$<

test-kvsam-san: $(KVSAM_BUILD)/test_kvsam_san
	ASAN_OPTIONS=abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 $<
