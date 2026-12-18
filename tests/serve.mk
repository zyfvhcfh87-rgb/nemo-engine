# nemo serve tests (sub-Makefile; the root Makefile is left alone). From any dir:
#   make -f tests/serve.mk test-serve-bin      # build/test_serve      (-O2)
#   make -f tests/serve.mk test-serve-san-bin  # build/test_serve_san  (ASan + UBSan)
#   make -f tests/serve.mk test-serve          # tests/run_serve.sh all
# The CLI itself (nemo serve) is built by tests/diag.mk (target nemo / nemo-san).
# Parent wiring at merge:  test-serve: ; $(MAKE) -f tests/serve.mk $@
.DEFAULT_GOAL := test-serve
include $(dir $(lastword $(MAKEFILE_LIST)))diag.mk

SERVE_TEST_SRC = $(addprefix $(DIAG_ROOT)/,$(filter-out src/main.cpp,$(DIAG_CORE))) \
                 $(DIAG_ROOT)/src/core/backend_metal.mm $(DIAG_ROOT)/src/core/image_io.mm \
                 $(DIAG_ROOT)/tests/test_serve.cpp
SERVE_TEST_HDR = $(DIAG_HDR) $(DIAG_ROOT)/tests/orch_synth.hpp $(DIAG_ROOT)/tests/tool_goldens.hpp

.PHONY: test-serve test-serve-bin test-serve-san-bin

test-serve-bin: $(DIAG_BUILD)/test_serve
test-serve-san-bin: $(DIAG_BUILD)/test_serve_san

$(DIAG_BUILD)/test_serve: $(SERVE_TEST_SRC) $(SERVE_TEST_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -I$(DIAG_ROOT)/tests -O2 $(SERVE_TEST_SRC) -o $@

$(DIAG_BUILD)/test_serve_san: $(SERVE_TEST_SRC) $(SERVE_TEST_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -I$(DIAG_ROOT)/tests -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all $(SERVE_TEST_SRC) -o $@

test-serve:
	$(DIAG_ROOT)/tests/run_serve.sh all
