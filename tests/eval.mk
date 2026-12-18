# nemo eval tests (sub-Makefile; the root Makefile is left alone). From any dir:
#   make -f tests/eval.mk test-eval-unit-bin      # build/test_eval_unit      (-O2)
#   make -f tests/eval.mk test-eval-unit-san-bin  # build/test_eval_unit_san  (ASan + UBSan)
#   make -f tests/eval.mk test-eval               # tests/run_eval.sh all
# The CLI itself (nemo eval) is built by tests/diag.mk (target nemo / nemo-san).
# Parent wiring at merge:  test-eval: ; $(MAKE) -f tests/eval.mk $@
.DEFAULT_GOAL := test-eval
include $(dir $(lastword $(MAKEFILE_LIST)))diag.mk

EVAL_TEST_SRC = $(addprefix $(DIAG_ROOT)/,$(filter-out src/main.cpp,$(DIAG_CORE))) \
                $(DIAG_ROOT)/src/core/backend_metal.mm $(DIAG_ROOT)/src/core/image_io.mm \
                $(DIAG_ROOT)/tests/test_eval_unit.cpp

.PHONY: test-eval test-eval-unit-bin test-eval-unit-san-bin

test-eval-unit-bin: $(DIAG_BUILD)/test_eval_unit
test-eval-unit-san-bin: $(DIAG_BUILD)/test_eval_unit_san

$(DIAG_BUILD)/test_eval_unit: $(EVAL_TEST_SRC) $(DIAG_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -O2 $(EVAL_TEST_SRC) -o $@

$(DIAG_BUILD)/test_eval_unit_san: $(EVAL_TEST_SRC) $(DIAG_HDR)
	@mkdir -p $(DIAG_BUILD)
	$(CXX) $(DIAG_FLAGS) -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all $(EVAL_TEST_SRC) -o $@

test-eval:
	$(DIAG_ROOT)/tests/run_eval.sh all
