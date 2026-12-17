# DSA sparse-attention kernels: build + test. Artifacts go to ./build (gitignored).
#
#   make            build the plan-driven Metal harness
#   make metallib   offline-compile the kernels (needs the Metal Toolchain)
#   make ref        numpy reference property selftests
#   make test       reference selftests + Metal vs numpy + timings (tests/test_dsa.py)
#   make test-fast  same without the T=65536 timing runs

BUILD   := build
HARNESS := $(BUILD)/dsa_harness
PYTHON  ?= $(shell [ -x ../../.venv/bin/python ] && echo ../../.venv/bin/python || echo python3)

all: $(HARNESS)

$(HARNESS): harness/dsa_harness.mm | $(BUILD)
	clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wextra $< -o $@ \
		-framework Foundation -framework Metal

$(BUILD)/dsa_kernels.air: dsa_kernels.metal | $(BUILD)
	xcrun -sdk macosx metal -c $< -o $@

$(BUILD)/dsa_kernels.metallib: $(BUILD)/dsa_kernels.air
	xcrun -sdk macosx metallib $< -o $@

metallib: $(BUILD)/dsa_kernels.metallib

$(BUILD):
	mkdir -p $@

ref:
	$(PYTHON) dsa_ref.py

test: $(HARNESS)
	$(PYTHON) ../../tests/test_dsa.py

test-fast: $(HARNESS)
	$(PYTHON) ../../tests/test_dsa.py --fast

clean:
	rm -rf $(BUILD)

.PHONY: all metallib ref test test-fast clean
