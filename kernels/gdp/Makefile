# GDP linear-attention kernels: build + test. Artifacts go to ./build (gitignored).
#
#   make            build the harness
#   make metallib   offline-compile the kernels (needs the Metal Toolchain)
#   make ref        numpy reference property selftests
#   make test       Metal vs numpy comparison (tests/test_gdp.py)

BUILD   := build
HARNESS := $(BUILD)/gdp_harness
PYTHON  ?= $(shell [ -x ../../.venv/bin/python ] && echo ../../.venv/bin/python || echo python3)

all: $(HARNESS)

$(HARNESS): harness/gdp_harness.mm | $(BUILD)
	clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wextra $< -o $@ \
		-framework Foundation -framework Metal

$(BUILD)/gdp_kernels.air: gdp_kernels.metal | $(BUILD)
	xcrun -sdk macosx metal -c $< -o $@

$(BUILD)/gdp_kernels.metallib: $(BUILD)/gdp_kernels.air
	xcrun -sdk macosx metallib $< -o $@

metallib: $(BUILD)/gdp_kernels.metallib

$(BUILD):
	mkdir -p $@

ref:
	$(PYTHON) gdp_ref.py

test: $(HARNESS)
	$(PYTHON) ../../tests/test_gdp.py

clean:
	rm -rf $(BUILD)

.PHONY: all metallib ref test clean
