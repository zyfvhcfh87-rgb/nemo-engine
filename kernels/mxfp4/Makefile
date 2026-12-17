# MXFP4 kernel build + test. Artifacts go to ./build (gitignored).
#
#   make            build the harness
#   make metallib   offline-compile the kernels (needs the Metal Toolchain:
#                   `xcodebuild -downloadComponent MetalToolchain`)
#   make test       run the comparison test (uses ../../.venv python if present)

BUILD   := build
HARNESS := $(BUILD)/mxfp4_harness
PYTHON  ?= $(shell [ -x ../../.venv/bin/python ] && echo ../../.venv/bin/python || echo python3)

all: $(HARNESS)

$(HARNESS): harness/mxfp4_harness.mm | $(BUILD)
	clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wextra $< -o $@ \
		-framework Foundation -framework Metal

$(BUILD)/mxfp4_kernels.air: mxfp4_kernels.metal | $(BUILD)
	xcrun -sdk macosx metal -c $< -o $@

$(BUILD)/mxfp4_kernels.metallib: $(BUILD)/mxfp4_kernels.air
	xcrun -sdk macosx metallib $< -o $@

metallib: $(BUILD)/mxfp4_kernels.metallib

$(BUILD):
	mkdir -p $@

test: $(HARNESS)
	$(PYTHON) test_mxfp4.py

clean:
	rm -rf $(BUILD)

.PHONY: all metallib test clean
