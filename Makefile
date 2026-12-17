# nemo-engine build: core weight store + tokenizer (clang++, C++17, std-only).
CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Isrc
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# --- core ---
build/test_weights: src/core/weights.cpp tests/test_weights.cpp src/core/weights.hpp src/core/json_min.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/core/weights.cpp tests/test_weights.cpp -o build/test_weights

# --- tokenizer ---
TOK_SRC = src/tokenizer/nemo_tokenizer.cpp
TOK_HDR = src/tokenizer/nemo_tokenizer.hpp src/tokenizer/unicode_tables.inc

# --- GDP linear attention (Metal) ---
test-gdp:
	$(MAKE) -C kernels/gdp test PYTHON=$(abspath $(PYTHON))

.PHONY: test-gdp
.PHONY: all test test-core test-tokenizer venv unicode-tables clean
all: build/tok_cli

build/tok_cli: tests/tok_cli.cpp $(TOK_SRC) $(TOK_HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/tok_cli.cpp $(TOK_SRC)

test: test-core test-tokenizer

test-core: build/test_weights
	./build/test_weights $(WEIGHTS_DIR)

test-tokenizer: build/tok_cli
	$(PYTHON) tests/test_tokenizer.py

# Test-only Python deps (regex = oracle's \p{..} support; tiktoken = upstream
# cross-check + Unicode-table generator), installed into ./.venv.
venv:
	python3 -m venv .venv && PIP_NO_CACHE_DIR=1 .venv/bin/pip install -q regex tiktoken

unicode-tables:
	.venv/bin/python tools/gen_unicode_tables.py > src/tokenizer/unicode_tables.inc

clean:
	rm -rf build