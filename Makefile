# nemo-engine tokenizer build + tests (clang++, C++17, no third-party deps).
CXX      ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
PYTHON   ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

TOK_SRC = src/tokenizer/nemo_tokenizer.cpp
TOK_HDR = src/tokenizer/nemo_tokenizer.hpp src/tokenizer/unicode_tables.inc

.PHONY: all test clean venv unicode-tables
all: build/tok_cli

build/tok_cli: tests/tok_cli.cpp $(TOK_SRC) $(TOK_HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/tok_cli.cpp $(TOK_SRC)

test: build/tok_cli
	$(PYTHON) tests/test_tokenizer.py

# Test-only Python deps (regex = oracle's \p{..} support; tiktoken = upstream
# cross-check + Unicode-table generator), installed into ./.venv.
venv:
	python3 -m venv .venv && PIP_NO_CACHE_DIR=1 .venv/bin/pip install -q regex tiktoken

unicode-tables:
	.venv/bin/python tools/gen_unicode_tables.py > src/tokenizer/unicode_tables.inc

clean:
	rm -rf build
