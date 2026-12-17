# nemo-engine build: core weight store + tokenizer (clang++, C++17, std-only).
CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Isrc
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# --- core ---
build/test_weights: src/core/weights.cpp tests/test_weights.cpp src/core/weights.hpp src/core/json_min.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/core/weights.cpp tests/test_weights.cpp -o build/test_weights

# --- router + expert arena (synthetic data only; never touches weights/) ---
ROUTER_SRC = src/core/router.cpp src/core/arena.cpp
ROUTER_HDR = src/core/router.hpp src/core/arena.hpp src/core/weights.hpp
build/test_router_arena: $(ROUTER_SRC) $(ROUTER_HDR) tests/test_router_arena.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread $(ROUTER_SRC) tests/test_router_arena.cpp -o $@

# --- tokenizer ---
TOK_SRC = src/tokenizer/nemo_tokenizer.cpp
TOK_HDR = src/tokenizer/nemo_tokenizer.hpp src/tokenizer/unicode_tables.inc

# --- GDP linear attention (Metal) ---
test-gdp:
	$(MAKE) -C kernels/gdp test PYTHON=$(abspath $(PYTHON))

.PHONY: all test test-core test-tokenizer test-router test-router-san test-gdp venv unicode-tables clean
all: build/tok_cli build/test_router_arena

build/tok_cli: tests/tok_cli.cpp $(TOK_SRC) $(TOK_HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/tok_cli.cpp $(TOK_SRC)

test: test-core test-tokenizer test-router

test-core: build/test_weights
	./build/test_weights $(WEIGHTS_DIR)

test-tokenizer: build/tok_cli
	$(PYTHON) tests/test_tokenizer.py

# Python oracle (std-only) -> golden vectors -> C++ replay + arena tests.
test-router: build/test_router_arena
	$(PYTHON) tests/router_oracle.py --out build/router_golden.txt
	./build/test_router_arena build/router_golden.txt build/arena_synth_experts.bin

# Same tests under ThreadSanitizer and ASan+UBSan (arena is multi-threaded).
SAN_SRC = $(ROUTER_SRC) tests/test_router_arena.cpp
build/test_router_arena_tsan: $(SAN_SRC) $(ROUTER_HDR)
	@mkdir -p build
	$(CXX) -std=c++17 -O1 -g -Isrc -pthread -fsanitize=thread $(SAN_SRC) -o $@
build/test_router_arena_asan: $(SAN_SRC) $(ROUTER_HDR)
	@mkdir -p build
	$(CXX) -std=c++17 -O1 -g -Isrc -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $(SAN_SRC) -o $@
test-router-san: build/test_router_arena_tsan build/test_router_arena_asan
	$(PYTHON) tests/router_oracle.py --out build/router_golden.txt
	TSAN_OPTIONS=halt_on_error=1 ./build/test_router_arena_tsan build/router_golden.txt build/arena_synth_experts.bin
	./build/test_router_arena_asan build/router_golden.txt build/arena_synth_experts.bin

# Test-only Python deps (regex = oracle's \p{..} support; tiktoken = upstream
# cross-check + Unicode-table generator), installed into ./.venv.
venv:
	python3 -m venv .venv && PIP_NO_CACHE_DIR=1 .venv/bin/pip install -q regex tiktoken numpy

unicode-tables:
	.venv/bin/python tools/gen_unicode_tables.py > src/tokenizer/unicode_tables.inc

clean:
	rm -rf build