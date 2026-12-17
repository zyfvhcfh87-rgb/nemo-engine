CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Isrc

build/test_weights: src/core/weights.cpp tests/test_weights.cpp src/core/weights.hpp src/core/json_min.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/core/weights.cpp tests/test_weights.cpp -o build/test_weights

test: build/test_weights
	./build/test_weights $(WEIGHTS_DIR)

.PHONY: test