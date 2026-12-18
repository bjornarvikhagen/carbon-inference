CXX       := clang++
CXXFLAGS  := -O3 -DNDEBUG -std=c++20 -mcpu=apple-m3 -Wall -Wextra -Wno-unused-parameter -Iinclude -Ibuild
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS   := -framework Metal -framework Foundation -framework CoreFoundation -lpthread

BUILD_DIR := build

CORE_OBJS := \
	$(BUILD_DIR)/json.o \
	$(BUILD_DIR)/tokenizer.o \
	$(BUILD_DIR)/loader.o \
	$(BUILD_DIR)/kv_cache.o \
	$(BUILD_DIR)/neon_backend.o \
	$(BUILD_DIR)/metal_backend.o \
	$(BUILD_DIR)/engine.o \
	$(BUILD_DIR)/prefix_snapshot.o \
	$(BUILD_DIR)/server.o

BINARIES := \
	$(BUILD_DIR)/carbon-serve \
	$(BUILD_DIR)/carbon-bench \
	$(BUILD_DIR)/carbon-test

.PHONY: all clean test bench

all: $(BINARIES) $(BUILD_DIR)/carbon-eval $(BUILD_DIR)/carbon-chat

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/kernels_embedded.h: kernels/kernels.metal | $(BUILD_DIR)
	python3 -c 'import pathlib; s = pathlib.Path("kernels/kernels.metal").read_text(); pathlib.Path("build/kernels_embedded.h").write_text("#pragma once\nnamespace carbon {\nstatic const char* kEmbeddedMetalKernels = R\"METAL(\n" + s + "\n)METAL\";\n}\n")'

$(BUILD_DIR)/%.o: src/%.cpp include/*.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/metal_backend.o: src/metal_backend.mm $(BUILD_DIR)/kernels_embedded.h include/*.h | $(BUILD_DIR)
	$(CXX) $(OBJCFLAGS) -c $< -o $@

$(BUILD_DIR)/main_server.o: src/main_server.cpp include/*.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main_bench.o: src/main_bench.cpp include/*.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_engine.o: tests/test_engine.cpp include/*.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/carbon-serve: $(CORE_OBJS) $(BUILD_DIR)/main_server.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/carbon-bench: $(CORE_OBJS) $(BUILD_DIR)/main_bench.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/carbon-test: $(CORE_OBJS) $(BUILD_DIR)/test_engine.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/fuzz-engine: tests/fuzz_engine.cpp $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

.PHONY: fuzz
fuzz: $(BUILD_DIR)/fuzz-engine
	./$(BUILD_DIR)/fuzz-engine

test: $(BUILD_DIR)/carbon-test
	./$(BUILD_DIR)/carbon-test

bench: $(BUILD_DIR)/carbon-bench
	./$(BUILD_DIR)/carbon-bench

clean:
	rm -rf $(BUILD_DIR)

$(BUILD_DIR)/carbon-eval: $(CORE_OBJS) $(BUILD_DIR)/main_eval.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/carbon-chat: $(CORE_OBJS) $(BUILD_DIR)/main_chat.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

MODEL ?= models/qwen2.5-1.5b-instruct-mlx-4bit
.PHONY: chat
chat: $(BUILD_DIR)/carbon-chat
	@$< "$(MODEL)"
