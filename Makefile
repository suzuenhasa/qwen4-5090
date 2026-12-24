NVCC := /usr/local/cuda/bin/nvcc
CXX  := g++

ARCH ?= -gencode arch=compute_120a,code=sm_120a
NVFP4_DEF := $(if $(findstring 120a,$(ARCH)),-DQ4K_ENABLE_NVFP4_PTX,)

CXXFLAGS  := -O3 -std=c++17 -march=native -Wall -Wextra -Iinclude -I/usr/local/cuda/include -pthread
NVCCFLAGS := -O3 -std=c++17 $(ARCH) $(NVFP4_DEF) -Iinclude --use_fast_math -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS   := -L/usr/local/cuda/lib64 -lcudart -lpthread

OBJS := build/gguf.o build/tokenizer.o build/qwen4_model.o build/kernels.o build/nvfp4_kernels.o build/mx_kernels.o build/dflash2.o build/main.o

all: qwen4-5090

build:
	mkdir -p build

build/%.o: src/%.cpp include/*.h include/*.cuh | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/kernels.o: src/kernels.cu include/kernels.cuh include/ggml_quants.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/nvfp4_kernels.o: src/nvfp4_kernels.cu include/nvfp4_kernels.cuh include/kernels.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/mx_kernels.o: src/mx_kernels.cu include/mx_kernels.cuh include/kernels.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/dflash2.o: src/dflash2.cu include/dflash2.h include/kernels.cuh include/nvfp4_kernels.cuh include/mx_kernels.cuh include/ggml_quants.h include/gguf.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

qwen4-5090: $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

unit_test: tests/unit_test.cu build/kernels.o build/nvfp4_kernels.o build/mx_kernels.o build/dflash2.o build/gguf.o | build
	$(NVCC) $(NVCCFLAGS) tests/unit_test.cu build/kernels.o build/nvfp4_kernels.o build/mx_kernels.o build/dflash2.o build/gguf.o -o build/unit_test $(LDFLAGS)

test_nvfp4: tests/test_nvfp4.cu build/nvfp4_kernels.o build/kernels.o | build
	$(NVCC) $(NVCCFLAGS) tests/test_nvfp4.cu build/nvfp4_kernels.o build/kernels.o -o build/test_nvfp4 $(LDFLAGS)

test_mx: tests/test_mx.cu build/mx_kernels.o build/nvfp4_kernels.o build/kernels.o | build
	$(NVCC) $(NVCCFLAGS) tests/test_mx.cu build/mx_kernels.o build/nvfp4_kernels.o build/kernels.o -o build/test_mx $(LDFLAGS)

bench_kernels: tests/bench_kernels.cu build/kernels.o build/nvfp4_kernels.o build/mx_kernels.o | build
	$(NVCC) $(NVCCFLAGS) tests/bench_kernels.cu build/kernels.o build/nvfp4_kernels.o build/mx_kernels.o -o build/bench_kernels $(LDFLAGS)

test: unit_test
	./build/unit_test

clean:
	rm -rf build qwen4-5090

.PHONY: all test clean unit_test test_nvfp4 test_mx bench_kernels
