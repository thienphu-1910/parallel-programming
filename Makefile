CXX := g++

CPPFLAGS := -Iinclude -isystem third_party
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -pedantic

ifeq ($(OS),Windows_NT)
TARGET := stitch.exe
else
TARGET := stitch
endif

SOURCES := src/main.cpp \
           src/image_io.cpp \
           $(wildcard src/v0_sequential/*.cpp)

HEADERS := $(wildcard include/*.h) \
           third_party/stb_image.h \
           third_party/stb_image_write.h

.PHONY: all

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@

# ----- V1 CUDA build -----

NVCC ?= nvcc
CUDA_ARCH ?= sm_75
NVCCFLAGS ?= -std=c++17 -O3

# Reuse the platform suffix selected above: stitch_cuda or stitch_cuda.exe.
CUDA_TARGET := stitch_cuda$(suffix $(TARGET))
V1_DIR := src/v1_cuda_basic

V1_SOURCES := $(V1_DIR)/v1_pipeline.cu \
              $(V1_DIR)/v1_stage1_preprocess.cu \
              $(V1_DIR)/v1_stage2_keypoints.cu \
              $(V1_DIR)/v1_stage3_descriptor.cu \
              $(V1_DIR)/v1_stage4.cu \
              $(V1_DIR)/v1_stage5.cu \
              $(V1_DIR)/v1_stage6.cu

# HEADERS already covers include/*.h and the stb headers.
# Add the public V1 headers and the private CUDA helper.
V1_HEADERS := include/gpu_versions.cuh \
              $(wildcard include/version_1/*.h) \
              $(V1_DIR)/v1_stage_common.cuh

.PHONY: cuda

cuda: $(CUDA_TARGET)

# main.cpp uses ENABLE_CUDA to expose --version 1.
# Keep the V0 sources in this executable because it also supports --version 0.
$(CUDA_TARGET): $(SOURCES) $(V1_SOURCES) $(HEADERS) $(V1_HEADERS) Makefile
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -DENABLE_CUDA \
		$(SOURCES) $(V1_SOURCES) -o $@