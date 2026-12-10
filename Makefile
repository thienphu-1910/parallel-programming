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

V2_DIR := src/v2_cuda_opt1
V2_SOURCES := $(V2_DIR)/v2_pipeline.cu $(V2_DIR)/v2_stage6.cu
V2_HEADERS := include/optimisation/v2_stage6_warp_blend.h \
              $(V2_DIR)/v2_stage6_internal.cuh

V3_DIR := src/v3_cuda_opt2
V3_SOURCES := $(V3_DIR)/v3_pipeline.cu $(V3_DIR)/v3_stage6.cu
V3_HEADERS := include/optimisation/v3_stage6_warp_blend.h

CUDA_SOURCES := $(SOURCES) $(V1_SOURCES) $(V2_SOURCES) $(V3_SOURCES)

.PHONY: cuda

cuda: $(CUDA_TARGET)

$(CUDA_TARGET): $(CUDA_SOURCES) $(HEADERS) $(V1_HEADERS) $(V2_HEADERS) $(V3_HEADERS) Makefile
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -DENABLE_CUDA \
		$(CUDA_SOURCES) -o $@
