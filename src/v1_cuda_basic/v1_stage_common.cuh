#ifndef V1_STAGE_COMMON_CUH
#define V1_STAGE_COMMON_CUH

#include <cuda_runtime.h>

#include "deterministic_tables.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace panorama::v1_detail {
    // Stage 2 guarantees this border and output limit. Stage 3 relies on both.
    inline constexpr int kHarrisMargin = 32;
    inline constexpr std::ptrdiff_t kHarrisMaxKeypoints = 2000;

    inline constexpr unsigned kBlockSide = 16;
    inline constexpr unsigned kMaxGridRows = 65535;

    static_assert(kGaussianWeights.size() == 2 * kGaussianRadius + 1);

    // Passing the coefficients by value lets both stages use the same kernel.
    // Stage 1 supplies its image-blur weights; Stage 2 supplies its Harris weights.
    struct GaussianTaps {
        float values[2 * kGaussianRadius + 1];
    };

    inline dim3 image_grid(unsigned width, unsigned height) {
        // The callers verify that width and height are positive.
        const unsigned cols = 1 + (width - 1) / kBlockSide;
        const unsigned rows = 1 + (height - 1) / kBlockSide;
        return dim3(cols, rows < kMaxGridRows ? rows : kMaxGridRows);
    }

    __device__ inline std::size_t pixel_index(unsigned x, unsigned y,
                                            unsigned width) {
        // Widen before multiplying to keep the row offset in size_t.
        return static_cast<std::size_t>(y) * width + x;
    }

    __device__ inline unsigned clamped_coordinate(unsigned coordinate,
                                                int offset,
                                                unsigned extent) {
        // At x = 0, an offset of -1 must remain negative until we clamp it.
        const long long shifted = static_cast<long long>(coordinate) + offset;
        const long long last = static_cast<long long>(extent) - 1;

        if (shifted < 0) {
            return 0;
        }
        return static_cast<unsigned>(shifted > last ? last : shifted);
    }

    inline void check_cuda(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(
                std::string(operation) + ": " + cudaGetErrorString(status));
        }
    }

    // Each .cu that uses this template gets its own private kernel instantiation.
    template <bool Horizontal>
    static __global__ void gaussian_pass(const float* input, float* output,
                                        unsigned width, unsigned height,
                                        GaussianTaps taps) {
        const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
        if (x >= width) {
            return;
        }

        const unsigned first_y = blockIdx.y * blockDim.y + threadIdx.y;
        const unsigned row_stride = gridDim.y * blockDim.y;

        // The stride also covers images taller than the capped grid.
        for (unsigned y = first_y; y < height; y += row_stride) {
            float sum = 0.0f;

            for (int d = -kGaussianRadius; d <= kGaussianRadius; ++d) {
                const unsigned sx = Horizontal ? clamped_coordinate(x, d, width) : x;
                const unsigned sy = Horizontal ? y : clamped_coordinate(y, d, height);

                // Clamping replicates the nearest edge pixel, matching V0.
                sum += taps.values[d + kGaussianRadius]
                    * input[pixel_index(sx, sy, width)];
            }

            output[pixel_index(x, y, width)] = sum;
        }
    }
} 

#endif // V1_STAGE_COMMON_CUH