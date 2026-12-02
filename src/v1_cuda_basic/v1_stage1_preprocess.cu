#include "version_1/v1_stage1_preprocess.h"
#include "v1_stage_common.cuh"

#include <limits>
#include <stdexcept>

namespace panorama {
    namespace {
        __global__ void rgb_to_grey(const std::uint8_t* rgb, float* grey, unsigned width, unsigned height){
            const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
            if (x >= width){
                return;
            }

            const unsigned first_y = blockIdx.y * blockDim.y + threadIdx.y;
            const unsigned row_stride = gridDim.y * blockDim.y;

            
            for (unsigned y = first_y; y < height; y += row_stride) {
                const std::size_t i = v1_detail::pixel_index(x, y, width);
                const std::size_t base = 3 * i;

                // RGB is interleaved. Keep the result on V0's 0–255 float scale.
                const float r = static_cast<float>(rgb[base]);
                const float g = static_cast<float>(rgb[base + 1]);
                const float b = static_cast<float>(rgb[base + 2]);

                grey[i] = 0.299f * r + 0.587f * g + 0.114f * b;
            }
        }
    }

    std::size_t v1_stage1_pixel_count(const ImageRGB& input){
        if (input.width <= 0 || input.height <= 0) {
            throw std::invalid_argument("V1 Stage 1: dimensions must be positive");
    }

        const auto width = static_cast<std::size_t>(input.width);
        const auto height = static_cast<std::size_t>(input.height);
        const auto limit = std::numeric_limits<std::size_t>::max();

        // Check each multiplication before using it to size a buffer.
        if (width > limit / height) {
            throw std::overflow_error("V1 Stage 1: pixel count overflows");
        }

        const std::size_t count = width * height;
        if (count > limit / 3 || count > limit / sizeof(float)) {
            throw std::overflow_error("V1 Stage 1: buffer size overflows");
        }
        if (input.pixels.size() != 3 * count) {
            throw std::invalid_argument("V1 Stage 1: expected three RGB bytes per pixel");
        }

        return count;
    }

    void v1_launch_preprocess(const std::uint8_t* rgb, float* smoothed, float* horizontal, int width, int height, cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("V1 Stage 1: dimensions must be positive");
        }
        if (!rgb || !smoothed || !horizontal || smoothed == horizontal) {
            throw std::invalid_argument("V1 Stage 1: invalid device buffers");
        }

        const auto w = static_cast<unsigned>(width);
        const auto h = static_cast<unsigned>(height);
        const dim3 block(v1_detail::kBlockSide, v1_detail::kBlockSide);
        const dim3 grid = v1_detail::image_grid(w, h);

        v1_detail::GaussianTaps taps{};
        for (std::size_t i = 0; i < kGaussianWeights.size(); ++i) {
            taps.values[i] = kGaussianWeights[i];
        }

        rgb_to_grey<<<grid, block, 0, stream>>>(rgb, smoothed, w, h);
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 1 RGB to greyscale");

        // Each blur reads neighboring pixels. A separate destination prevents
        // a thread from replacing a value that another thread still needs.
        v1_detail::gaussian_pass<true><<<grid, block, 0, stream>>>(
            smoothed, horizontal, w, h, taps);
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 1 horizontal blur");

        // The horizontal pass has finished reading smoothed before this
        // same-stream launch writes the final image back into that allocation.
        v1_detail::gaussian_pass<false><<<grid, block, 0, stream>>>(
            horizontal, smoothed, w, h, taps);
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 1 vertical blur");
    }
}