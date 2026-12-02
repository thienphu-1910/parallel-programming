#include "version_1/v1_stage2_keypoints.h"
#include "v1_stage_common.cuh"

#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
    namespace {
        using PixelOffset = std::ptrdiff_t;

        constexpr float kHarrisK = 0.04f;
        constexpr float kRelativeThreshold = 0.01f;

        v1_detail::GaussianTaps make_harris_taps() {
            constexpr double sigma = 1.5;
            static_assert(kGaussianRadius == 2, "Harris expects a five-tap window");

            v1_detail::GaussianTaps taps{};
            double total = 0.0;

            // Preserve V0's rounding order. It sums the original double weights,
            // stores each weight as float, then divides the stored floats by total.
            for (int offset = -kGaussianRadius; offset <= kGaussianRadius; ++offset) {
                const double d = static_cast<double>(offset);
                const double weight = std::exp(-(d * d) / (2.0 * sigma * sigma));
                taps.values[offset + kGaussianRadius] = static_cast<float>(weight);
                total += weight;
            }
            for (float& tap : taps.values) {
                tap = static_cast<float>(tap / total);
            }

            return taps;
        }

        struct ComputeTensor {
            const float* grey;
            float* xx;
            float* yy;
            float* xy;
            unsigned width;
            unsigned height;

            __device__ void operator()(PixelOffset i) const {
                const unsigned x = static_cast<unsigned>(i % width);
                const unsigned y = static_cast<unsigned>(i / width);

                const unsigned left   = v1_detail::clamped_coordinate(x, -1, width);
                const unsigned right  = v1_detail::clamped_coordinate(x,  1, width);
                const unsigned top    = v1_detail::clamped_coordinate(y, -1, height);
                const unsigned bottom = v1_detail::clamped_coordinate(y,  1, height);

                // The Sobel center coefficient is zero in both directions.
                const float tl = grey[v1_detail::pixel_index(left,  top,    width)];
                const float tc = grey[v1_detail::pixel_index(x,     top,    width)];
                const float tr = grey[v1_detail::pixel_index(right, top,    width)];
                const float ml = grey[v1_detail::pixel_index(left,  y,      width)];
                const float mr = grey[v1_detail::pixel_index(right, y,      width)];
                const float bl = grey[v1_detail::pixel_index(left,  bottom, width)];
                const float bc = grey[v1_detail::pixel_index(x,     bottom, width)];
                const float br = grey[v1_detail::pixel_index(right, bottom, width)];

                const float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
                const float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);

                // A symmetric 2×2 structure tensor has three independent entries.
                xx[i] = gx * gx;
                yy[i] = gy * gy;
                xy[i] = gx * gy;
            }
        };

        struct ComputeResponse {
            const float* xx;
            const float* yy;
            const float* xy;
            float* response;

            __device__ void operator()(PixelOffset i) const {
                const float det = xx[i] * yy[i] - xy[i] * xy[i];
                const float trace = xx[i] + yy[i];
                response[i] = det - kHarrisK * trace * trace;
            }
        };

        struct InteriorPixel {
            int width;
            int interior_width;

            __host__ __device__ PixelOffset operator()(PixelOffset j) const {
                // Map an interior-only index back into the full image. Neighboring
                // rows in the response buffer are still separated by the full width.
                const PixelOffset y = j / interior_width + v1_detail::kHarrisMargin;
                const PixelOffset x = j % interior_width + v1_detail::kHarrisMargin;
                return y * width + x;
            }
        };

        struct ReadResponse {
            const float* response;

            __host__ __device__ float operator()(PixelOffset i) const {
                return response[i];
            }
        };

        struct IsHarrisPeak {
            const float* response;
            int width;
            float threshold;

            __host__ __device__ bool operator()(PixelOffset i) const {
                const float center = response[i];
                if (center <= 0.0f || center <= threshold) {
                    return false;
                }

                // The margin guarantees that all nine positions are in bounds.
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const PixelOffset j = i + static_cast<PixelOffset>(dy) * width + dx;
                        const float neighbor = response[j];

                        // For equal responses, the earlier row-major neighbor wins.
                        if (neighbor > center || (neighbor == center && j < i)) {
                            return false;
                        }
                    }
                }
                return true;
            }
        };

        struct StrongerFirst {
            const float* response;

            __host__ __device__ bool operator()(PixelOffset a, PixelOffset b) const {
                if (response[a] != response[b]) {
                    return response[a] > response[b];
                }
                return a < b;  // Break score ties by y, then x.
            }
        };

        struct MakeKeypoint {
            const float* response;
            int width;

            __host__ __device__ Keypoint operator()(PixelOffset i) const {
                return Keypoint{
                    static_cast<float>(i % width),
                    static_cast<float>(i / width),
                    response[i]
                };
            }
        };
    }  

    std::size_t v1_detect_keypoints(const float* smoothed, int width, int height,
                                    float* xx, float* yy, float* xy, float* scratch,
                                    std::ptrdiff_t* candidates, Keypoint* output,
                                    cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("V1 Stage 2: dimensions must be positive");
        }

        constexpr int margin = v1_detail::kHarrisMargin;
        if (width <= 2 * margin || height <= 2 * margin) {
            return 0;  // No pixel has the required border on all four sides.
        }
        if (!smoothed || !xx || !yy || !xy || !scratch || !candidates || !output) {
            throw std::invalid_argument("V1 Stage 2: missing device buffer");
        }

        const auto w = static_cast<unsigned>(width);
        const auto h = static_cast<unsigned>(height);
        const PixelOffset pixel_count = static_cast<PixelOffset>(width) * height;
        const int interior_width = width - 2 * margin;
        const int interior_height = height - 2 * margin;
        const PixelOffset interior_count = static_cast<PixelOffset>(interior_width) * interior_height;

        // Thrust and the explicit CUDA kernels must use the same stream.
        const auto policy = thrust::cuda::par.on(stream);
        const auto first = thrust::make_counting_iterator<PixelOffset>(0);

        thrust::for_each_n(policy, first, pixel_count, ComputeTensor{smoothed, xx, yy, xy, w, h});

        const dim3 block(v1_detail::kBlockSide, v1_detail::kBlockSide);
        const dim3 grid = v1_detail::image_grid(w, h);
        static const v1_detail::GaussianTaps taps = make_harris_taps();

        // Each tensor component uses the same scratch plane. Stream ordering
        // finishes its vertical pass before the next component reuses scratch.
        const auto smooth_product = [&](float* plane) {
            v1_detail::gaussian_pass<true><<<grid, block, 0, stream>>>(plane, scratch, w, h, taps);
            v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 2 horizontal tensor blur");

            v1_detail::gaussian_pass<false><<<grid, block, 0, stream>>>(scratch, plane, w, h, taps);
            v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 2 vertical tensor blur");
        };

        smooth_product(xx);
        smooth_product(yy);
        smooth_product(xy);

        // After the last blur, scratch can hold the Harris response map.
        float* response = scratch;
        thrust::for_each_n(policy, first, pixel_count, ComputeResponse{xx, yy, xy, response});

        const auto interior = thrust::make_transform_iterator(first, InteriorPixel{width, interior_width});
        const auto interior_end = interior + interior_count;

        // Only eligible interior pixels contribute to the relative threshold.
        const float maximum = thrust::transform_reduce(
            policy, interior, interior_end, ReadResponse{response},
            0.0f, thrust::maximum<float>{});
        if (maximum <= 0.0f) {
            return 0;
        }

        const float threshold = kRelativeThreshold * maximum;
        const auto end = thrust::copy_if(
            policy, interior, interior_end, candidates,
            IsHarrisPeak{response, width, threshold});

        const PixelOffset survivors = end - candidates;
        if (survivors == 0) {
            return 0;
        }

        // Sort every surviving peak before truncating. A strong corner can
        // occur near the end of the image.
        thrust::sort(policy, candidates, end, StrongerFirst{response});

        const PixelOffset kept = std::min(survivors, v1_detail::kHarrisMaxKeypoints);
        thrust::transform(policy, candidates, candidates + kept, output,
                        MakeKeypoint{response, width});

        return static_cast<std::size_t>(kept);
    }
} 