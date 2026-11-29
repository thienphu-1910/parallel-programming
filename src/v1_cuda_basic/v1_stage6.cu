// CUDA adaptation by Codex. Based on src/v0_sequential/v0_stage6_warp_blend.cpp
// by THoangHa.

#include "v0_sequential.h"
#include "v1_stage_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace panorama {
    namespace {
        constexpr int kMaxCanvasSide = 16384;
        constexpr long long kMaxCanvasPixels = 100000000LL;
        constexpr double kPixelTolerance = 1e-7;

        static_assert(kMaxCanvasSide <= v1_detail::kBlockSide * v1_detail::kMaxGridRows,
                      "V1 Stage 6 must launch enough threads for every canvas row");

        struct Matrix {
            double h[9];
        };

        struct RgbView {
            const std::uint8_t* pixels;
            int width;
            int height;
        };

        struct CanvasGeometry {
            int origin_x;
            int origin_y;
            int width;
            int height;
            Matrix inverse;
        };

        // Preserve the separate multiply and add used by V0 at sampling and
        // rounding boundaries, even when CUDA enables FMA contraction.
        __host__ __device__ double add_product(double sum, double a, double b) {
#ifdef __CUDA_ARCH__
            return __dadd_rn(sum, __dmul_rn(a, b));
#else
            return sum + a * b;
#endif
        }

        __device__ float add_product(float sum, float a, float b) {
            return __fadd_rn(sum, __fmul_rn(a, b));
        }

        __host__ __device__ bool finite_coordinate(double value) {
#ifdef __CUDA_ARCH__
            return ::isfinite(value);
#else
            return std::isfinite(value);
#endif
        }

        __host__ __device__ double transform_coordinate(const double* row, double x,
                                                        double y) {
            return add_product(row[0] * x, row[1], y) + row[2];
        }

        __host__ __device__ bool project(const Matrix& matrix, double x, double y,
                                         double& ox, double& oy) {
            const double w = transform_coordinate(matrix.h + 6, x, y);
            if (!finite_coordinate(w) || ::fabs(w) < 1e-12) {
                return false;
            }

            ox = transform_coordinate(matrix.h, x, y) / w;
            oy = transform_coordinate(matrix.h + 3, x, y) / w;
            return finite_coordinate(ox) && finite_coordinate(oy);
        }

        bool invert(const Matrix& matrix, Matrix& inverse) {
            const double* m = matrix.h;
            const double a = m[0], b = m[1], c = m[2];
            const double d = m[3], e = m[4], f = m[5];
            const double g = m[6], h = m[7], i = m[8];

            const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
            if (std::fabs(det) < 1e-12) {
                return false;
            }

            const double inv = 1.0 / det;
            inverse = Matrix{{(e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv,
                              (f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv,
                              (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv}};
            return true;
        }

        double snap_near_integer(double value) {
            const double rounded = std::round(value);
            return std::fabs(value - rounded) <= kPixelTolerance ? rounded : value;
        }

        CanvasGeometry plan_canvas(RgbView a, RgbView b, const Homography& homography) {
            if (!homography.valid) {
                throw std::invalid_argument("Stage 6: homography is not valid.");
            }

            Matrix forward{};
            for (std::size_t i = 0; i < homography.h.size(); ++i) {
                forward.h[i] = homography.h[i];
                if (!std::isfinite(forward.h[i])) {
                    throw std::invalid_argument("Stage 6: nonfinite homography.");
                }
            }

            Matrix inverse{};
            if (!invert(forward, inverse)) {
                throw std::invalid_argument("Stage 6: homography is not invertible.");
            }
            for (double value : inverse.h) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Stage 6: nonfinite inverse homography.");
                }
            }

            const double last_x = static_cast<double>(b.width - 1);
            const double last_y = static_cast<double>(b.height - 1);
            const double corners[4][2] = {{0.0, 0.0}, {last_x, 0.0}, {0.0, last_y}, {last_x, last_y}};

            // The denominator is affine in x and y. Its sign at the four
            // corners establishes whether B's footprint crosses infinity.
            bool positive = false;
            bool negative = false;
            for (const auto& corner : corners) {
                const double w = transform_coordinate(forward.h + 6, corner[0], corner[1]);
                if (!std::isfinite(w) || std::fabs(w) < 1e-12) {
                    throw std::invalid_argument("Stage 6: projection is singular at an image corner.");
                }
                positive = positive || w > 0.0;
                negative = negative || w < 0.0;
            }
            if (positive && negative) {
                throw std::invalid_argument("Stage 6: projection crosses infinity inside image B.");
            }

            double min_x = 0.0;
            double min_y = 0.0;
            double max_x = static_cast<double>(a.width - 1);
            double max_y = static_cast<double>(a.height - 1);
            for (const auto& corner : corners) {
                double x = 0.0;
                double y = 0.0;
                if (!project(forward, corner[0], corner[1], x, y)) {
                    throw std::invalid_argument("Stage 6: invalid projected corner.");
                }

                x = snap_near_integer(x);
                y = snap_near_integer(y);
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }

            const double left = std::floor(min_x);
            const double top = std::floor(min_y);
            const double width = std::ceil(max_x) - left + 1.0;
            const double height = std::ceil(max_y) - top + 1.0;
            if (!std::isfinite(left) || !std::isfinite(top) ||
                !std::isfinite(width) || !std::isfinite(height) ||
                width < 1.0 || height < 1.0 ||
                width > kMaxCanvasSide || height > kMaxCanvasSide ||
                width * height > kMaxCanvasPixels) {
                throw std::overflow_error("Stage 6: panorama canvas is too large.");
            }

            // Including A's origin also bounds the negative canvas offset.
            return CanvasGeometry{static_cast<int>(left), static_cast<int>(top),
                                  static_cast<int>(width), static_cast<int>(height), inverse};
        }

        __device__ bool inside_sample_domain(RgbView image, double& x, double& y) {
            const double max_x = static_cast<double>(image.width - 1);
            const double max_y = static_cast<double>(image.height - 1);
            // project() already verified that x and y are finite.
            if (x < -kPixelTolerance || x > max_x + kPixelTolerance ||
                y < -kPixelTolerance || y > max_y + kPixelTolerance) {
                return false;
            }

            x = ::fmin(max_x, ::fmax(0.0, x));
            y = ::fmin(max_y, ::fmax(0.0, y));
            return true;
        }

        __device__ void accumulate_sample(RgbView image, double x, double y,
                                          float (&color)[3], float& total_weight) {
            // Accepted coordinates are nonnegative, so truncation is floor.
            const unsigned x0 = static_cast<unsigned>(x);
            const unsigned y0 = static_cast<unsigned>(y);
            const unsigned max_x = static_cast<unsigned>(image.width - 1);
            const unsigned max_y = static_cast<unsigned>(image.height - 1);
            const unsigned x1 = x0 < max_x ? x0 + 1 : x0;
            const unsigned y1 = y0 < max_y ? y0 + 1 : y0;

            const float fx = static_cast<float>(x - x0);
            const float fy = static_cast<float>(y - y0);
            const auto* top_left = image.pixels + 3 * v1_detail::pixel_index(x0, y0, image.width);
            const auto* top_right = image.pixels + 3 * v1_detail::pixel_index(x1, y0, image.width);
            const auto* bottom_left = image.pixels + 3 * v1_detail::pixel_index(x0, y1, image.width);
            const auto* bottom_right = image.pixels + 3 * v1_detail::pixel_index(x1, y1, image.width);

            const double dx = ::fmin(x + 1.0, image.width - x);
            const double dy = ::fmin(y + 1.0, image.height - y);
            const float weight = static_cast<float>(::fmin(dx, dy));

            #pragma unroll
            for (unsigned ch = 0; ch < 3; ++ch) {
                const float top = add_product(top_left[ch] * (1.0f - fx), top_right[ch], fx);
                const float bottom = add_product(bottom_left[ch] * (1.0f - fx), bottom_right[ch], fx);
                const float value = add_product(top * (1.0f - fy), bottom, fy);
                color[ch] = add_product(color[ch], weight, value);
            }
            total_weight += weight;
        }

        __device__ std::uint8_t to_byte(float value) {
            const float rounded = ::floorf(value + 0.5f);
            return static_cast<std::uint8_t>(::fminf(255.0f, ::fmaxf(0.0f, rounded)));
        }

        __global__ void warp_blend(RgbView a, RgbView b, CanvasGeometry canvas,
                                   std::uint8_t* output) {
            const unsigned cx = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned cy = blockIdx.y * blockDim.y + threadIdx.y;
            if (cx >= static_cast<unsigned>(canvas.width) ||
                cy >= static_cast<unsigned>(canvas.height)) {
                return;
            }

            const double ax = static_cast<int>(cx) + canvas.origin_x;
            const double ay = static_cast<int>(cy) + canvas.origin_y;
            float color[3]{};
            float total_weight = 0.0f;

            if (ax >= 0.0 && ax <= a.width - 1 && ay >= 0.0 && ay <= a.height - 1) {
                accumulate_sample(a, ax, ay, color, total_weight);
            }

            double bx = 0.0;
            double by = 0.0;
            if (project(canvas.inverse, ax, ay, bx, by) && inside_sample_domain(b, bx, by)) {
                accumulate_sample(b, bx, by, color, total_weight);
            }

            // Each thread writes all channels of its pixel, including black
            // pixels outside both images. No device prefill is needed.
            const std::size_t base = 3 * v1_detail::pixel_index(cx, cy, canvas.width);
            #pragma unroll
            for (unsigned ch = 0; ch < 3; ++ch) {
                output[base + ch] = total_weight > 0.0f
                    ? to_byte(__fdiv_rn(color[ch], total_weight))
                    : std::uint8_t{0};
            }
        }
    }

    // Inputs are the original packed RGB device buffers, each holding
    // 3 * width * height bytes. The host homography maps B to A. This call
    // returns the host panorama after the queued warp and download finish.
    ImageRGB v1_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
                       const std::uint8_t* rgb_b, int width_b, int height_b,
                       const Homography& homography, cudaStream_t stream) {
        if (width_a <= 0 || height_a <= 0 || width_b <= 0 || height_b <= 0) {
            throw std::invalid_argument("V1 Stage 6: image dimensions must be positive");
        }
        if (!rgb_a || !rgb_b) {
            throw std::invalid_argument("V1 Stage 6: missing RGB device buffer");
        }

        const RgbView a{rgb_a, width_a, height_a};
        const RgbView b{rgb_b, width_b, height_b};
        const CanvasGeometry geometry = plan_canvas(a, b, homography);
        const std::size_t bytes = 3 * static_cast<std::size_t>(geometry.width) * geometry.height;

        ImageRGB output;
        output.width = geometry.width;
        output.height = geometry.height;
        output.pixels.resize(bytes);

        void* allocation = nullptr;
        v1_detail::check_cuda(cudaMalloc(&allocation, bytes), "V1 Stage 6 allocate canvas");
        const std::unique_ptr<void, decltype(&cudaFree)> device_output(allocation, cudaFree);

        const dim3 block(v1_detail::kBlockSide, v1_detail::kBlockSide);
        const dim3 grid = v1_detail::image_grid(geometry.width, geometry.height);
        warp_blend<<<grid, block, 0, stream>>>(
            a, b, geometry, static_cast<std::uint8_t*>(device_output.get()));
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 6 warp and blend");
        v1_detail::check_cuda(cudaMemcpyAsync(output.pixels.data(), device_output.get(), bytes,
                                             cudaMemcpyDeviceToHost, stream),
                              "V1 Stage 6 download canvas");
        v1_detail::check_cuda(cudaStreamSynchronize(stream), "V1 Stage 6 finish canvas");
        return output;
    }
}
