// The canvas, general pixel arithmetic and host output lifecycle match V1.
// Only the tile classification and the two shortcuts change the render path.
// The optional standalone benchmark links the original stages 1–5 and runs the complete pipeline.
#include "optimisation/v2_stage6_warp_blend.h"
#include "v2_stage6_internal.cuh"
#include "../v1_cuda_basic/v1_stage_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace panorama {
    namespace {
        constexpr int kMaxCanvasSide = 16384;
        constexpr long long kMaxCanvasPixels = 100000000LL;
        constexpr double kPixelTolerance = 1e-7;
        constexpr double kMinProjectDenominator = 1e-12;

        static_assert(kMaxCanvasSide <= v1_detail::kBlockSide * v1_detail::kMaxGridRows,
                      "V2 Stage 6 must launch enough threads for every canvas row");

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
            if (!finite_coordinate(w) || ::fabs(w) < kMinProjectDenominator) {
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
                if (!std::isfinite(w) || std::fabs(w) < kMinProjectDenominator) {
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

        enum class TileKind { General, Empty, OnlyA };

        struct TileRect {
            int left, top, right, bottom;  // Inclusive pixel centres in A's frame.
        };

        struct Range {
            double lo, hi;
        };

        __device__ Range row_range(const double* row, const TileRect& rect) {
            // The sign of each affine coefficient chooses the extremal endpoint.
            const int xmin = row[0] >= 0.0 ? rect.left : rect.right;
            const int xmax = row[0] >= 0.0 ? rect.right : rect.left;
            const int ymin = row[1] >= 0.0 ? rect.top : rect.bottom;
            const int ymax = row[1] >= 0.0 ? rect.bottom : rect.top;
            return {transform_coordinate(row, xmin, ymin),
                    transform_coordinate(row, xmax, ymax)};
        }

        __device__ bool axis_misses_b(Range numerator, bool negative_w,
                                      double largest_abs_w, int size) {
            if (!finite_coordinate(numerator.lo) || !finite_coordinate(numerator.hi)) {
                return false;
            }
            if (negative_w) {
                numerator = Range{-numerator.hi, -numerator.lo};
            }
            // W now has positive sign. Dividing the endpoint nearest zero by
            // the largest denominator bounds the nearest possible coordinate.
            if (numerator.hi < 0.0) {
                return numerator.hi / largest_abs_w < -kPixelTolerance;
            }
            return numerator.lo > 0.0 &&
                   numerator.lo / largest_abs_w > (size - 1) + kPixelTolerance;
        }

        __device__ TileKind classify_tile(RgbView a, RgbView b,
                                          const CanvasGeometry& canvas, const TileRect& rect) {
            const bool inside_a = rect.left >= 0 && rect.top >= 0 &&
                                  rect.right < a.width && rect.bottom < a.height;
            const bool outside_a = rect.right < 0 || rect.bottom < 0 ||
                                   rect.left >= a.width || rect.top >= a.height;
            if (!inside_a && !outside_a) {
                return TileKind::General;
            }

            const double* h = canvas.inverse.h;
            const Range w = row_range(h + 6, rect);
            const bool negative_w = w.hi <= -kMinProjectDenominator;
            if (!finite_coordinate(w.lo) || !finite_coordinate(w.hi) ||
                (!negative_w && w.lo < kMinProjectDenominator)) {
                return TileKind::General;
            }
            const double largest_abs_w = negative_w ? -w.lo : w.hi;
            const bool outside_b =
                axis_misses_b(row_range(h, rect), negative_w, largest_abs_w, b.width) ||
                axis_misses_b(row_range(h + 3, rect), negative_w, largest_abs_w, b.height);

            if (!outside_b) {
                return TileKind::General;
            }
            return inside_a ? TileKind::OnlyA : TileKind::Empty;
        }

        __device__ void render_general_pixel(RgbView a, RgbView b, const CanvasGeometry& canvas,
                                             unsigned cx, unsigned cy, std::uint8_t* output) {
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

        __global__ void warp_blend_tiles(RgbView a, RgbView b, CanvasGeometry canvas,
                                         std::uint8_t* output) {
            __shared__ TileKind kind;
            const int left = static_cast<int>(blockIdx.x * blockDim.x);
            const int top = static_cast<int>(blockIdx.y * blockDim.y);

            if (threadIdx.x == 0 && threadIdx.y == 0) {
                const int right = min(left + static_cast<int>(blockDim.x), canvas.width) - 1;
                const int bottom = min(top + static_cast<int>(blockDim.y), canvas.height) - 1;
                kind = classify_tile(a, b, canvas,
                                     {left + canvas.origin_x, top + canvas.origin_y,
                                      right + canvas.origin_x, bottom + canvas.origin_y});
            }
            // Partial blocks still require every thread to reach this barrier.
            __syncthreads();

            const unsigned cx = left + threadIdx.x;
            const unsigned cy = top + threadIdx.y;
            if (cx >= static_cast<unsigned>(canvas.width) ||
                cy >= static_cast<unsigned>(canvas.height)) {
                return;
            }
            if (kind == TileKind::General) {
                render_general_pixel(a, b, canvas, cx, cy, output);
                return;
            }

            auto* dst = output + 3 * v1_detail::pixel_index(cx, cy, canvas.width);
            if (kind == TileKind::Empty) {
                dst[0] = dst[1] = dst[2] = 0;
                return;
            }

            // Integer A coordinates give an exact RGB sample. With A as the
            // sole contributor its positive feather weight cancels out.
            const int ax = static_cast<int>(cx) + canvas.origin_x;
            const int ay = static_cast<int>(cy) + canvas.origin_y;
            const auto* src = a.pixels + 3 * v1_detail::pixel_index(ax, ay, a.width);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }

    namespace v2_detail {

    void stitch_to_host(const std::uint8_t* rgb_a, int width_a, int height_a,
                        const std::uint8_t* rgb_b, int width_b, int height_b,
                        const Homography& homography,
                        PrepareHostOutput prepare_output, void* output_context,
                        cudaStream_t stream, const char* operation_prefix) {
        const std::string prefix = operation_prefix != nullptr
            ? operation_prefix
            : "Stage 6";

        if (width_a <= 0 || height_a <= 0 || width_b <= 0 || height_b <= 0) {
            throw std::invalid_argument(
                prefix + ": image dimensions must be positive");
        }
        if (!rgb_a || !rgb_b) {
            throw std::invalid_argument(prefix + ": missing RGB device buffer");
        }
        if (prepare_output == nullptr) {
            throw std::invalid_argument(prefix + ": missing host output preparer");
        }

        const RgbView a{rgb_a, width_a, height_a};
        const RgbView b{rgb_b, width_b, height_b};
        const CanvasGeometry geometry = plan_canvas(a, b, homography);
        const std::size_t bytes = 3 * static_cast<std::size_t>(geometry.width) * geometry.height;

        std::uint8_t* const host_output = prepare_output(
            output_context, geometry.width, geometry.height, bytes, stream);
        if (host_output == nullptr) {
            throw std::runtime_error(prefix + ": host output preparer returned null");
        }

        void* allocation = nullptr;
        const std::string allocate_operation = prefix + " allocate canvas";
        v1_detail::check_cuda(
            cudaMalloc(&allocation, bytes), allocate_operation.c_str());
        const std::unique_ptr<void, decltype(&cudaFree)> device_output(allocation, cudaFree);

        const dim3 block(v1_detail::kBlockSide, v1_detail::kBlockSide);
        const dim3 grid = v1_detail::image_grid(geometry.width, geometry.height);
        warp_blend_tiles<<<grid, block, 0, stream>>>(
            a, b, geometry, static_cast<std::uint8_t*>(device_output.get()));
        const std::string render_operation = prefix + " warp and blend";
        v1_detail::check_cuda(cudaGetLastError(), render_operation.c_str());

        const std::string download_operation = prefix + " download canvas";
        v1_detail::check_cuda(
            cudaMemcpyAsync(host_output, device_output.get(), bytes,
                            cudaMemcpyDeviceToHost, stream),
            download_operation.c_str());

        const std::string finish_operation = prefix + " finish canvas";
        v1_detail::check_cuda(
            cudaStreamSynchronize(stream), finish_operation.c_str());
    }

    }  // namespace v2_detail

    // Inputs are the original packed RGB device buffers, each holding
    // 3 * width * height bytes. The host homography maps B to A. This call
    // returns the host panorama after the queued warp and download finish.
    ImageRGB v2_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
                       const std::uint8_t* rgb_b, int width_b, int height_b,
                       const Homography& homography, cudaStream_t stream) {
        ImageRGB output;
        const auto prepare_pageable = [](
            void* context, int width, int height, std::size_t byte_count,
            cudaStream_t) -> std::uint8_t* {
                auto& image = *static_cast<ImageRGB*>(context);
                image.width = width;
                image.height = height;
                image.pixels.resize(byte_count);
                return image.pixels.data();
            };

        v2_detail::stitch_to_host(
            rgb_a, width_a, height_a, rgb_b, width_b, height_b, homography,
            prepare_pageable, &output, stream, "V2 Stage 6");
        return output;
    }
}

#ifdef PANORAMA_V2_STANDALONE
#include "gpu_versions.cuh"
#include "image_io.h"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <utility>

namespace panorama {
    // Compile v1_pipeline.cu as a separate object with v1_run_pipeline and
    // v1_stitch renamed to these V2 symbols. The original pipeline supplies
    // stage boundaries, transfers and cleanup for a like-for-like benchmark.
    V0Result v2_run_pipeline(const ImageRGB&, const ImageRGB&);
}

int main(int argc, char** argv) {
    constexpr const char* usage =
        "Usage: stitch_v2 <left> <right> <output.png> --version 2 [--runs N]";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }

    try {
        if ((argc != 6 && argc != 8) ||
            std::string_view(argv[4]) != "--version" || std::string_view(argv[5]) != "2") {
            throw std::invalid_argument(usage);
        }
        int runs = 5;
        if (argc == 8) {
            const std::string_view arg(argv[7]);
            const char* end = arg.data() + arg.size();
            const auto parsed = std::from_chars(arg.data(), end, runs);
            if (std::string_view(argv[6]) != "--runs" || parsed.ec != std::errc{} ||
                parsed.ptr != end || runs <= 0) {
                throw std::invalid_argument(usage);
            }
        }
        const auto a = panorama::load_rgb_image(argv[1]);
        const auto b = panorama::load_rgb_image(argv[2]);
        panorama::v1_initialize_pipeline();
        (void)panorama::v2_run_pipeline(a, b);  // Untimed warm-up, as in V1.

        panorama::StageTimings sums{};
        panorama::V0Result last;
        double minimum = std::numeric_limits<double>::infinity();
        for (int run = 0; run < runs; ++run) {
            auto result = panorama::v2_run_pipeline(a, b);
            for (std::size_t i = 0; i < sums.stage_ms.size(); ++i) {
                sums.stage_ms[i] += result.timings.stage_ms[i];
            }
            sums.total_ms += result.timings.total_ms;
            minimum = std::min(minimum, result.timings.total_ms);
            if (run == runs - 1) {
                last = std::move(result);
            }
        }
        panorama::save_rgb_png(argv[3], last.panorama);
        constexpr const char* names[] = {
            "Preprocessing", "Keypoint detection", "Descriptor extraction",
            "Matching", "Homography estimation", "Warping and blending"
        };
        std::cout << "Version: V2, tile-classified CUDA renderer\n"
                  << "Image A: " << a.width << " x " << a.height << '\n'
                  << "Image B: " << b.width << " x " << b.height << '\n'
                  << "Timed runs: " << runs << '\n' << std::fixed << std::setprecision(3);
        for (std::size_t i = 0; i < sums.stage_ms.size(); ++i) {
            std::cout << "Stage " << i + 1 << " (" << names[i] << "): "
                      << sums.stage_ms[i] / runs << " ms average\n";
        }
        std::cout << "Pipeline total: " << sums.total_ms / runs << " ms average\n"
                  << "Pipeline minimum: " << minimum << " ms\n"
                  << "Keypoints A: " << last.keypoints_a << '\n'
                  << "Keypoints B: " << last.keypoints_b << '\n'
                  << "Matches: " << last.match_count << '\n'
                  << "Inliers: " << last.homography.inlier_count << '\n'
                  << "Panorama: " << last.panorama.width << " x " << last.panorama.height
                  << "\nSaved: " << argv[3] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
#endif
