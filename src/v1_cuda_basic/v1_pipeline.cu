#include "v1_stage_common.cuh"
#include "gpu_versions.cuh"
#include "timer.h"

#include "version_1/v1_stage1_preprocess.h"
#include "version_1/v1_stage2_keypoints.h"
#include "version_1/v1_stage3_descriptor.h"
#include "version_1/v1_stage4_matching.h"
#include "version_1/v1_stage5_ransac.h"
#include "version_1/v1_stage6_warp_blend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace panorama {
    namespace {

        // All stages use the default stream for this sequential V1 baseline.
        const cudaStream_t pipeline_stream = nullptr;

        // Make cudaMalloc allocations release themselves when their owner leaves
        // scope, including when a stage throws an exception.
        struct DeviceDeleter {
            void operator()(void* pointer) const noexcept {
                cudaFree(pointer);
            }
        };

        template <typename T>
        using DeviceBuffer = std::unique_ptr<T, DeviceDeleter>;

        template <typename T>
        DeviceBuffer<T> allocate_device(std::size_t count, const char* operation) {
            // A flat or small image can legitimately have zero features.
            if (count == 0) {
                return {};
            }

            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                throw std::overflow_error(std::string(operation) + ": size overflow");
            }

            void* allocation = nullptr;
            v1_detail::check_cuda(cudaMalloc(&allocation, count * sizeof(T)), operation);
            return DeviceBuffer<T>(static_cast<T*>(allocation));
        }

        // These are the only outputs from Stages 1–3 that later stages need.
        // Grayscale and Harris workspace can be released after extraction.
        struct ImageFeatures {
            DeviceBuffer<std::uint8_t> rgb;
            DeviceBuffer<Keypoint> keypoints;
            DeviceBuffer<std::uint32_t> descriptors;
            std::size_t count = 0;
        };

        // A kernel launch can return while the GPU is still working. Wait before
        // reading the wall clock so each stage is charged for its own work.
        void finish_stage(double& elapsed_ms, const CpuTimer& timer,
                        const char* operation) {
            v1_detail::check_cuda(cudaStreamSynchronize(pipeline_stream), operation);
            elapsed_ms += timer.elapsed_ms();
        }

        ImageFeatures extract_features(const ImageRGB& input, StageTimings& timings) {
            ImageFeatures features;
            CpuTimer timer;

            // ----- Stage 1: upload RGB and produce smoothed grayscale -----
            // This validates the dimensions, byte count, and allocation sizes.
            const std::size_t pixels = v1_stage1_pixel_count(input);

            features.rgb = allocate_device<std::uint8_t>(
                input.pixels.size(), "V1 allocate RGB image");
            auto smoothed = allocate_device<float>(pixels, "V1 allocate smoothed image");

            v1_detail::check_cuda(
                cudaMemcpyAsync(features.rgb.get(), input.pixels.data(),
                                input.pixels.size(), cudaMemcpyHostToDevice,
                                pipeline_stream),
                "V1 upload RGB image");

            {
                // Stage 1 uses this plane for the horizontal blur. After the
                // vertical pass finishes, Stage 2 can reuse it as Harris scratch.
                auto scratch = allocate_device<float>(pixels, "V1 allocate scratch image");

                v1_launch_preprocess(features.rgb.get(), smoothed.get(), scratch.get(),
                                    input.width, input.height, pipeline_stream);

                finish_stage(timings.stage_ms[0], timer, "V1 finish Stage 1");

                // ----- Stage 2: detect and rank Harris keypoints -----
                timer.reset();

                constexpr int margin = v1_detail::kHarrisMargin;
                const int interior_width = std::max(0, input.width - 2 * margin);
                const int interior_height = std::max(0, input.height - 2 * margin);
                const std::size_t interior_pixels =
                    static_cast<std::size_t>(interior_width) * interior_height;

                if (interior_pixels > 0) {
                    auto xx = allocate_device<float>(pixels, "V1 allocate Harris xx");
                    auto yy = allocate_device<float>(pixels, "V1 allocate Harris yy");
                    auto xy = allocate_device<float>(pixels, "V1 allocate Harris xy");

                    // Stage 2 collects all surviving peaks before ranking them.
                    // Only its final keypoint output is capped at 2,000.
                    auto candidates = allocate_device<std::ptrdiff_t>(
                        interior_pixels, "V1 allocate Harris candidates");

                    const std::size_t keypoint_capacity = std::min(
                        interior_pixels,
                        static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints));

                    features.keypoints = allocate_device<Keypoint>(
                        keypoint_capacity, "V1 allocate keypoints");

                    features.count = v1_detect_keypoints(
                        smoothed.get(), input.width, input.height,
                        xx.get(), yy.get(), xy.get(), scratch.get(),
                        candidates.get(), features.keypoints.get(), pipeline_stream);
                }

                // With no eligible interior pixels, features.count remains zero,
                // matching v1_detect_keypoints' small-image behavior.
                finish_stage(timings.stage_ms[1], timer, "V1 finish Stage 2");
            }

            // ----- Stage 3: build one 256-bit descriptor per retained point -----
            timer.reset();

            features.descriptors = allocate_device<std::uint32_t>(
                features.count * kBriefWords, "V1 allocate BRIEF descriptors");

            // The existing launcher accepts zero keypoints and returns immediately.
            v1_launch_descriptors(smoothed.get(), input.width, input.height,
                                features.keypoints.get(), features.count,
                                features.descriptors.get(), pipeline_stream);

            finish_stage(timings.stage_ms[2], timer, "V1 finish Stage 3");

            // smoothed is released here. RGB, keypoints, and descriptors move
            // back to the caller through ImageFeatures.
            return features;
        }

    } 

    void v1_initialize_pipeline() {
        // Stage 3 reads the fixed BRIEF pattern from device constant memory.
        // Upload it once per selected GPU, outside the measured runs.
        v1_upload_brief_pattern(pipeline_stream);
        v1_detail::check_cuda(cudaStreamSynchronize(pipeline_stream),
                            "V1 initialize BRIEF pattern");
    }

    V0Result v1_run_pipeline(const ImageRGB& image_a, const ImageRGB& image_b) {
        CpuTimer total_timer;
        V0Result result{};

        {
            // Stage timings 1–3 accumulate the work on BOTH input images.
            auto a = extract_features(image_a, result.timings);
            auto b = extract_features(image_b, result.timings);

            result.keypoints_a = a.count;
            result.keypoints_b = b.count;

            // ----- Stage 4: match A descriptors against B descriptors -----
            CpuTimer timer;

            // Each A descriptor can produce at most one accepted match.
            auto matches = allocate_device<Match>(a.count, "V1 allocate matches");

            result.match_count = v1_match_descriptors(
                a.descriptors.get(), a.count,
                b.descriptors.get(), b.count,
                matches.get(), pipeline_stream);

            finish_stage(result.timings.stage_ms[3], timer, "V1 finish Stage 4");

            if (result.match_count < 4) {
                throw std::runtime_error(
                    "V1: homography estimation requires at least four matches; found " +
                    std::to_string(result.match_count) + ".");
            }

            // The remaining stages use the match indices and keypoint positions.
            a.descriptors.reset();
            b.descriptors.reset();

            // ----- Stage 5: estimate the homography mapping B into A -----
            timer.reset();

            result.homography = v1_estimate_homography(
                a.keypoints.get(), a.count,
                b.keypoints.get(), b.count,
                matches.get(), result.match_count, pipeline_stream);

            finish_stage(result.timings.stage_ms[4], timer, "V1 finish Stage 5");

            if (!result.homography.valid) {
                throw std::runtime_error(
                    "V1: homography estimation failed. Keypoints A=" +
                    std::to_string(a.count) + ", keypoints B=" +
                    std::to_string(b.count) + ", accepted matches=" +
                    std::to_string(result.match_count) + ".");
            }

            // Release feature data before Stage 6 allocates the panorama.
            matches.reset();
            a.keypoints.reset();
            b.keypoints.reset();

            // ----- Stage 6: warp and blend the ORIGINAL color images -----
            timer.reset();

            result.panorama = v1_stitch(
                a.rgb.get(), image_a.width, image_a.height,
                b.rgb.get(), image_b.width, image_b.height,
                result.homography, pipeline_stream);

            // v1_stitch already checks the stream and downloads the host image.
            result.timings.stage_ms[5] = timer.elapsed_ms();
        }

        // Match V0's timing boundary: intermediate buffers are released
        // before the total pipeline time is recorded.
        result.timings.total_ms = total_timer.elapsed_ms();
        return result;
    }

} 