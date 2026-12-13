#include "../v1_cuda_basic/v1_stage_common.cuh"
#include "gpu_versions.cuh"
#include "optimisation/v3_stage6_warp_blend.h"
#include "timer.h"

#include "version_1/v1_stage1_preprocess.h"
#include "version_1/v1_stage2_keypoints.h"
#include "version_1/v1_stage3_descriptor.h"
#include "version_1/v1_stage4_matching.h"
#include "version_1/v1_stage5_ransac.h"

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

// Keep V3's stages 1-5 and stream behavior identical to V2. The only pipeline
// change is the reusable registered destination used by Stage 6.
const cudaStream_t pipeline_stream = nullptr;

struct DeviceDeleter {
    void operator()(void* pointer) const noexcept {
        cudaFree(pointer);
    }
};

template <typename T>
using DeviceBuffer = std::unique_ptr<T, DeviceDeleter>;

template <typename T>
DeviceBuffer<T> allocate_device(std::size_t count, const char* operation) {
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

struct ImageFeatures {
    DeviceBuffer<std::uint8_t> rgb;
    DeviceBuffer<Keypoint> keypoints;
    DeviceBuffer<std::uint32_t> descriptors;
    std::size_t count = 0;
};

ImageFeatures extract_features(const ImageRGB& input, StageTimings& timings,
                               v1_detail::CudaStageTimer& timer) {
    ImageFeatures features;
    const std::size_t pixels = v1_stage1_pixel_count(input);

    features.rgb = allocate_device<std::uint8_t>(
        input.pixels.size(), "V3 allocate RGB image");
    auto smoothed = allocate_device<float>(pixels, "V3 allocate smoothed image");

    {
        auto scratch = allocate_device<float>(pixels, "V3 allocate scratch image");

        timer.start();
        v1_detail::check_cuda(
            cudaMemcpyAsync(features.rgb.get(), input.pixels.data(),
                            input.pixels.size(), cudaMemcpyHostToDevice,
                            pipeline_stream),
            "V3 upload RGB image");

        v1_launch_preprocess(features.rgb.get(), smoothed.get(), scratch.get(),
                             input.width, input.height, pipeline_stream);

        timings.stage_ms[0] += timer.stop_ms("V3 finish Stage 1");

        constexpr int margin = v1_detail::kHarrisMargin;
        const int interior_width = std::max(0, input.width - 2 * margin);
        const int interior_height = std::max(0, input.height - 2 * margin);
        const std::size_t interior_pixels =
            static_cast<std::size_t>(interior_width) * interior_height;

        if (interior_pixels > 0) {
            auto xx = allocate_device<float>(pixels, "V3 allocate Harris xx");
            auto yy = allocate_device<float>(pixels, "V3 allocate Harris yy");
            auto xy = allocate_device<float>(pixels, "V3 allocate Harris xy");

            auto candidates = allocate_device<std::ptrdiff_t>(
                interior_pixels, "V3 allocate Harris candidates");

            const std::size_t keypoint_capacity = std::min(
                interior_pixels,
                static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints));

            features.keypoints = allocate_device<Keypoint>(
                keypoint_capacity, "V3 allocate keypoints");

            timer.start();
            features.count = v1_detect_keypoints(
                smoothed.get(), input.width, input.height,
                xx.get(), yy.get(), xy.get(), scratch.get(),
                candidates.get(), features.keypoints.get(), pipeline_stream);
            timings.stage_ms[1] += timer.stop_ms("V3 finish Stage 2");
        }
        // An empty interior launches no detector and contributes zero time.
    }

    features.descriptors = allocate_device<std::uint32_t>(
        features.count * kBriefWords, "V3 allocate BRIEF descriptors");

    timer.start();
    v1_launch_descriptors(smoothed.get(), input.width, input.height,
                          features.keypoints.get(), features.count,
                          features.descriptors.get(), pipeline_stream);

    timings.stage_ms[2] += timer.stop_ms("V3 finish Stage 3");
    return features;
}

}  // namespace

const V0Result& v3_run_pipeline(const ImageRGB& image_a,
                                const ImageRGB& image_b,
                                V3OutputWorkspace& workspace) {
    // Create timing events outside the end-to-end interval.
    v1_detail::CudaStageTimer timer(pipeline_stream);
    CpuTimer total_timer;
    V0Result& result = workspace.result_;

    // Preserve panorama's allocation and registration across runs. All other
    // result fields describe only the current invocation.
    result.homography = Homography{};
    result.timings = StageTimings{};
    result.keypoints_a = 0;
    result.keypoints_b = 0;
    result.match_count = 0;

    {
        auto a = extract_features(image_a, result.timings, timer);
        auto b = extract_features(image_b, result.timings, timer);

        result.keypoints_a = a.count;
        result.keypoints_b = b.count;

        auto matches = allocate_device<Match>(a.count, "V3 allocate matches");

        timer.start();
        result.match_count = v1_match_descriptors(
            a.descriptors.get(), a.count,
            b.descriptors.get(), b.count,
            matches.get(), pipeline_stream);

        result.timings.stage_ms[3] = timer.stop_ms("V3 finish Stage 4");

        if (result.match_count < 4) {
            throw std::runtime_error(
                "V3: homography estimation requires at least four matches; found " +
                std::to_string(result.match_count) + ".");
        }

        a.descriptors.reset();
        b.descriptors.reset();

        timer.start();
        result.homography = v1_estimate_homography(
            a.keypoints.get(), a.count,
            b.keypoints.get(), b.count,
            matches.get(), result.match_count, pipeline_stream);

        result.timings.stage_ms[4] = timer.stop_ms("V3 finish Stage 5");

        if (!result.homography.valid) {
            throw std::runtime_error(
                "V3: homography estimation failed. Keypoints A=" +
                std::to_string(a.count) + ", keypoints B=" +
                std::to_string(b.count) + ", accepted matches=" +
                std::to_string(result.match_count) + ".");
        }

        matches.reset();
        a.keypoints.reset();
        b.keypoints.reset();

        timer.start();
        v3_stitch(
            a.rgb.get(), image_a.width, image_a.height,
            b.rgb.get(), image_b.width, image_b.height,
            result.homography, workspace, pipeline_stream);

        // v3_stitch synchronizes after downloading directly into workspace.
        result.timings.stage_ms[5] = timer.stop_ms("V3 finish Stage 6");
    }

    result.timings.total_ms = total_timer.elapsed_ms();
    return result;
}

}  // namespace panorama
