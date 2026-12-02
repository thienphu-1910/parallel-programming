#include "version_1/v1_stage3_descriptor.h"
#include "v1_stage_common.cuh"
#include "brief_pattern.h"

#include <stdexcept>

namespace panorama {
    namespace {
        static_assert(kBriefBits == 256 && kBriefWords == 8);
        static_assert(v1_detail::kHarrisMargin >= kBriefRadius,
                    "Stage 2 must leave enough border for every BRIEF sample");

        // All threads evaluate the same pattern entry at each loop iteration.
        // CUDA constant memory can broadcast that entry to threads in a warp.
        __constant__ BriefPair device_brief_pattern[kBriefBits];

        __global__ void describe_keypoints(const float* smoothed, unsigned width,
                                        const Keypoint* keypoints, std::size_t count,
                                        std::uint32_t* descriptor_words) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) {
                return;
            }

            // Stage 2 stores integer pixel positions in float fields. Keep the
            // arithmetic signed when adding the pattern's negative offsets.
            const int x = static_cast<int>(keypoints[i].x);
            const int y = static_cast<int>(keypoints[i].y);

            for (std::size_t word = 0; word < kBriefWords; ++word) {
                std::uint32_t packed = 0;

                for (unsigned position = 0; position < 32; ++position) {
                    const std::size_t bit = word * 32 + position;
                    const BriefPair pair = device_brief_pattern[bit];

                    const auto first_index = v1_detail::pixel_index(
                        x + pair.dx1, y + pair.dy1, width);
                    const auto second_index = v1_detail::pixel_index(
                        x + pair.dx2, y + pair.dy2, width);

                    // Match V0 exactly. Equal intensities leave the bit clear.
                    // Pattern entry 0 maps to the least-significant bit of word 0.
                    if (smoothed[first_index] < smoothed[second_index]) {
                        packed |= std::uint32_t{1} << position;
                    }
                }

                // One thread owns all eight words for keypoint i. Descriptor order
                // therefore matches Stage 2's ranking regardless of execution order.
                descriptor_words[i * kBriefWords + word] = packed;
            }
        }

    }

    void v1_upload_brief_pattern(cudaStream_t stream) {
        // Use the project's fixed table so V0 and V1 compare the same pixels.
        const cudaError_t status = cudaMemcpyToSymbolAsync(
            device_brief_pattern, kBriefPattern.data(),
            kBriefPattern.size() * sizeof(BriefPair),
            0, cudaMemcpyHostToDevice, stream);

        v1_detail::check_cuda(status, "V1 Stage 3 BRIEF pattern upload");
    }

    void v1_launch_descriptors(const float* smoothed, int width, int height,
                            const Keypoint* keypoints, std::size_t keypoint_count,
                            std::uint32_t* descriptor_words, cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("V1 Stage 3: dimensions must be positive");
        }
        if (keypoint_count == 0) {
            return;  // A flat image can legitimately produce no descriptors.
        }
        if (keypoint_count >
            static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints)) {
            throw std::invalid_argument("V1 Stage 3: count exceeds the Stage 2 limit");
        }
        if (width <= 2 * kBriefRadius || height <= 2 * kBriefRadius) {
            throw std::invalid_argument("V1 Stage 3: image is too small for a BRIEF patch");
        }
        if (!smoothed || !keypoints || !descriptor_words) {
            throw std::invalid_argument("V1 Stage 3: missing device buffer");
        }

        constexpr unsigned threads = 128;
        const auto blocks =
            static_cast<unsigned>((keypoint_count + threads - 1) / threads);

        describe_keypoints<<<blocks, threads, 0, stream>>>(
            smoothed, static_cast<unsigned>(width), keypoints,
            keypoint_count, descriptor_words);
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 3 BRIEF descriptors");
    }
} 