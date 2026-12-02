#ifndef V1_STAGE3_DESCRIPTOR_H
#define V1_STAGE3_DESCRIPTOR_H

#include "v0_sequential.h"  // Keypoint

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace panorama {

    // Call once per selected GPU before the first descriptor launch.
    // Use the same stream for upload and launch, or order them with an event.
    void v1_upload_brief_pattern(cudaStream_t stream);

    // smoothed and keypoints must belong to the same image. keypoints contains
    // the ordered Stage 2 output. Each center must have a full BRIEF patch in
    // bounds. descriptor_words has room for keypoint_count * kBriefWords words.
    void v1_launch_descriptors(const float* smoothed, int width, int height,
                            const Keypoint* keypoints, std::size_t keypoint_count,
                            std::uint32_t* descriptor_words, cudaStream_t stream);

}  // namespace panorama

#endif // V1_STAGE3_DESCRIPTOR_H