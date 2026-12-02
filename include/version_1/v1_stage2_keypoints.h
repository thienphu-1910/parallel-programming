#ifndef V1_STAGE2_KEYPOINTS_H
#define V1_STAGE2_KEYPOINTS_H

#include "v0_sequential.h"

#include <cuda_runtime_api.h>

#include <cstddef>

namespace panorama {

    // smoothed is the Stage 1 device image. xx, yy, xy, and scratch are four
    // separate full-image device float buffers, distinct from smoothed.

    // candidates needs one offset per eligible interior pixel. output needs
    // space for up to 2,000 Keypoints. The return value is the number written.
    std::size_t v1_detect_keypoints(const float* smoothed, int width, int height,
                                    float* xx, float* yy, float* xy, float* scratch,
                                    std::ptrdiff_t* candidates, Keypoint* output,
                                    cudaStream_t stream);
}

#endif //V1_STAGE2_KEYPOINTS_H