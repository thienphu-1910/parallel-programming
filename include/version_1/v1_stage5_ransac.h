#ifndef V1_STAGE5_RANSAC_H
#define V1_STAGE5_RANSAC_H

#include "v0_sequential.h"  // Keypoint, Match, Homography

#include <cuda_runtime_api.h>
#include <cstddef>

namespace panorama {

    // keypoints_a, keypoints_b, and matches are device buffers.
    // Pass the accepted match count returned by Stage 4.
    //
    // The returned host homography maps image B into image A's coordinate frame.
    // Check its valid field before passing it to Stage 6.
    Homography v1_estimate_homography(const Keypoint* keypoints_a,
                                    std::size_t count_a,
                                    const Keypoint* keypoints_b,
                                    std::size_t count_b,
                                    const Match* matches,
                                    std::size_t match_count,
                                    cudaStream_t stream);

}  


#endif // V1_STAGE5_RANSAC_H