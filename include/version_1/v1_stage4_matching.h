#ifndef V1_STAGE4_MATCHING_H
#define V1_STAGE4_MATCHING_H

#include "common.h"  // Match

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace panorama {

    // descriptors_a and descriptors_b are device buffers produced by Stage 3.
    // Each descriptor occupies kBriefWords consecutive 32-bit words.
    //
    // matches is a device output buffer with capacity for count_a elements.
    // The return value is the number of accepted matches, in ascending A-index order.
    std::size_t v1_match_descriptors(const std::uint32_t* descriptors_a,
                                    std::size_t count_a,
                                    const std::uint32_t* descriptors_b,
                                    std::size_t count_b,
                                    Match* matches,
                                    cudaStream_t stream);

}  

#endif // V1_STAGE4_MATCHING_H 