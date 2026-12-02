#ifndef V1_STAGE6_WARP_BLEND_H
#define V1_STAGE6_WARP_BLEND_H

#include "v0_sequential.h"  // ImageRGB, Homography

#include <cuda_runtime_api.h>
#include <cstdint>

namespace panorama {

    // rgb_a and rgb_b are the original packed RGB device buffers.
    // Each holds three bytes per pixel and uses its own width and height.
    //
    // homography is the B-to-A transform returned by Stage 5.
    // The returned ImageRGB owns the completed panorama in host memory.
    ImageRGB v1_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
                    const std::uint8_t* rgb_b, int width_b, int height_b,
                    const Homography& homography, cudaStream_t stream);

}  

#endif // V1_STAGE6_WARP_BLEND_H