#ifndef V2_STAGE6_WARP_BLEND_H
#define V2_STAGE6_WARP_BLEND_H

#include "v0_sequential.h"  // ImageRGB and Homography

#include <cuda_runtime_api.h>
#include <cstdint>

namespace panorama {

// rgb_a and rgb_b point to packed RGB images in device memory.
// homography maps image B into image A's coordinate system.
// The returned panorama owns its pixels in host memory.
ImageRGB v2_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
                   const std::uint8_t* rgb_b, int width_b, int height_b,
                   const Homography& homography, cudaStream_t stream);

}

#endif // V2_STAGE6_WARP_BLEND_H