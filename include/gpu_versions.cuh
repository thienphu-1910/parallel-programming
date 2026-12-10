#pragma once

#include "optimisation/v3_stage6_warp_blend.h"
#include "v0_sequential.h"  // ImageRGB and V0Result

namespace panorama {

    void v1_initialize_pipeline();
    V0Result v1_run_pipeline(const ImageRGB& image_a, const ImageRGB& image_b);
    V0Result v2_run_pipeline(const ImageRGB& image_a, const ImageRGB& image_b);
}
