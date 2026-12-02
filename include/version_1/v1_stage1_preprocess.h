#ifndef V1_STAGE1_PREPROCESS_H
#define V1_STAGE1_PREPROCESS_H

#include "common.h" // ImageRGB

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace panorama {
    // Validate the host image before allocating or uploading its device buffers.
    std::size_t v1_stage1_pixel_count(const ImageRGB& input);

    // rgb holds three device bytes per pixel. smoothed and horizontal are
    // distinct device float buffers, each holding width * height elements.
    // After the queued work finishes, smoothed contains the Stage 1 result.
    void v1_launch_preprocess(const std::uint8_t* rgb, float* smoothed, float* horizontal, int width, int height, cudaStream_t stream);

}

#endif // V1_STAGE1_PREPROCESS_H