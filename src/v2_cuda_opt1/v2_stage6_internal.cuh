#ifndef V2_STAGE6_INTERNAL_CUH
#define V2_STAGE6_INTERNAL_CUH

#include "v0_sequential.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace panorama::v2_detail {

// Called after the shared V2 canvas planner has determined the exact output
// dimensions, but before the render kernel is launched. Implementations must
// return storage for byte_count packed RGB bytes that remains valid until the
// queued download has completed.
using PrepareHostOutput = std::uint8_t* (*)(
    void* context,
    int width,
    int height,
    std::size_t byte_count,
    cudaStream_t stream);

// Shared Stage 6 implementation. V2 supplies a fresh pageable vector; V3
// supplies its reusable, registered vector. In both cases the planner, device
// allocation, tile kernel, copy, and synchronization are identical.
void stitch_to_host(const std::uint8_t* rgb_a, int width_a, int height_a,
                    const std::uint8_t* rgb_b, int width_b, int height_b,
                    const Homography& homography,
                    PrepareHostOutput prepare_output, void* output_context,
                    cudaStream_t stream, const char* operation_prefix);

}  // namespace panorama::v2_detail

#endif  // V2_STAGE6_INTERNAL_CUH
