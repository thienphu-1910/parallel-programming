#ifndef V3_STAGE6_WARP_BLEND_H
#define V3_STAGE6_WARP_BLEND_H

#include "v0_sequential.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace panorama {

class V3OutputWorkspace;

// Runs the complete V3 pipeline. The returned reference and its panorama stay
// valid until the workspace is reused or destroyed. Keeping the result in the
// workspace avoids copying the downloaded panorama into a second host vector.
const V0Result& v3_run_pipeline(const ImageRGB& image_a,
                                const ImageRGB& image_b,
                                V3OutputWorkspace& workspace);

// Uses V2's canvas planner and tile renderer, then downloads directly into the
// registered ImageRGB owned by workspace.
void v3_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
               const std::uint8_t* rgb_b, int width_b, int height_b,
               const Homography& homography, V3OutputWorkspace& workspace,
               cudaStream_t stream);

class V3OutputWorkspace {
public:
    V3OutputWorkspace() = default;
    ~V3OutputWorkspace() noexcept;

    V3OutputWorkspace(const V3OutputWorkspace&) = delete;
    V3OutputWorkspace& operator=(const V3OutputWorkspace&) = delete;
    V3OutputWorkspace(V3OutputWorkspace&&) = delete;
    V3OutputWorkspace& operator=(V3OutputWorkspace&&) = delete;

    const V0Result& result() const noexcept { return result_; }
    const ImageRGB& image() const noexcept { return result_.panorama; }

    // Explicit teardown lets the CLI report the one-time unregistration cost.
    // The image remains ordinary readable host memory after this call.
    double release_registration();

    double registration_ms() const noexcept { return registration_ms_; }
    double unregistration_ms() const noexcept { return unregistration_ms_; }
    std::size_t registration_count() const noexcept {
        return registration_count_;
    }

private:
    friend const V0Result& v3_run_pipeline(const ImageRGB&, const ImageRGB&,
                                           V3OutputWorkspace&);
    friend void v3_stitch(const std::uint8_t*, int, int,
                          const std::uint8_t*, int, int,
                          const Homography&, V3OutputWorkspace&,
                          cudaStream_t);

    static std::uint8_t* prepare_callback(void* context, int width, int height,
                                          std::size_t byte_count,
                                          cudaStream_t stream);
    std::uint8_t* prepare(int width, int height, std::size_t byte_count,
                          cudaStream_t stream);
    void release_registration_noexcept() noexcept;

    V0Result result_;
    std::uint8_t* registered_address_ = nullptr;
    std::size_t registered_bytes_ = 0;
    cudaStream_t last_stream_ = nullptr;
    bool has_stream_ = false;
    double registration_ms_ = 0.0;
    double unregistration_ms_ = 0.0;
    std::size_t registration_count_ = 0;
};

}  // namespace panorama

#endif  // V3_STAGE6_WARP_BLEND_H
