#include "optimisation/v3_stage6_warp_blend.h"

#include "../v1_cuda_basic/v1_stage_common.cuh"
#include "../v2_cuda_opt1/v2_stage6_internal.cuh"
#include "timer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace panorama {

V3OutputWorkspace::~V3OutputWorkspace() noexcept {
    release_registration_noexcept();
}

double V3OutputWorkspace::release_registration() {
    if (registered_address_ == nullptr) {
        registered_bytes_ = 0;
        has_stream_ = false;
        return 0.0;
    }

    // Every normal Stage 6 call already synchronizes. This extra check makes
    // explicit teardown and growth safe even after a partially failed call.
    if (has_stream_) {
        v1_detail::check_cuda(
            cudaStreamSynchronize(last_stream_),
            "V3 workspace finish pending download before unregister");
    }

    CpuTimer timer;
    const cudaError_t status = cudaHostUnregister(registered_address_);
    const double elapsed_ms = timer.elapsed_ms();
    unregistration_ms_ += elapsed_ms;
    v1_detail::check_cuda(status, "V3 workspace unregister output");

    registered_address_ = nullptr;
    registered_bytes_ = 0;
    last_stream_ = nullptr;
    has_stream_ = false;
    return elapsed_ms;
}

void V3OutputWorkspace::release_registration_noexcept() noexcept {
    if (registered_address_ == nullptr) {
        return;
    }

    if (has_stream_) {
        (void)cudaStreamSynchronize(last_stream_);
    }
    (void)cudaHostUnregister(registered_address_);

    registered_address_ = nullptr;
    registered_bytes_ = 0;
    last_stream_ = nullptr;
    has_stream_ = false;
}

std::uint8_t* V3OutputWorkspace::prepare_callback(
    void* context, int width, int height, std::size_t byte_count,
    cudaStream_t stream) {
    if (context == nullptr) {
        throw std::invalid_argument("V3 Stage 6: missing output workspace");
    }
    return static_cast<V3OutputWorkspace*>(context)->prepare(
        width, height, byte_count, stream);
}

std::uint8_t* V3OutputWorkspace::prepare(
    int width, int height, std::size_t byte_count, cudaStream_t stream) {
    if (width <= 0 || height <= 0 || byte_count == 0) {
        throw std::invalid_argument("V3 workspace: invalid output dimensions");
    }

    ImageRGB& output = result_.panorama;
    if (registered_address_ != nullptr &&
        output.pixels.data() != registered_address_) {
        throw std::logic_error(
            "V3 workspace: registered output address changed unexpectedly");
    }

    if (registered_address_ == nullptr || byte_count > registered_bytes_) {
        // cudaHostUnregister must run while the old vector allocation is still
        // alive. Only then may resize reallocate its storage.
        if (registered_address_ != nullptr) {
            (void)release_registration();
        }

        output.width = 0;
        output.height = 0;
        output.pixels.resize(byte_count);

        CpuTimer timer;
        const cudaError_t status = cudaHostRegister(
            output.pixels.data(), byte_count, cudaHostRegisterDefault);
        registration_ms_ += timer.elapsed_ms();
        v1_detail::check_cuda(status, "V3 workspace register output");

        registered_address_ = output.pixels.data();
        registered_bytes_ = byte_count;
        ++registration_count_;
    } else {
        // A smaller logical image can reuse the larger registered allocation.
        // std::vector::resize does not reallocate while the old capacity fits.
        output.pixels.resize(byte_count);
        if (output.pixels.data() != registered_address_) {
            throw std::logic_error(
                "V3 workspace: output resize invalidated registered storage");
        }
    }

    output.width = width;
    output.height = height;
    last_stream_ = stream;
    has_stream_ = true;
    return output.pixels.data();
}

void v3_stitch(const std::uint8_t* rgb_a, int width_a, int height_a,
               const std::uint8_t* rgb_b, int width_b, int height_b,
               const Homography& homography, V3OutputWorkspace& workspace,
               cudaStream_t stream) {
    v2_detail::stitch_to_host(
        rgb_a, width_a, height_a, rgb_b, width_b, height_b, homography,
        &V3OutputWorkspace::prepare_callback, &workspace, stream, "V3 Stage 6");
}

}  // namespace panorama
