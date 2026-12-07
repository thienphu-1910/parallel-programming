#include "version_1/v1_stage4_matching.h"
#include "v1_stage_common.cuh"
#include "common.h"

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace panorama {
    namespace {
        constexpr int kInvalidDistance = static_cast<int>(kBriefBits) + 1;
        constexpr std::size_t kInvalidIndex =
            std::numeric_limits<std::size_t>::max();

        constexpr unsigned kThreadsPerBlock = 256;

        static_assert(kBriefBits == 256,
                      "V1 Stage 4 expects BRIEF-256 descriptors");
        static_assert(kBriefWords * 32 == kBriefBits,
                      "Descriptor storage must match its bit count");
        static_assert(
            kMatchRatioNumerator > 0 &&
                kMatchRatioNumerator < kMatchRatioDenominator,
            "Matching ratio must be strictly between zero and one");

        struct IsAccepted {
            __host__ __device__ bool operator()(std::uint8_t flag) const {
                return flag != 0;
            }
        };

        struct NearestTwo {
            std::size_t best_index;
            int best_distance;
            int second_distance;
        };

        struct NearestOne {
            std::size_t best_index;
            int best_distance;
        };

        __device__ int hamming_distance(const std::uint32_t* first,
                                        const std::uint32_t* second) {
            int distance = 0;

            #pragma unroll
            for (std::size_t word = 0; word < kBriefWords; ++word) {
                distance += __popc(first[word] ^ second[word]);
            }

            return distance;
        }

        // Every descriptor pair is independent, so one thread evaluates one
        // entry of the A-by-B distance matrix.
        __global__ void compute_distances(const std::uint32_t* descriptors_a,
                                          std::size_t count_a,
                                          const std::uint32_t* descriptors_b,
                                          std::size_t count_b,
                                          int* distances) {
            const std::size_t pair =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t pair_count = count_a * count_b;
            if (pair >= pair_count) {
                return;
            }

            const std::size_t i = pair / count_b;
            const std::size_t j = pair - i * count_b;

            distances[pair] = hamming_distance(
                descriptors_a + i * kBriefWords,
                descriptors_b + j * kBriefWords);
        }

        // A thread owns one row and visits B in increasing index order. This
        // retains V0's first-index tie-breaking for the best two neighbors.
        __global__ void find_forward_neighbors(const int* distances,
                                               std::size_t count_a,
                                               std::size_t count_b,
                                               NearestTwo* forward) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count_a) {
                return;
            }

            NearestTwo nearest{kInvalidIndex, kInvalidDistance,
                               kInvalidDistance};
            const int* row = distances + i * count_b;

            for (std::size_t j = 0; j < count_b; ++j) {
                const int distance = row[j];

                if (distance < nearest.best_distance) {
                    nearest.second_distance = nearest.best_distance;
                    nearest.best_distance = distance;
                    nearest.best_index = j;
                }
                else if (distance < nearest.second_distance) {
                    nearest.second_distance = distance;
                }
            }

            forward[i] = nearest;
        }

        // A thread owns one column and visits A in increasing index order so
        // equal reverse distances select the same descriptor as V0.
        __global__ void find_reverse_neighbors(const int* distances,
                                               std::size_t count_a,
                                               std::size_t count_b,
                                               NearestOne* reverse) {
            const std::size_t j =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (j >= count_b) {
                return;
            }

            NearestOne nearest{kInvalidIndex, kInvalidDistance};

            for (std::size_t i = 0; i < count_a; ++i) {
                const int distance = distances[i * count_b + j];
                if (distance < nearest.best_distance) {
                    nearest.best_distance = distance;
                    nearest.best_index = i;
                }
            }

            reverse[j] = nearest;
        }

        // Produce one candidate per A descriptor. A stable copy_if below
        // removes rejected candidates without changing their A-index order.
        __global__ void filter_matches(const NearestTwo* forward,
                                       const NearestOne* reverse,
                                       std::size_t count_a,
                                       Match* candidates,
                                       std::uint8_t* accepted) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count_a) {
                return;
            }

            const NearestTwo nearest = forward[i];
            bool keep = nearest.best_index != kInvalidIndex &&
                        nearest.second_distance != kInvalidDistance;

            if (keep) {
                keep = kMatchRatioDenominator * nearest.best_distance <
                       kMatchRatioNumerator * nearest.second_distance;
            }
            if (keep) {
                keep = reverse[nearest.best_index].best_index == i;
            }

            candidates[i] = Match{
                i,
                keep ? nearest.best_index : std::size_t{0},
                keep ? nearest.best_distance : 0
            };
            accepted[i] = static_cast<std::uint8_t>(keep);
        }

        unsigned block_count(std::size_t item_count) {
            return static_cast<unsigned>(
                (item_count + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }
    }

    // descriptors_a and descriptors_b are the packed device buffers produced
    // by Stage 3. matches is a device buffer with room for count_a elements.
    // The returned count is the number of matches written in deterministic
    // A-descriptor order.
    std::size_t v1_match_descriptors(const std::uint32_t* descriptors_a,
                                     std::size_t count_a,
                                     const std::uint32_t* descriptors_b,
                                     std::size_t count_b,
                                     Match* matches,
                                     cudaStream_t stream) {
        // V0 also returns no matches when the forward ratio test cannot be run.
        if (count_a == 0 || count_b < 2) {
            return 0;
        }
        if (!descriptors_a || !descriptors_b || !matches) {
            throw std::invalid_argument("V1 Stage 4: missing device buffer");
        }
        if (count_a > static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints) ||
            count_b > static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints)) {
            throw std::invalid_argument(
                "V1 Stage 4: descriptor count exceeds the Stage 2 limit");
        }
        if (count_a > std::numeric_limits<std::size_t>::max() / count_b) {
            throw std::overflow_error("V1 Stage 4: distance matrix is too large");
        }

        const std::size_t pair_count = count_a * count_b;
        thrust::device_vector<int> distances(pair_count);
        thrust::device_vector<NearestTwo> forward(count_a);
        thrust::device_vector<NearestOne> reverse(count_b);
        thrust::device_vector<Match> candidates(count_a);
        thrust::device_vector<std::uint8_t> accepted(count_a);

        compute_distances<<<block_count(pair_count), kThreadsPerBlock, 0, stream>>>(
            descriptors_a, count_a, descriptors_b, count_b,
            thrust::raw_pointer_cast(distances.data()));
        v1_detail::check_cuda(cudaGetLastError(),
                              "V1 Stage 4 Hamming distances");

        find_forward_neighbors<<<block_count(count_a), kThreadsPerBlock, 0, stream>>>(
            thrust::raw_pointer_cast(distances.data()), count_a, count_b,
            thrust::raw_pointer_cast(forward.data()));
        v1_detail::check_cuda(cudaGetLastError(),
                              "V1 Stage 4 forward nearest neighbors");

        find_reverse_neighbors<<<block_count(count_b), kThreadsPerBlock, 0, stream>>>(
            thrust::raw_pointer_cast(distances.data()), count_a, count_b,
            thrust::raw_pointer_cast(reverse.data()));
        v1_detail::check_cuda(cudaGetLastError(),
                              "V1 Stage 4 reverse nearest neighbors");

        filter_matches<<<block_count(count_a), kThreadsPerBlock, 0, stream>>>(
            thrust::raw_pointer_cast(forward.data()),
            thrust::raw_pointer_cast(reverse.data()), count_a,
            thrust::raw_pointer_cast(candidates.data()),
            thrust::raw_pointer_cast(accepted.data()));
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 4 match filtering");

        const auto policy = thrust::cuda::par.on(stream);
        const auto end = thrust::copy_if(
            policy, candidates.begin(), candidates.end(), accepted.begin(), matches,
            IsAccepted{});

        return static_cast<std::size_t>(end - matches);
    }
}
