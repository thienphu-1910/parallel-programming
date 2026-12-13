#include "version_1/v1_stage5_ransac.h"
#include "v0_sequential.h"
#include "v1_stage_common.cuh"

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace panorama {
    namespace {
        constexpr int kRansacIterations = 2000;
        constexpr double kInlierThresholdSq = 3.0 * 3.0;
        constexpr unsigned kMinInliers = 8;
        constexpr std::uint32_t kRansacSeed = 0x9E3779B9u;
        constexpr unsigned kSampleSize = 4;
        constexpr unsigned kThreadsPerBlock = 128;

        struct Point {
            double x;
            double y;
        };

        struct Correspondence {
            Point src;  // B
            Point dst;  // A
        };

        struct Matrix {
            double h[9];
        };

        struct Sample {
            unsigned indices[kSampleSize];
        };

        struct Hypothesis {
            Matrix model;
            unsigned inlier_count;
        };

        // Duplicate draws consume RNG values, so samples must use the same
        // sequential xorshift stream and rejection order as V0.
        // Generate the same deterministic sample sequence as V0.
        __global__ void generate_samples(
            Sample* samples,
            unsigned count
        ) {
            if (blockIdx.x != 0 || threadIdx.x != 0) {
                return;
            }

            std::uint32_t state = kRansacSeed;

            for (int trial = 0; trial < kRansacIterations; ++trial) {
                Sample& sample = samples[trial];
                unsigned filled = 0;

                while (filled < kSampleSize) {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;

                    const unsigned candidate = state % count;

                    unsigned i = 0;

                    while (i < filled &&
                        sample.indices[i] != candidate) {
                        ++i;
                    }

                    if (i == filled) {
                        sample.indices[filled++] = candidate;
                    }
                }
            }
        }

        // Keep V0's separate operations in device code so CUDA contraction
        // cannot change pivot decisions or near-threshold inlier decisions.
        __host__ __device__ double add_product(double sum, double a, double b) {
#ifdef __CUDA_ARCH__
            return __dadd_rn(sum, __dmul_rn(a, b));
#else
            return sum + a * b;
#endif
        }

        __host__ __device__ double subtract_product(double sum, double a, double b) {
#ifdef __CUDA_ARCH__
            return __dsub_rn(sum, __dmul_rn(a, b));
#else
            return sum - a * b;
#endif
        }

        __host__ __device__ Matrix multiply(const Matrix& a, const Matrix& b) {
            Matrix result{};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        sum = add_product(sum, a.h[3 * i + k], b.h[3 * k + j]);
                    }
                    result.h[3 * i + j] = sum;
                }
            }
            return result;
        }

        template <bool Source>
        __host__ __device__ bool make_normalization(const Correspondence* data,
                                                    unsigned count,
                                                    Matrix& transform,
                                                    Matrix& inverse) {
            double cx = 0.0;
            double cy = 0.0;
            for (unsigned i = 0; i < count; ++i) {
                const Point p = Source ? data[i].src : data[i].dst;
                cx += p.x;
                cy += p.y;
            }
            cx /= count;
            cy /= count;

            double mean_distance = 0.0;
            for (unsigned i = 0; i < count; ++i) {
                const Point p = Source ? data[i].src : data[i].dst;
                const double dx = p.x - cx;
                const double dy = p.y - cy;
                mean_distance += ::sqrt(add_product(dx * dx, dy, dy));
            }
            mean_distance /= count;
            if (mean_distance < 1e-9) {
                return false;
            }

            const double s = ::sqrt(2.0) / mean_distance;
            transform = Matrix{{s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0}};
            inverse = Matrix{{1.0 / s, 0.0, cx, 0.0, 1.0 / s, cy, 0.0, 0.0, 1.0}};
            return true;
        }

        // Pivot columns and back substitution depend on earlier results.
        __host__ __device__ bool solve_8x8(double (&m)[8][9], double (&x)[8]) {
            for (int col = 0; col < 8; ++col) {
                int pivot = col;
                double best = ::fabs(m[col][col]);
                for (int row = col + 1; row < 8; ++row) {
                    const double value = ::fabs(m[row][col]);
                    if (value > best) {
                        best = value;
                        pivot = row;
                    }
                }
                if (best < 1e-12) {
                    return false;
                }
                if (pivot != col) {
                    for (int c = 0; c < 9; ++c) {
                        const double value = m[col][c];
                        m[col][c] = m[pivot][c];
                        m[pivot][c] = value;
                    }
                }

                for (int row = col + 1; row < 8; ++row) {
                    const double factor = m[row][col] / m[col][col];
                    for (int c = col; c < 9; ++c) {
                        m[row][c] = subtract_product(m[row][c], factor, m[col][c]);
                    }
                }
            }

            for (int row = 7; row >= 0; --row) {
                double sum = m[row][8];
                for (int col = row + 1; col < 8; ++col) {
                    sum = subtract_product(sum, m[row][col], x[col]);
                }
                x[row] = sum / m[row][row];
            }
            return true;
        }

        __host__ __device__ double transform_coordinate(const double* row,
                                                        Point p) {
            return add_product(row[0] * p.x, row[1], p.y) + row[2];
        }

        // V0's normalized least-squares fit with h33 = 1.
        // The same device function handles four-point hypotheses
        // and final refinement using all winning inliers.
        __host__ __device__ bool fit_homography(const Correspondence* data,
                                               unsigned count,
                                               Matrix& result) {
            Matrix ts{}, ts_inv{}, td{}, td_inv{};
            if (!make_normalization<true>(data, count, ts, ts_inv) ||
                !make_normalization<false>(data, count, td, td_inv)) {
                return false;
            }

            double ata[8][9]{};
            for (unsigned k = 0; k < count; ++k) {
                const double x = transform_coordinate(ts.h, data[k].src);
                const double y = transform_coordinate(ts.h + 3, data[k].src);
                const double u = transform_coordinate(td.h, data[k].dst);
                const double v = transform_coordinate(td.h + 3, data[k].dst);

                const double rows[2][8] = {
                    {x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y},
                    {0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y}
                };
                const double rhs[2] = {u, v};
                for (int r = 0; r < 2; ++r) {
                    for (int i = 0; i < 8; ++i) {
                        for (int j = 0; j < 8; ++j) {
                            ata[i][j] = add_product(ata[i][j], rows[r][i], rows[r][j]);
                        }
                        ata[i][8] = add_product(ata[i][8], rows[r][i], rhs[r]);
                    }
                }
            }

            double solution[8]{};
            if (!solve_8x8(ata, solution)) {
                return false;
            }

            const Matrix hn{{solution[0], solution[1], solution[2],
                             solution[3], solution[4], solution[5],
                             solution[6], solution[7], 1.0}};
            Matrix h = multiply(td_inv, multiply(hn, ts));
            const double scale = h.h[8];
            if (::fabs(scale) < 1e-12) {
                return false;
            }
            for (double& value : h.h) {
                value /= scale;
            }
            result = h;
            return true;
        }

        struct RefitResult {
            Matrix model;
            bool valid;
        };

        // Refit the winning homography using all accepted inliers.
        __global__ void refit_homography_kernel(
            const Correspondence* inliers,
            unsigned inlier_count,
            RefitResult* result
        ) {
            if (blockIdx.x != 0 || threadIdx.x != 0) {
                return;
            }

            RefitResult output{};

            if (inlier_count >= kMinInliers) {
                output.valid = fit_homography(
                    inliers,
                    inlier_count,
                    output.model
                );
            }

            result[0] = output;
        }

        __host__ __device__ bool is_inlier(const Matrix& h, const Correspondence& c) {
            const double w = transform_coordinate(h.h + 6, c.src);
            if (::fabs(w) < 1e-12) {
                return false;
            }
            const double dx = transform_coordinate(h.h, c.src) / w - c.dst.x;
            const double dy = transform_coordinate(h.h + 3, c.src) / w - c.dst.y;
            return add_product(dx * dx, dy, dy) <= kInlierThresholdSq;
        }

        struct IsInlier {
            Matrix model;

            __host__ __device__ bool operator()(const Correspondence& c) const {
                return is_inlier(model, c);
            }
        };

        struct FewerInliers {
            __host__ __device__ bool operator()(const Hypothesis& a,
                                                const Hypothesis& b) const {
                return a.inlier_count < b.inlier_count;
            }
        };

        __global__ void gather_correspondences(const Keypoint* keypoints_a,
                                               std::size_t count_a,
                                               const Keypoint* keypoints_b,
                                               std::size_t count_b,
                                               const Match* matches,
                                               unsigned count,
                                               Correspondence* data,
                                               int* invalid_match) {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count) {
                return;
            }

            const Match match = matches[i];
            if (match.index_a >= count_a || match.index_b >= count_b) {
                atomicExch(invalid_match, 1);
                return;
            }

            const Keypoint a = keypoints_a[match.index_a];
            const Keypoint b = keypoints_b[match.index_b];
            data[i] = Correspondence{{b.x, b.y}, {a.x, a.y}};
        }

        __global__ void evaluate_hypotheses(const Correspondence* data,
                                            unsigned count,
                                            const Sample* samples,
                                            Hypothesis* hypotheses) {
            __shared__ Matrix model;
            __shared__ bool fitted;
            __shared__ unsigned counts[kThreadsPerBlock];

            // Trial index is also the output index, independent of scheduling.
            if (threadIdx.x == 0) {
                Correspondence sample[kSampleSize];
                for (unsigned i = 0; i < kSampleSize; ++i) {
                    sample[i] = data[samples[blockIdx.x].indices[i]];
                }
                fitted = fit_homography(sample, kSampleSize, model);
            }
            __syncthreads();

            if (!fitted) {
                if (threadIdx.x == 0) {
                    hypotheses[blockIdx.x] = Hypothesis{};
                }
                return;
            }

            unsigned local_count = 0;
            for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
                local_count += is_inlier(model, data[i]);
            }
            counts[threadIdx.x] = local_count;
            __syncthreads();

            for (unsigned stride = kThreadsPerBlock / 2; stride > 0; stride /= 2) {
                if (threadIdx.x < stride) {
                    counts[threadIdx.x] += counts[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                hypotheses[blockIdx.x] = Hypothesis{model, counts[0]};
            }
        }
    }

    // Inputs are device buffers from Stages 2 and 4. This call returns a host
    // homography (B -> A) and uses stream for all input-dependent device work.
    Homography v1_estimate_homography(const Keypoint* keypoints_a, std::size_t count_a,
                                      const Keypoint* keypoints_b, std::size_t count_b,
                                      const Match* matches, std::size_t match_count,
                                      cudaStream_t stream) {
        if (match_count == 0) {
            return {};
        }
        if (!matches || (count_a != 0 && !keypoints_a) || (count_b != 0 && !keypoints_b)) {
            throw std::invalid_argument("V1 Stage 5: missing device buffer");
        }
        if (match_count > static_cast<std::size_t>(v1_detail::kHarrisMaxKeypoints)) {
            throw std::invalid_argument("V1 Stage 5: match count exceeds the Stage 4 limit");
        }

        const auto count = static_cast<unsigned>(match_count);
        thrust::device_vector<Correspondence> data(count);
        thrust::device_vector<int> invalid(1);
        int* const invalid_device = thrust::raw_pointer_cast(invalid.data());
        v1_detail::check_cuda(cudaMemsetAsync(invalid_device, 0, sizeof(int), stream),
                              "V1 Stage 5 reset match validation");
        const unsigned blocks = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
        gather_correspondences<<<blocks, kThreadsPerBlock, 0, stream>>>(
            keypoints_a, count_a, keypoints_b, count_b, matches, count,
            thrust::raw_pointer_cast(data.data()), invalid_device);
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 5 gather correspondences");

        int invalid_match = 0;
        v1_detail::check_cuda(cudaMemcpyAsync(&invalid_match, invalid_device,
                                             sizeof(invalid_match), cudaMemcpyDeviceToHost, stream),
                              "V1 Stage 5 copy match validation");
        v1_detail::check_cuda(cudaStreamSynchronize(stream), "V1 Stage 5 validate matches");
        if (invalid_match) {
            throw std::invalid_argument("V1 Stage 5: match index out of range");
        }
        if (count < kMinInliers) {
            return {};
        }

        thrust::device_vector<Sample> device_samples(
            kRansacIterations
        );

        thrust::device_vector<Hypothesis> hypotheses(
            kRansacIterations
        );

        generate_samples<<<1, 1, 0, stream>>>(
            thrust::raw_pointer_cast(device_samples.data()),
            count
        );

        v1_detail::check_cuda(
            cudaGetLastError(),
            "V1 Stage 5 generate samples"
        );

        evaluate_hypotheses<<<kRansacIterations, kThreadsPerBlock, 0, stream>>>(
            thrust::raw_pointer_cast(data.data()), count,
            thrust::raw_pointer_cast(device_samples.data()),
            thrust::raw_pointer_cast(hypotheses.data()));
        v1_detail::check_cuda(cudaGetLastError(), "V1 Stage 5 evaluate hypotheses");

        const auto policy = thrust::cuda::par.on(stream);
        // max_element returns the first maximum, matching V0's strict update.
        const auto best = thrust::max_element(policy, hypotheses.begin(), hypotheses.end(),
                                              FewerInliers{});
        const auto best_device = thrust::raw_pointer_cast(hypotheses.data()) +
                                 (best - hypotheses.begin());
        Hypothesis winner{};
        v1_detail::check_cuda(cudaMemcpyAsync(&winner, best_device,
                                             sizeof(winner), cudaMemcpyDeviceToHost, stream),
                              "V1 Stage 5 copy winning hypothesis");
        v1_detail::check_cuda(cudaStreamSynchronize(stream), "V1 Stage 5 select winner");
        if (winner.inlier_count < kMinInliers) {
            return {};
        }

        // Stable compaction keeps the same summation order for the refit as V0.
        thrust::device_vector<Correspondence> inliers(count);
        const auto inlier_end = thrust::copy_if(policy, data.begin(), data.end(), inliers.begin(),
                                                IsInlier{winner.model});
        const auto inlier_count = static_cast<unsigned>(inlier_end - inliers.begin());
        thrust::device_vector<RefitResult> device_refit(1);

        refit_homography_kernel<<<1, 1, 0, stream>>>(
            thrust::raw_pointer_cast(inliers.data()),
            inlier_count,
            thrust::raw_pointer_cast(device_refit.data())
        );

        v1_detail::check_cuda(
            cudaGetLastError(),
            "V1 Stage 5 refit homography"
        );

        RefitResult host_refit{};

        v1_detail::check_cuda(
            cudaMemcpyAsync(
                &host_refit,
                thrust::raw_pointer_cast(device_refit.data()),
                sizeof(RefitResult),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "V1 Stage 5 download refined homography"
        );

        v1_detail::check_cuda(
            cudaStreamSynchronize(stream),
            "V1 Stage 5 finish homography refinement"
        );

        if (!host_refit.valid) {
            return {};
        }

        const Matrix refined = host_refit.model;

        // Recompute the final inlier count using the refined homography.
        // This preserves the same validation procedure as V0.
        const auto final_count = thrust::count_if(
            policy,
            data.begin(),
            data.end(),
            IsInlier{refined}
        );

        if (final_count < kMinInliers) {
            return {};
        }

        Homography output;
        for (std::size_t i = 0; i < output.h.size(); ++i) {
            output.h[i] = refined.h[i];
        }
        output.inlier_count = static_cast<std::size_t>(final_count);
        output.valid = true;
        return output;
    }
}
