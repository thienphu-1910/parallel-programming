#include "image_io.h"
#include "v0_sequential.h"

#ifdef ENABLE_CUDA
#include "gpu_versions.cuh"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace {
    #ifdef ENABLE_CUDA
        constexpr int kMaxVersion = 3;
        constexpr const char* kVersionArgument = "<0|1|2|3>";
    #else
        constexpr int kMaxVersion = 0;
        constexpr const char* kVersionArgument = "0";
    #endif


    struct Options {
        std::filesystem::path left;
        std::filesystem::path right;
        std::filesystem::path output;

        int version = 0;
        int runs = 5;
    };

    void print_usage(const char* program){
        std::cout
            << "Usage:\n  " << program
            << " <left_image> <right_image> <output.png>"
            << " --version " << kVersionArgument << " [--runs N]\n";
    }

    int parse_integer(std::string_view text, const char* option){
        int value = 0;

        const auto parsed = std::from_chars(
            text.data(),
            text.data() + text.size(),
            value
        );

        if (parsed.ec != std::errc{} ||
            parsed.ptr != text.data() + text.size()) {
            throw std::invalid_argument(
                std::string("Invalid integer for ") + option +
                ": " + std::string(text)
            );
        }

        return value;
    }

    Options parse_options(int argc, char* argv[]){
        if (argc < 6) {
            throw std::invalid_argument(
                "Expected three image paths and a --version argument."
            );
        }

        Options options;
        options.left = std::filesystem::u8path(argv[1]);
        options.right = std::filesystem::u8path(argv[2]);
        options.output = std::filesystem::u8path(argv[3]);

        bool version_seen = false;
        bool runs_seen = false;

        for (int i = 4; i < argc; ++i) {
            const std::string_view option = argv[i];

            if (option != "--version" && option != "--runs") {
                throw std::invalid_argument(
                    "Unknown option: " + std::string(option)
                );
            }

            if (i + 1 >= argc) {
                throw std::invalid_argument(
                    "Missing value for " + std::string(option)
                );
            }

            const char* option_name = argv[i];
            ++i;
            const int value = parse_integer(argv[i], option_name);

            if (option == "--version") {
                if (version_seen) {
                    throw std::invalid_argument(
                        "--version was provided more than once."
                    );
                }

                options.version = value;
                version_seen = true;
            } else {
                if (runs_seen) {
                    throw std::invalid_argument(
                        "--runs was provided more than once."
                    );
                }

                options.runs = value;
                runs_seen = true;
            }
        }

        if (!version_seen) {
            throw std::invalid_argument("Missing required --version argument.");
        }

        if (options.version < 0 || options.version > kMaxVersion) {
            throw std::invalid_argument(
                std::string("Supported --version values for this build: ") +
                kVersionArgument);
        }

        if (options.runs <= 0) {
            throw std::invalid_argument(
                "--runs must be a positive integer."
            );
        }

        if (options.output.extension() != ".png") {
            throw std::invalid_argument(
                "Output filename must end in .png."
            );
        }

        return options;
    }

}

int main(int argc, char* argv[]){

    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        print_usage(argv[0]);
        return 0;
    }

    try {
        const Options options = parse_options(argc, argv);

        // Disk I/O is outside all pipeline timings.
        const auto image_a =
            panorama::load_rgb_image(options.left);

        const auto image_b =
            panorama::load_rgb_image(options.right);

        auto run_pipeline = &panorama::v0_run_pipeline;
        const char* version_label = "V0, single-threaded CPU";

        #ifdef ENABLE_CUDA
            std::unique_ptr<panorama::V3OutputWorkspace> v3_workspace;

            if (options.version != 0) {
                // All GPU versions use the same deterministic BRIEF pattern.
                panorama::v1_initialize_pipeline();

                if (options.version == 1) {
                    run_pipeline = &panorama::v1_run_pipeline;
                    version_label = "V1, basic CUDA";
                } else if (options.version == 2) {
                    run_pipeline = &panorama::v2_run_pipeline;
                    version_label = "V2, tile-classified CUDA renderer";
                } else {
                    v3_workspace =
                        std::make_unique<panorama::V3OutputWorkspace>();
                    version_label = "V3, reusable pinned host output";
                }
            }
        #endif

        std::cout
            << "Version: " << version_label << '\n'
            << "Image A: " << image_a.width
            << " x " << image_a.height << '\n'
            << "Image B: " << image_b.width
            << " x " << image_b.height << '\n'
            << "Timed runs: " << options.runs << '\n'
            << "Stage timer: " << (options.version == 0 ? "CPU wall clock" : "CUDA events")
            << '\n';

        if (options.runs < 5) {
            std::cout
                << "Debug run: use at least 5 timed runs "
                << "for reported benchmarks.\n";
        }

        // Exercise the selected pipeline once before measuring it. V3 creates
        // and registers its output allocation here, then reuses it below.
        #ifdef ENABLE_CUDA
            double v3_first_panorama_ms = 0.0;
            if (v3_workspace) {
                const auto& warmup = panorama::v3_run_pipeline(
                    image_a, image_b, *v3_workspace);
                v3_first_panorama_ms = warmup.timings.total_ms;
            } else
        #endif
        {
            (void)run_pipeline(image_a, image_b);
        }

        panorama::StageTimings accumulated{};
        double minimum_total_ms =
            std::numeric_limits<double>::infinity();

        auto accumulate_result = [&](const panorama::V0Result& result) {
            for (std::size_t stage = 0; stage < 6; ++stage) {
                accumulated.stage_ms[stage] +=
                    result.timings.stage_ms[stage];
            }

            accumulated.total_ms += result.timings.total_ms;

            minimum_total_ms = std::min(
                minimum_total_ms,
                result.timings.total_ms
            );
        };

        panorama::V0Result owned_final_result;
        const panorama::V0Result* final_result = nullptr;

        #ifdef ENABLE_CUDA
            if (v3_workspace) {
                for (int run = 0; run < options.runs; ++run) {
                    const auto& result = panorama::v3_run_pipeline(
                        image_a, image_b, *v3_workspace);
                    accumulate_result(result);
                }
                final_result = &v3_workspace->result();
            } else
        #endif
        {
            for (int run = 0; run < options.runs; ++run) {
                auto result = run_pipeline(image_a, image_b);
                accumulate_result(result);

                // Retain only the final panorama for saving.
                if (run == options.runs - 1) {
                    owned_final_result = std::move(result);
                }
            }
            final_result = &owned_final_result;
        }

        const double count = static_cast<double>(options.runs);

        for (double& stage_ms : accumulated.stage_ms) {
            stage_ms /= count;
        }

        accumulated.total_ms /= count;

        // Save once, after all measured runs finish.
        panorama::save_rgb_png(
            options.output,
            final_result->panorama
        );

        #ifdef ENABLE_CUDA
            if (v3_workspace) {
                // Saving has consumed the pinned bytes. Teardown is kept out of
                // the pipeline mean and reported separately.
                (void)v3_workspace->release_registration();
            }
        #endif

        constexpr std::array<const char*, 6> stage_names{
            "Preprocessing",
            "Keypoint detection",
            "Descriptor extraction",
            "Matching",
            "Homography estimation",
            "Warping and blending"
        };

        std::cout << std::fixed << std::setprecision(3);

        for (std::size_t stage = 0; stage < 6; ++stage) {
            std::cout
                << "Stage " << stage + 1
                << " (" << stage_names[stage] << "): "
                << accumulated.stage_ms[stage]
                << " ms average\n";
        }

        std::cout
            << "Pipeline total: "
            << accumulated.total_ms << " ms average\n"
            << "Pipeline minimum: "
            << minimum_total_ms << " ms\n";

        #ifdef ENABLE_CUDA
            if (v3_workspace) {
                std::cout
                    << "First panorama (includes registration): "
                    << v3_first_panorama_ms << " ms\n"
                    << "Pinned host registrations: "
                    << v3_workspace->registration_count() << '\n'
                    << "Pinned registration setup: "
                    << v3_workspace->registration_ms() << " ms\n"
                    << "Pinned registration teardown: "
                    << v3_workspace->unregistration_ms() << " ms\n";
            }
        #endif

        std::cout
            << "Keypoints A: " << final_result->keypoints_a << '\n'
            << "Keypoints B: " << final_result->keypoints_b << '\n'
            << "Matches: " << final_result->match_count << '\n'
            << "Inliers: "
            << final_result->homography.inlier_count << '\n'
            << "Panorama: "
            << final_result->panorama.width << " x "
            << final_result->panorama.height << '\n'
            << "Saved: " << options.output.u8string() << '\n';

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
