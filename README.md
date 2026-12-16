# Panorama Image Stitching using CUDA

**Vietnam National University, Ho Chi Minh City**  
**University of Science**  
**Faculty of Information Technology**

**CSC14120 – Parallel Programming**  
**Final Project – Group 04**

[Video Demo](youtube.com/watch?v=fPOJ-FyfYC8&feature=youtu.be)

---

## 1. Setup Instructions

### 1.1 Software Requirements

| Software             | Requirement                |
| -------------------- | -------------------------- |
| Operating System     | Linux / Google Colab       |
| Programming Language | C++17 and CUDA C++         |
| C++ Compiler         | GCC/G++ with C++17 support |
| CUDA Toolkit         | CUDA 12.6.3 recommended    |
| CUDA Compiler        | NVCC                       |
| Build System         | GNU Make                   |
| GPU Profiler         | NVIDIA Nsight Systems      |
| Version Control      | Git                        |
| Python               | Python 3                   |

### 1.2 Libraries and Dependencies

#### C++ and CUDA Libraries

| Library              | Purpose                                               |
| -------------------- | ----------------------------------------------------- |
| CUDA Runtime API     | GPU execution, memory management and synchronization  |
| NVIDIA Thrust        | Parallel sorting, reduction, compaction and selection |
| C++ Standard Library | Data structures, mathematical operations and timing   |
| stb_image            | Input image loading                                   |
| stb_image_write      | Output panorama generation                            |

The following libraries are included in the repository:

```text
third_party/
├── stb_image.h
└── stb_image_write.h
```

CUDA Runtime and NVIDIA Thrust are provided by the CUDA Toolkit.

The stitching executable does not require OpenCV or other external
image processing libraries.

#### Python Libraries

The following Python libraries are used for dataset preparation,
validation, benchmarking and result visualization in the notebook.

| Library     | Purpose                                      |
| ----------- | -------------------------------------------- |
| NumPy       | Numerical computation                        |
| Pandas      | Result processing and comparison tables      |
| Matplotlib  | Performance charts and visualization         |
| Pillow      | Image loading and pixel-level validation     |
| OpenCV      | Dataset preparation and synthetic validation |
| pillow-heif | HEIC/HEIF image decoding                     |
| IPython     | Interactive notebook execution               |

Install the Python dependencies if necessary.

```bash
python3 -m pip install numpy pandas matplotlib pillow \
    opencv-python-headless pillow-heif ipython jupyter
```

### 1.3 Clone the Repository

Download the latest source code and dataset from the `dev_v1` branch.

```bash
git clone --branch dev_v1 --single-branch https://github.com/thienphu-1910/parallel-programming.git
```

Navigate to the project directory.

```bash
cd parallel-programming
```

To update an existing repository:

```bash
git switch dev_v1
git pull --ff-only origin dev_v1
```

The repository contains all source files, header files, build
configurations, supporting scripts and prepared input images.

### 1.4 Dataset Setup

The complete dataset is included directly in the GitHub repository
and automatically downloaded during repository cloning.

No additional dataset download or manual image preparation is required.

| Scene     | Directory          | Filename Prefix |
| --------- | ------------------ | --------------- |
| Classroom | `site1_indoor`     | `indoor`        |
| Street    | `site2_outdoor`    | `outdoor`       |
| Skyline   | `site3_custom`     | `skyline`       |
| Apartment | `challenging_pair` | `flats`         |

Each scene contains three prepared image resolutions.

| Resolution | Dimensions  | Directory          |
| ---------- | ----------- | ------------------ |
| 720p       | 1280 × 720  | `small_1280x720`   |
| 1080p      | 1920 × 1080 | `medium_1920x1080` |
| 4K         | 3840 × 2160 | `large_3840x2160`  |

The dataset follows the directory structure below.

```text
dataset/
├── site1_indoor/
├── site2_outdoor/
├── site3_custom/
└── challenging_pair/
```

Each scene directory follows the same organization.

```text
site1_indoor/
├── raw/
├── small_1280x720/
│   ├── indoor_left_1280x720.jpg
│   └── indoor_right_1280x720.jpg
├── medium_1920x1080/
│   ├── indoor_left_1920x1080.jpg
│   └── indoor_right_1920x1080.jpg
└── large_3840x2160/
    ├── indoor_left_3840x2160.jpg
    └── indoor_right_3840x2160.jpg
```

### 1.5 Linux Environment Setup

Install the required build tools on Ubuntu-based systems.

```bash
sudo apt update
sudo apt install -y build-essential git python3-pip
```

Install a compatible NVIDIA driver and CUDA Toolkit for GPU execution.

Official installation resources:

- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
- [CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)

Verify the installed environment.

```bash
nvidia-smi
nvcc --version
g++ --version
make --version
nsys --version
```

### 1.6 Google Colab Setup

Google Colab is the recommended environment for reproducing
the final experiments.

1. Open the submitted final report notebook in Google Colab.
2. Select **Runtime → Change runtime type**.
3. Select **T4 GPU**.
4. Save the runtime configuration.
5. Select **Runtime → Run all**.

The notebook automatically downloads the latest `dev_v1` branch,
retrieves the dataset, compiles the executable and executes
the benchmark experiments.

---

## 2. Compilation Commands

All compilation commands must be executed from the project root
directory containing the `Makefile`.

### 2.1 Compile All Versions

The following command compiles the complete project for the
NVIDIA Tesla T4 GPU.

```bash
make -B cuda TARGET=stitch_cpu CUDA_TARGET=stitch CUDA_ARCH=sm_75
```

The compilation generates a unified executable named `stitch`
supporting all four implementations.

| Version | Implementation                  |
| ------- | ------------------------------- |
| V0      | Sequential CPU                  |
| V1      | Basic CUDA                      |
| V2      | Tile-based Warping and Blending |
| V3      | Reusable Pinned Host Memory     |

The compilation uses:

| Compiler Option | Purpose                               |
| --------------- | ------------------------------------- |
| `-std=c++17`    | Enable C++17 features                 |
| `-O3`           | Enable compiler optimizations         |
| `-arch=sm_75`   | Target NVIDIA Turing GPU architecture |
| `-DENABLE_CUDA` | Enable CUDA implementations           |
| `-B`            | Force recompilation through Make      |

Verify the executable.

```bash
./stitch --help
```

Expected output:

```text
Usage:
  ./stitch <left_image> <right_image> <output.png> --version <0|1|2|3> [--runs N]
```

For a different NVIDIA GPU architecture, modify `CUDA_ARCH`
according to the GPU's compute capability and installed CUDA Toolkit.

### 2.2 Compile V0 Only

For systems without an NVIDIA GPU or CUDA Toolkit, the sequential
CPU implementation can be compiled separately.

#### Linux

```bash
make -B TARGET=stitch_cpu
```

Verify the executable.

```bash
./stitch_cpu --help
```

#### Windows PowerShell

Using MSYS2 UCRT64 with `g++` and `mingw32-make` available on PATH:

```powershell
mingw32-make -B TARGET=stitch_cpu.exe
```

Verify the executable.

```powershell
.\stitch_cpu.exe --help
```

The CPU-only executable supports `--version 0`.

---

## 3. Execution Instructions

### 3.1 Command-Line Interface

All four implementations use the following command-line format.

```bash
./stitch <left_image> <right_image> <output.png> --version <0|1|2|3> [--runs N]
```

| Argument        | Description                                                            |
| --------------- | ---------------------------------------------------------------------- |
| `<left_image>`  | Path to reference image A                                              |
| `<right_image>` | Path to image B, which is transformed into image A's coordinate system |
| `<output.png>`  | Destination of the resulting panorama                                  |
| `--version`     | Select the implementation version                                      |
| `--runs`        | Number of measured pipeline executions, default 5                      |

The output filename must have a lowercase `.png` extension.

The program automatically creates missing output directories.

Each execution performs one warm-up followed by the specified
number of measured pipeline executions.

Use at least five measured executions for performance benchmarking.

### 3.2 V0 – Sequential CPU

Run the sequential implementation using the Classroom 1080p pair.

```bash
./stitch dataset/site1_indoor/medium_1920x1080/indoor_left_1920x1080.jpg \
    dataset/site1_indoor/medium_1920x1080/indoor_right_1920x1080.jpg \
    indoor_1080p_v0.png --version 0 --runs 5
```

For the CPU-only build:

```bash
./stitch_cpu dataset/site1_indoor/medium_1920x1080/indoor_left_1920x1080.jpg \
    dataset/site1_indoor/medium_1920x1080/indoor_right_1920x1080.jpg \
    indoor_1080p_v0.png --version 0 --runs 5
```

### 3.3 V1 – Basic CUDA

Run the basic CUDA implementation using the same input pair.

```bash
./stitch dataset/site1_indoor/medium_1920x1080/indoor_left_1920x1080.jpg \
    dataset/site1_indoor/medium_1920x1080/indoor_right_1920x1080.jpg \
    indoor_1080p_v1.png --version 1 --runs 5
```

### 3.4 V2 – Tile-based Warping and Blending

Run the first optimized CUDA implementation.

```bash
./stitch dataset/site1_indoor/medium_1920x1080/indoor_left_1920x1080.jpg \
    dataset/site1_indoor/medium_1920x1080/indoor_right_1920x1080.jpg \
    indoor_1080p_v2.png --version 2 --runs 5
```

### 3.5 V3 – Reusable Pinned Host Memory

Run the second optimized CUDA implementation.

```bash
./stitch dataset/site1_indoor/medium_1920x1080/indoor_left_1920x1080.jpg \
    dataset/site1_indoor/medium_1920x1080/indoor_right_1920x1080.jpg \
    indoor_1080p_v3.png --version 3 --runs 5
```

### 3.6 Additional Execution Examples

#### Street – 720p

```bash
./stitch dataset/site2_outdoor/small_1280x720/outdoor_left_1280x720.jpg \
    dataset/site2_outdoor/small_1280x720/outdoor_right_1280x720.jpg \
    outdoor_720p_v3.png --version 3 --runs 5
```

#### Skyline – 4K

```bash
./stitch dataset/site3_custom/large_3840x2160/skyline_left_3840x2160.jpg \
    dataset/site3_custom/large_3840x2160/skyline_right_3840x2160.jpg \
    skyline_4k_v3.png --version 3 --runs 5
```

#### Apartment – 1080p

```bash
./stitch dataset/challenging_pair/medium_1920x1080/flats_left_1920x1080.jpg \
    dataset/challenging_pair/medium_1920x1080/flats_right_1920x1080.jpg \
    flats_1080p_v3.png --version 3 --runs 5
```

### 3.7 GPU Profiling

NVIDIA Nsight Systems can be used to collect GPU kernel execution
times and memory transfer measurements.

Generate a profiling report for V3 using the Skyline 4K pair.

```bash
nsys profile --trace=cuda --force-overwrite=true \
    -o skyline_4k_v3 \
    ./stitch \
    dataset/site3_custom/large_3840x2160/skyline_left_3840x2160.jpg \
    dataset/site3_custom/large_3840x2160/skyline_right_3840x2160.jpg \
    skyline_4k_v3_profile.png \
    --version 3 --runs 5
```

Display GPU activity statistics.

```bash
nsys stats --report cuda_gpu_trace skyline_4k_v3.nsys-rep
```

Export profiling results to CSV.

```bash
nsys stats --report cuda_gpu_trace \
    --format csv skyline_4k_v3.nsys-rep \
    > skyline_4k_v3_trace.csv
```

Profiling experiments are performed separately from ordinary
benchmark executions to avoid introducing profiler overhead
into end-to-end performance comparisons.

---

## 4. Hardware Requirements

### 4.1 Reference Hardware Configuration

The GPU experiments were conducted using Google Colab with
the following reference hardware configuration.

| Component               | Specification             |
| ----------------------- | ------------------------- |
| Execution Platform      | Google Colab              |
| GPU Model               | NVIDIA Tesla T4           |
| GPU Architecture        | Turing                    |
| CUDA Compute Capability | 7.5                       |
| GPU Memory              | 16 GB GDDR6               |
| CUDA Compilation Target | `sm_75`                   |
| Host Memory             | 12 GB or more recommended |
| CPU Architecture        | x86-64                    |

### 4.2 Hardware Requirements by Version

| Version | CPU Required | NVIDIA GPU Required | CUDA Toolkit Required |
| ------- | ------------ | ------------------- | --------------------- |
| V0      | Yes          | No                  | No                    |
| V1      | Yes          | Yes                 | Yes                   |
| V2      | Yes          | Yes                 | Yes                   |
| V3      | Yes          | Yes                 | Yes                   |

V0 can operate independently using the CPU-only build.

V1, V2 and V3 require a compatible CUDA-capable NVIDIA GPU,
NVIDIA driver and CUDA Toolkit.

### 4.3 Memory Requirements

Memory consumption depends on the input resolution, number of
detected features and dimensions of the output panorama.

The processing pipeline requires memory for:

- Original RGB input images.
- Grayscale and Gaussian-filtered images.
- Harris response maps.
- Keypoints and BRIEF descriptors.
- Feature matching results.
- RANSAC hypotheses and inlier information.
- Output panorama buffers.
- Intermediate GPU processing buffers.

V3 additionally requires sufficient host memory to accommodate
the registered pinned output buffer.

Large output panoramas may require substantially more memory
than either original input image.

The reported hardware configuration is a reference environment.
The minimum memory requirement depends on the input images and
resulting panorama geometry.

Verify the available GPU memory using:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
```

---

## 5. Expected Outputs

### 5.1 Panorama Images

Each successful execution generates one RGB panorama in PNG format.

The four Classroom example commands produce the following files.

```text
indoor_1080p_v0.png
indoor_1080p_v1.png
indoor_1080p_v2.png
indoor_1080p_v3.png
```

The panorama dimensions are determined dynamically from the
estimated homography and output bounding box.

The expected panorama should contain:

- Image A in the reference coordinate system.
- Image B transformed into image A's coordinate system.
- Blended overlapping regions.
- Black pixels in regions outside both projected images.

The GPU implementations are expected to produce panoramas
consistent with the sequential CPU reference.

### 5.2 Console Output

Each execution reports the following information.

| Output Field     | Description                             |
| ---------------- | --------------------------------------- |
| Version          | Selected implementation                 |
| Image A          | Dimensions of the first input image     |
| Image B          | Dimensions of the second input image    |
| Timed runs       | Number of measured executions           |
| Stage timer      | CPU wall clock or CUDA events           |
| Stage 1          | Average preprocessing time              |
| Stage 2          | Average keypoint detection time         |
| Stage 3          | Average descriptor extraction time      |
| Stage 4          | Average feature matching time           |
| Stage 5          | Average homography estimation time      |
| Stage 6          | Average warping and blending time       |
| Pipeline total   | Average end-to-end execution time       |
| Pipeline minimum | Minimum measured execution time         |
| Keypoints A      | Number of detected keypoints in image A |
| Keypoints B      | Number of detected keypoints in image B |
| Matches          | Number of accepted feature matches      |
| Inliers          | Number of RANSAC inliers                |
| Panorama         | Output panorama dimensions              |
| Saved            | Output image location                   |

V3 additionally reports the following measurements.

| Output Field                 | Description                                         |
| ---------------------------- | --------------------------------------------------- |
| First panorama               | First execution time, including memory registration |
| Pinned host registrations    | Number of host memory registrations                 |
| Pinned registration setup    | Memory registration overhead                        |
| Pinned registration teardown | Memory unregistration overhead                      |

All execution times are reported in milliseconds.

### 5.3 Sample Console Output

The following example is taken from the recorded V3
Classroom 1080p experiment on an NVIDIA Tesla T4.

```text
Version: V3, reusable pinned host output
Image A: 1920 x 1080
Image B: 1920 x 1080
Timed runs: 5
Stage timer: CUDA events
Stage 1 (Preprocessing): 3.351 ms average
Stage 2 (Keypoint detection): 2.377 ms average
Stage 3 (Descriptor extraction): 0.198 ms average
Stage 4 (Matching): 0.336 ms average
Stage 5 (Homography estimation): 7.974 ms average
Stage 6 (Warping and blending): 6.572 ms average
Pipeline total: 27.353 ms average
Pipeline minimum: 24.603 ms
First panorama (includes registration): 41.175 ms
Pinned host registrations: 1
Pinned registration setup: 0.781 ms
Pinned registration teardown: 0.449 ms
Keypoints A: 510
Keypoints B: 392
Matches: 155
Inliers: 144
Panorama: 3086 x 1596
Saved: indoor_1080p_v3.png
```

Actual execution times may vary depending on the hardware,
available memory, system workload and runtime environment.

### 5.4 Profiling Outputs

The Nsight Systems profiling example generates the following files.

| File                        | Description                            |
| --------------------------- | -------------------------------------- |
| `skyline_4k_v3.nsys-rep`    | NVIDIA Nsight Systems profiling report |
| `skyline_4k_v3_trace.csv`   | Exported CUDA activity measurements    |
| `skyline_4k_v3_profile.png` | Panorama generated during profiling    |

### 5.5 Notebook Outputs

Executing the complete final report notebook generates:

- Panorama images for all four implementations.
- Per-stage execution time tables.
- Average and minimum pipeline execution times.
- GPU correctness validation tables.
- Kernel and memory transfer measurements.
- Speedup comparison tables.
- Performance visualization charts.
- Side-by-side panorama galleries.
- Exported benchmark results and execution logs.

The notebook prints the locations of the generated results
archive and full-resolution panorama images after execution.
