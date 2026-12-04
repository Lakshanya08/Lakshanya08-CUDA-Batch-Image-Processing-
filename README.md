# GPU-Accelerated Batch Image Processing Using CUDA

## 1. Project Overview

GPU-Accelerated Batch Image Processing Using CUDA is a parallel computing project developed using CUDA C++ and Python.

The project implements the Sobel Edge Detection algorithm to process a batch of 200 grayscale images, each having a resolution of 256 × 256 pixels.

A custom CUDA kernel performs parallel pixel processing using NVIDIA GPU threads. A CPU reference implementation is also included to verify the correctness of the GPU-generated images.

The project measures CPU and GPU execution times and evaluates the performance of GPU acceleration.

## 2. Project Objectives

- Implement image processing using CUDA C++.
- Develop a custom CUDA kernel for Sobel edge detection.
- Generate and process 200 grayscale images.
- Perform batch image processing using GPU parallelism.
- Compare CPU and GPU execution times.
- Validate GPU results against CPU reference results.
- Save processed images for visual inspection.

## 3. Problem Statement

Traditional CPU-based image processing can become computationally expensive when processing large numbers of images. Processing individual pixels sequentially can increase execution time.

This project addresses this problem by using CUDA parallel computing to process multiple image pixels simultaneously on an NVIDIA GPU.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| CUDA C++ | GPU parallel programming |
| NVIDIA CUDA Toolkit | CUDA compilation |
| Python | Dataset generation |
| NumPy | Image data generation |
| Matplotlib | Image visualization |
| Google Colab | Development and execution |
| GitHub | Source code management |

## 5. System Architecture

```text
              START
                |
                v
       Generate 200 Images
                |
                v
        Load Image Dataset
                |
                v
       Allocate GPU Memory
                |
                v
       Transfer CPU to GPU
                |
                v
        Launch CUDA Kernel
                |
                v
        Sobel Edge Detection
                |
                v
       Transfer GPU to CPU
                |
                v
       CPU Reference Testing
                |
                v
        Validate GPU Output
                |
                v
       Save Processed Images
                |
                v
       Compare Execution Time
                |
                v
               END
```

## 6. Sobel Edge Detection Algorithm

The Sobel operator detects edges by calculating changes in pixel intensity.

Horizontal gradient:

```text
-1   0   1
-2   0   2
-1   0   1
```

Vertical gradient:

```text
-1  -2  -1
 0   0   0
 1   2   1
```

The edge magnitude is calculated using:

```text
G = sqrt(Gx * Gx + Gy * Gy)
```

The resulting magnitude is converted into an 8-bit grayscale pixel value.

## 7. Google Colab Setup

The project was designed to run in Google Colab using an NVIDIA GPU.

### Step 1: Enable GPU

1. Open Google Colab.
2. Select Runtime.
3. Select Change runtime type.
4. Choose an available GPU runtime.
5. Save the settings.

### Step 2: Check GPU Availability

```python
!nvidia-smi
```

### Step 3: Check CUDA Compiler

```python
!nvcc --version
```

### Step 4: Install Python Dependencies

```python
!pip install -q numpy matplotlib
```

### Step 5: Create Project Folders

```python
import os

os.makedirs("cuda_image_project/src", exist_ok=True)
os.makedirs("cuda_image_project/scripts", exist_ok=True)
os.makedirs("cuda_image_project/dataset", exist_ok=True)
os.makedirs("cuda_image_project/processed", exist_ok=True)

%cd cuda_image_project
```

## 8. Dataset Generation Program

File: `scripts/generate_dataset.py`

This Python program generates 200 synthetic grayscale images of size 256 × 256 pixels in PGM format.

```python
import os
import numpy as np

OUTPUT_DIR = "dataset"
NUM_IMAGES = 200
WIDTH = 256
HEIGHT = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)

for i in range(NUM_IMAGES):

    image = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    # Generate a random background
    image[:] = rng.integers(20, 100)

    # Add horizontal and vertical patterns
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if (x + y + i) % 45 < 3:
                image[y, x] = 220

    # Add random noise
    noise = rng.integers(
        0, 30, size=(HEIGHT, WIDTH), dtype=np.uint8
    )

    image = np.clip(
        image.astype(np.int16) + noise.astype(np.int16),
        0,
        255
    ).astype(np.uint8)

    # Save PGM image
    filename = os.path.join(
        OUTPUT_DIR, f"image_{i:03d}.pgm"
    )

    with open(filename, "wb") as f:
        f.write(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode())
        f.write(image.tobytes())

print(f"SUCCESS: {NUM_IMAGES} images generated!")
```

### Dataset Generation Command

```python
!python3 scripts/generate_dataset.py
```

## 9. Complete CUDA C++ Program

File: `src/batch_sobel.cu`

This program contains:

- PGM image loading.
- PGM image saving.
- CUDA GPU memory allocation.
- CUDA Sobel edge detection kernel.
- CPU reference implementation.
- GPU and CPU output verification.
- Execution time measurement.
- Batch image processing.

```cpp
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if (error != cudaSuccess) {                           \
            std::cerr << "CUDA Error: "                        \
                      << cudaGetErrorString(error) << '\n';   \
            return 1;                                         \
        }                                                     \
    } while (0)

struct Image {
    int width;
    int height;
    std::vector<unsigned char> pixels;
};

bool loadPGM(const std::string& filename, Image& image) {
    std::ifstream file(filename, std::ios::binary);

    if (!file) {
        return false;
    }

    std::string magic;
    int maxValue;

    file >> magic;

    if (magic != "P5") {
        return false;
    }

    file >> image.width >> image.height >> maxValue;
    file.get();

    if (image.width <= 0 || image.height <= 0 ||
        maxValue != 255) {
        return false;
    }

    size_t count =
        static_cast<size_t>(image.width) * image.height;

    image.pixels.resize(count);

    file.read(
        reinterpret_cast<char*>(image.pixels.data()),
        static_cast<std::streamsize>(count)
    );

    return file.good() ||
           static_cast<size_t>(file.gcount()) == count;
}

bool savePGM(
    const std::string& filename,
    const Image& image
) {
    std::ofstream file(filename, std::ios::binary);

    if (!file) {
        return false;
    }

    file << "P5\n"
         << image.width << " "
         << image.height << "\n255\n";

    file.write(
        reinterpret_cast<const char*>(image.pixels.data()),
        static_cast<std::streamsize>(image.pixels.size())
    );

    return file.good();
}

__global__ void sobelBatch(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int imageCount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int imageIndex = blockIdx.z;

    if (imageIndex >= imageCount ||
        x >= width || y >= height) {
        return;
    }

    int imageSize = width * height;
    int base = imageIndex * imageSize;

    int index = base + y * width + x;

    if (x == 0 || y == 0 ||
        x == width - 1 || y == height - 1) {
        output[index] = 0;
        return;
    }

    int gx =
        -input[index - width - 1]
        +input[index - width + 1]
        -2 * input[index - 1]
        +2 * input[index + 1]
        -input[index + width - 1]
        +input[index + width + 1];

    int gy =
        -input[index - width - 1]
        -2 * input[index - width]
        -input[index - width + 1]
        +input[index + width - 1]
        +2 * input[index + width]
        +input[index + width + 1];

    float magnitude = sqrtf(
        static_cast<float>(gx * gx + gy * gy)
    );

    output[index] = static_cast<unsigned char>(
        fminf(255.0f, magnitude)
    );
}

void cpuSobel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {

            int index = y * width + x;

            if (x == 0 || y == 0 ||
                x == width - 1 || y == height - 1) {
                output[index] = 0;
                continue;
            }

            int gx =
                -input[index - width - 1]
                +input[index - width + 1]
                -2 * input[index - 1]
                +2 * input[index + 1]
                -input[index + width - 1]
                +input[index + width + 1];

            int gy =
                -input[index - width - 1]
                -2 * input[index - width]
                -input[index - width + 1]
                +input[index + width - 1]
                +2 * input[index + width]
                +input[index + width + 1];

            float magnitude = std::sqrt(
                static_cast<float>(gx * gx + gy * gy)
            );

            output[index] =
                static_cast<unsigned char>(
                    std::min(255.0f, magnitude)
                );
        }
    }
}

int main(int argc, char* argv[]) {

    std::string inputDir = "dataset";
    std::string outputDir = "processed";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--input-dir" && i + 1 < argc) {
            inputDir = argv[++i];
        }
        else if (arg == "--output-dir" && i + 1 < argc) {
            outputDir = argv[++i];
        }
    }

    fs::create_directories(outputDir);

    std::vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file() &&
            entry.path().extension() == ".pgm") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    if (files.empty()) {
        std::cerr << "No PGM images found.\n";
        return 1;
    }

    std::vector<Image> images;

    for (const auto& path : files) {
        Image image;

        if (!loadPGM(path.string(), image)) {
            std::cerr << "Unable to load: "
                      << path << '\n';
            return 1;
        }

        images.push_back(std::move(image));
    }

    int width = images[0].width;
    int height = images[0].height;

    for (const auto& image : images) {
        if (image.width != width ||
            image.height != height) {
            std::cerr << "All images must have equal dimensions.\n";
            return 1;
        }
    }

    int imageCount = static_cast<int>(images.size());

    size_t imageSize =
        static_cast<size_t>(width) * height;

    size_t totalBytes = imageSize * imageCount;

    std::vector<unsigned char> hostInput(totalBytes);
    std::vector<unsigned char> hostOutput(totalBytes);
    std::vector<unsigned char> cpuOutput(totalBytes);

    for (int i = 0; i < imageCount; ++i) {
        std::copy(
            images[i].pixels.begin(),
            images[i].pixels.end(),
            hostInput.begin() + i * imageSize
        );
    }

    // CPU reference execution
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < imageCount; ++i) {
        cpuSobel(
            hostInput.data() + i * imageSize,
            cpuOutput.data() + i * imageSize,
            width,
            height
        );
    }

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(
            cpuEnd - cpuStart
        ).count();

    // GPU processing
    int device = 0;
    cudaDeviceProp properties;

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    unsigned char* dInput = nullptr;
    unsigned char* dOutput = nullptr;

    auto gpuStart = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&dInput), totalBytes
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&dOutput), totalBytes
    ));

    CUDA_CHECK(cudaMemcpy(
        dInput,
        hostInput.data(),
        totalBytes,
        cudaMemcpyHostToDevice
    ));

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y,
        imageCount
    );

    sobelBatch<<<grid, block>>>(
        dInput,
        dOutput,
        width,
        height,
        imageCount
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        hostOutput.data(),
        dOutput,
        totalBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));

    auto gpuEnd = std::chrono::high_resolution_clock::now();

    double gpuTime =
        std::chrono::duration<double, std::milli>(
            gpuEnd - gpuStart
        ).count();

    // Verify CPU and GPU results
    bool passed = (hostOutput == cpuOutput);

    // Save output images
    for (int i = 0; i < imageCount; ++i) {
        Image outputImage;

        outputImage.width = width;
        outputImage.height = height;

        outputImage.pixels.assign(
            hostOutput.begin() + i * imageSize,
            hostOutput.begin() + (i + 1) * imageSize
        );

        std::string outputName =
            (fs::path(outputDir) /
             files[i].filename()).string();

        if (!savePGM(outputName, outputImage)) {
            std::cerr << "Failed to save: "
                      << outputName << '\n';
            return 1;
        }
    }

    std::cout << "\n========== CUDA BATCH IMAGE PROCESSING ==========\n";

    std::cout << "GPU: " << properties.name << '\n';
    std::cout << "Images processed: " << imageCount << '\n';
    std::cout << "Image dimensions: "
              << width << " x " << height << '\n';

    std::cout << "Total pixels: "
              << imageSize * imageCount << '\n';

    std::cout << "CPU execution time (ms): "
              << cpuTime << '\n';

    std::cout << "GPU execution time (ms): "
              << gpuTime << '\n';

    if (gpuTime > 0.0) {
        std::cout << "CPU/GPU speedup: "
                  << cpuTime / gpuTime << "x\n";
    }

    std::cout << "CPU/GPU output verification: "
              << (passed ? "PASSED" : "FAILED")
              << '\n';

    std::cout << "Processed images saved in: "
              << outputDir << '\n';

    std::cout << "=================================================\n";

    return passed ? 0 : 1;
}
```

## 10. Makefile

File: `Makefile`

```makefile
NVCC = nvcc
TARGET = batch_sobel
SOURCE = src/batch_sobel.cu

all:
	$(NVCC) -O3 -std=c++17 $(SOURCE) -o $(TARGET)

clean:
	rm -f $(TARGET)

run: all
	./$(TARGET) --input-dir dataset --output-dir processed
```

## 11. .gitignore

File: `.gitignore`

```text
batch_sobel
*.o
*.out
.venv/
__pycache__/
.ipynb_checkpoints/
```

## 12. Compilation and Execution

Compile the CUDA program:

```bash
make
```

Run the program:

```bash
./batch_sobel --input-dir dataset --output-dir processed
```

Clean the executable:

```bash
make clean
```

## 13. Output and Execution Evidence

<img width="870" height="396" alt="image" src="https://github.com/user-attachments/assets/cce6efc2-198e-4d53-9f99-453d03410edc" />


## 14. Sample Execution Output Format

The following is an example of the output format. Replace the placeholders with your actual Colab execution results.

```text
========== CUDA BATCH IMAGE PROCESSING ==========

GPU: [Your NVIDIA GPU]
Images processed: 200
Image dimensions: 256 x 256
Total pixels: 13107200

CPU execution time (ms): [Actual CPU time]
GPU execution time (ms): [Actual GPU time]
CPU/GPU speedup: [Actual speedup]x

CPU/GPU output verification: PASSED
Processed images saved in: processed

=================================================
```

<img width="856" height="502" alt="image" src="https://github.com/user-attachments/assets/038c2cd6-e869-4fb4-a9b4-c9b858e5e86a" />


## 15. Performance Analysis

The project compares the CPU reference implementation with the CUDA GPU implementation.

The speedup is calculated using:

```text
Speedup = CPU Execution Time / GPU Execution Time
```

A speedup greater than 1 indicates that GPU execution was faster in the measured test.

GPU performance depends on the number of images, image resolution, GPU hardware, kernel launch overhead, and memory transfer time.

The execution results should be evaluated using the actual timings obtained in Google Colab.

## 16. Applications

- Industrial visual inspection.
- Automated quality inspection.
- Computer vision.
- Image preprocessing.
- Manufacturing inspection systems.
- Medical image processing.
- Large-scale image analysis.

## 17. Challenges and Learning Outcomes

This project provides practical experience in:

- CUDA kernel programming.
- GPU thread indexing.
- Parallel image processing.
- GPU memory allocation.
- CPU-to-GPU and GPU-to-CPU data transfer.
- Batch processing.
- CUDA compilation using NVCC.
- CPU and GPU result verification.
- Performance measurement.

An important observation is that GPU execution includes kernel launch and memory transfer overhead. Therefore, GPU execution is not guaranteed to be faster for every small workload.

## 18. Future Enhancements

- Increase the number of images and image resolution.
- Implement additional image processing algorithms.
- Optimize pixel access using CUDA shared memory.
- Support JPEG and PNG image formats.
- Develop a graphical user interface.
- Integrate machine learning for automated defect classification.
- Deploy the system as a web application.

## 19. Conclusion

This project demonstrates GPU-accelerated batch image processing using CUDA C++ and the Sobel Edge Detection algorithm.

By assigning individual image pixels to CUDA threads, the system performs parallel image processing on an NVIDIA GPU.

The project also includes a CPU reference implementation for output validation and execution-time measurements for performance evaluation.

Overall, this project demonstrates practical applications of CUDA programming, GPU parallel computing, image processing, memory management, and performance analysis.

## 20. Project Information

**Project Title:** GPU-Accelerated Batch Image Processing Using CUDA

**Project Category:** CUDA at Scale Independent Project

**Programming Language:** CUDA C++ and Python

**Development Environment:** Google Colab

**GPU Platform:** NVIDIA GPU

**Repository Name:** CUDA-Batch-Image-Processing

**Author:** Lakshanya.N

**Institution:** Saveetha Engineering College

---
