#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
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
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
};

bool loadPGM(const std::string& filename, Image& image) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) return false;

    std::string magic;
    int maxValue = 0;
    file >> magic;
    if (magic != "P5") return false;

    file >> image.width >> image.height >> maxValue;
    file.get();

    if (image.width <= 0 || image.height <= 0 || maxValue != 255) {
        return false;
    }

    const size_t count =
        static_cast<size_t>(image.width) * image.height;
    image.pixels.resize(count);

    file.read(reinterpret_cast<char*>(image.pixels.data()),
              static_cast<std::streamsize>(count));

    return file.good() ||
           static_cast<size_t>(file.gcount()) == count;
}

bool savePGM(const std::string& filename, const Image& image) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return false;

    file << "P5\n" << image.width << " "
         << image.height << "\n255\n";

    file.write(reinterpret_cast<const char*>(image.pixels.data()),
               static_cast<std::streamsize>(image.pixels.size()));
    return file.good();
}

__global__ void sobelBatch(const unsigned char* input,
                           unsigned char* output,
                           int width,
                           int height,
                           int imageCount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int imageIndex = blockIdx.z;

    if (imageIndex >= imageCount || x >= width || y >= height) {
        return;
    }

    const int imageSize = width * height;
    const int base = imageIndex * imageSize;
    const int index = base + y * width + x;

    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        output[index] = 0;
        return;
    }

    const int gx =
        -input[index - width - 1] + input[index - width + 1]
        - 2 * input[index - 1] + 2 * input[index + 1]
        - input[index + width - 1] + input[index + width + 1];

    const int gy =
        -input[index - width - 1] - 2 * input[index - width]
        - input[index - width + 1]
        + input[index + width - 1] + 2 * input[index + width]
        + input[index + width + 1];

    const float magnitude =
        sqrtf(static_cast<float>(gx * gx + gy * gy));

    output[index] = static_cast<unsigned char>(fminf(255.0f, magnitude));
}

void cpuSobel(const unsigned char* input,
              unsigned char* output,
              int width,
              int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int index = y * width + x;

            if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
                output[index] = 0;
                continue;
            }

            const int gx =
                -input[index - width - 1] + input[index - width + 1]
                - 2 * input[index - 1] + 2 * input[index + 1]
                - input[index + width - 1] + input[index + width + 1];

            const int gy =
                -input[index - width - 1] - 2 * input[index - width]
                - input[index - width + 1]
                + input[index + width - 1] + 2 * input[index + width]
                + input[index + width + 1];

            const float magnitude =
                std::sqrt(static_cast<float>(gx * gx + gy * gy));

            output[index] = static_cast<unsigned char>(
                std::min(255.0f, magnitude));
        }
    }
}

int main(int argc, char* argv[]) {
    std::string inputDir = "dataset";
    std::string outputDir = "processed";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--input-dir" && i + 1 < argc) {
            inputDir = argv[++i];
        } else if (arg == "--output-dir" && i + 1 < argc) {
            outputDir = argv[++i];
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--input-dir DIR] [--output-dir DIR]\n";
            return 1;
        }
    }

    if (!fs::exists(inputDir) || !fs::is_directory(inputDir)) {
        std::cerr << "Input directory does not exist: " << inputDir << '\n';
        return 1;
    }
    fs::create_directories(outputDir);

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    if (files.empty()) {
        std::cerr << "No PGM images found in " << inputDir << '\n';
        return 1;
    }

    std::vector<Image> images;
    for (const auto& path : files) {
        Image image;
        if (!loadPGM(path.string(), image)) {
            std::cerr << "Unable to load PGM image: " << path << '\n';
            return 1;
        }
        images.push_back(std::move(image));
    }

    const int width = images[0].width;
    const int height = images[0].height;
    for (const auto& image : images) {
        if (image.width != width || image.height != height) {
            std::cerr << "All images must have identical dimensions.\n";
            return 1;
        }
    }

    const int imageCount = static_cast<int>(images.size());
    const size_t imageSize = static_cast<size_t>(width) * height;
    const size_t totalBytes = imageSize * imageCount;

    std::vector<unsigned char> hostInput(totalBytes);
    std::vector<unsigned char> hostOutput(totalBytes);
    std::vector<unsigned char> cpuOutput(totalBytes);

    for (int i = 0; i < imageCount; ++i) {
        std::copy(images[i].pixels.begin(), images[i].pixels.end(),
                  hostInput.begin() + static_cast<size_t>(i) * imageSize);
    }

    const auto cpuStart = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < imageCount; ++i) {
        cpuSobel(hostInput.data() + static_cast<size_t>(i) * imageSize,
                 cpuOutput.data() + static_cast<size_t>(i) * imageSize,
                 width, height);
    }
    const auto cpuEnd = std::chrono::high_resolution_clock::now();

    const double cpuTime =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    unsigned char* dInput = nullptr;
    unsigned char* dOutput = nullptr;

    const auto gpuStart = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dInput), totalBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOutput), totalBytes));
    CUDA_CHECK(cudaMemcpy(dInput, hostInput.data(), totalBytes,
                          cudaMemcpyHostToDevice));

    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y,
                    imageCount);

    sobelBatch<<<grid, block>>>(dInput, dOutput, width, height, imageCount);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hostOutput.data(), dOutput, totalBytes,
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));

    const auto gpuEnd = std::chrono::high_resolution_clock::now();
    const double gpuTime =
        std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();

    const bool passed = (hostOutput == cpuOutput);

    for (int i = 0; i < imageCount; ++i) {
        Image outputImage;
        outputImage.width = width;
        outputImage.height = height;
        const auto begin = hostOutput.begin() +
                           static_cast<size_t>(i) * imageSize;
        outputImage.pixels.assign(begin, begin + imageSize);

        const std::string outputName =
            (fs::path(outputDir) / files[i].filename()).string();

        if (!savePGM(outputName, outputImage)) {
            std::cerr << "Failed to save output: " << outputName << '\n';
            return 1;
        }
    }

    std::cout << "\n========== CUDA BATCH IMAGE PROCESSING ==========\n";
    std::cout << "GPU: " << properties.name << '\n';
    std::cout << "Images processed: " << imageCount << '\n';
    std::cout << "Image dimensions: " << width << " x " << height << '\n';
    std::cout << "Total pixels: " << imageSize * imageCount << '\n';
    std::cout << "CPU execution time (ms): " << cpuTime << '\n';
    std::cout << "GPU execution time (ms): " << gpuTime << '\n';

    if (gpuTime > 0.0) {
        std::cout << "CPU/GPU speedup: " << cpuTime / gpuTime << "x\n";
    }

    std::cout << "CPU/GPU output verification: "
              << (passed ? "PASSED" : "FAILED") << '\n';
    std::cout << "Processed images saved in: " << outputDir << '\n';
    std::cout << "=================================================\n";

    return passed ? 0 : 1;
}
