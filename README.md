# GPU-Accelerated Image Processing Using CUDA

<p align="center">
  <b>GPU Specialization Capstone Project</b><br>
  Parallel Computing | CUDA C++ | Image Processing | GPU Acceleration
</p>

---

## 1. Project Overview

GPU-Accelerated Image Processing Using CUDA is a parallel computing project developed to improve the performance and efficiency of digital image processing using NVIDIA CUDA technology.

The project implements the Sobel edge detection algorithm using CUDA C++ to identify edges and boundaries in grayscale images. It utilizes GPU parallel processing, where multiple threads simultaneously perform image pixel computations, reducing processing time for suitable workloads compared with conventional CPU-based processing.

The system processes a dataset of 200 synthetic grayscale images, each with a resolution of 256 × 256 pixels. Two implementations are developed: CPU-based image processing using Python and NumPy, and GPU-based image processing using CUDA C++.

The execution times of both implementations are measured and compared to evaluate GPU acceleration. The project also verifies output correctness and generates performance graphs to visualize the results.

Google Colab is used as the development environment to access cloud-based NVIDIA GPU resources without requiring a dedicated physical GPU on the local computer.

## 2. Project Objective

The primary objective is to design and implement an efficient GPU-based image processing system using CUDA C++ and demonstrate the advantages of parallel computing over traditional CPU-based image processing.

### Specific Objectives

- Implement Sobel edge detection using CUDA C++.
- Utilize GPU parallel processing to execute image operations simultaneously.
- Generate and process 200 grayscale images.
- Develop CPU and GPU implementations for comparison.
- Measure CPU execution time and GPU execution time.
- Evaluate GPU kernel performance and end-to-end processing time.
- Verify the correctness of CPU and GPU output images.
- Generate performance comparison graphs.
- Demonstrate CUDA programming using Google Colab.

## 3. Problem Statement

Traditional CPU-based image processing can become computationally expensive when processing large image datasets or performing repetitive pixel-level operations.

Since image processing involves computations across thousands or millions of pixels, executing these operations sequentially or with limited parallelism can increase processing time.

This project addresses the problem by implementing GPU-based parallel image processing using NVIDIA CUDA. It distributes pixel-level computations across multiple GPU threads, enabling simultaneous processing and providing an opportunity to improve computational performance.

## 4. Proposed System

The proposed system uses CUDA C++ to implement the Sobel edge detection algorithm.

The input images are generated as grayscale images and loaded into CPU memory. The image data is transferred to GPU memory, where CUDA threads independently process individual pixels.

Each CUDA thread calculates the horizontal and vertical gradients using Sobel operators. The resulting gradient magnitude identifies the edges present in the image.

After GPU processing, the output data is transferred back to CPU memory and saved as an image.

The system also executes a CPU-based Sobel implementation and compares the processing results and execution times.

## 5. System Architecture

```text
              START
                |
                v
       Generate Image Dataset
                |
                v
       Convert Images to Grayscale
                |
                v
          Load Image Data
                |
         +------+------+
         |             |
         v             v
     CPU Processing   GPU Processing
         |             |
         v             v
     NumPy Sobel     CUDA Kernel
         |             |
         |        GPU Thread Execution
         |             |
         |        Calculate Gx and Gy
         |             |
         |        Generate Edge Image
         |             |
         |        Copy Output to CPU
         |             |
         +------+------+
                |
                v
       Compare Processing Results
                |
                v
       Measure Execution Time
                |
                v
       Generate Performance Graph
                |
                v
          Save Output Images
                |
                v
               END
```

## 6. Technologies and Tools

| Technology | Purpose |
|---|---|
| NVIDIA CUDA C++ | GPU parallel programming |
| NVIDIA GPU | Parallel image computation |
| Google Colab | Cloud-based execution |
| Python | Dataset generation and analysis |
| NumPy | Numerical computation |
| OpenCV | Image processing and image handling |
| Matplotlib | Graphs and image visualization |
| Pandas | Benchmark data analysis |
| GitHub | Source code management |

## 7. Hardware and Software Requirements

### Hardware Requirements

- Computer or laptop
- Internet connection
- NVIDIA GPU provided through Google Colab
- Sufficient Google Colab runtime resources

### Software Requirements

- Python 3
- Google Colab
- CUDA Toolkit and NVIDIA CUDA compiler (`nvcc`)
- NumPy
- OpenCV
- Matplotlib
- Pandas

**Note:** A physical NVIDIA GPU is not required on the local laptop. Google Colab can provide a cloud GPU when available.

## 8. Project Modules

### Module 1: Input Image Generation

Generates 200 synthetic grayscale images with a resolution of 256 × 256 pixels.

### Module 2: CPU Image Processing

Implements Sobel edge detection using Python and NumPy.

### Module 3: GPU Image Processing

Implements Sobel edge detection using CUDA C++ and GPU threads.

### Module 4: GPU Memory Management

Transfers input image data from CPU memory to GPU memory and transfers the processed results back to CPU memory.

### Module 5: Performance Analysis

Measures CPU processing time, GPU kernel execution time, and GPU end-to-end processing time.

### Module 6: Output Visualization

Displays the original grayscale image and its edge-detected output.

### Module 7: Result Validation

Compares CPU and GPU output images to verify processing correctness.

---

# 9. Algorithm – Sobel Edge Detection

The Sobel operator is an image processing algorithm used to detect edges by calculating changes in image intensity.

It uses two convolution matrices.

### Horizontal Gradient (Gx)

```text
-1   0   1
-2   0   2
-1   0   1
```

### Vertical Gradient (Gy)

```text
-1  -2  -1
 0   0   0
 1   2   1
```

### Edge Magnitude

The edge magnitude is calculated using:

```text
G = sqrt(Gx² + Gy²)
```

The resulting magnitude is clipped to the range 0–255 for an 8-bit grayscale image.

---

# 10. Complete Source Code

## A. CUDA Program – sobel.cu

This program performs Sobel edge detection using CUDA parallel threads.

```cpp
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " \
                  << cudaGetErrorString(err) << std::endl; \
        return 1; \
    } \
} while (0)

__global__ void sobel_kernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    if (x == 0 || y == 0 ||
        x == width - 1 || y == height - 1) {
        output[idx] = 0;
        return;
    }

    int p00 = input[(y-1)*width + (x-1)];
    int p01 = input[(y-1)*width + x];
    int p02 = input[(y-1)*width + (x+1)];

    int p10 = input[y*width + (x-1)];
    int p12 = input[y*width + (x+1)];

    int p20 = input[(y+1)*width + (x-1)];
    int p21 = input[(y+1)*width + x];
    int p22 = input[(y+1)*width + (x+1)];

    int gx = -p00 + p02
             - 2*p10 + 2*p12
             - p20 + p22;

    int gy = -p00 - 2*p01 - p02
             + p20 + 2*p21 + p22;

    int magnitude = (int)sqrtf(
        float(gx * gx + gy * gy)
    );

    output[idx] = (unsigned char)
        (magnitude > 255 ? 255 : magnitude);
}

int main(int argc, char** argv) {

    if (argc != 5) {
        std::cerr << "Usage: ./sobel width height input.raw output.raw\n";
        return 2;
    }

    int width = std::atoi(argv[1]);
    int height = std::atoi(argv[2]);

    if (width < 3 || height < 3) {
        std::cerr << "Invalid image dimensions\n";
        return 2;
    }

    size_t bytes = (size_t)width * height;

    std::vector<unsigned char> input(bytes);
    std::vector<unsigned char> output(bytes);

    std::ifstream in(argv[3], std::ios::binary);

    if (!in) {
        std::cerr << "Input file error\n";
        return 1;
    }

    in.read(
        reinterpret_cast<char*>(input.data()),
        bytes
    );

    if (in.gcount() != (std::streamsize)bytes) {
        std::cerr << "Incorrect input file size\n";
        return 1;
    }

    in.close();

    unsigned char *d_input = nullptr;
    unsigned char *d_output = nullptr;

    CUDA_CHECK(cudaMalloc(
        (void**)&d_input, bytes
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_output, bytes
    ));

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto total_start =
        std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMemcpy(
        d_input,
        input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    dim3 threads(16, 16);

    dim3 blocks(
        (width + 15) / 16,
        (height + 15) / 16
    );

    CUDA_CHECK(cudaEventRecord(start));

    sobel_kernel<<<blocks, threads>>>(
        d_input,
        d_output,
        width,
        height
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernel_ms = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &kernel_ms, start, stop
    ));

    CUDA_CHECK(cudaMemcpy(
        output.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    auto total_end =
        std::chrono::high_resolution_clock::now();

    std::ofstream out(argv[4], std::ios::binary);

    if (!out) {
        std::cerr << "Output file error\n";
        return 1;
    }

    out.write(
        reinterpret_cast<char*>(output.data()),
        bytes
    );

    out.close();

    double total_ms =
        std::chrono::duration<double, std::milli>(
            total_end - total_start
        ).count();

    std::cout << "GPU_KERNEL_MS=" << kernel_ms << "\n";
    std::cout << "GPU_TOTAL_MS=" << total_ms << "\n";

    std::cout << "IMAGE_WIDTH=" << width << "\n";
    std::cout << "IMAGE_HEIGHT=" << height << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

## B. CPU Sobel Program – cpu_sobel.py

This program performs Sobel edge detection using NumPy.

```python
import numpy as np

def sobel_cpu(image):

    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            "Expected a 2-D uint8 grayscale image"
        )

    img = image.astype(np.int32)

    output = np.zeros_like(
        image, dtype=np.uint8
    )

    p00 = img[:-2, :-2]
    p01 = img[:-2, 1:-1]
    p02 = img[:-2, 2:]

    p10 = img[1:-1, :-2]
    p12 = img[1:-1, 2:]

    p20 = img[2:, :-2]
    p21 = img[2:, 1:-1]
    p22 = img[2:, 2:]

    gx = (
        -p00 + p02
        - 2*p10 + 2*p12
        - p20 + p22
    )

    gy = (
        -p00 - 2*p01 - p02
        + p20 + 2*p21 + p22
    )

    magnitude = np.sqrt(
        gx.astype(np.float32)**2 +
        gy.astype(np.float32)**2
    )

    output[1:-1, 1:-1] = np.clip(
        magnitude, 0, 255
    ).astype(np.uint8)

    return output
```

## C. GPU Benchmark Program – gpu_benchmark.py

This program executes the compiled CUDA program and collects GPU timing information.

```python
from pathlib import Path
import re
import subprocess
import numpy as np

def run_cuda(executable, image, output_path):

    image = np.ascontiguousarray(
        image, dtype=np.uint8
    )

    height, width = image.shape

    input_file = Path("input_temp.raw")

    output_file = Path(output_path).with_suffix(".raw")

    image.tofile(input_file)

    result = subprocess.run(
        [
            str(executable),
            str(width),
            str(height),
            str(input_file),
            str(output_file)
        ],
        check=True,
        capture_output=True,
        text=True
    )

    text = result.stdout

    kernel_time = float(
        re.search(
            r"GPU_KERNEL_MS=([0-9.eE+-]+)",
            text
        ).group(1)
    )

    total_time = float(
        re.search(
            r"GPU_TOTAL_MS=([0-9.eE+-]+)",
            text
        ).group(1)
    )

    output = np.fromfile(
        output_file,
        dtype=np.uint8
    ).reshape(height, width)

    return output, kernel_time, total_time
```

---

# 11. Installation and Execution

## Step 1: Open Google Colab

Visit:

https://colab.research.google.com/

Create a new notebook.

## Step 2: Enable GPU

Navigate to:

Runtime → Change runtime type → Hardware accelerator → T4 GPU

Select Save.

GPU availability depends on Colab resource limits.

## Step 3: Verify GPU

Execute:

```python
!nvidia-smi
```

Check the CUDA compiler:

```python
!nvcc --version
```

Check CUDA availability:

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(
        "GPU Name:",
        torch.cuda.get_device_name(0)
    )
```

## Step 4: Install Dependencies

```python
!pip install numpy opencv-python-headless matplotlib pandas
```

## Step 5: Compile CUDA Program

After uploading the project folder to Colab:

```python
!nvcc -O2 -std=c++14 src/sobel.cu -o sobel
```

## Step 6: Generate Input Dataset

```python
import os
import numpy as np
import cv2

os.makedirs("input_images", exist_ok=True)
os.makedirs("processed_images", exist_ok=True)

N_IMAGES = 200

WIDTH = 256
HEIGHT = 256

rng = np.random.default_rng(42)

images = []

for i in range(N_IMAGES):

    image = rng.integers(
        0,
        256,
        (HEIGHT, WIDTH),
        dtype=np.uint8
    )

    images.append(image)

    cv2.imwrite(
        f"input_images/image_{i}.png",
        image
    )

print("200 images generated successfully")
```

## Step 7: Execute GPU Image Processing

```python
import subprocess
import numpy as np
import cv2

for i, image in enumerate(images):

    image.tofile("input.raw")

    subprocess.run(
        [
            "./sobel",
            "256",
            "256",
            "input.raw",
            "output.raw"
        ],
        check=True
    )

    output = np.fromfile(
        "output.raw",
        dtype=np.uint8
    ).reshape(256, 256)

    cv2.imwrite(
        f"processed_images/output_{i}.png",
        output
    )

print("GPU processing completed successfully")
```

## Step 8: Display Processed Image

```python
import matplotlib.pyplot as plt

original = images[0]

processed = cv2.imread(
    "processed_images/output_0.png",
    cv2.IMREAD_GRAYSCALE
)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(processed, cmap="gray")
plt.title("GPU Sobel Output")
plt.axis("off")

plt.show()
```

## Step 9: CPU and GPU Performance Comparison

```python
import time
import pandas as pd

from cpu_sobel import sobel_cpu

results = []

for i, image in enumerate(images):

    start = time.perf_counter()

    cpu_output = sobel_cpu(image)

    cpu_time = (
        time.perf_counter() - start
    ) * 1000

    image.tofile("input.raw")

    process = subprocess.run(
        [
            "./sobel",
            "256",
            "256",
            "input.raw",
            "output.raw"
        ],
        capture_output=True,
        text=True,
        check=True
    )

    gpu_output = np.fromfile(
        "output.raw",
        dtype=np.uint8
    ).reshape(256, 256)

    import re

    kernel_time = float(
        re.search(
            r"GPU_KERNEL_MS=([0-9.eE+-]+)",
            process.stdout
        ).group(1)
    )

    total_time = float(
        re.search(
            r"GPU_TOTAL_MS=([0-9.eE+-]+)",
            process.stdout
        ).group(1)
    )

    results.append({
        "Image": i,
        "CPU Time (ms)": cpu_time,
        "GPU Kernel Time (ms)": kernel_time,
        "GPU Total Time (ms)": total_time,
        "Output Match": np.array_equal(
            cpu_output, gpu_output
        )
    })

df = pd.DataFrame(results)

print(df.head())

print(
    "All outputs match:",
    df["Output Match"].all()
)
```

## Step 10: Generate Performance Graph

```python
import matplotlib.pyplot as plt

cpu_avg = df["CPU Time (ms)"].mean()

gpu_kernel_avg = df[
    "GPU Kernel Time (ms)"
].mean()

gpu_total_avg = df[
    "GPU Total Time (ms)"
].mean()

labels = [
    "CPU Processing",
    "GPU Kernel",
    "GPU End-to-End"
]

values = [
    cpu_avg,
    gpu_kernel_avg,
    gpu_total_avg
]

plt.figure(figsize=(9, 5))

plt.bar(labels, values)

plt.ylabel("Average Execution Time (ms)")

plt.title(
    "CPU vs GPU Image Processing Performance"
)

plt.tight_layout()

plt.savefig(
    "performance_comparison.png",
    dpi=160
)

plt.show()

print("CPU Average:", cpu_avg, "ms")
print("GPU Kernel Average:", gpu_kernel_avg, "ms")
print("GPU Total Average:", gpu_total_avg, "ms")
```

---

# 12. Performance Evaluation

The project evaluates performance using three measurements.

| Measurement | Description |
|---|---|
| CPU Execution Time | Time required by the CPU NumPy implementation |
| GPU Kernel Time | Time required to execute the CUDA kernel |
| GPU End-to-End Time | Time including GPU memory transfers and kernel execution |

### Performance Speedup

The speedup can be calculated using:

```text
Speedup = CPU Execution Time / GPU Execution Time
```

For a fair comparison, use either GPU kernel time or end-to-end time consistently and clearly identify which one is being compared.

A speedup greater than 1 indicates that the GPU measurement is faster than the corresponding CPU measurement.

Actual results depend on GPU hardware, CPU performance, image dimensions, and memory-transfer overhead.

---

# 13. Output Screenshots

<img width="657" height="75" alt="image" src="https://github.com/user-attachments/assets/3780401e-47c6-4ecf-af42-323ccc0ccbce" />

<img width="1006" height="552" alt="image" src="https://github.com/user-attachments/assets/fd72c65f-cbbf-4c3c-ab3b-3664afc91e8e" />

<img width="547" height="65" alt="image" src="https://github.com/user-attachments/assets/9a8620f5-7e59-4a1a-a454-e7d5137a2c6b" />

<img width="1158" height="487" alt="image" src="https://github.com/user-attachments/assets/5900e32c-830e-4723-a3e9-ddd38b0acea7" />


# 14. Output Results

The project generates the following outputs:

- Original grayscale images.
- CUDA-based Sobel edge-detected images.
- CPU-based Sobel edge-detected images.
- CPU execution time.
- GPU kernel execution time.
- GPU end-to-end execution time.
- Performance comparison graph.
- CPU and GPU correctness verification.
- Benchmark CSV file.

**Note:** The actual output screenshots and benchmark measurements should be added after successful Google Colab execution.

---

# 15. Applications

1. Medical image processing.
2. Industrial image inspection.
3. Object detection and recognition.
4. Autonomous vehicle vision systems.
5. Robotics and automation.
6. Video processing applications.
7. Computer vision research.
8. Real-time image analysis.

# 16. Advantages

- Uses GPU parallel computing.
- Processes multiple image pixels simultaneously.
- Demonstrates CUDA C++ programming.
- Provides CPU and GPU performance comparison.
- Supports batch image processing.
- Generates visual performance reports.
- Uses cloud-based GPU resources.

# 17. Limitations

- GPU access depends on Google Colab availability.
- The sample dataset contains synthetic images.
- Processing time depends on image resolution and hardware.
- GPU memory transfers can add overhead.
- The current implementation focuses on Sobel edge detection rather than advanced image recognition.

# 18. Future Enhancements

- Implement Gaussian blur using CUDA.
- Add Canny edge detection.
- Implement image sharpening and filtering.
- Support larger image datasets.
- Develop real-time video processing.
- Optimize CUDA memory access using shared memory.
- Implement advanced GPU-based computer vision algorithms.
- Explore deep learning-based image processing.

# 19. Conclusion

GPU-Accelerated Image Processing Using CUDA demonstrates the application of parallel computing to digital image processing. By implementing Sobel edge detection using CUDA C++, the project distributes image computations across GPU threads and evaluates the performance against a CPU-based implementation.

The system processes multiple grayscale images, generates edge-detected outputs, validates CPU and GPU results, and measures execution time. The performance comparison provides practical insights into GPU acceleration, parallel execution, and memory-transfer overhead.

This project provides a foundation for developing advanced GPU-based image processing and computer vision applications.

# 20. Project Repository Structure

```text
GPU-Accelerated-Image-Processing-CUDA/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── sobel.cu
│   ├── cpu_sobel.py
│   └── gpu_benchmark.py
│
├── notebooks/
│   └── GPU_Image_Processing_Capstone.ipynb
│
├── results/
│   ├── README.md
│   ├── performance_comparison.png
│   └── output_comparison.png
│
├── screenshots/
│   └── README.md
│
├── video/
│   └── README.md
│
└── reports/
    └── README.md
```

# 21. How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/GPU-Accelerated-Image-Processing-CUDA.git
```

2. Navigate to the project directory:

```bash
cd GPU-Accelerated-Image-Processing-CUDA
```

3. Install Python dependencies:

```bash
pip install -r requirements.txt
```

4. Open the Google Colab notebook:

```text
notebooks/GPU_Image_Processing_Capstone.ipynb
```

5. Enable GPU runtime.

6. Execute the notebook cells in order.

7. Download the generated output files.

**Important:** The CUDA source must be compiled inside a CUDA-enabled environment. Installing Python dependencies alone does not install or provide an NVIDIA GPU.

# 22. Capstone Submission Details

| Requirement | Submission |
|---|---|
| Project Description | GPU-Accelerated Image Processing Using CUDA |
| Project Objective | Parallel image processing and GPU performance evaluation |
| Demonstration Video | Add your recorded project demonstration |
| Peer Review | Add actual peer-review screenshot |
| GitHub Repository | Add your public repository URL |
| Project Score | Submit the actual course score as a PDF |

# 23. References

1. NVIDIA CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. NVIDIA CUDA Toolkit Documentation: https://docs.nvidia.com/cuda/
3. OpenCV Documentation: https://docs.opencv.org/
4. NumPy Documentation: https://numpy.org/doc/
5. Google Colab: https://colab.research.google.com/
6. Matplotlib Documentation: https://matplotlib.org/stable/

# 24. Author Information

**Project Title:** GPU-Accelerated Image Processing Using CUDA

**Project Category:** GPU Specialization Capstone Project

**Programming Language:** CUDA C++ and Python

**Execution Platform:** Google Colab

**Institution:** Saveetha Engineering College

**Author:** LAKSHANYA.N

**Academic Year:** 2026

---

<p align="center">
  <b>GPU-Accelerated Image Processing Using CUDA</b><br>
  Parallel Computing | High Performance Computing | CUDA Programming
</p>
