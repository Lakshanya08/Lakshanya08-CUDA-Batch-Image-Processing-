# GPU-Accelerated Batch Image Processing Using CUDA

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-green)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![GPU](https://img.shields.io/badge/GPU-NVIDIA-brightgreen)

## Project Overview

This project implements batch Sobel edge detection using CUDA C++. It generates 200 synthetic grayscale PGM images (256 x 256), processes them using a custom CUDA kernel, validates GPU output against a CPU reference, and reports CPU/GPU timings.

## Repository Structure

```text
CUDA-Batch-Image-Processing/
├── src/
│   └── batch_sobel.cu
├── scripts/
│   └── generate_dataset.py
├── dataset/       # Generated input images (not included)
├── processed/     # Generated output images (not included)
├── screenshots/  # Add your execution screenshots here
├── Makefile
├── README.md
└── .gitignore
```

## Requirements

- NVIDIA GPU and a compatible NVIDIA driver
- CUDA Toolkit with `nvcc`
- C++17-compatible compiler
- Python 3
- NumPy

Google Colab with an enabled NVIDIA GPU is also suitable.

## Run in Google Colab

Check GPU and CUDA compiler:

```bash
!nvidia-smi
!nvcc --version
```

Install Python dependency:

```bash
!pip install -q numpy matplotlib
```

Create the project folders and enter the project directory:

```python
import os
os.makedirs("cuda_image_project/src", exist_ok=True)
os.makedirs("cuda_image_project/scripts", exist_ok=True)
os.makedirs("cuda_image_project/dataset", exist_ok=True)
os.makedirs("cuda_image_project/processed", exist_ok=True)
%cd cuda_image_project
```

Place `generate_dataset.py` in `scripts/` and `batch_sobel.cu` in `src/`, then run:

```bash
python3 scripts/generate_dataset.py
make
./batch_sobel --input-dir dataset --output-dir processed
```

Clean the executable:

```bash
make clean
```

## Algorithm

The Sobel operator uses horizontal and vertical 3 x 3 convolution masks to calculate image gradients. The edge magnitude is:

```text
G = sqrt(Gx * Gx + Gy * Gy)
```

The CUDA kernel assigns a GPU thread to each pixel in each image. A three-dimensional grid uses the z dimension to select the image in the batch.

## Validation and Performance

The program compares the GPU output byte-for-byte with the CPU reference output. A successful run should report:

```text
CPU/GPU output verification: PASSED
```

The program reports the number of images, image dimensions, CPU time, GPU time, and calculated speedup. Actual timings depend on the GPU, workload, and memory transfer overhead. GPU execution is not guaranteed to be faster for every workload.

## Execution Evidence

Add your actual screenshots to the `screenshots/` folder and update the image paths if your filenames differ.

### GPU Information

![GPU Information](screenshots/gpu_information.png)

### Dataset Generation

![Dataset Generation](screenshots/dataset_generation.png)

### CUDA Compilation

![CUDA Compilation](screenshots/cuda_compilation.png)

### Program Execution

![Program Execution](screenshots/program_execution.png)

### Original and Processed Images

![Image Processing Result](screenshots/image_processing_result.png)

## Applications

- Industrial visual inspection
- Computer vision preprocessing
- Manufacturing inspection
- Image filtering and edge detection
- Large-scale image processing

## Learning Outcomes

This project demonstrates CUDA kernel development, GPU thread indexing, device memory allocation, host-device data transfer, batch processing, CPU-GPU validation, and performance measurement.

## Future Enhancements

- Increase batch size and image resolution
- Optimize memory access with shared memory
- Support JPEG and PNG inputs
- Add more image processing algorithms
- Integrate machine-learning-based defect classification

## Conclusion

This project demonstrates GPU-accelerated batch image processing using CUDA C++ and Sobel edge detection. A CPU reference implementation is used to validate the GPU results, and timing measurements are reported to evaluate the execution performance.

## Project Information

- **Project:** GPU-Accelerated Batch Image Processing Using CUDA
- **Category:** CUDA at Scale Independent Project
- **Languages:** CUDA C++ and Python
- **Environment:** Google Colab / NVIDIA CUDA environment
- **Author:** Add your name
- **Institution:** Add your institution
