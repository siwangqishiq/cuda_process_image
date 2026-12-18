
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// ------------------------------------------------------------
// Image utilities
// ------------------------------------------------------------

uint8_t* ReadImage(const char* filename, int& width, int& height) {
    int channels = 0;

    uint8_t* pixels = stbi_load(
        filename,
        &width,
        &height,
        &channels,
        STBI_rgb_alpha
    );

    if (!pixels) {
        std::cerr << "Failed to load image: " << filename << std::endl;
        return nullptr;
    }

    std::cout << "Image: " << width << " x " << height << std::endl;

    return pixels;
}

bool WriteImage(
    const char* filename,
    const uint8_t* pixels,
    int width,
    int height
) {
    int result = stbi_write_png(
        filename,
        width,
        height,
        4,
        pixels,
        width * 4
    );

    return result != 0;
}

// ------------------------------------------------------------
// Gaussian kernel
// ------------------------------------------------------------

std::vector<float> GenerateGaussianKernel(int radius, float sigma) {
    const int kernelSize = radius * 2 + 1;

    std::vector<float> kernel(kernelSize * kernelSize);

    float sum = 0.0f;

    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const float value = std::exp(
                -(x * x + y * y) / (2.0f * sigma * sigma)
            );

            const int index = (y + radius) * kernelSize + (x + radius);

            kernel[index] = value;
            sum += value;
        }
    }

    // Normalize
    for (float& value : kernel) {
        value /= sum;
    }

    return kernel;
}

// ------------------------------------------------------------
// CPU Gaussian blur
// ------------------------------------------------------------

void ProcessImageCPU(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    const std::vector<float>& kernel,
    int radius
) {
    const int kernelSize = radius * 2 + 1;

    const auto start = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;

            for (int ky = -radius; ky <= radius; ++ky) {
                for (int kx = -radius; kx <= radius; ++kx) {
                    const int px = std::clamp(x + kx, 0, width - 1);
                    const int py = std::clamp(y + ky, 0, height - 1);

                    const int pixelIndex = (py * width + px) * 4;

                    const int kernelIndex =
                        (ky + radius) * kernelSize + (kx + radius);

                    const float weight = kernel[kernelIndex];

                    r += input[pixelIndex + 0] * weight;
                    g += input[pixelIndex + 1] * weight;
                    b += input[pixelIndex + 2] * weight;
                }
            }

            const int outputIndex = (y * width + x) * 4;

            output[outputIndex + 0] = static_cast<uint8_t>(r);
            output[outputIndex + 1] = static_cast<uint8_t>(g);
            output[outputIndex + 2] = static_cast<uint8_t>(b);

            // Preserve alpha
            output[outputIndex + 3] = input[outputIndex + 3];
        }
    }

    const auto end = std::chrono::high_resolution_clock::now();

    const double elapsed =
        std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "CPU time: " << elapsed << " ms" << std::endl;
}

// ------------------------------------------------------------
// CUDA Gaussian blur kernel
// ------------------------------------------------------------

__global__ void cudaGaussianBlur(
    const uint8_t* input,
    uint8_t* output,
    const float* kernel,
    int width,
    int height,
    int radius
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    const int totalPixels = width * height;

    const int stride = blockDim.x * gridDim.x;

    const int kernelSize = radius * 2 + 1;

    for (int i = tid; i < totalPixels; i += stride) {
        const int x = i % width;
        const int y = i / width;

        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;

        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                const int px = max(0, min(x + kx, width - 1));
                const int py = max(0, min(y + ky, height - 1));

                const int pixelIndex = (py * width + px) * 4;

                const int kernelIndex =
                    (ky + radius) * kernelSize + (kx + radius);

                const float weight = kernel[kernelIndex];

                r += input[pixelIndex + 0] * weight;
                g += input[pixelIndex + 1] * weight;
                b += input[pixelIndex + 2] * weight;
            }
        }

        const int outputIndex = i * 4;

        output[outputIndex + 0] = static_cast<uint8_t>(r);
        output[outputIndex + 1] = static_cast<uint8_t>(g);
        output[outputIndex + 2] = static_cast<uint8_t>(b);

        // Preserve alpha
        output[outputIndex + 3] = input[outputIndex + 3];
    }
}

// ------------------------------------------------------------
// CUDA error checking
// ------------------------------------------------------------

bool CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr
            << operation << " failed: "
            << cudaGetErrorString(error)
            << std::endl;

        return false;
    }

    return true;
}

// ------------------------------------------------------------
// CUDA Gaussian blur
// ------------------------------------------------------------

bool ProcessImageCUDA(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    const std::vector<float>& kernel,
    int radius
) {
    const size_t pixelCount =
        static_cast<size_t>(width) * height;

    const size_t imageSize = pixelCount * 4;

    const size_t kernelSize = kernel.size() * sizeof(float);

    uint8_t* deviceInput = nullptr;
    uint8_t* deviceOutput = nullptr;
    float* deviceKernel = nullptr;

    cudaError_t ret = cudaSuccess;

    // Allocate GPU memory
    ret = cudaMalloc(&deviceInput, imageSize);
    if (!CheckCuda(ret, "cudaMalloc deviceInput")) {
        goto cleanup;
    }

    ret = cudaMalloc(&deviceOutput, imageSize);
    if (!CheckCuda(ret, "cudaMalloc deviceOutput")) {
        goto cleanup;
    }

    ret = cudaMalloc(&deviceKernel, kernelSize);
    if (!CheckCuda(ret, "cudaMalloc deviceKernel")) {
        goto cleanup;
    }

    // Copy input image and Gaussian kernel to GPU
    ret = cudaMemcpy(
        deviceInput,
        input,
        imageSize,
        cudaMemcpyHostToDevice
    );

    if (!CheckCuda(ret, "cudaMemcpy input")) {
        goto cleanup;
    }

    ret = cudaMemcpy(
        deviceKernel,
        kernel.data(),
        kernelSize,
        cudaMemcpyHostToDevice
    );

    if (!CheckCuda(ret, "cudaMemcpy kernel")) {
        goto cleanup;
    }

    {
        const int blockSize = 256;

        const int gridSize = std::min(
            static_cast<int>((pixelCount + blockSize - 1) / blockSize),
            65535
        );

        // CUDA kernel timing
        cudaEvent_t startEvent;
        cudaEvent_t stopEvent;

        ret = cudaEventCreate(&startEvent);
        if (!CheckCuda(ret, "cudaEventCreate start")) {
            goto cleanup;
        }

        ret = cudaEventCreate(&stopEvent);
        if (!CheckCuda(ret, "cudaEventCreate stop")) {
            cudaEventDestroy(startEvent);
            goto cleanup;
        }

        cudaEventRecord(startEvent);

        cudaGaussianBlur<<<gridSize, blockSize>>>(
            deviceInput,
            deviceOutput,
            deviceKernel,
            width,
            height,
            radius
        );

        ret = cudaGetLastError();

        if (!CheckCuda(ret, "cudaGaussianBlur launch")) {
            cudaEventDestroy(startEvent);
            cudaEventDestroy(stopEvent);
            goto cleanup;
        }

        cudaEventRecord(stopEvent);

        ret = cudaEventSynchronize(stopEvent);

        if (!CheckCuda(ret, "cudaEventSynchronize")) {
            cudaEventDestroy(startEvent);
            cudaEventDestroy(stopEvent);
            goto cleanup;
        }

        float kernelTime = 0.0f;

        ret = cudaEventElapsedTime(
            &kernelTime,
            startEvent,
            stopEvent
        );

        cudaEventDestroy(startEvent);
        cudaEventDestroy(stopEvent);

        if (!CheckCuda(ret, "cudaEventElapsedTime")) {
            goto cleanup;
        }

        std::cout << "CUDA kernel time: "
                  << kernelTime << " ms" << std::endl;
    }

    // Copy result back to CPU
    ret = cudaMemcpy(
        output,
        deviceOutput,
        imageSize,
        cudaMemcpyDeviceToHost
    );

    if (!CheckCuda(ret, "cudaMemcpy output")) {
        goto cleanup;
    }

cleanup:

    if (deviceInput) {
        cudaFree(deviceInput);
    }

    if (deviceOutput) {
        cudaFree(deviceOutput);
    }

    if (deviceKernel) {
        cudaFree(deviceKernel);
    }

    return ret == cudaSuccess;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: cuda_blur <image_path>" << std::endl;
        return 1;
    }

    int width = 0;
    int height = 0;

    uint8_t* input = ReadImage(argv[1], width, height);

    if (!input) {
        return 1;
    }

    const size_t imageSize =
        static_cast<size_t>(width) * height * 4;

    std::vector<uint8_t> cpuOutput(imageSize);
    std::vector<uint8_t> cudaOutput(imageSize);

    // Gaussian parameters
    const int radius = 15;
    const float sigma = 5.0f;

    const auto kernel = GenerateGaussianKernel(radius, sigma);

    std::cout << "Gaussian radius: " << radius << std::endl;
    std::cout << "Gaussian sigma: " << sigma << std::endl;

    // CPU
    std::cout << "\nRunning CPU..." << std::endl;

    ProcessImageCPU(
        input,
        cpuOutput.data(),
        width,
        height,
        kernel,
        radius
    );

    // CUDA total time
    std::cout << "\nRunning CUDA..." << std::endl;

    const auto cudaStart = std::chrono::high_resolution_clock::now();

    const bool success = ProcessImageCUDA(
        input,
        cudaOutput.data(),
        width,
        height,
        kernel,
        radius
    );

    const auto cudaEnd = std::chrono::high_resolution_clock::now();

    if (!success) {
        stbi_image_free(input);
        return 1;
    }

    const double cudaTotalTime =
        std::chrono::duration<double, std::milli>(
            cudaEnd - cudaStart
        ).count();

    std::cout << "CUDA total time: "
              << cudaTotalTime << " ms" << std::endl;

    // Save results
    if (!WriteImage("output_cpu.png", cpuOutput.data(), width, height)) {
        std::cerr << "Failed to write CPU image." << std::endl;
    }

    if (!WriteImage("output_cuda.png", cudaOutput.data(), width, height)) {
        std::cerr << "Failed to write CUDA image." << std::endl;
    }

    std::cout << "\nDone." << std::endl;

    stbi_image_free(input);

    return 0;
}
