
#include <cuda_runtime.h>

#include <iostream>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>

// stb_image
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// stb_image_write
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// ------------------------------------------------------------
// Configuration
// ------------------------------------------------------------

#define MAX_RADIUS 15
#define MAX_KERNEL_SIZE (MAX_RADIUS * 2 + 1)

// ------------------------------------------------------------
// CUDA error checking
// ------------------------------------------------------------

bool CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << " failed: "
                  << cudaGetErrorString(error) << std::endl;
        return false;
    }

    return true;
}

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
        std::cerr << "Failed to load image: "
                  << filename << std::endl;
        return nullptr;
    }

    std::cout << "Loaded image: "
              << width << " x " << height << std::endl;

    return pixels;
}

bool WriteImage(
    const char* filename,
    const uint8_t* pixels,
    int width,
    int height
) {
    const int result = stbi_write_png(
        filename,
        width,
        height,
        4,
        pixels,
        width * 4
    );

    if (!result) {
        std::cerr << "Failed to write image: "
                  << filename << std::endl;
        return false;
    }

    return true;
}

// ------------------------------------------------------------
// Generate Gaussian kernel
// ------------------------------------------------------------

void GenerateGaussianKernel(
    float* kernel,
    int radius,
    float sigma
) {
    const int kernelSize = radius * 2 + 1;

    float sum = 0.0f;

    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const float value = expf(
                -(x * x + y * y) / (2.0f * sigma * sigma)
            );

            const int index =
                (y + radius) * kernelSize + (x + radius);

            kernel[index] = value;
            sum += value;
        }
    }

    // Normalize Gaussian kernel
    for (int i = 0; i < kernelSize * kernelSize; ++i) {
        kernel[i] /= sum;
    }
}

// ------------------------------------------------------------
// CPU Gaussian blur
// ------------------------------------------------------------

void ProcessImageCPU(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    const float* kernel,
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
                    int px = x + kx;
                    int py = y + ky;

                    // Clamp boundary
                    if (px < 0) px = 0;
                    if (px >= width) px = width - 1;

                    if (py < 0) py = 0;
                    if (py >= height) py = height - 1;

                    const size_t pixelIndex =
                        (static_cast<size_t>(py) * width + px) * 4;

                    const int kernelIndex =
                        (ky + radius) * kernelSize + (kx + radius);

                    const float weight = kernel[kernelIndex];

                    r += input[pixelIndex] * weight;
                    g += input[pixelIndex + 1] * weight;
                    b += input[pixelIndex + 2] * weight;
                }
            }

            const size_t outputIndex =
                (static_cast<size_t>(y) * width + x) * 4;

            output[outputIndex] = static_cast<uint8_t>(r);
            output[outputIndex + 1] = static_cast<uint8_t>(g);
            output[outputIndex + 2] = static_cast<uint8_t>(b);

            // Preserve alpha
            output[outputIndex + 3] = input[outputIndex + 3];
        }
    }

    const auto end = std::chrono::high_resolution_clock::now();

    const double elapsed =
        std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "CPU time: "
              << elapsed << " ms" << std::endl;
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

    const int stride = blockDim.x * gridDim.x;

    const int totalPixels = width * height;

    const int kernelSize = radius * 2 + 1;

    for (int i = tid; i < totalPixels; i += stride) {
        const int x = i % width;
        const int y = i / width;

        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;

        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                int px = x + kx;
                int py = y + ky;

                // Clamp boundary
                if (px < 0) px = 0;
                if (px >= width) px = width - 1;

                if (py < 0) py = 0;
                if (py >= height) py = height - 1;

                const size_t pixelIndex =
                    (static_cast<size_t>(py) * width + px) * 4;

                const int kernelIndex =
                    (ky + radius) * kernelSize + (kx + radius);

                const float weight = kernel[kernelIndex];

                r += input[pixelIndex] * weight;
                g += input[pixelIndex + 1] * weight;
                b += input[pixelIndex + 2] * weight;
            }
        }

        const size_t outputIndex = static_cast<size_t>(i) * 4;

        output[outputIndex] = static_cast<uint8_t>(r);
        output[outputIndex + 1] = static_cast<uint8_t>(g);
        output[outputIndex + 2] = static_cast<uint8_t>(b);

        // Preserve alpha
        output[outputIndex + 3] = input[outputIndex + 3];
    }
}

// ------------------------------------------------------------
// CUDA image processing
// ------------------------------------------------------------

bool ProcessImageCUDA(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    const float* kernel,
    int radius
) {
    const size_t pixelCount =
        static_cast<size_t>(width) * height;

    const size_t imageSize = pixelCount * 4;

    const int kernelSize = radius * 2 + 1;

    const size_t kernelBytes =
        static_cast<size_t>(kernelSize) * kernelSize * sizeof(float);

    uint8_t* deviceInput = nullptr;
    uint8_t* deviceOutput = nullptr;
    float* deviceKernel = nullptr;

    cudaError_t ret = cudaMalloc(
        reinterpret_cast<void**>(&deviceInput),
        imageSize
    );

    if (!CheckCuda(ret, "cudaMalloc deviceInput")) {
        goto cleanup;
    }

    ret = cudaMalloc(
        reinterpret_cast<void**>(&deviceOutput),
        imageSize
    );

    if (!CheckCuda(ret, "cudaMalloc deviceOutput")) {
        goto cleanup;
    }

    ret = cudaMalloc(
        reinterpret_cast<void**>(&deviceKernel),
        kernelBytes
    );

    if (!CheckCuda(ret, "cudaMalloc deviceKernel")) {
        goto cleanup;
    }

    // Host -> Device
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
        kernel,
        kernelBytes,
        cudaMemcpyHostToDevice
    );

    if (!CheckCuda(ret, "cudaMemcpy kernel")) {
        goto cleanup;
    }

    {
        const int blockSize = 256;

        const int gridSize = static_cast<int>(
            (pixelCount + blockSize - 1) / blockSize
        );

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

    // Device -> Host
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

    if (deviceInput) cudaFree(deviceInput);
    if (deviceOutput) cudaFree(deviceOutput);
    if (deviceKernel) cudaFree(deviceKernel);

    return ret == cudaSuccess;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: cuda_process_image <image_path>"
                  << std::endl;
        return 1;
    }

    int width = 0;
    int height = 0;

    uint8_t* input = ReadImage(argv[1], width, height);

    if (!input) {
        return 1;
    }

    if (width <= 0 || height <= 0) {
        std::cerr << "Invalid image dimensions." << std::endl;
        stbi_image_free(input);
        return 1;
    }

    const size_t imageSize =
        static_cast<size_t>(width) * height * 4;

    uint8_t* cpuOutput = new uint8_t[imageSize];
    uint8_t* cudaOutput = new uint8_t[imageSize];

    // Gaussian parameters
    const int radius = 15;
    const float sigma = 5.0f;

    float kernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];

    GenerateGaussianKernel(kernel, radius, sigma);

    std::cout << "Gaussian radius: " << radius << std::endl;
    std::cout << "Gaussian sigma: " << sigma << std::endl;

    // CPU
    std::cout << "\nRunning CPU..." << std::endl;

    ProcessImageCPU(
        input,
        cpuOutput,
        width,
        height,
        kernel,
        radius
    );

    // CUDA
    std::cout << "\nRunning CUDA..." << std::endl;

    const auto cudaStart =
        std::chrono::high_resolution_clock::now();

    const bool success = ProcessImageCUDA(
        input,
        cudaOutput,
        width,
        height,
        kernel,
        radius
    );

    const auto cudaEnd =
        std::chrono::high_resolution_clock::now();

    if (!success) {
        std::cerr << "CUDA processing failed." << std::endl;

        stbi_image_free(input);
        delete[] cpuOutput;
        delete[] cudaOutput;

        return 1;
    }

    const double cudaTotalTime =
        std::chrono::duration<double, std::milli>(
            cudaEnd - cudaStart
        ).count();

    std::cout << "CUDA total time: "
              << cudaTotalTime << " ms" << std::endl;

    // Save output
    WriteImage("output_cpu.png", cpuOutput, width, height);
    WriteImage("output_cuda.png", cudaOutput, width, height);

    // Cleanup
    stbi_image_free(input);

    delete[] cpuOutput;
    delete[] cudaOutput;

    std::cout << "\nDone." << std::endl;

    return 0;
}
