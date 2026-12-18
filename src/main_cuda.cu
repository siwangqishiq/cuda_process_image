#include <iostream>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#pragma nv_diag_suppress 550
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <chrono>

const int OK = 0;
const int FAIL = -1;

uint8_t *ReadImage(std::string &path,uint32_t &imageWidth, uint32_t &imageHeight){
    int width = 0;
    int height = 0;
    int channel = 0;

    uint8_t *pixels = stbi_load(path.c_str(), &width, &height, &channel, STBI_rgb_alpha);
    std::cout << "image size " << width << "  " << height << "  " << channel << std::endl;
    // stbi_image_free(pixels);

    imageWidth = width;
    imageHeight = height;
    return pixels; 
}

void WritePixelToPngFile(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    if(pixels == nullptr){
        return;
    }

    const int stride = w * STBI_rgb_alpha;
    stbi_write_png("output.png", w, h, STBI_rgb_alpha, pixels, stride);
}

__global__ void cudaGrayFilter(const uint32_t width, const uint32_t height, uint32_t *pixels, uint32_t *output){
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t N = width * height;
    const uint32_t stride = blockDim.x * gridDim.x;
    
    for(uint32_t i = tid; i < N; i += stride){
        const uint32_t rgba = pixels[i];

        uint32_t r = (rgba >> 0) & 0xFF;
        uint32_t g = (rgba >> 8) & 0xFF;
        uint32_t b = (rgba >> 16) & 0xFF;
        uint32_t a = (rgba >> 24) & 0xFF;

        uint32_t gray = static_cast<uint32_t>(
            0.299f * r +
            0.587f * g +
            0.114f * b
        );

        output[i] = (a << 24)|(gray << 16)|(gray << 8)| gray;
    }
}

int ProcessImageCPU(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    const uint32_t blockSize = 256;
    const uint32_t gridSize = (w * h + blockSize - 1) / blockSize;

    std::cout << "gridSize " << gridSize << " blockSize " << blockSize 
            << " total " << (blockSize * gridSize) << "\n";

    auto start = std::chrono::steady_clock::now();

    const uint32_t channelCount = 4;
    const uint32_t byteSize = w * h * channelCount; //总字节空间数

    uint32_t *deviceInputPixels;
    auto ret = cudaMalloc(&deviceInputPixels, byteSize);
    if(ret != cudaSuccess){
        std::cerr << "cuda malloc failed\n";
        return FAIL;
    }

    uint32_t *deviceOuputPixels;
    ret = cudaMalloc(&deviceOuputPixels, byteSize);
    if(ret != cudaSuccess){
        std::cerr << "cuda malloc output pixels failed\n";
        return FAIL;
    }

    ret = cudaMemcpy(deviceInputPixels, pixels, byteSize, cudaMemcpyHostToDevice);
    if(ret != cudaSuccess){
        std::cerr << "cuda memory copy failed\n";
        return FAIL;
    }

    // dim3 gridDim = {1,1,1};
    // dim3 blockDim = {1,1,1};
    
    cudaGrayFilter<<<blockSize, gridSize>>>(w,h, deviceInputPixels , deviceOuputPixels);
    cudaDeviceSynchronize();

    ret = cudaMemcpy(pixels, deviceOuputPixels, byteSize, cudaMemcpyDeviceToHost);
    if(ret != cudaSuccess){
        std::cerr << "cuda memory cpy failed\n";
        return FAIL;
    }

    ret = cudaFree(deviceInputPixels);
    ret = cudaFree(deviceOuputPixels);
    if(ret != cudaSuccess){
        std::cerr << "cuda free device pixels failed\n";
        return FAIL;
    }

    auto end = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "CPU time: " << elapsed << " us\n";

    return OK;
}

int main(int argc , char *argv[]){
    if(argc < 2){
        std::cerr << "params error! you need set image path\n";
        return -1;
    }
    std::string path = argv[1];
    uint32_t width;
    uint32_t height;

    uint8_t *pixels = ReadImage(path, width , height);

    ProcessImageCPU(pixels, width,height);

    WritePixelToPngFile(pixels, width, height);
    stbi_image_free(pixels);
    return 0;
}
