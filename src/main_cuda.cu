#include <iostream>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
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

__global__ void cudaProcess(const uint32_t width, const uint32_t height, uint8_t *pixels, uint32_t N){
    
}

int ProcessImageCPU(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    const uint32_t channelCount = 4;
    const uint32_t size = w * h * channelCount;


    // memcpy(outputPixels, pixels, size);
    // const int stride = w * STBI_rgb_alpha;

    // auto start = std::chrono::steady_clock::now();
    
    // //TODO cuda Kernel

    // auto end = std::chrono::steady_clock::now();
    // auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    // std::cout << "GPU cost time: " << elapsed << " us\n";

    // stbi_write_png("output.png", w, h, STBI_rgb_alpha, outputPixels, stride);

    // delete[] outputPixels;
    return OK;
}

void WritePixelToPngFile(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    if(pixels == nullptr){
        return;
    }

    const int stride = w * STBI_rgb_alpha;
    stbi_write_png("output.png", w, h, STBI_rgb_alpha, pixels, stride);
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

    stbi_image_free(pixels);
    return 0;
}