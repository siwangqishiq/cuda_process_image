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

void WritePixelToPngFile(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    if(pixels == nullptr){
        return;
    }

    const int stride = w * STBI_rgb_alpha;
    stbi_write_png("output.png", w, h, STBI_rgb_alpha, pixels, stride);
}

int ProcessImageCPU(uint8_t *pixels ,const uint32_t w, const uint32_t h){
    auto start = std::chrono::steady_clock::now();
    
    const uint32_t ChannelCount = 4; //RGBA
    const uint32_t size = w * h * ChannelCount;
    uint8_t *outputPixels = new uint8_t[size];

    memcpy(outputPixels, pixels, size);
    const int stride = w * ChannelCount;

    for(int j = 0; j < h ;j++){
        for(int i = 0 ; i < w; i++){
            uint8_t r = outputPixels[j * stride + i * ChannelCount + 0];
            uint8_t g = outputPixels[j * stride + i * ChannelCount + 1];
            uint8_t b = outputPixels[j * stride + i * ChannelCount + 2];
            // uint8_t a = outputPixels[j * stride + i * STBI_rgb_alpha + 3];

            uint8_t gray = static_cast<uint8_t>(
                0.299f * r +
                0.587f * g +
                0.114f * b
            );

            outputPixels[j * stride + i * ChannelCount + 0] = gray;
            outputPixels[j * stride + i * ChannelCount + 1] = gray;
            outputPixels[j * stride + i * ChannelCount + 2] = gray;
        }//end for i
    }//end for j

    auto end = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "CPU time: " << elapsed << " us\n";
    
    WritePixelToPngFile(outputPixels, w, h);
    delete[] outputPixels;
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

    stbi_image_free(pixels);
    return 0;
}