
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <chrono>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int OK = 0;
const int FAIL = -1;

uint8_t *ReadImage(std::string &path, uint32_t &imageWidth, uint32_t &imageHeight){
    int width = 0;
    int height = 0;
    int channel = 0;

    uint8_t *pixels = stbi_load(
        path.c_str(), &width, &height, &channel, STBI_rgb_alpha
    );

    if(pixels == nullptr){
        std::cerr << "Failed to load image: " << path << "\n";
        return nullptr;
    }

    std::cout << "image size " << width << "  "
              << height << "  " << channel << std::endl;

    imageWidth = width;
    imageHeight = height;
    return pixels;
}

void WritePixelToPngFile(uint8_t *pixels, const uint32_t w, const uint32_t h){
    if(pixels == nullptr){
        return;
    }

    const int stride = w * STBI_rgb_alpha;

    if(!stbi_write_png("output.png", w, h, STBI_rgb_alpha, pixels, stride)){
        std::cerr << "Failed to write output.png\n";
    }
}

// 生成一维高斯核
std::vector<float> GenerateGaussianKernel(const int radius, const float sigma){
    const int size = radius * 2 + 1;

    std::vector<float> kernel(size);

    float sum = 0.0f;

    for(int i = -radius; i <= radius; i++){
        const float value = std::exp(
            -(i * i) / (2.0f * sigma * sigma)
        );

        kernel[i + radius] = value;
        sum += value;
    }

    // 归一化
    for(float &value : kernel){
        value /= sum;
    }

    return kernel;
}

int ProcessImageCPU(
    uint8_t *pixels,
    const uint32_t w,
    const uint32_t h)
{
    if(pixels == nullptr || w == 0 || h == 0){
        return FAIL;
    }

    const int radius = 15;
    const float sigma = 5.0f;

    const uint32_t channelCount = 4;
    const size_t size = static_cast<size_t>(w) * h * channelCount;

    uint8_t *outputPixels = new uint8_t[size];

    const int kernelSize = radius * 2 + 1;
    const int stride = w * channelCount;

    // 生成二维高斯核
    std::vector<float> kernel = GenerateGaussianKernel(radius, sigma);

    std::vector<float> kernel2D(kernelSize * kernelSize);

    for(int y = -radius; y <= radius; y++){
        for(int x = -radius; x <= radius; x++){
            kernel2D[(y + radius) * kernelSize + x + radius] =
                kernel[y + radius] * kernel[x + radius];
        }
    }

    auto start = std::chrono::steady_clock::now();

    for(uint32_t j = 0; j < h; j++){
        for(uint32_t i = 0; i < w; i++){

            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;

            for(int ky = -radius; ky <= radius; ky++){
                for(int kx = -radius; kx <= radius; kx++){

                    const int px = std::clamp(
                        static_cast<int>(i) + kx, 0, static_cast<int>(w) - 1
                    );

                    const int py = std::clamp(
                        static_cast<int>(j) + ky, 0, static_cast<int>(h) - 1
                    );

                    const size_t index =
                        static_cast<size_t>(py) * stride + px * channelCount;

                    const float weight =
                        kernel2D[(ky + radius) * kernelSize + kx + radius];

                    r += pixels[index + 0] * weight;
                    g += pixels[index + 1] * weight;
                    b += pixels[index + 2] * weight;
                }
            }

            const size_t outputIndex =
                static_cast<size_t>(j) * stride + i * channelCount;

            outputPixels[outputIndex + 0] =
                static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f));

            outputPixels[outputIndex + 1] =
                static_cast<uint8_t>(std::clamp(g, 0.0f, 255.0f));

            outputPixels[outputIndex + 2] =
                static_cast<uint8_t>(std::clamp(b, 0.0f, 255.0f));

            // 保留原始 Alpha
            outputPixels[outputIndex + 3] = pixels[outputIndex + 3];
        }
    }

    auto end = std::chrono::steady_clock::now();

    auto elapsed = std::chrono::duration_cast<
        std::chrono::microseconds
    >(end - start).count();

    std::cout << "CPU time: " << elapsed << " us\n";

    WritePixelToPngFile(outputPixels, w, h);

    delete[] outputPixels;
    return OK;
}

int main(int argc, char *argv[]){
    if(argc < 2){
        std::cerr << "params error! you need set image path\n";
        return FAIL;
    }

    std::string path = argv[1];

    uint32_t width = 0;
    uint32_t height = 0;

    uint8_t *pixels = ReadImage(path, width, height);

    if(pixels == nullptr){
        return FAIL;
    }

    const int ret = ProcessImageCPU(pixels, width, height);

    stbi_image_free(pixels);

    return ret;
}
