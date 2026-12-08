/*
 * File:    MnistData.cpp
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 */
#include "MnistData.h"
#include <cstdint>
#include <fstream>

namespace {

//# idx headers are big-endian 32-bit ints
std::uint32_t readBigEndian(std::ifstream& in)
{
    unsigned char b[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(b), 4);
    return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | b[3];
}

} // namespace

bool MnistData::load(const std::string& imageFile, const std::string& labelFile)
{
    std::ifstream img(imageFile, std::ios::binary);
    std::ifstream lab(labelFile, std::ios::binary);
    if (!img || !lab)
        return false;

    //# images: magic 2051, count, rows, cols, then count*rows*cols bytes
    if (readBigEndian(img) != 2051)
        return false;
    std::uint32_t n = readBigEndian(img);
    std::uint32_t rows = readBigEndian(img);
    std::uint32_t cols = readBigEndian(img);
    //# labels: magic 2049, count, then count bytes
    if (readBigEndian(lab) != 2049 || readBigEndian(lab) != n || rows * cols != kPixels)
        return false;

    std::vector<unsigned char> pix(static_cast<std::size_t>(n) * kPixels);
    std::vector<unsigned char> lbl(n);
    img.read(reinterpret_cast<char*>(pix.data()), static_cast<std::streamsize>(pix.size()));
    lab.read(reinterpret_cast<char*>(lbl.data()), static_cast<std::streamsize>(lbl.size()));
    if (!img || !lab)
        return false;

    count_ = static_cast<int>(n);
    images_.resize(pix.size());
    labels_.resize(lbl.size());
    for (std::size_t i = 0; i < pix.size(); ++i)
        images_[i] = static_cast<float>(pix[i]) / 255.0f;
    for (std::size_t i = 0; i < lbl.size(); ++i)
        labels_[i] = static_cast<float>(lbl[i]);
    return true;
}
