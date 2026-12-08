//File:    MnistData.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 2, 2026

//Loads one MNIST split from the idx files: pixels scaled to [0, 1]
//labels stored as floats.


#pragma once
#include <string>
#include <vector>

class MnistData
{
public:
    static constexpr int kPixels = 28 * 28;
    static constexpr int kClasses = 10;

    bool load(const std::string& imageFile, const std::string& labelFile);

    int count() const { return count_; }
    const std::vector<float>& images() const { return images_; }
    const std::vector<float>& labels() const { return labels_; }   

private:
    int count_ = 0;
    std::vector<float> images_;
    std::vector<float> labels_;
};
