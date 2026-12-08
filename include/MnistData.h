/*
 * File:    MnistData.h
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * Loads one MNIST split (images + labels, the original idx files) into host
 * memory: pixels scaled to [0, 1], labels stored as floats (0..9).
 */
#pragma once
#include <string>
#include <vector>

class MnistData
{
public:
    static constexpr int kPixels = 28 * 28;
    static constexpr int kClasses = 10;

    //# imageFile / labelFile are the unzipped idx files, e.g. train-images-idx3-ubyte
    bool load(const std::string& imageFile, const std::string& labelFile);

    int count() const { return count_; }
    const std::vector<float>& images() const { return images_; }   //# count x 784
    const std::vector<float>& labels() const { return labels_; }   //# count x 1

private:
    int count_ = 0;
    std::vector<float> images_;
    std::vector<float> labels_;
};
