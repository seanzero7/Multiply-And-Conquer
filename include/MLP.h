/*
 * File:    MLP.h
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * The network: 784 -> H -> H -> 10, ReLU on the two hidden layers, softmax +
 * cross-entropy loss, plain SGD.
 */
#pragma once
#include "DenseLayer.h"
#include "Matrix.h"
#include <cstdint>
#include <random>

class Backend;

class MLP
{
public:
    MLP(Backend& backend, int hidden, int batch, std::uint32_t seed);

    //# one SGD step on a batch; returns the batch's mean loss
    float trainStep(const Matrix& X, const Matrix& labels, float lr);
    //# forward pass only, for test accuracy
    const Matrix& logits(const Matrix& X);

private:
    Backend& backend_;
    std::mt19937 rng_;   //# declared before the layers so it is seeded first
    DenseLayer l1_, l2_, l3_;
    Matrix dLogits_, dH2_, dH1_;
};
