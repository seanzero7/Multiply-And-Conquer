//File:    MLP.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 3, 2026

//The network is: input 784 -> H -> H -> 10 with ReLU, softmax cross-entropy, and SGD.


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

    //One SGD step on a batch. Returns the batch's mean loss
    float trainStep(const Matrix& X, const Matrix& labels, float lr);
    //Forward pass only, for test accuracy to make sure its learning properly. 
    const Matrix& logits(const Matrix& X);

private:
    Backend& backend_;
    std::mt19937 rng_;   //seeded
    DenseLayer l1_, l2_, l3_;
    Matrix dLogits_, dH2_, dH1_;
};
