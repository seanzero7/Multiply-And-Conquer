/*
 * File:    DenseLayer.h
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * One fully connected layer, out = X * W + b (optionally followed by ReLU),
 * with its gradients. Every operation goes through the Backend, so the same
 * layer code runs on all five backends.
 */
#pragma once
#include "Matrix.h"
#include <random>

class Backend;

class DenseLayer
{
public:
    //# weights drawn from rng (He uniform), biases start at 0
    DenseLayer(Backend& backend, int in, int out, int batch, bool useRelu, std::mt19937& rng);

    const Matrix& forward(const Matrix& X);
    //# dOut is the gradient wrt this layer's output (overwritten by the ReLU mask);
    //# fills dW, db and, if dX is given, the gradient wrt the input
    void backward(const Matrix& X, Matrix& dOut, Matrix* dX);
    void update(float lr);

    const Matrix& output() const { return out_; }

private:
    Backend& backend_;
    bool useRelu_;
    Matrix W_, b_, dW_, db_, out_;
    Matrix Xt_, Wt_;   //# transposes for the backward GEMMs
};
