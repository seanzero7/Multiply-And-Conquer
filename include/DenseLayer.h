//File:    DenseLayer.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 3, 2026

//One fully connected layer, out = X * W + b
//All math is done on Backend.


#pragma once
#include "Matrix.h"
#include <random>

class Backend;

class DenseLayer
{
public:
    //weights drawn from rng (He init, apparently better than Xavier?), biases start at 0
    DenseLayer(Backend& backend, int in, int out, int batch, bool useRelu, std::mt19937& rng);

    const Matrix& forward(const Matrix& X);
    //dOut is the gradient wrt this layer's output
    void backward(const Matrix& X, Matrix& dOut, Matrix* dX);
    void update(float lr);

    const Matrix& output() const { return out_; }

private:
    Backend& backend_;
    bool useRelu_;
    Matrix W_, b_, dW_, db_, out_;
    Matrix Xt_, Wt_;   //transposes for the backward GEMMs
};
