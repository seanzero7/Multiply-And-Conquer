/*
 * File:    DenseLayer.cpp
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 */
#include "DenseLayer.h"
#include "Backend.h"
#include <cmath>
#include <vector>

DenseLayer::DenseLayer(Backend& backend, int in, int out, int batch, bool useRelu, std::mt19937& rng)
    : backend_(backend), useRelu_(useRelu),
      W_(backend, in, out), b_(backend, 1, out), dW_(backend, in, out), db_(backend, 1, out),
      out_(backend, batch, out), Xt_(backend, in, batch), Wt_(backend, out, in)
{
    //# raw mt19937 draws (no distribution), so every backend gets identical weights
    const double limit = std::sqrt(6.0 / in);
    std::vector<float> w(static_cast<std::size_t>(in) * out);
    for (float& v : w)
        v = static_cast<float>((2.0 * (rng() / 4294967295.0) - 1.0) * limit);
    W_.upload(w);
    b_.upload(std::vector<float>(static_cast<std::size_t>(out), 0.0f));
}

const Matrix& DenseLayer::forward(const Matrix& X)
{
    backend_.gemm(X, W_, out_);   //# out = X * W
    backend_.addBias(out_, b_);
    if (useRelu_)
        backend_.relu(out_);
    return out_;
}

void DenseLayer::backward(const Matrix& X, Matrix& dOut, Matrix* dX)
{
    if (useRelu_)
        backend_.reluGrad(dOut, out_);           //# no gradient where ReLU was off
    backend_.transpose(X, Xt_);
    backend_.gemm(Xt_, dOut, dW_);               //# dW = X^T * dOut
    backend_.colSum(dOut, db_);                  //# db = column sums of dOut
    if (dX)
    {
        backend_.transpose(W_, Wt_);
        backend_.gemm(dOut, Wt_, *dX);           //# dX = dOut * W^T
    }
}

void DenseLayer::update(float lr)
{
    backend_.sgd(W_, dW_, lr);
    backend_.sgd(b_, db_, lr);
}
