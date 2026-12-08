//File:    Backend.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 1, 2026

//Abstract interface for one compute backend. Every Matrix lives in its
//backend's memory, so training never copies data between CPU and GPU.


#pragma once
#include <cstddef>

class Matrix;

class Backend
{
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;

    //memory
    virtual float* alloc(std::size_t n) = 0;
    virtual void release(float* p) = 0;
    virtual void toDevice(float* dst, const float* src, std::size_t n) = 0;
    virtual void toHost(float* dst, const float* src, std::size_t n) = 0;
    virtual void sync() {}//waits for queued GPU work

    //C = A * B   (A is M x K, B is K x N, C is M x N)
    virtual void gemm(const Matrix& A, const Matrix& B, Matrix& C) = 0;
    virtual void transpose(const Matrix& A, Matrix& At) = 0;      

    virtual void addBias(Matrix& Z, const Matrix& b) = 0; //Z[i][j] += b[j]
    virtual void relu(Matrix& Z) = 0; //RELU is max(Z, 0)
    virtual void reluGrad(Matrix& dZ, const Matrix& A) = 0;
    virtual void colSum(const Matrix& dZ, Matrix& db) = 0;
    virtual void sgd(Matrix& W, const Matrix& dW, float lr) = 0; //W = W - (lr*grad(W))
    //softmax + cross entropy for a batch: returns the mean loss
    virtual float softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits) = 0;
};
