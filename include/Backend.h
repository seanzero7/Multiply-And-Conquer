/*
 * File:    Backend.h
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * Abstract interface for one compute backend. Every Matrix lives in its
 * backend's memory (host RAM for the CPU backends, GPU memory for the CUDA
 * ones), so a training step never copies weights between CPU and GPU.
 * All matrices are row-major floats.
 */
#pragma once
#include <cstddef>

class Matrix;

class Backend
{
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;

    // memory
    virtual float* alloc(std::size_t n) = 0;
    virtual void release(float* p) = 0;
    virtual void toDevice(float* dst, const float* src, std::size_t n) = 0;
    virtual void toHost(float* dst, const float* src, std::size_t n) = 0;
    virtual void sync() {}   //# wait for queued GPU work (CPU backends: nothing)

    // C = A * B   (A is M x K, B is K x N, C is M x N)
    virtual void gemm(const Matrix& A, const Matrix& B, Matrix& C) = 0;
    virtual void transpose(const Matrix& A, Matrix& At) = 0;         // At = A^T

    virtual void addBias(Matrix& Z, const Matrix& b) = 0;            // Z[i][j] += b[j]
    virtual void relu(Matrix& Z) = 0;                                // Z = max(Z, 0)
    virtual void reluGrad(Matrix& dZ, const Matrix& A) = 0;          // dZ[i][j] = 0 where A[i][j] <= 0
    virtual void colSum(const Matrix& dZ, Matrix& db) = 0;           // db[j] = sum over rows of dZ[i][j]
    virtual void sgd(Matrix& W, const Matrix& dW, float lr) = 0;     // W -= lr * dW
    // softmax + cross entropy for a batch: returns the mean loss and writes
    // dLogits = (softmax - onehot) / rows. labels hold the class as a float.
    virtual float softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits) = 0;
};
