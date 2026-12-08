//File:    CpuBackend.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 2, 2026

//The two CPU backends. CpuSerialBackend runs plain single-threaded loops;
//CpuOmpBackend inherits it and only parallelizes gemm() with OpenMP.


#pragma once
#include "Backend.h"

class CpuSerialBackend : public Backend
{
public:
    const char* name() const override { return "serial"; }
    float* alloc(std::size_t n) override;
    void release(float* p) override;
    void toDevice(float* dst, const float* src, std::size_t n) override;
    void toHost(float* dst, const float* src, std::size_t n) override;

    void gemm(const Matrix& A, const Matrix& B, Matrix& C) override;
    void transpose(const Matrix& A, Matrix& At) override;
    void addBias(Matrix& Z, const Matrix& b) override;
    void relu(Matrix& Z) override;
    void reluGrad(Matrix& dZ, const Matrix& A) override;
    void colSum(const Matrix& dZ, Matrix& db) override;
    void sgd(Matrix& W, const Matrix& dW, float lr) override;
    float softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits) override;
};

class CpuOmpBackend : public CpuSerialBackend
{
public:
    const char* name() const override { return "omp"; }
    void gemm(const Matrix& A, const Matrix& B, Matrix& C) override;
};
