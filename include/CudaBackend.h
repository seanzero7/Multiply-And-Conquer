/*
 * File:    CudaBackend.h
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * The three GPU backends. CudaBackend keeps every Matrix in GPU memory and
 * runs the small element-wise steps as CUDA kernels; it leaves gemm() to its
 * three subclasses, so the only difference between them is the matrix multiply:
 *   CudaNaiveBackend  one thread per output, reads straight from global memory
 *   CudaTiledBackend  16 x 16 shared-memory tiles
 *   CublasBackend     cublasSgemm
 */
#pragma once
#include "Backend.h"
#include <cublas_v2.h>

class CudaBackend : public Backend
{
public:
    ~CudaBackend() override;
    float* alloc(std::size_t n) override;
    void release(float* p) override;
    void toDevice(float* dst, const float* src, std::size_t n) override;
    void toHost(float* dst, const float* src, std::size_t n) override;
    void sync() override;

    void transpose(const Matrix& A, Matrix& At) override;
    void addBias(Matrix& Z, const Matrix& b) override;
    void relu(Matrix& Z) override;
    void reluGrad(Matrix& dZ, const Matrix& A) override;
    void colSum(const Matrix& dZ, Matrix& db) override;
    void sgd(Matrix& W, const Matrix& dW, float lr) override;
    float softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits) override;

private:
    float* rowLoss_ = nullptr;   //# per-row loss for softmaxXent, on the GPU
    int rowLossSize_ = 0;
};

class CudaNaiveBackend : public CudaBackend
{
public:
    const char* name() const override { return "naive"; }
    void gemm(const Matrix& A, const Matrix& B, Matrix& C) override;
};

class CudaTiledBackend : public CudaBackend
{
public:
    const char* name() const override { return "tiled"; }
    void gemm(const Matrix& A, const Matrix& B, Matrix& C) override;
};

class CublasBackend : public CudaBackend
{
public:
    CublasBackend();
    ~CublasBackend() override;
    const char* name() const override { return "cublas"; }
    void gemm(const Matrix& A, const Matrix& B, Matrix& C) override;

private:
    cublasHandle_t handle_;
};
