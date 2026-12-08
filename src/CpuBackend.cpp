//File:    CpuBackend.cpp
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 2, 2026


#include "CpuBackend.h"
#include "Matrix.h"
#include <algorithm>
#include <cmath>
#include <cstring>

float* CpuSerialBackend::alloc(std::size_t n) { return new float[n](); }
void CpuSerialBackend::release(float* p) { delete[] p; }
void CpuSerialBackend::toDevice(float* dst, const float* src, std::size_t n) { std::memcpy(dst, src, n * sizeof(float)); }
void CpuSerialBackend::toHost(float* dst, const float* src, std::size_t n) { std::memcpy(dst, src, n * sizeof(float)); }

//Same triple loop as the CPU check in project 25 matmul.cu, with M, N, K
void CpuSerialBackend::gemm(const Matrix& A, const Matrix& B, Matrix& C)
{
    const int M = A.rows(), K = A.cols(), N = B.cols();
    const float* a = A.data();
    const float* b = B.data();
    float* c = C.data();
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += a[i * K + k] * b[k * N + j];
            c[i * N + j] = acc;
        }
    }
}

//rows of C split across threads (adapted from project 08 omp parallel for)
void CpuOmpBackend::gemm(const Matrix& A, const Matrix& B, Matrix& C)
{
    const int M = A.rows(), K = A.cols(), N = B.cols();
    const float* a = A.data();
    const float* b = B.data();
    float* c = C.data();
#pragma omp parallel for
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += a[i * K + k] * b[k * N + j];
            c[i * N + j] = acc;
        }
    }
}

void CpuSerialBackend::transpose(const Matrix& A, Matrix& At)
{
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            At.data()[j * A.rows() + i] = A.data()[i * A.cols() + j];
}

void CpuSerialBackend::addBias(Matrix& Z, const Matrix& b)
{
    for (int i = 0; i < Z.rows(); ++i)
        for (int j = 0; j < Z.cols(); ++j)
            Z.data()[i * Z.cols() + j] += b.data()[j];
}

void CpuSerialBackend::relu(Matrix& Z)
{
    for (int i = 0; i < Z.size(); ++i)
        Z.data()[i] = std::max(Z.data()[i], 0.0f);
}

void CpuSerialBackend::reluGrad(Matrix& dZ, const Matrix& A)
{
    for (int i = 0; i < dZ.size(); ++i)
        if (A.data()[i] <= 0.0f)
            dZ.data()[i] = 0.0f;
}

void CpuSerialBackend::colSum(const Matrix& dZ, Matrix& db)
{
    for (int j = 0; j < dZ.cols(); ++j)
    {
        float acc = 0.0f;
        for (int i = 0; i < dZ.rows(); ++i)
            acc += dZ.data()[i * dZ.cols() + j];
        db.data()[j] = acc;
    }
}

void CpuSerialBackend::sgd(Matrix& W, const Matrix& dW, float lr)
{
    for (int i = 0; i < W.size(); ++i)
        W.data()[i] -= lr * dW.data()[i];
}

float CpuSerialBackend::softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits)
{
    const int rows = logits.rows(), cols = logits.cols();
    float total = 0.0f;
    for (int i = 0; i < rows; ++i)
    {
        const float* z = logits.data() + i * cols;
        float* d = dLogits.data() + i * cols;
        const int label = static_cast<int>(labels.data()[i]);
        float zmax = z[0];
        for (int j = 1; j < cols; ++j)
            zmax = std::max(zmax, z[j]);
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j)
            sum += std::exp(z[j] - zmax);     //subtract the max so exp can't overflow. Learned this in Deep Learning at GT. Numerical stability
        for (int j = 0; j < cols; ++j)
        {
            const float p = std::exp(z[j] - zmax) / sum;
            d[j] = (p - (j == label ? 1.0f : 0.0f)) / static_cast<float>(rows);
        }
        total += std::log(sum) - (z[label] - zmax);   //= -log(softmax[label])
    }
    return total / static_cast<float>(rows);
}
