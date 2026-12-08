/*
 * File:    CudaBackend.cu
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 */
#include "CudaBackend.h"
#include "Matrix.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

//# from lab 4 cuda_check.h
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorName(err__), __FILE__, __LINE__,          \
                         cudaGetErrorString(err__));                           \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

namespace {

constexpr int TILE = 16;   //# 16 x 16 thread blocks, as in project 25

//# adapted from project 25 matmul.cu (matmulNaive): N x N changed to M x K times K x N
__global__ void matmulNaive(const float* A, const float* B, float* C, int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N)
    {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

//# adapted from project 25 matmul.cu (matmulTiled): N x N changed to M x K times K x N
__global__ void matmulTiled(const float* A, const float* B, float* C, int M, int N, int K)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t)
    {
        int aCol = t * TILE + tx, bRow = t * TILE + ty;
        As[ty][tx] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();                       //# tile fully loaded
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                       //# done before the tile is overwritten
    }
    if (row < M && col < N)
        C[row * N + col] = acc;
}

//# like project 22 transpose.cu (transposeNaive), one element per thread, rows x cols
__global__ void transposeKernel(const float* in, float* out, int rows, int cols)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < rows && x < cols)
        out[x * rows + y] = in[y * cols + x];
}

__global__ void addBiasKernel(float* Z, const float* b, int rows, int cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols)
        Z[i] += b[i % cols];
}

__global__ void reluKernel(float* Z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        Z[i] = fmaxf(Z[i], 0.0f);
}

__global__ void reluGradKernel(float* dZ, const float* A, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && A[i] <= 0.0f)
        dZ[i] = 0.0f;
}

//# one thread per column, rows summed in order (same order as the CPU loop)
__global__ void colSumKernel(const float* dZ, float* db, int rows, int cols)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cols)
    {
        float acc = 0.0f;
        for (int i = 0; i < rows; ++i)
            acc += dZ[i * cols + j];
        db[j] = acc;
    }
}

__global__ void sgdKernel(float* W, const float* dW, float lr, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        W[i] -= lr * dW[i];
}

//# one thread per row, same math as CpuSerialBackend::softmaxXent
__global__ void softmaxXentKernel(const float* logits, const float* labels, float* dLogits,
                                  float* rowLoss, int rows, int cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows)
        return;
    const float* z = logits + i * cols;
    float* d = dLogits + i * cols;
    const int label = static_cast<int>(labels[i]);
    float zmax = z[0];
    for (int j = 1; j < cols; ++j)
        zmax = fmaxf(zmax, z[j]);
    float sum = 0.0f;
    for (int j = 0; j < cols; ++j)
        sum += expf(z[j] - zmax);
    for (int j = 0; j < cols; ++j)
    {
        const float p = expf(z[j] - zmax) / sum;
        d[j] = (p - (j == label ? 1.0f : 0.0f)) / static_cast<float>(rows);
    }
    rowLoss[i] = logf(sum) - (z[label] - zmax);
}

int blocksFor(int n) { return (n + 255) / 256; }

} // namespace

// ---- shared GPU memory and element-wise steps -------------------------------
CudaBackend::~CudaBackend()
{
    if (rowLoss_)
        cudaFree(rowLoss_);
}

float* CudaBackend::alloc(std::size_t n)
{
    float* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(float)));
    return p;
}

void CudaBackend::release(float* p) { CUDA_CHECK(cudaFree(p)); }

void CudaBackend::toDevice(float* dst, const float* src, std::size_t n)
{
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
}

void CudaBackend::toHost(float* dst, const float* src, std::size_t n)
{
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
}

void CudaBackend::sync() { CUDA_CHECK(cudaDeviceSynchronize()); }

void CudaBackend::addBias(Matrix& Z, const Matrix& b)
{
    addBiasKernel<<<blocksFor(Z.size()), 256>>>(Z.data(), b.data(), Z.rows(), Z.cols());
    CUDA_CHECK_LAST();
}

void CudaBackend::relu(Matrix& Z)
{
    reluKernel<<<blocksFor(Z.size()), 256>>>(Z.data(), Z.size());
    CUDA_CHECK_LAST();
}

void CudaBackend::reluGrad(Matrix& dZ, const Matrix& A)
{
    reluGradKernel<<<blocksFor(dZ.size()), 256>>>(dZ.data(), A.data(), dZ.size());
    CUDA_CHECK_LAST();
}

void CudaBackend::colSum(const Matrix& dZ, Matrix& db)
{
    colSumKernel<<<blocksFor(dZ.cols()), 256>>>(dZ.data(), db.data(), dZ.rows(), dZ.cols());
    CUDA_CHECK_LAST();
}

void CudaBackend::sgd(Matrix& W, const Matrix& dW, float lr)
{
    sgdKernel<<<blocksFor(W.size()), 256>>>(W.data(), dW.data(), lr, W.size());
    CUDA_CHECK_LAST();
}

float CudaBackend::softmaxXent(const Matrix& logits, const Matrix& labels, Matrix& dLogits)
{
    const int rows = logits.rows();
    if (rowLossSize_ < rows)
    {
        if (rowLoss_)
            CUDA_CHECK(cudaFree(rowLoss_));
        CUDA_CHECK(cudaMalloc(&rowLoss_, rows * sizeof(float)));
        rowLossSize_ = rows;
    }
    softmaxXentKernel<<<blocksFor(rows), 256>>>(logits.data(), labels.data(), dLogits.data(), rowLoss_,
                                                rows, logits.cols());
    CUDA_CHECK_LAST();
    //# only the per-row losses come back to the CPU, summed in row order like the CPU backend
    std::vector<float> loss(static_cast<std::size_t>(rows));
    CUDA_CHECK(cudaMemcpy(loss.data(), rowLoss_, rows * sizeof(float), cudaMemcpyDeviceToHost));
    float total = 0.0f;
    for (float v : loss)
        total += v;
    return total / static_cast<float>(rows);
}

void CudaBackend::transpose(const Matrix& A, Matrix& At)
{
    dim3 block(TILE, TILE);
    dim3 grid((A.cols() + TILE - 1) / TILE, (A.rows() + TILE - 1) / TILE);
    transposeKernel<<<grid, block>>>(A.data(), At.data(), A.rows(), A.cols());
    CUDA_CHECK_LAST();
}

// ---- the three matrix multiplies --------------------------------------------
void CudaNaiveBackend::gemm(const Matrix& A, const Matrix& B, Matrix& C)
{
    const int M = A.rows(), K = A.cols(), N = B.cols();
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmulNaive<<<grid, block>>>(A.data(), B.data(), C.data(), M, N, K);
    CUDA_CHECK_LAST();
}

void CudaTiledBackend::gemm(const Matrix& A, const Matrix& B, Matrix& C)
{
    const int M = A.rows(), K = A.cols(), N = B.cols();
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmulTiled<<<grid, block>>>(A.data(), B.data(), C.data(), M, N, K);
    CUDA_CHECK_LAST();
}

CublasBackend::CublasBackend()
{
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "cublasCreate failed\n");
        std::exit(2);
    }
}

CublasBackend::~CublasBackend() { cublasDestroy(handle_); }

//# same call as project 25 matmul.cu: cuBLAS is column-major, so pass B first and
//# get row-major C = A * B back
void CublasBackend::gemm(const Matrix& A, const Matrix& B, Matrix& C)
{
    const int M = A.rows(), K = A.cols(), N = B.cols();
    const float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B.data(), N, A.data(), K, &beta, C.data(), N);
}
