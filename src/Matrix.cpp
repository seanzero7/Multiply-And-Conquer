/*
 * File:    Matrix.cpp
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 */
#include "Matrix.h"
#include "Backend.h"

Matrix::Matrix(Backend& backend, int rows, int cols)
    : backend_(backend), rows_(rows), cols_(cols), data_(nullptr), owns_(true)
{
    data_ = backend_.alloc(static_cast<std::size_t>(size()));
}

Matrix::Matrix(Backend& backend, int rows, int cols, float* data)
    : backend_(backend), rows_(rows), cols_(cols), data_(data), owns_(false)
{
}

Matrix::~Matrix()
{
    if (owns_)
        backend_.release(data_);
}

void Matrix::upload(const std::vector<float>& host)
{
    backend_.toDevice(data_, host.data(), static_cast<std::size_t>(size()));
}

std::vector<float> Matrix::download() const
{
    std::vector<float> host(static_cast<std::size_t>(size()));
    backend_.toHost(host.data(), data_, host.size());
    return host;
}
