//File:    Matrix.h
//Course:  ECE 6122 Final Project: Multiply and Conquer
//Author:  Sean Hall   Date: Dec 1, 2026

//A (rows x cols) row-major float matrix in a Backend's memory


#pragma once
#include <vector>

class Backend;

class Matrix
{
public:
    Matrix(Backend& backend, int rows, int cols);                 //owns its memory
    Matrix(Backend& backend, int rows, int cols, float* data);    //view, owns nothing
    ~Matrix();
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int size() const { return rows_ * cols_; }
    float* data() { return data_; }
    const float* data() const { return data_; }

    void upload(const std::vector<float>& host);    //host to backend memory
    std::vector<float> download() const;            //backend memory to host

private:
    Backend& backend_;
    int rows_;
    int cols_;
    float* data_;
    bool owns_;
};
