/*
 * File:    MLP.cpp
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 */
#include "MLP.h"
#include "Backend.h"
#include "MnistData.h"

MLP::MLP(Backend& backend, int hidden, int batch, std::uint32_t seed)
    : backend_(backend), rng_(seed),
      l1_(backend, MnistData::kPixels, hidden, batch, true, rng_),
      l2_(backend, hidden, hidden, batch, true, rng_),
      l3_(backend, hidden, MnistData::kClasses, batch, false, rng_),
      dLogits_(backend, batch, MnistData::kClasses), dH2_(backend, batch, hidden), dH1_(backend, batch, hidden)
{
}

float MLP::trainStep(const Matrix& X, const Matrix& labels, float lr)
{
    const Matrix& h1 = l1_.forward(X);
    const Matrix& h2 = l2_.forward(h1);
    const Matrix& z = l3_.forward(h2);
    float loss = backend_.softmaxXent(z, labels, dLogits_);

    l3_.backward(h2, dLogits_, &dH2_);
    l2_.backward(h1, dH2_, &dH1_);
    l1_.backward(X, dH1_, nullptr);   //# the input needs no gradient

    l1_.update(lr);
    l2_.update(lr);
    l3_.update(lr);
    return loss;
}

const Matrix& MLP::logits(const Matrix& X)
{
    return l3_.forward(l2_.forward(l1_.forward(X)));
}
