/*
 * File:    main.cpp
 * Course:  ECE 4122/6122 Final Project: Multiply and Conquer
 * Author:  Sean Hall   Date: Dec 4, 2026
 *
 * Trains the same seeded MLP (784 -> H -> H -> 10) on MNIST with one of five
 * backends and reports step time, GEMM throughput and test accuracy.
 *
 *   mlp --backend serial|omp|naive|tiled|cublas [--hidden H] [--steps S]
 *       [--batch B] [--lr LR] [--seed S] [--warmup W] [--data DIR] [--csv FILE]
 *
 * Output: a loss line every 100 steps, then one RESULT line. --csv also writes
 * every step's loss (step,loss) for comparing backends.
 */
#include "Backend.h"
#include "CpuBackend.h"
#include "CudaBackend.h"
#include "MLP.h"
#include "Matrix.h"
#include "MnistData.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

namespace {

struct Options
{
    std::string backend;
    int hidden = 128;
    int steps = 2000;
    int batch = 128;
    float lr = 0.1f;
    unsigned long seed = 1;
    int warmup = 10;      //# untimed steps at the start
    std::string data = "data";
    std::string csv;
};

//# adapted from my lab 3 CheckInput: whole string must be a number in range
bool parseLong(const char* s, long lo, long hi, long& out)
{
    char* end = nullptr;
    out = std::strtol(s, &end, 10);
    return *s != '\0' && *end == '\0' && out >= lo && out <= hi;
}

bool parseArgs(int argc, char* argv[], Options& o)
{
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        long v = 0;
        if (a == "--backend" && i + 1 < argc)
            o.backend = argv[++i];
        else if (a == "--hidden" && i + 1 < argc && parseLong(argv[++i], 1, 16384, v))
            o.hidden = static_cast<int>(v);
        else if (a == "--steps" && i + 1 < argc && parseLong(argv[++i], 1, 10000000, v))
            o.steps = static_cast<int>(v);
        else if (a == "--batch" && i + 1 < argc && parseLong(argv[++i], 1, 10000, v))
            o.batch = static_cast<int>(v);
        else if (a == "--lr" && i + 1 < argc)
        {
            char* end = nullptr;
            o.lr = std::strtof(argv[++i], &end);
            if (*end != '\0' || !(o.lr > 0.0f))
                return false;
        }
        else if (a == "--seed" && i + 1 < argc && parseLong(argv[++i], 0, 4294967295L, v))
            o.seed = static_cast<unsigned long>(v);
        else if (a == "--warmup" && i + 1 < argc && parseLong(argv[++i], 0, 1000000, v))
            o.warmup = static_cast<int>(v);
        else if (a == "--data" && i + 1 < argc)
            o.data = argv[++i];
        else if (a == "--csv" && i + 1 < argc)
            o.csv = argv[++i];
        else
            return false;
    }
    return o.warmup < o.steps;
}

std::unique_ptr<Backend> makeBackend(const std::string& name)
{
    if (name == "serial") return std::make_unique<CpuSerialBackend>();
    if (name == "omp")    return std::make_unique<CpuOmpBackend>();
    if (name == "naive")  return std::make_unique<CudaNaiveBackend>();
    if (name == "tiled")  return std::make_unique<CudaTiledBackend>();
    if (name == "cublas") return std::make_unique<CublasBackend>();
    return nullptr;
}

} // namespace

int main(int argc, char* argv[])
{
    Options o;
    if (!parseArgs(argc, argv, o))
    {
        std::cout << "Invalid input.\n";
        return 1;
    }
    std::unique_ptr<Backend> backend = makeBackend(o.backend);
    if (!backend)
    {
        std::cout << "Invalid input.\n";
        return 1;
    }

    MnistData train, test;
    if (!train.load(o.data + "/train-images-idx3-ubyte", o.data + "/train-labels-idx1-ubyte") ||
        !test.load(o.data + "/t10k-images-idx3-ubyte", o.data + "/t10k-labels-idx1-ubyte"))
    {
        std::cerr << "Could not read the MNIST files in " << o.data << " (see README)\n";
        return 1;
    }
    const int batchesPerEpoch = train.count() / o.batch;
    if (batchesPerEpoch < 1)
    {
        std::cout << "Invalid input.\n";
        return 1;
    }

    //# the whole data set is copied to the backend once; batches are views into it
    Matrix trainX(*backend, train.count(), MnistData::kPixels), trainY(*backend, train.count(), 1);
    Matrix testX(*backend, test.count(), MnistData::kPixels), testY(*backend, test.count(), 1);
    trainX.upload(train.images());
    trainY.upload(train.labels());
    testX.upload(test.images());
    testY.upload(test.labels());

    MLP net(*backend, o.hidden, o.batch, static_cast<std::uint32_t>(o.seed));
    std::ofstream csv;
    if (!o.csv.empty())
    {
        csv.open(o.csv);
        csv << "step,loss\n";
    }

    std::printf("backend=%s hidden=%d steps=%d batch=%d lr=%g seed=%lu\n", backend->name(), o.hidden, o.steps,
                o.batch, o.lr, o.seed);
    double timedSeconds = 0.0;
    float loss = 0.0f;
    for (int step = 0; step < o.steps; ++step)
    {
        //# fixed batch order: batch b is rows [b*B, b*B + B) of the training set
        const int b = step % batchesPerEpoch;
        Matrix X(*backend, o.batch, MnistData::kPixels, trainX.data() + b * o.batch * MnistData::kPixels);
        Matrix y(*backend, o.batch, 1, trainY.data() + b * o.batch);

        backend->sync();
        auto t0 = std::chrono::steady_clock::now();
        loss = net.trainStep(X, y, o.lr);
        backend->sync();   //# GPU work must finish before the clock stops
        auto t1 = std::chrono::steady_clock::now();
        if (step >= o.warmup)
            timedSeconds += std::chrono::duration<double>(t1 - t0).count();

        if (csv.is_open())
            csv << step + 1 << ',' << loss << std::endl;   //# flush every step so a killed run keeps its losses
        if ((step + 1) % 100 == 0)
        {
            std::printf("step %d loss=%.6f\n", step + 1, loss);
            std::fflush(stdout);
        }
    }

    //# test accuracy over the full test batches (10000 / B of them)
    int correct = 0, seen = 0;
    for (int b = 0; b < test.count() / o.batch; ++b)
    {
        Matrix X(*backend, o.batch, MnistData::kPixels, testX.data() + b * o.batch * MnistData::kPixels);
        std::vector<float> z = net.logits(X).download();
        for (int i = 0; i < o.batch; ++i)
        {
            int best = 0;
            for (int j = 1; j < MnistData::kClasses; ++j)
                if (z[static_cast<std::size_t>(i) * MnistData::kClasses + j] > z[static_cast<std::size_t>(i) * MnistData::kClasses + best])
                    best = j;
            if (best == static_cast<int>(test.labels()[static_cast<std::size_t>(b) * o.batch + i]))
                ++correct;
            ++seen;
        }
    }

    //# matrix-multiply FLOPs in one step: forward (3 GEMMs), dW (3), dX (2)
    const double B = o.batch, H = o.hidden, In = MnistData::kPixels, Out = MnistData::kClasses;
    const double fwd = 2.0 * B * (In * H + H * H + H * Out);
    const double flopsPerStep = 2.0 * fwd + 2.0 * B * (H * H + H * Out);
    const int timedSteps = o.steps - o.warmup;
    const double msPerStep = 1000.0 * timedSeconds / timedSteps;
    const double gflops = flopsPerStep / (msPerStep / 1000.0) / 1e9;

    std::printf("RESULT backend=%s hidden=%d steps=%d timed_steps=%d ms_per_step=%.4f gflops=%.2f "
                "final_loss=%.6f test_acc=%.4f\n",
                backend->name(), o.hidden, o.steps, timedSteps, msPerStep, gflops, loss,
                static_cast<double>(correct) / seen);
    return 0;
}
