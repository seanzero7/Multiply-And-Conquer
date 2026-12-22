# Multiply and Conquer: Five Backends, One Network

An MLP trained on MNIST from scratch in C++, with five interchangeable backends for the matrix
multiply: single-threaded CPU, OpenMP, a naive CUDA kernel, a tiled CUDA kernel, and cuBLAS.

Every backend trains the same network from the same seeded weights on the same batches, so the
backend is the only thing that changes. The hidden width H is swept from 128 to 4096 to see how
step time, GFLOPS, and speedup scale with matrix size.

Final project for ECE 6122 at Georgia Tech, by Sean C. Hall.

**Main results at H = 4096**

- cuBLAS trains a step in 0.69 ms, compared to 27.3 s for the single-threaded triple loop
- The tiled CUDA kernel is 1.5x faster than the naive one, and reaches 29% of cuBLAS throughput
- OpenMP on 16 threads is 15.6x faster than serial
- All five backends learn the same network, at about 97.7% test accuracy (serial was only timed at this width)

## Architecture

![Architecture](images/architecture.png)

The network is 784 → H → H → 10 with ReLU, softmax cross-entropy, and plain SGD. `MLP` and
`DenseLayer` contain no CPU or GPU code. They call the `Backend` interface, and each backend supplies
its own `gemm()`:

| `--backend` | Class | Matrix multiply |
|---|---|---|
| `serial` | `CpuSerialBackend` | Plain triple loop on one thread |
| `omp` | `CpuOmpBackend` | Same loop with `#pragma omp parallel for` over the rows |
| `naive` | `CudaNaiveBackend` | One GPU thread per output element, reading global memory |
| `tiled` | `CudaTiledBackend` | 16 x 16 tiles loaded into shared memory |
| `cublas` | `CublasBackend` | `cublasSgemm` |

One training step runs 8 matrix multiplies: 3 forward, 3 for the weight gradients, and 2 to pass
gradients back through the layers. On the GPU backends the data set and weights stay in GPU memory,
and only the per-row losses are copied back each step.

```
├── CMakeLists.txt
├── images/               figures in this README
├── include/              class headers
└── src/
    ├── main.cpp          command line, training loop, timing, test accuracy
    ├── MLP.cpp           the network
    ├── DenseLayer.cpp    one fully connected layer, forward and backward
    ├── Matrix.cpp        row-major float matrix in a backend's memory
    ├── MnistData.cpp     loads the MNIST files
    ├── CpuBackend.cpp    serial and OpenMP backends
    └── CudaBackend.cu    naive, tiled, and cuBLAS backends
```

## Results

Measured on one Georgia Tech PACE-ICE node type: 1x NVIDIA H200 and 16 cores of an Intel Xeon
Platinum 8562Y+. Each run is 2000 steps with batch size 128 and learning rate 0.1. The first 10 steps
are not timed.

### Time per step

![Time per training step](images/step_time.png)

ms per step (speedup over serial):

| H | serial | omp | naive | tiled | cublas |
|---|---|---|---|---|---|
| 128 | 35.04 | 4.758 (7.4x) | 0.1396 (251x) | 0.1353 (259x) | 0.1385 (253x) |
| 256 | 96.93 | 7.543 (12.9x) | 0.1618 (599x) | 0.1495 (648x) | 0.1451 (668x) |
| 512 | 264.6 | 28.22 (9.4x) | 0.2240 (1181x) | 0.1845 (1434x) | 0.1533 (1726x) |
| 1024 | 1713.5 | 94.15 (18.2x) | 0.3935 (4355x) | 0.3088 (5549x) | 0.1859 (9217x) |
| 2048 | 5764.4 | 298.3 (19.3x) | 1.057 (5452x) | 0.7562 (7623x) | 0.3038 (18975x) |
| 4096 | 27321* | 1746.8 (15.6x) | 3.651 (7483x) | 2.367 (11543x) | 0.6901 (39590x) |

\* Timed over 50 steps (40 timed) instead of 2000, which would have taken about 15 hours.

The serial baseline is a plain triple loop with no cache blocking or CPU BLAS, so these speedups are
much larger than they would be against an optimized CPU library.

### Throughput

![Matrix-multiply throughput](images/gflops.png)

GEMM GFLOPS:

| H | serial | omp | naive | tiled | cublas |
|---|---|---|---|---|---|
| 128 | 1.85 | 13.65 | 465 | 480 | 469 |
| 256 | 1.60 | 20.56 | 958 | 1037 | 1069 |
| 512 | 1.55 | 14.56 | 1834 | 2226 | 2679 |
| 1024 | 0.71 | 13.00 | 3111 | 3965 | 6586 |
| 2048 | 0.70 | 13.61 | 3839 | 5367 | 13360 |
| 4096 | 0.53 | 8.34 | 3988 | 6152 | 21100 |

- **Small H:** the three GPU backends take about the same time, since the matrices are too small to
  keep the GPU busy. The tiled kernel matches cuBLAS at H = 128 and 256.
- **Large H:** the naive and tiled kernels level off, while cuBLAS keeps scaling to 21 TFLOPS.
- **CPU:** throughput drops as H grows and the matrices get larger.

### Same network on every backend

![Loss curves for every H](images/loss_curves.png)

`omp` matches `serial` exactly at every step. The GPU backends round differently, so their losses drift
slightly:

| Compared to serial | Tolerance | Largest difference |
|---|---|---|
| Final loss | 2% | 1.99% (`naive` and `tiled`, H = 1024) |
| Test accuracy | 0.2 percentage points | 0.04 percentage points |

At H = 4096 the GPU backends are compared to `omp`, since `serial` ran only 50 steps there. Test
accuracy at 2000 steps goes from about 96.6% at H = 128 to 97.7% at H = 4096.

## Build and run

Needs CMake 3.18+, a C++17 compiler with OpenMP, and the
[CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) (cuBLAS is included). Built with GCC 12.3.0
and CUDA 12.6.1 on Red Hat Enterprise Linux 9.8.

Download MNIST into `data/`:

```bash
mkdir -p data && cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    wget https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz && gunzip $f.gz
done
cd ..
```

Build and run:

```bash
# on PACE-ICE, first:
#   salloc -p ice-gpu --gres=gpu:h200:1 -N 1 --ntasks=1 --cpus-per-task=16 --mem=32G -t 1:00:00
#   module load gcc/12.3.0 cuda/12.6.1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
export OMP_NUM_THREADS=16
./build/mlp --backend cublas --hidden 1024
```

Each run ends with one line:

```
RESULT backend=cublas hidden=1024 steps=2000 timed_steps=1990 ms_per_step=0.1859 gflops=6586.34 final_loss=0.046605 test_acc=0.9717
```

All options are listed at the top of [src/main.cpp](src/main.cpp).
