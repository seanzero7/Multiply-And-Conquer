# ECE 6122 Final Project: Multiply and Conquer — Five Backends, One Network

**Name:** Sean C. Hall
**GT username:** shall316
**Section:** ECE 6122 (individual project)

An MLP (784 → H → H → 10) trained on MNIST from scratch in C++. The same seeded network is trained
on five backends for the matrix multiply: `serial` (CPU), `omp` (OpenMP), `naive` (CUDA),
`tiled` (CUDA, shared memory), and `cublas`. Special topics used: OpenMP and CUDA.

Verification: no video. Built and run on PACE-ICE.

## Machine and libraries

PACE-ICE, Red Hat Enterprise Linux 9.8, `ice-gpu` node with 1x NVIDIA H200 and an Intel Xeon
Platinum 8562Y+ (16 cores). Modules: `gcc/12.3.0`, `cuda/12.6.1`.

No third-party libraries. It only uses the CUDA Toolkit with cuBLAS
(https://developer.nvidia.com/cuda-toolkit) and OpenMP, which comes with GCC (https://www.openmp.org/).

## MNIST setup

Download link: https://ossci-datasets.s3.amazonaws.com/mnist/

```
mkdir -p data && cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    wget https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz && gunzip $f.gz
done
cd ..
```

The program reads `data/` by default (`--data DIR` to change it).

## Build and run (PACE-ICE)

```
salloc -p ice-gpu --gres=gpu:h200:1 -N 1 --ntasks=1 --cpus-per-task=16 --mem=32G -t 1:00:00
module load gcc/12.3.0 cuda/12.6.1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
export OMP_NUM_THREADS=16
./build/mlp --backend cublas --hidden 1024
./build/mlp --backend serial --hidden 4096 --steps 50
./build/mlp --backend abc
```

Options are listed in the comment block at the top of `src/main.cpp` (defaults: 2000 steps,
batch 128, lr 0.1, seed 1, 10 untimed warmup steps). `--csv FILE` saves the loss at every step.
Invalid input prints `Invalid input.` and exits 1. Each run ends with one line like:

```
RESULT backend=cublas hidden=1024 steps=2000 timed_steps=1990 ms_per_step=0.1859 gflops=6586.34 final_loss=0.046605 test_acc=0.9717
```

## Custom classes

- `Matrix` — row-major float matrix stored in a backend's memory
- `Backend` — interface (gemm, transpose, and the element-wise training ops)
- `CpuSerialBackend`, `CpuOmpBackend` — CPU backends
- `CudaBackend` — GPU base class, with `CudaNaiveBackend`, `CudaTiledBackend`, `CublasBackend`
- `DenseLayer` — one fully connected layer
- `MLP` — the network
- `MnistData` — loads the MNIST files

## Results

All runs were 2000 steps on the same node type, except `serial` at H = 4096 (see below).
The raw logs and per-step loss CSVs are in `results/`.

ms per step (speedup over serial):

| H | serial | omp | naive | tiled | cublas |
|---|---|---|---|---|---|
| 128 | 35.04 | 4.758 (7.4x) | 0.1396 (251x) | 0.1353 (259x) | 0.1385 (253x) |
| 256 | 96.93 | 7.543 (12.9x) | 0.1618 (599x) | 0.1495 (648x) | 0.1451 (668x) |
| 512 | 264.6 | 28.22 (9.4x) | 0.2240 (1181x) | 0.1845 (1434x) | 0.1533 (1726x) |
| 1024 | 1713.5 | 94.15 (18.2x) | 0.3935 (4355x) | 0.3088 (5549x) | 0.1859 (9217x) |
| 2048 | 5764.4 | 298.3 (19.3x) | 1.057 (5452x) | 0.7562 (7623x) | 0.3038 (18975x) |
| 4096 | 27321* | 1746.8 (15.6x) | 3.651 (7483x) | 2.367 (11543x) | 0.6901 (39590x) |

GEMM GFLOPS:

| H | serial | omp | naive | tiled | cublas |
|---|---|---|---|---|---|
| 128 | 1.85 | 13.65 | 465 | 480 | 469 |
| 256 | 1.60 | 20.56 | 958 | 1037 | 1069 |
| 512 | 1.55 | 14.56 | 1834 | 2226 | 2679 |
| 1024 | 0.71 | 13.00 | 3111 | 3965 | 6586 |
| 2048 | 0.70 | 13.61 | 3839 | 5367 | 13360 |
| 4096 | 0.53 | 8.34 | 3988 | 6152 | 21100 |

The GPU is faster than the CPU at every width. At small H the three GPU backends are about the
same (~0.14 ms), since the matrices are too small to keep the GPU busy. The tiled kernel matches
cuBLAS at H = 128–256, but drops to 29% of cuBLAS GFLOPS at H = 4096. OpenMP gets 7–19x on 16 threads.

## Matching loss curves

The backends add in a different order, so the losses are not bit-identical. Tolerance:
- `omp` vs `serial`: identical
- GPU backends vs `serial`: final loss within 2%, test accuracy within 0.2 percentage points

All runs pass. `omp` is identical to `serial` at every step. The largest GPU differences are 1.99%
final loss (`naive`/`tiled` at H = 1024) and 0.04 percentage points accuracy. At H = 4096 the GPU
backends are compared to `omp`, which is identical to `serial` over its 50 steps.

## Slow backend

\* `serial` at H = 4096 takes about 27 s per step (2000 steps would take about 15 hours), so it was
timed over a fixed 50 steps (40 timed) instead of trained to completion. Its loss and accuracy are
not compared to the other runs.
