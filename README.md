# Experiment 6: CUDA Memory Optimization Techniques

## 1. Introduction

This experiment examines how memory access patterns and shared-memory optimization affect CUDA kernel performance on an NVIDIA GeForce RTX 5060 Ti GPU.

Two major workloads are implemented and evaluated:

- **Matrix Transpose:** Comparison of uncoalesced global-memory access with an optimized shared-memory tiled transpose.
- **Matrix Multiplication:** Performance evaluation of a basic CUDA matrix multiplication kernel without shared-memory reuse.

The transpose implementation uses shared-memory tiling, swapped block coordinates, and bank-conflict padding to improve memory access efficiency.

Three complete benchmark runs were conducted to compare execution time, effective memory bandwidth, speedup, and numerical correctness.

## 2. Objectives

- Understand global-memory coalescing in CUDA.
- Implement a basic matrix transpose kernel.
- Optimize matrix transpose using shared memory.
- Study the effect of shared-memory bank conflicts.
- Apply padding to shared-memory tiles.
- Implement and benchmark naive CUDA matrix multiplication.
- Compare execution time and memory bandwidth across multiple runs.
- Verify the correctness of all kernel outputs.

## 3. Experimental Environment

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| CUDA Architecture | sm_120 |
| Operating System | Windows |
| Build Environment | CUDA-enabled Visual Studio Developer Command Prompt |
| Working Directory | `C:\CUDA_Labs` |
| Matrix Transpose Size | 4096 × 4096 |
| Matrix Multiplication Size | 1024 × 1024 |
| Data Type | Float32 |
| Benchmark Runs | 3 complete runs |

Compilation command:

```bash
nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
```

## 4. Kernel Implementation and Concepts

### 4.1 Uncoalesced Matrix Transpose

The basic transpose kernel reads input elements in a contiguous manner, but writes the transposed elements using a strided memory pattern.

Input indexing:

`in[y * N + x]`

Output indexing:

`out[x * N + y]`

Although adjacent threads read adjacent memory locations, their output writes are separated by a stride of 4096 elements.

This reduces global-memory coalescing and affects memory bandwidth.

### 4.2 Optimized Matrix Transpose Using Shared Memory

The optimized transpose uses shared memory to reorganize data before writing it back to global memory.

The implementation follows these steps:

1. Threads load a 32 × 32 tile from global memory.
2. The tile is stored in shared memory.
3. `__syncthreads()` ensures all threads finish loading.
4. Threads read the tile in transposed order.
5. Swapped block coordinates make output writes contiguous across adjacent threads.

The shared-memory array uses the dimensions:

`tile[32][33]`

The additional column prevents shared-memory bank conflicts during column-wise access.

**Thread and grid configuration:**

- Block dimensions: 32 × 32
- Threads per block: 1024
- Grid dimensions: 128 × 128
- Total blocks: 16,384

### 4.3 Naive Matrix Multiplication

The second workload implements a basic CUDA matrix multiplication kernel.

Each CUDA thread calculates one output element:

\[
C[i][j]=\sum_{k=0}^{N-1}A[i][k]\times B[k][j]
\]

For a 1024 × 1024 matrix, each thread performs the required multiplication and accumulation for its assigned output element.

This implementation does not use shared-memory tiling. Therefore, matrix elements are repeatedly fetched from global memory.

## 5. Performance Calculation

The following formulas are used to evaluate the benchmark results.

### Average Execution Time

\[
T_{avg}=\frac{T_1+T_2+T_3}{3}
\]

### Transpose Speedup

\[
Speedup=\frac{T_{uncoalesced}}{T_{coalesced}}
\]

### Effective Memory Bandwidth

Considering one read and one write of an N × N Float32 matrix:

\[
Bandwidth=\frac{2\times N\times N\times4}{Execution\ Time}
\]

### Matrix Multiplication Performance

\[
GFLOPS=\frac{2\times N^3}{Execution\ Time\times10^9}
\]

Execution time is converted into seconds when calculating bandwidth and GFLOPS.

## 6. Repository Structure

```text
Experiment_6/
│
├── images/
│   ├── 01_compile_and_run1.png
│   ├── 02_complete_run2.png
│   ├── 03_complete_run3.png
│   ├── 04_initial_transpose_validation.png
│   ├── performance_comparison_dashboard.png
│   ├── transpose_execution_and_bandwidth.png
│   ├── transpose_speedup_analysis.png
│   └── naive_matmul_performance.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── Makefile
│   └── exp6.cu
│
├── .gitignore
└── README.md
```

### Important Files

| File | Purpose |
|---|---|
| `src/exp6.cu` | Contains transpose and matrix multiplication CUDA kernels |
| `src/Makefile` | Automates compilation using NVCC |
| `scripts/generate_charts.py` | Generates performance comparison charts |
| `images/` | Stores execution screenshots and performance visualizations |

## 7. Execution Procedure

### Step 1: Initialize CUDA Environment

Open the CUDA-enabled Visual Studio Developer Command Prompt.

Navigate to:

```bash
cd C:\CUDA_Labs
```

### Step 2: Compile the CUDA Program

```bash
nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
```

### Step 3: Execute the Program

```bash
exp6.exe
```

The program performs the matrix transpose and matrix multiplication benchmarks and displays their execution times, bandwidth, speedup, and correctness status.

### Step 4: Repeat the Benchmark

Execute the program for three complete runs and record the results.

The initial transpose-only validation is retained as supplementary evidence and is not included in the three-run averages.

## 8. Experimental Results

### 8.1 Part A — Matrix Transpose

Matrix dimensions: **4096 × 4096 (Float32)**

| Execution | Uncoalesced Time | Uncoalesced BW | Coalesced Time | Coalesced BW | Speedup |
|---|---:|---:|---:|---:|---:|
| Run 1 | 0.791 ms | 169.65 GB/s | 0.455 ms | 294.91 GB/s | 1.74× |
| Run 2 | 0.822 ms | 163.28 GB/s | 0.447 ms | 300.29 GB/s | 1.84× |
| Run 3 | 0.814 ms | 164.85 GB/s | 0.429 ms | 312.94 GB/s | 1.90× |
| **Average** | **0.809 ms** | **165.93 GB/s** | **0.444 ms** | **302.71 GB/s** | **1.83×** |

Supplementary initial validation:

| Uncoalesced Time | Coalesced Time | Speedup |
|---:|---:|---:|
| 0.823 ms | 0.423 ms | 1.94× |

All transpose correctness checks reported **PASS**.

### 8.2 Part B — Naive Matrix Multiplication

Matrix dimensions: **1024 × 1024 (Float32)**

| Execution | Time | Performance | Correctness |
|---|---:|---:|---|
| Run 1 | 1.546 ms | 1388.80 GFLOPS | PASS |
| Run 2 | 1.527 ms | 1406.63 GFLOPS | PASS |
| Run 3 | 1.516 ms | 1416.18 GFLOPS | PASS |
| **Average** | **1.530 ms** | **1403.87 GFLOPS** | **PASS** |

## 9. Performance Visualizations

The experiment includes the following generated charts:

1. Overall performance comparison dashboard.
2. Transpose execution-time and bandwidth comparison.
3. Speedup analysis across the three benchmark runs.
4. Naive matrix multiplication performance.

These visualizations help compare the optimized and baseline implementations.

## 10. Result Analysis

### 10.1 Improvement Through Memory Coalescing

The optimized transpose achieved an average execution time of 0.444 ms compared with 0.809 ms for the uncoalesced implementation.

This produced an average speedup of **1.83×**.

The improvement comes from reorganizing memory accesses so adjacent threads perform contiguous global-memory writes.

### 10.2 Shared-Memory Padding

Using a 32 × 33 shared-memory tile instead of 32 × 32 helps eliminate bank conflicts during transposed column accesses.

The optimized implementation achieved an average effective bandwidth of 302.71 GB/s, compared with 165.93 GB/s for the uncoalesced implementation.

This represents an **82.4% increase in effective bandwidth**.

### 10.3 Naive Matrix Multiplication Performance

The 1024 × 1024 matrix multiplication kernel achieved an average performance of **1403.87 GFLOPS** with an execution time of 1.530 ms.

Although all correctness checks passed, the kernel repeatedly accesses matrix elements from global memory.

Using shared-memory tiling in a future optimized implementation could reduce redundant memory accesses.

### 10.4 Variation Across Runs

Small differences were observed between the three benchmark runs.

For example, coalesced transpose execution time varied from 0.455 ms to 0.429 ms.

Such variations can occur due to GPU clock behavior and operating-system scheduling.

## 11. Conclusion

This experiment demonstrated how CUDA memory access patterns influence GPU performance.

The shared-memory tiled transpose, combined with swapped block coordinates and 32 × 33 padding, improved the average transpose performance from 0.809 ms to 0.444 ms, achieving a **1.83× speedup** and an **82.4% bandwidth improvement**.

The naive 1024 × 1024 matrix multiplication kernel achieved an average of **1403.87 GFLOPS**.

All transpose and matrix multiplication correctness checks passed across the benchmark runs.

Overall, the experiment highlights the importance of memory coalescing, shared-memory optimization, and bank-conflict reduction in CUDA programming.
