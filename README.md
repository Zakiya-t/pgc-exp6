# Experiment 6: Memory Optimization in CUDA

> **Course:** Memory Systems and Synchronization  
> **Lab:** Experiment 6 — Coalesced vs. Uncoalesced Global Memory Access, Shared-Memory Tiling & Naive Matrix Multiplication  
> **Target Platform:** CUDA C/C++ on NVIDIA RTX 4500 Ada Generation (`sm_89`)

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Objectives & Learning Outcomes](#2-objectives--learning-outcomes)
3. [System & Software Configuration](#3-system--software-configuration)
4. [Architecture & Kernel Design](#4-architecture--kernel-design)
5. [Experimental Procedure & Execution Steps](#5-experimental-procedure--execution-steps)
6. [Methodology & Evaluation Metrics](#6-methodology--evaluation-metrics)
7. [Results & Performance Analysis](#7-results--performance-analysis)
8. [Performance Comparison Graph & Execution Captures](#8-performance-comparison-graph--execution-captures)
9. [Conclusion](#9-conclusion)
10. [Author](#10-author)

---

## 1. Problem Statement

On modern GPUs, compute throughput far outpaces off-chip DRAM (global memory) bandwidth. Because GPU threads execute in lockstep groups of **32 threads called warps**, the memory controller achieves peak bandwidth only when consecutive threads in a warp access **contiguous, aligned addresses** in global memory (**memory coalescing**).

When a kernel performs **strided** or scattered global memory accesses—such as writing matrix columns in row-major order during a naive matrix transpose—each warp issues up to 32 separate memory transactions and wastes most of the fetched cache lines. Similarly, in **naive matrix multiplication**, each thread repeatedly streams rows and columns directly from global memory with zero on-chip data reuse, keeping the kernel severely **memory-bound**.

This experiment investigates how global-memory access patterns dictate GPU performance by:
1. Comparing an **uncoalesced** matrix transpose against a **coalesced** shared-memory tiled transpose (with bank-conflict padding).
2. Benchmarking a **naive matrix multiplication** kernel to observe the performance ceiling of uncached/un-reused global memory traffic.

---

## 2. Objectives & Learning Outcomes

- **Analyze Memory Coalescing:** Demonstrate quantitatively how coalesced vs. strided global-memory accesses impact effective memory bandwidth ($\text{GB/s}$) and kernel latency ($\text{ms}$).
- **2D Grid & Block Mapping:** Design and launch 2D CUDA kernels using `dim3` thread blocks (`32 × 32` for transpose, `16 × 16` for matrix multiplication) and grid dimensions with boundary guards.
- **Shared-Memory Optimization & Bank Conflict Avoidance:** Use on-chip `__shared__` memory (`tile[32][33]`) with `__syncthreads()` and `+1` column padding to convert strided column writes into coalesced row writes without shared-memory bank conflicts.
- **Accurate GPU Benchmarking:** Measure kernel execution time on the device using **CUDA Events** (`cudaEvent_t`) with warm-up launches and multi-iteration averaging, computing effective bandwidth ($\text{GB/s}$) and compute throughput ($\text{GFLOPS}$).
- **Host-Side Correctness Verification:** Validate all GPU kernel outputs against deterministic CPU reference checks.

---

## 3. System & Software Configuration

All benchmarks were compiled and executed locally on a workstation equipped with an **NVIDIA Ada Lovelace** GPU under Windows WDDM.

| Component | Specification / Version | Source / Verification |
| :--- | :--- | :--- |
| **GPU Model** | NVIDIA RTX 4500 Ada Generation | `nvidia-smi` / `cudaGetDeviceProperties` |
| **Compute Capability** | `8.9` (`sm_89`, Ada Lovelace) | `exp6.exe` runtime output |
| **GPU Memory (VRAM)** | `24,570 MiB` (~24 GB) | `nvidia-smi` |
| **Power Cap / Driver Model** | `210 W` TDP / Windows `WDDM` | `nvidia-smi` |
| **NVIDIA Driver / KMD** | `610.47` (CUDA UMD `13.3`) | `nvidia-smi` |
| **CUDA Compiler (`nvcc`)** | Release `13.4`, `V13.4.92` (`cuda_13.4.r13.4`) | `nvcc --version` |
| **Host Compiler / Shell** | Visual Studio 2026 Developer Command Prompt `v18.11.4` (`x64`) | `vcvarsall.bat` |
| **Language & Optimization** | CUDA C/C++, compiled with `-O2 -arch=sm_89` | `nvcc` build flags |

---

## 4. Architecture & Kernel Design

### 4.1 Memory Access Patterns & Shared-Memory Tiling

```mermaid
flowchart LR
    subgraph Naive["Kernel 1: transposeNaive (Uncoalesced)"]
        G1["Global Memory (in)<br/>Row-major read: in[y*N + x]<br/>COALESCED (1-4 txns/warp)"] --> R1["Thread Registers<br/>1 element/thread"]
        R1 --> G2["Global Memory (out)<br/>Column write: out[x*N + y]<br/>STRIDED by N (Up to 32 txns/warp)"]
    end

    subgraph Coalesced["Kernel 2: transposeCoalesced (Shared-Memory Tile)"]
        G3["Global Memory (in)<br/>Row-major read: in[y*N + x]<br/>COALESCED"] --> SM["Shared Memory<br/>__shared__ float tile[32][33]<br/>(+1 padding avoids 32-way bank conflicts)"]
        SM -->|"__syncthreads() +<br/>swapped blockIdx"| G4["Global Memory (out)<br/>Row-major write: out[y*N + x]<br/>COALESCED"]
    end
```

### 4.2 Implemented Kernels ([`exp6.cu`](exp6.cu))

| Kernel | Grid & Block Config | Default Size ($N$) | Memory Access Behaviour |
| :--- | :--- | :--- | :--- |
| **`transposeNaive`** | `blockT(32, 32)`<br/>`gridT(128, 128)` | `4096 × 4096` (`64 MiB` per matrix) | Threads read `in[y * N + x]` (coalesced across warp `threadIdx.x`), then write `out[x * N + y]` with stride `N` (uncoalesced). |
| **`transposeCoalesced`** | `blockT(32, 32)`<br/>`gridT(128, 128)` | `4096 × 4096` (`64 MiB` per matrix) | Loads a `32 × 32` tile coalesced into `__shared__ float tile[32][33]`, calls `__syncthreads()`, swaps `blockIdx.x` / `blockIdx.y`, and writes `tile[threadIdx.x][threadIdx.y]` coalesced to `out[y * N + x]`. The `+1` column padding eliminates 32-way shared-memory bank conflicts when reading columns of `tile`. |
| **`matMulNaive`** | `block(16, 16)`<br/>`grid(64, 64)` | `1024 × 1024` (`4 MiB` per matrix) | Each thread computes one output `C[row][col]` over `k = 0..N-1`. Performs `2` global loads (`A[row*N+k]`, `B[k*N+col]`) per multiply-add (`2` FLOPs) with no shared-memory reuse. |

---

## 5. Experimental Procedure & Execution Steps

1. **Verify GPU & Compiler Environment:**
   Opened the **Visual Studio 2026 Developer Command Prompt (`x64`)** and verified the GPU driver and CUDA toolkit:
   ```bat
   nvidia-smi
   nvcc --version
   ```
2. **Implement Kernels & Host Harness ([`exp6.cu`](exp6.cu)):**
   - Defined `TILE = 32`, `BLK = 16`, and the `CHECK(...)` CUDA error-handling macro.
   - Implemented `transposeNaive`, `transposeCoalesced`, and `matMulNaive`.
   - Added CUDA-event timing (`timeTranspose` with `20` repetitions and inline `matMulNaive` timing with `5` repetitions, each preceded by a warm-up launch).
   - Added CPU verification functions (`checkTranspose` for full-matrix exact match; `checkMatMul` for 20 randomized double-precision spot checks).
3. **Compile for Target GPU Architecture:**
   - Initial compilation without an architecture flag (`nvcc -O2 -o exp6.exe exp6.cu`) produced a runtime PTX JIT mismatch because `nvcc` 13.4 emitted PTX newer than the installed CUDA 13.3 user-mode driver:
     ```text
     CUDA error: the provided PTX was compiled with an unsupported toolchain. (exp6.cu:83)
     ```
   - Recompiled directly to native **Ada Lovelace (`sm_89`)** SASS binary to resolve the mismatch:
     ```bat
     nvcc -O2 -arch=sm_89 -o exp6.exe exp6.cu
     ```
4. **Execute & Record Measurements:**
   Ran the executable with default matrix sizes (`NT = 4096`, `NM = 1024`):
   ```bat
   exp6.exe
   ```
   *(Optional custom sizes are supported via CLI arguments: `exp6.exe <NT> <NM>`, e.g., `exp6.exe 2048 512`.)*

---

## 6. Methodology & Evaluation Metrics

### Timing Protocol
Because CUDA kernel launches are asynchronous relative to the host CPU, wall-clock CPU timers do not capture true GPU execution time. Instead, [`exp6.cu`](exp6.cu) uses **CUDA Events**:
1. Issue **1 warm-up kernel launch** followed by `cudaDeviceSynchronize()` to eliminate first-launch initialization overhead and JIT/driver latency.
2. Record start event (`cudaEventRecord(s)`), launch the kernel `reps` times (`20` for transpose, `5` for matmul), record stop event (`cudaEventRecord(e)`), synchronize (`cudaEventSynchronize(e)`), and divide total elapsed time by `reps`.

### Performance & Verification Formulas

- **Effective Memory Bandwidth (Matrix Transpose)** — accounts for 1 global read + 1 global write of every 4-byte `float`:

$$\text{Effective Bandwidth (GB/s)} = \frac{2 \times N^2 \times 4\text{ bytes}}{\text{Time (ms)} \times 10^6}$$

- **Compute Throughput (Matrix Multiplication)** — accounts for 1 multiply + 1 add ($2\text{ FLOPs}$) per inner-loop step across $N^3$ steps:

$$\text{Throughput (GFLOPS)} = \frac{2 \times N^3}{\text{Time (ms)} \times 10^6}$$

- **Coalescing Speedup:**

$$\text{Speedup} = \frac{t_{\text{uncoalesced}}}{t_{\text{coalesced}}}$$

- **Correctness Criteria:**
  - **Transpose (`checkTranspose`):** Exact element-wise check `out[j * N + i] == in[i * N + j]` across all $4096^2 = 16,777,216$ elements.
  - **MatMul (`checkMatMul`):** Double-precision reference accumulation across `20` random `(i, j)` coordinates with relative/absolute tolerance `|ref - C[i*N+j]| <= 1e-3 * |ref| + 1e-3`.

---

## 7. Results & Performance Analysis

### 7.1 Measured Observation Table (`NVIDIA RTX 4500 Ada Generation`, CC `8.9`)

| Kernel | Matrix Size ($N$) | Execution Time ($\text{ms}$) | Effective Bandwidth / Throughput | Verification |
| :--- | :---: | :---: | :---: | :---: |
| **Transpose: Uncoalesced (`transposeNaive`)** | `4096 × 4096` | `0.739 ms` | `181.7 GB/s` | `PASS` |
| **Transpose: Coalesced (`transposeCoalesced`)** | `4096 × 4096` | `0.394 ms` | `340.7 GB/s` | `PASS` |
| **Naive Matrix Multiplication (`matMulNaive`)** | `1024 × 1024` | `0.896 ms` | `2395.6 GFLOPS` | `PASS` |

- **Measured Transpose Speedup (Uncoalesced / Coalesced):** **`1.88x`** (`0.739 ms` $\rightarrow$ `0.394 ms`)

### 7.2 Comparison with Lab Manual Reference (`Tesla T4`, CC `7.5`)

| Metric | RTX 4500 Ada (Measured) | Tesla T4 (Lab Manual Ref.) | Relative Difference |
| :--- | :---: | :---: | :--- |
| **Transpose Uncoalesced Time** | `0.739 ms` (`181.7 GB/s`) | `1.850 ms` (`145.1 GB/s`) | `2.50x` lower latency |
| **Transpose Coalesced Time** | `0.394 ms` (`340.7 GB/s`) | `0.720 ms` (`372.8 GB/s`) | `1.83x` lower latency |
| **Transpose Speedup** | `1.88x` | `2.57x` | Both confirm strong coalescing gains |
| **Naive MatMul Time / Rate** | `0.896 ms` (`2395.6 GFLOPS`) | `3.900 ms` (`550.6 GFLOPS`) | `4.35x` higher throughput |

### 7.3 Technical Analysis

1. **Why Coalesced Transpose Wins (`1.88x` Speedup):**
   In `transposeNaive`, consecutive threads in a warp (`threadIdx.x = 0..31`) read contiguous elements of `in`, but write to `out[x * N + y]` where adjacent threads are separated by `N = 4096` floats (`16 KiB` stride). Each warp write fractures into many uncoalesced global memory transactions. By staging a `32 × 32` tile in on-chip shared memory (`transposeCoalesced`), swapping block coordinates, and writing row-wise across `threadIdx.x`, **both** global loads and global stores become fully coalesced, boosting effective bandwidth from **`181.7 GB/s` to `340.7 GB/s`**.
2. **Role of `+1` Shared-Memory Padding (`tile[TILE][TILE + 1]`):**
   Shared memory is organized into **32 banks** (4-byte stride). Without padding (`tile[32][32]`), reading down a column `tile[threadIdx.x][threadIdx.y]` maps all 32 threads in a warp to the **same memory bank**, serializing into a **32-way bank conflict**. Adding one extra column (`[32][33]`) shifts successive rows by 1 bank, ensuring all 32 threads in a warp hit **32 distinct banks** in parallel.
3. **Why Ada Lovelace Uncoalesced Transpose Is Still Relatively Fast (`181.7 GB/s` vs. `145.1 GB/s` on T4):**
   Ada Lovelace (`sm_89`) features a large on-die L2 cache that partially buffers strided writes compared to older Turing (`sm_75`) architectures—explaining why the uncoalesced-to-coalesced speedup is `1.88x` on RTX 4500 Ada versus `2.57x` on Tesla T4. Even with large L2 caching, eliminating strided global writes via shared memory nearly doubles effective bandwidth (`+87.5%`).
4. **Why Naive Matrix Multiplication Remains Memory-Bound (`2395.6 GFLOPS`):**
   In `matMulNaive`, each of the $N^2 = 1{,}048{,}576$ threads executes $N = 1024$ loop iterations, performing `2` global reads (`8 bytes`) for `2` floating-point operations (`1` multiply + `1` add)—an arithmetic intensity of only **$0.25\text{ FLOP/byte}$** (or 1 global load per FLOP). Although `2395.6 GFLOPS` (`0.896 ms`) on RTX 4500 Ada is `4.35x` faster than the T4 reference (`550.6 GFLOPS`), it still represents a small fraction of Ada's peak FP32 compute because every element of `A` and `B` is fetched from global memory $N$ times instead of being reused from shared memory.

---

## 8. Performance Comparison Graph & Execution Captures

### Performance Comparison Graph

![CUDA Experiment 6 Performance Comparison](results/performance_comparison.png)

### Captured Terminal Output & Environment Verification

| Verification Step | Screenshot |
| :--- | :--- |
| **GPU & Driver Configuration (`nvidia-smi`)** | ![GPU Configuration](results/comfig.png) |
| **CUDA Compiler Version (`nvcc --version`)** | ![CUDA Compiler Version](results/version.png) |
| **Build (`-arch=sm_89`) & Benchmark Results (`exp6.exe`)** | ![Execution Results](results/result.png) |

---

## 9. Conclusion

This experiment demonstrates that **memory access patterns and data locality dominate GPU kernel performance**, even when total data movement remains identical:

- Converting strided global-memory writes into contiguous, bank-conflict-free transfers via a padded `__shared__` memory tile (`tile[32][33]`) reduced `4096 × 4096` matrix transpose latency from **`0.739 ms` to `0.394 ms`**, delivering a **`1.88x` speedup** and increasing effective global bandwidth from **`181.7 GB/s` to `340.7 GB/s`**.
- The naive `1024 × 1024` matrix multiplication benchmark executed in **`0.896 ms` (`2395.6 GFLOPS`)** with all outputs verified against CPU references (`PASS`), confirming that kernels lacking shared-memory data reuse remain limited by global-memory traffic (`1` global load per FLOP).
- **Next Optimization Step:** Apply **shared-memory tiling** to `matMulNaive` (staging $B \times B$ sub-matrices of `A` and `B` in `__shared__` memory) to cut global memory traffic by a factor of $B$ and unlock much higher arithmetic intensity.

---

## 10. Author

- **Name:** `Zakiya-t`
- **Roll Number:** `01FE24BCI038`
- **Email:** `01fe24bci038@kletech.ac.in`
- **Experiment:** Memory Systems and Synchronization — Experiment 6: Memory Optimization in CUDA
