[![MIT license](https://img.shields.io/badge/license-MIT-blue)](LICENSE) ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599c) ![CUDA 12.8+](https://img.shields.io/badge/CUDA-12.8%2B-76b900) ![CUDA-aware MPI](https://img.shields.io/badge/MPI-CUDA--aware-555)

# MightyBatticeLoltzmann 🦗

Multi-GPU D2Q9 Lattice Boltzmann fluid simulation, implemented in CUDA with MPI domain decomposition for distributed-memory runs on many GPUs across different cluster nodes.

The implementation simulates shear-wave decay and lid-driven cavity flow. It was built step by step as coursework for [HPC: Distributed-Memory Parallelization on GPUs](https://pastewka.github.io/Accelerators/). First optimizing the kernels for a single-GPU implementation, then using MPI to distribute them over up to **40 × H100 GPUs**, where it was measured at **1101 billion lattice updates per second (BLUPS)**, representing 96% of perfect linear scaling.

<p align="center">
  <img src="assets/readme/streamlines.webp" width="49%" alt="Streamlines of a lid-driven cavity simulation">
  <img src="assets/readme/velocities.webp" width="49%" alt="Velocity magnitude of a lid-driven cavity simulation">
</p>

*Example of lid-driven cavity simulation with 25,000 × 25,000 cells, ω = 1.5 and lid velocity 0.1, over 90 million time steps on 8 × H100 GPUs: streamlines (left) and velocity magnitude (right).*

## Benchmarks

All benchmarks ran the lid-driven cavity with the main solver versions (`cuda_mpi/04`), using one MPI rank per GPU on cluster nodes equipped with 4 GPUs each. Throughput is measured in billion lattice updates per second (BLUPS).

#### Single GPU

Grid sizes from 100² to 30,000² cells for 10,000 time steps, measured with `cuda_mpi/04` on a single rank. The table lists the highest measured BLUPS values for each GPU:

![Throughput in BLUPS over grid size on a single H100, A100, and RTX 5070 Ti in single and double precision](assets/readme/bench_single_fp32_fp64.png)

| GPU | FP32 peak BLUPS | FP64 peak BLUPS |
|---|---|---|
| H100 | 28.7 | 14.6 |
| A100 | 21.0 | 11.0 |
| RTX 5070 Ti | 10.4 | 2.6 |

#### Multiple GPUs

Grid sizes of 30,000² and 60,000² cells for 5,000 time steps in FP32 precision. Efficiency is measured against perfect scaling of a single GPU (28.7 BLUPS for one H100, 20.6 BLUPS for one A100, times the number of GPUs):

![Throughput in BLUPS over the number of GPUs for 30,000 and 60,000 squared grids](assets/readme/bench_multi_30k_60k.png)

<table>
<tr>
<td valign="top">

| H100 GPUs | | 30,000² cells | Scaling efficiency | | 60,000² cells | Scaling efficiency |
|---|---|---|---|---|---|---|
| 8 | | 222.5 | 97% | | 227.2 | 99% |
| 12 | | 335.2 | 97% | | 337.7 | 98% |
| 16 | | 431.3 | 94% | | 451.9 | 98% |
| 20 | | 540.4 | 94% | | 565.2 | 98% |
| 24 | | 645.2 | 94% | | 674.8 | 98% |
| 30 | | 788.2 | 92% | | 840.7 | 98% |
| 40 | | 998.4 | 87% | | **1101.2** | **96%** |

</td>
<td valign="top">

| A100 GPUs | | 30,000² cells | Scaling efficiency |
|---|---|---|---|
| 1 | | 20.6 | 100% |
| 2 | | 41.2 | 100% |
| 4 | | 80.9 | 98% |
| 6 | | 122.2 | 99% |
| 8 | | 162.8 | 99% |
| 12 | | 243.1 | 98% |
| 16 | | 322.9 | 98% |
| 24 | | 474.1 | **96%** |

</td>
</tr>
</table>

The full results are in the `benchmarks_*.txt` files in [implementations/cuda_mpi/04](implementations/cuda_mpi/04), and the raw cluster output is in [scripts/cluster/BwUniCluster3/legacy/logs](scripts/cluster/BwUniCluster3/legacy/logs).

## Repository layout

```
implementations/
  cuda_basic/01–19   single-GPU versions, 18 is the main solver
  cuda_mpi/01–07     multi-GPU versions, 04 is the main solver
  */tools/           shared export code and Python plotting scripts
scripts/cluster/     Slurm job scripts, simulation inputs, and job logs
```

<details>
<summary>What changed in each version</summary>

**Single GPU (`implementations/cuda_basic/`)**

* `01` - first attempt with separate kernels for density, velocity, collision, and streaming, and non-coalesced memory access
* `02` - coalesced memory access
* `03` - attempts to load distribution values into shared memory
* `04` - fused density/velocity and collision/streaming kernels, fewer global memory loads (big gain)
* `05` - one fully fused kernel for all operations (big gain)
* `06` - attempt at explicitly vectorized memory access (unfinished, does not compile)
* `07` - version 05 with explicitly unrolled loops
* `08` - version 05 with pull instead of push streaming, no shared memory
* `09` - version 08 with shared memory (unfinished, does not compile)
* `10` - version 05 without global writes of density and velocity, no shared memory (big gain)
* `11` - version 10 with non-coalesced memory access (big drop)
* `12` - version 10 with flattened 1D arrays instead of 2D arrays
* `13` - version 10 with inlined device functions, optional density/velocity writes, new lid-driven cavity mode
* `14` - FP32/FP64 selection at compile time
* `15` - micro-optimized computations
* `16` - pull streaming with shared memory again
* `17` - no loop unrolling hints
* `18` - better data export and progress display (main single-GPU result)
* `19` - optional input file for simulation parameters

**Multi GPU (`implementations/cuda_mpi/`)**

* `01` - first MPI version of `cuda_basic/18`, 1D domain decomposition along the y-axis with separate halo arrays
* `02` - separate kernels for inner and outer cells
* `03` - optional input file for simulation parameters
* `04` - asynchronous MPI communication, overlapping the halo exchange with the inner-cell computation (main solver)
* `05` - attempt at 2D domain decomposition (unfinished, does not compile)
* `06` - version 04 without the branchless kernel variant and unused code
* `07` - simplified copy of 04 for presentation screenshots (not meant to compile)

</details>

## Build and run

Use CMake 3.26 or newer. CUDA builds require NVIDIA CUDA Toolkit 12.8 or newer. The default CUDA configuration builds version `cuda_basic_18`. Enable `MBL_ENABLE_MPI` to build version `cuda_mpi_04`. Enable `MBL_BUILD_LEGACY` to build additional solver prototype versions and examples. Some legacy targets also require MPI.

## Limitations

- D2Q9 lattice with a single-relaxation-time (BGK) collision model only
- 1D domain decomposition, so the grid height must be divisible by the number of GPUs
- Distributed runs require CUDA-aware MPI and one GPU per rank
