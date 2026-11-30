// CUDA & MPI implementation of Lattice-Boltzmann with notable properties:
// - coalesced memory accesses of df values
// - shared memory tiling for df values
// - fully fused density/velocity/collision/streaming kernel (push)
// - lid-driven cavity with bounce-back boundary conditions
// - fp32/fp64 precision switch at compile-time for df, density, velocity values
// - int and fp versions of the directions vectors to avoid casting
// - export interval synced global write-back of density and velocity values
// - 1D domain decomposition along the Y-axis for multi-rank execution
// - additional halo arrays for push streaming and async MPI halo exchange
// - separate kernels for inner/outer cells
// - optional input.txt file for simulation parameters passed via command line
// - overlap of MPI communication and compute kernel for inner cells

#include "../../tools/config.cuh"
#include "../../tools/data_export.h"
#include "../../tools/utilities.h"
#include "initialization.cuh"
#include "simulation.cuh"
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <iterator>
#include <mpi.h>
#ifdef MBL_HAVE_MPIX_QUERY_CUDA_SUPPORT
#include <mpi-ext.h>
#endif
#include <spdlog/spdlog.h>
#include <vector>



int main(int argc, char *argv[])
{
    // configure spdlog to display error messages like this:
    // [year-month-day hour:min:sec] [type] [message]
    spdlog::set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");

    // =========================================================================
    // MPI handling
    // =========================================================================
    MPI_Init(&argc, &argv);

    // get the total number of processes and the rank of this process
    int RANK_SIZE, RANK;
    MPI_Comm_size(MPI_COMM_WORLD, &RANK_SIZE);
    MPI_Comm_rank(MPI_COMM_WORLD, &RANK);

    // split by node
    MPI_Comm NODE_COMM;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &NODE_COMM);

    int RANK_SIZE_LOCAL, RANK_LOCAL;
    MPI_Comm_size(NODE_COMM, &RANK_SIZE_LOCAL);
    MPI_Comm_rank(NODE_COMM, &RANK_LOCAL);

    // =========================================================================
    // GPU selection
    // =========================================================================
    char hostname[MPI_MAX_PROCESSOR_NAME]{};
    int hostname_length = 0;
    MPI_Get_processor_name(hostname, &hostname_length);

    const auto AbortStartup = [&](const std::string& message)
    {
        SPDLOG_ERROR("Rank {} (local {}) on {}: {}",
            RANK, RANK_LOCAL, hostname, message);

        // stops all processes
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::abort();
    };

    int N_GPUS_VISIBLE = 0;
    cudaError_t device_err = cudaGetDeviceCount(&N_GPUS_VISIBLE);
    if (device_err != cudaSuccess || N_GPUS_VISIBLE == 0)
    {
        AbortStartup(fmt::format("No usable CUDA GPU is visible ({})",
            cudaGetErrorString(device_err)));
    }

    // pick GPU by local rank, or device 0 when the scheduler exposes one GPU per rank
    const int DEVICE = N_GPUS_VISIBLE == 1 ? 0 : RANK_LOCAL;
    if (DEVICE >= N_GPUS_VISIBLE)
    {
        AbortStartup(fmt::format("Local rank {} has only {} visible CUDA GPUs",
            RANK_LOCAL, N_GPUS_VISIBLE));
    }

    device_err = cudaSetDevice(DEVICE);
    if (device_err != cudaSuccess)
    {
        AbortStartup(fmt::format("Cannot select CUDA device {} ({})",
            DEVICE, cudaGetErrorString(device_err)));
    }

    cudaDeviceProp props{};
    device_err = cudaGetDeviceProperties(&props, DEVICE);
    if (device_err != cudaSuccess)
    {
        AbortStartup(fmt::format("Cannot read properties for CUDA device {} ({})",
            DEVICE, cudaGetErrorString(device_err)));
    }

    // compare GPU UUIDs because different ranks can see the same GPU as device 0
    const auto& uuid = props.uuid.bytes;
    std::vector<cudaUUID_t> local_uuids(RANK_SIZE_LOCAL);
    MPI_Allgather(uuid, sizeof(uuid), MPI_BYTE, local_uuids.data(),
        sizeof(uuid), MPI_BYTE, NODE_COMM);
    MPI_Comm_free(&NODE_COMM);

    for (int local_rank = 0; local_rank < RANK_SIZE_LOCAL; local_rank++)
    {
        if (local_rank != RANK_LOCAL &&
            std::equal(std::begin(uuid), std::end(uuid), local_uuids[local_rank].bytes))
        {
            AbortStartup(fmt::format("Local ranks {} and {} selected the same CUDA GPU",
                RANK_LOCAL, local_rank));
        }
    }

    std::string uuid_hex;
    for (const char byte : uuid)
    {
        uuid_hex += fmt::format("{:02x}", static_cast<unsigned char>(byte));
    }
    SPDLOG_INFO("Rank {} (local {}) on {} assigned CUDA device {} of {} ({}; UUID {})",
        RANK, RANK_LOCAL, hostname, DEVICE, N_GPUS_VISIBLE, props.name, uuid_hex);

    // =========================================================================
    // parameters and input file handling
    // =========================================================================
    // default input parameters before potentially loading an input file
    SimulationParameters parameters
    {
        // scale
        .N_X_TOTAL =    15'000,
        .N_Y_TOTAL =    10'000,
        .N_STEPS =      10'000,

        // parameters
        .omega =        1.7,
        .rho_0 =        1.0,
        .u_max =        0.1,
        .u_lid =        0.1,
        .n_sin =        2.0,

        // export
        .export_interval =  250'000,
        .export_name =      "H_B",
        .export_num =       "04",
        .export_rho =       false,
        .export_u_x =       false,
        .export_u_y =       false,
        .export_u_mag =     false,

        // mode
        .shear_wave_decay =     false,
        .lid_driven_cavity =    true,

        // misc
        .branchless =           false
    };

    // (optional) overwrite default with simulation parameters from a file
    if (RANK == 0)
    {
        // default input path and optional overwrite via first command line arg
        std::string inputPath = (argc > 1) ? argv[1] : "<unspecified>";

        if (std::filesystem::exists(inputPath))
        {
            std::ifstream infile(inputPath);
            std::string line;
            while (std::getline(infile, line))
            {
                // skip comments and empty lines
                if (line.empty() || line[0] == '#') continue;

                std::istringstream iss(line);
                std::string key, value;
                if (!(iss >> key >> value)) continue;

                OverwriteSimulationParameters(parameters, key, value);
            }

            printf("\n");
            SPDLOG_INFO("Rank 0 loaded parameters from {}",
                inputPath);
        }
        else
        {
            printf("\n");
            SPDLOG_WARN("Rank 0 did not find input file {}, using default parameters",
                inputPath);
        }

        DisplaySimulationParameters(parameters);
    }

    MPI_Bcast(&parameters, sizeof(SimulationParameters), MPI_BYTE, 0, MPI_COMM_WORLD);

    // simulation domain width, height, and number of cells before decomposition
    const uint32_t N_X_TOTAL =      parameters.N_X_TOTAL;
    const uint32_t N_Y_TOTAL =      parameters.N_Y_TOTAL;
    const uint32_t N_STEPS =        parameters.N_STEPS;
    const uint64_t N_CELLS_TOTAL =  static_cast<uint64_t>(N_X_TOTAL) * N_Y_TOTAL;

    // relaxation factor, rest density, max shear wave velocity, lid velocity,
    // number of sine periods, wavenumber (frequency)
    const FP omega =    parameters.omega;
    const FP rho_0 =    parameters.rho_0;
    const FP u_max =    parameters.u_max;
    const FP u_lid =    parameters.u_lid;
    const FP n_sin =    parameters.n_sin;
    const FP w_num =    (FP_CONST(2.0) * FP_PI * n_sin) / static_cast<FP>(N_Y_TOTAL);

    // data export settings
    const uint32_t export_interval =    parameters.export_interval;
    const std::string export_name =     parameters.export_name;
    const std::string export_num =      parameters.export_num;
    const bool export_rho =             parameters.export_rho;
    const bool export_u_x =             parameters.export_u_x;
    const bool export_u_y =             parameters.export_u_y;
    const bool export_u_mag =           parameters.export_u_mag;

    // simulation mode
    const bool shear_wave_decay =       parameters.shear_wave_decay;
    const bool lid_driven_cavity =      parameters.lid_driven_cavity;

    // misc stuff
    const bool branchless =             parameters.branchless;

#ifdef MBL_HAVE_MPIX_QUERY_CUDA_SUPPORT
    // halo exchange uses device buffers from step 2
    if (N_STEPS > 1 && (shear_wave_decay || RANK_SIZE > 1) && !MPIX_Query_cuda_support())
    {
        AbortStartup("MPI cannot exchange CUDA buffers. Load a CUDA-aware Open MPI build.");
    }
#endif

    // =========================================================================
    // domain decomposition
    // =========================================================================
    // rank 0: owns rows        0   to    (Y/r) - 1
    // rank 1: owns rows    (Y/r)   to   (2Y/r) - 1
    // rank 2: owns rows   (2Y/r)   to   (3Y/r) - 1
    // rank 3: ...
    const uint32_t N_X =            N_X_TOTAL;
    const uint32_t N_Y =            N_Y_TOTAL / RANK_SIZE;
    const uint32_t Y_START =        N_Y * RANK;
    const uint32_t Y_END =          Y_START + N_Y - 1;
    const uint32_t N_CELLS =        N_X * N_Y;
    const uint32_t N_CELLS_INNER =  (N_Y - 2) * N_X;
    const uint32_t N_CELLS_OUTER =  2 * N_X;
    const int RANK_ABOVE =          (RANK + 1) % RANK_SIZE;             // periodic
    const int RANK_BELOW =          (RANK - 1 + RANK_SIZE) % RANK_SIZE; // periodic
    const bool IS_TOP_RANK =        RANK == RANK_SIZE - 1;
    const bool IS_BOTTOM_RANK =     RANK == 0;

    if (N_Y_TOTAL % RANK_SIZE != 0)
    {
        if (RANK == 0)
        {
            SPDLOG_ERROR("Total Y must be divisible by number of processes ({} % {} != 0)",
                N_Y_TOTAL, RANK_SIZE);

            // stops all processes
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // =========================================================================
    // data structures and CUDA stuff
    // =========================================================================
    // host-side arrays of 9 pointers to device-side df arrays
    // df = [ pointer -> GPU array for dir 0, ..., pointer -> GPU array for dir 8 ]
    FP* df[9];
    FP* df_next[9];

    // for each dir i, allocate 1D array of size N_CELLS on the device
    // and store a pointer to it in df[i] / df_next[i]
    for (uint32_t i = 0; i < 9; i++)
    {
        // (regular df arrays)
        cudaMalloc(&df[i], N_CELLS * sizeof(FP));
        cudaMalloc(&df_next[i], N_CELLS * sizeof(FP));
    }

    // domain decomposition-specific df arrays for the halo cells
    // ---------
    // | 6 2 5 |
    // | 3 0 1 |
    // | 7 4 8 |
    // ---------
    FP* df_halo_top[3]; // directions 2, 5, 6 map to indices 0, 1, 2 in the array
    FP* df_halo_bottom[3]; // directions 4, 7, 8 map to indices 0, 1, 2 in the array

    // for each select dir i, allocate 1D array of size N_X on the device
    // and store a pointer to it in df_halo_top[i] / df_halo_bottom[i]
    for (uint32_t i = 0; i < 3; i++)
    {
        // (halo df arrays)
        cudaMalloc(&df_halo_top[i], N_X * sizeof(FP));
        cudaMalloc(&df_halo_bottom[i], N_X * sizeof(FP));
    }

    // device-side arrays of 9 (3 for halos) pointers to device-side df arrays
    // (same as the df[9] pointer array, but now located on the device and used
    // as a device-side handle for the SoA data used in compute kernels)
    FP** dvc_df;
    FP** dvc_df_next;
    cudaMalloc(&dvc_df, 9 * sizeof(FP*));
    cudaMalloc(&dvc_df_next, 9 * sizeof(FP*));
    // (halo df arrays)
    FP** dvc_df_halo_top;
    FP** dvc_df_halo_bottom;
    cudaMalloc(&dvc_df_halo_top, 3 * sizeof(FP*));
    cudaMalloc(&dvc_df_halo_bottom, 3 * sizeof(FP*));

    // copy the contents of the host-side handles to the device-side handles
    // (because CUDA does not support directly passing an array of pointers)
    cudaMemcpy(dvc_df, df, 9 * sizeof(FP*), cudaMemcpyHostToDevice);
    cudaMemcpy(dvc_df_next, df_next, 9 * sizeof(FP*), cudaMemcpyHostToDevice);
    // (halo df arrays)
    cudaMemcpy(dvc_df_halo_top, df_halo_top, 3 * sizeof(FP*), cudaMemcpyHostToDevice);
    cudaMemcpy(dvc_df_halo_bottom, df_halo_bottom, 3 * sizeof(FP*), cudaMemcpyHostToDevice);

    // pointers to the device-side density and velocity arrays
    FP* dvc_rho;
    FP* dvc_u_x;
    FP* dvc_u_y;

    // for each array, allocate memory of size N_CELLS on the device
    cudaMalloc(&dvc_rho, N_CELLS * sizeof(FP));
    cudaMalloc(&dvc_u_x, N_CELLS * sizeof(FP));
    cudaMalloc(&dvc_u_y, N_CELLS * sizeof(FP));

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        // specify detailed logging for the error message
        spdlog::set_pattern("[%Y-%m-%d %H:%M:%S] [%s:%#] [%^%l%$] %v");

        SPDLOG_ERROR("CUDA error: {}\n", cudaGetErrorString(err));

        // return to basic logging
        spdlog::set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");
    }

    // =========================================================================
    // device info and initialization
    // =========================================================================
    // collect buffers and other data for export context
    SimulationExportContext context;
    context.dvc_df = dvc_df;
    context.dvc_df_next = dvc_df_next;
    context.dvc_rho = dvc_rho;
    context.dvc_u_x = dvc_u_x;
    context.dvc_u_y = dvc_u_y;
    context.COMM = MPI_COMM_WORLD;
    context.N_X = N_X;
    context.N_Y = N_Y;
    context.N_X_TOTAL = N_X_TOTAL;
    context.N_Y_TOTAL = N_Y_TOTAL;
    context.Y_START = Y_START;
    context.N_CELLS = N_CELLS;
    context.RANK = RANK;

    // device and memory usage infos
    GPUInfo myInfo = GetDeviceInfos(RANK, DEVICE);
    std::vector<GPUInfo> allInfo;
    if (RANK == 0) { allInfo.resize(RANK_SIZE); }

    MPI_Gather(&myInfo, sizeof(GPUInfo), MPI_BYTE,
               allInfo.data(), sizeof(GPUInfo),
               MPI_BYTE, 0, MPI_COMM_WORLD);

    DisplayDeviceInfos(allInfo, N_X, N_Y, RANK);
    // TODO: add additional metrics that are interesting for this use case
    DisplayDomainDecompositionInfo(N_X, N_Y, N_X_TOTAL, N_Y_TOTAL, N_STEPS, RANK_SIZE, RANK);

    if (shear_wave_decay)
    {
        Launch_ApplyInitialCondition_ShearWaveDecay_K(dvc_df, dvc_rho, dvc_u_x,
            dvc_u_y, rho_0, u_max, w_num, N_X, N_Y, Y_START, N_CELLS);
    }
    if (lid_driven_cavity)
    {
        Launch_ApplyInitialCondition_LidDrivenCavity_K(dvc_df, dvc_rho, dvc_u_x,
            dvc_u_y, rho_0, N_CELLS);
    }

    // =========================================================================
    // main simulation loop
    // =========================================================================
    // start timing only after all ranks finished initialization
    MPI_Barrier(MPI_COMM_WORLD);
    auto start_time = std::chrono::steady_clock::now();

    for (uint32_t step = 1; step <= N_STEPS; step++)
    {
        // decide which data needs global write-backs due to exports
        bool write_rho = false;
        bool write_u_x = false;
        bool write_u_y = false;

        SelectWriteBackData(step, export_interval, export_rho, export_u_x,
            export_u_y, export_u_mag, write_rho, write_u_x, write_u_y);

        // track requests for synchronization (4 per direction)
        MPI_Request max_requests[4 * 3];
        int req_idx = 0;

        // direction mapping for the halo arrays
        // ---------
        // | 6 2 5 |
        // | 3 0 1 |
        // | 7 4 8 |
        // ---------
        constexpr int dir_map_halo_top[3] =     { 2, 5, 6 };
        constexpr int dir_map_halo_bottom[3] =  { 4, 7, 8 };

        // async MPI sends/receive halo exchange, parallel to inner cell compute
        // (no exchange between top and bottom rank for lid driven cavity,
        // but full exchange for shear wave decay)
        for (uint32_t i = 0; i < 3; i++)
        {
            if (step == 1) { break; }

            int dir_top = dir_map_halo_top[i];          // {2, 5, 6}
            int dir_bottom = dir_map_halo_bottom[i];    // {4, 7, 8}

            // for diagonal directions that bounce back from walls, send/receive
            // only N_X - 1 elements and use offsets for the array pointers
            int offset_top = 0;
            int offset_bottom = 0;
            int count = N_X;

            // transfer of top halos in dir 5, and bottom halos in dir 7
            if (lid_driven_cavity && i == 1)
            {
                // TODO: should offsets be the opposite?
                offset_top = 1;
                offset_bottom = 0;
                count -= 1;
            }

            // transfer of top halos in dir 6, and bottom halos in dir 8
            if (lid_driven_cavity && i == 2)
            {
                // TODO: should offsets be the opposite?
                offset_top = 0;
                offset_bottom = 1;
                count -= 1;
            }

            // for each of the 3 top directions, do these halo exchanges:

            // send top halo buffer to the rank above
            if (not IS_TOP_RANK || shear_wave_decay)
            {
                // for a lid driven cavity, the rop rank does not do this
                MPI_Isend(
                    df_halo_top[i] + offset_top,
                    count, FP_MPI_TYPE,
                    RANK_ABOVE, dir_top,
                    MPI_COMM_WORLD, &max_requests[req_idx++]);
            }

            // receive the top halo from the rank below into the own bottom row
            // (overwrite entries from 0 to N_X)
            if (not IS_BOTTOM_RANK || shear_wave_decay)
            {
                // for a lid driven cavity, the bottom rank does not do this
                MPI_Irecv(
                   df_next[dir_top] + offset_top,
                   count, FP_MPI_TYPE,
                   RANK_BELOW, dir_top,
                   MPI_COMM_WORLD, &max_requests[req_idx++]);
            }

            // for each of the 3 bottom directions, do these halo exchanges:

            // send bottom halo buffer to the rank below
            if (not IS_BOTTOM_RANK || shear_wave_decay)
            {
                // for a lid driven cavity, the bottom rank does not do this
                MPI_Isend(
                    df_halo_bottom[i] + offset_bottom,
                    count, FP_MPI_TYPE,
                    RANK_BELOW, dir_bottom + 3,
                    MPI_COMM_WORLD, &max_requests[req_idx++]);
            }

            // receive the bottom halo from the rank above into the own top row
            // (overwrite entries from (N_Y - 1) * N_X to N_Y * N_X)
            if (not IS_TOP_RANK || shear_wave_decay)
            {
                // for a lid driven cavity, the rop rank does not do this
                MPI_Irecv(
                    df_next[dir_bottom] + (N_Y - 1) * N_X + offset_bottom,
                    count, FP_MPI_TYPE,
                    RANK_ABOVE, dir_bottom + 3,
                    MPI_COMM_WORLD, &max_requests[req_idx++]);
            }
        }

        // only process inner cells that don't stream to halo arrays
        // shear wave decay with pbc -> [1, ..., N_Y - 2] * N_X
        // lid driven cavity with bbbc -> [1, ..., N_Y - 1] * N_X or [0, ..., N_Y - 2] * N_X
        Launch_FullyFusedLatticeUpdate_Push_Inner(
            dvc_df, dvc_df_next, dvc_rho, dvc_u_x, dvc_u_y, omega, N_X, N_Y,
            N_X_TOTAL, N_Y_TOTAL, N_STEPS, N_CELLS_INNER, RANK, shear_wave_decay,
            lid_driven_cavity, write_rho, write_u_x, write_u_y);

        // wait for async MPI halo exchanges to finish, before outer cells can start compute
        MPI_Waitall(req_idx, max_requests, MPI_STATUSES_IGNORE);

        // only process outer cells that stream to halo arrays for 3 out of 9 directions
        // shear wave decay with pbc -> [0, N_Y - 1] * N_X
        // lid driven cavity with bbbc -> [0] * N_X or [0, N_Y - 1] * N_X
        Launch_FullyFusedLatticeUpdate_Push_Outer(
            dvc_df, dvc_df_next, dvc_df_halo_top, dvc_df_halo_bottom,
            dvc_rho, dvc_u_x, dvc_u_y, omega, u_lid, N_X, N_Y, N_X_TOTAL,
            N_Y_TOTAL, Y_START, N_STEPS, N_CELLS_OUTER, RANK, shear_wave_decay,
            lid_driven_cavity, branchless, write_rho, write_u_x, write_u_y);

        // swap host pointers to the df arrays used by the MPI communication
        if (step != 1) { std::swap(df, df_next); }
        // swap device pointers to the df arrays used by the compute kernels
        std::swap(dvc_df, dvc_df_next);

        // export actual data from the arrays that have been written back to
        ExportSelectedData(context, export_name, export_num, step,
            export_interval, export_rho, export_u_x, export_u_y, export_u_mag);

        if (RANK == 0) { DisplayProgressBar(step, N_STEPS); }
    }

    // stop timing only after all ranks finished the last step
    MPI_Barrier(MPI_COMM_WORLD);
    if (RANK == 0)
    {
        auto end_time = std::chrono::steady_clock::now();
        // TODO: add additional metrics that are interesting for this use case
        DisplayPerformanceStats(start_time, end_time, N_X_TOTAL, N_Y_TOTAL, N_STEPS);
        SPDLOG_INFO("------------------------------------------------------\n\n\n");
    }

    // =========================================================================
    // cleanup
    // =========================================================================
    for (uint32_t i = 0; i < 9; i++)
    {
        cudaFree(df[i]);
        cudaFree(df_next[i]);
    }
    for (uint32_t i = 0; i < 3; i++)
    {
        cudaFree(df_halo_top[i]);
        cudaFree(df_halo_bottom[i]);
    }
    cudaFree(dvc_df);
    cudaFree(dvc_df_next);
    cudaFree(dvc_rho);
    cudaFree(dvc_u_x);
    cudaFree(dvc_u_y);

    MPI_Finalize();

    return 0;
}
