#!/bin/bash -x
#SBATCH --job-name=smoke_b200
#SBATCH --partition=gpu-b200
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --mem=128gb
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err

# modules
module purge
module load NVHPC/26.9-CUDA-13.3.0

# same UCX setting as the HPC-X env.sh wrapper
export UCX_CUDA_IPC_ENABLE_MNNVL=no

# compile host code with GCC, not the NVHPC compilers
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
export CC=gcc CXX=g++

set -eu

# grid as wide as the strong scaling runs with 1000 rows per GPU, on 8 GPUs across 2 nodes,
# covering halo exchange within and between nodes
nx=60000
ny=8000
gpus=8

# submit from the repo root
cd "$SLURM_SUBMIT_DIR"
RUN_DIR="$PWD/build/$SLURM_JOB_NAME-$SLURM_JOB_ID"
input_base="$PWD/scripts/cluster/HoreKa2/inputs/input_scaling.txt"
test -r "$input_base"
mkdir -p "$RUN_DIR/runs"

# diagnostics
echo "job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION nodes=$SLURM_JOB_NODELIST ranks=$SLURM_NTASKS"
echo "start time=$(date '+%Y-%m-%d %H:%M:%S')"
echo "run directory=$RUN_DIR"
echo "input base=$input_base"
module list 2>&1
nvidia-smi
nvidia-smi topo -m

# build both precisions before any run
for precision in fp32 fp64; do
    cmake -S . -B "$RUN_DIR/$precision" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=100-real \
        -DMBL_PRECISION="${precision^^}" -DMBL_ENABLE_MPI=ON -DBUILD_TESTING=OFF
    cmake --build "$RUN_DIR/$precision" --target cuda_mpi_04 --parallel "$SLURM_CPUS_PER_TASK"
done

# run each precision once on all GPUs, exit with an error if any run fails
failed=0
for precision in fp32 fp64; do
    cd "$RUN_DIR/$precision"
    name="smoke_${precision}_${nx}x${ny}_${gpus}gpus"
    input="$RUN_DIR/runs/$name.txt"
    log="$RUN_DIR/runs/$name.log"
    sed -E "s/^N_X_TOTAL .*/N_X_TOTAL $nx/; s/^N_Y_TOTAL .*/N_Y_TOTAL $ny/" "$input_base" > "$input"

    rc=0
    mpirun --bind-to none --map-by ppr:4:node -np "$gpus" ./implementations/cuda_mpi/cuda_mpi_04 "$input" > "$log" 2>&1 || rc=$?

    cat "$log"
    if [ "$rc" -ne 0 ] || grep -q "CUDA error" "$log"; then
        echo "$name failed (mpirun exit code=$rc, log=$log) $(grep -m 1 "CUDA error" "$log")" >&2
        failed=1
    fi
done

echo "finish time=$(date '+%Y-%m-%d %H:%M:%S')"
exit "$failed"
