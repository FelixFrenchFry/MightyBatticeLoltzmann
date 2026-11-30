#!/bin/bash -x
#SBATCH --job-name=prototype
#SBATCH --partition=gpu-h100
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --threads-per-core=1
#SBATCH --time=00:05:00
#SBATCH --mem=249600mb
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err

set -eu

# modules
module purge
module load GCC/15.2.0 CUDA/13.3.0 OpenMPI

# submit from the repo root
cd "$SLURM_SUBMIT_DIR" # TODO: replace with hardcoded path?
BUILD_DIR="$PWD/build/$SLURM_JOB_NAME-$SLURM_JOB_ID"
input="$PWD/scripts/cluster/HoreKa2/inputs/input_prototype.txt"
test -r "$input"

# diagnostics
echo "job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION nodes=$SLURM_JOB_NODELIST ranks=$SLURM_NTASKS"
echo "start time=$(date '+%Y-%m-%d %H:%M:%S')"
echo "build directory=$BUILD_DIR"
echo "input=$input"
module list 2>&1

# build it
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90-real \
    -DMBL_ENABLE_MPI=ON -DBUILD_TESTING=OFF
cmake --build "$BUILD_DIR" --target cuda_mpi_04 --parallel "$SLURM_CPUS_PER_TASK"

# run
cd "$BUILD_DIR"
rc=0
mpirun -np "$SLURM_NTASKS" --bind-to core \
    --map-by "ppr:$SLURM_NTASKS_PER_NODE:node:PE=$SLURM_CPUS_PER_TASK" \
    ./implementations/cuda_mpi/cuda_mpi_04 "$input" || rc=$?

echo "finish time=$(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code=$rc"
exit "$rc"
