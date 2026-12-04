#!/bin/bash -x
#SBATCH --job-name=scaling_h100
#SBATCH --partition=gpu-h100
#SBATCH --nodes=20
#SBATCH --ntasks=80
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --time=01:00:00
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

# strong scaling: grid side length per precision
declare -A strong_size=([fp32]=60000 [fp64]=42000)

# weak scaling: grid width and rows per GPU per precision
weak_width=10000
declare -A weak_rows=([fp32]=10000 [fp64]=5000)

# GPU counts per precision
declare -A strong_gpus=(
    [fp32]="4 8 12 16 20 24 32 40 48 60 80"
    [fp64]="4 8 12 16 20 24 28 40 48 56 60 80"
)
declare -A weak_gpus=(
    [fp32]="1 2 4 8 12 16 20 24 32 40 48 60 80"
    [fp64]="1 2 4 8 12 16 20 24 28 40 48 56 60 80"
)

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
    cmake -S . -B "$RUN_DIR/$precision" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90-real \
        -DMBL_PRECISION="${precision^^}" -DMBL_ENABLE_MPI=ON -DBUILD_TESTING=OFF
    cmake --build "$RUN_DIR/$precision" --target cuda_mpi_04 --parallel "$SLURM_CPUS_PER_TASK"
done

# run one grid on a number of GPUs, filling nodes before using the next one
run() {
    local name="$1" nx="$2" ny="$3" r="$4"
    local input="$RUN_DIR/runs/$name.txt"
    local log="$RUN_DIR/runs/$name.log"
    sed -E "s/^N_X_TOTAL .*/N_X_TOTAL $nx/; s/^N_Y_TOTAL .*/N_Y_TOTAL $ny/" "$input_base" > "$input"

    local rc=0
    mpirun --bind-to none --map-by ppr:4:node -np "$r" ./implementations/cuda_mpi/cuda_mpi_04 "$input" > "$log" 2>&1 || rc=$?

    if [ "$rc" -ne 0 ] || grep -q "CUDA error" "$log"; then
        echo "$name failed (mpirun exit code=$rc, log=$log) $(grep -m 1 "CUDA error" "$log")" >&2
        return
    fi
    cat "$log"
}

# run each precision once per GPU count, strong then weak scaling
for precision in fp32 fp64; do
    cd "$RUN_DIR/$precision"

    n="${strong_size[$precision]}"
    for r in ${strong_gpus[$precision]}; do
        run "strong_${precision}_${n}x${n}_${r}gpus" "$n" "$n" "$r"
    done

    for r in ${weak_gpus[$precision]}; do
        ny=$((r * ${weak_rows[$precision]}))
        run "weak_${precision}_${weak_width}x${ny}_${r}gpus" "$weak_width" "$ny" "$r"
    done
done

echo "finish time=$(date '+%Y-%m-%d %H:%M:%S')"
