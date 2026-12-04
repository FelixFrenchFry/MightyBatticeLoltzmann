#!/bin/bash -x
#SBATCH --job-name=single_b200_sweep
#SBATCH --partition=gpu-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --time=00:40:00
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

# maximum square grid side length per precision
declare -A max_size=([fp32]=45000 [fp64]=30000)

# square grid side lengths in ascending order
sizes=(
    100
    200
    300
    400
    500
    1000
    1500
    2000
    2500
    3000
    3500
    5000
    7000
    9000
    11000
    13000
    15000
    20000
    25000
    30000
    35000
    40000
    45000
    50000
)

# submit from the repo root
cd "$SLURM_SUBMIT_DIR"
RUN_DIR="$PWD/build/$SLURM_JOB_NAME-$SLURM_JOB_ID"
input_base="$PWD/scripts/cluster/HoreKa2/inputs/input_sweep.txt"
test -r "$input_base"
mkdir -p "$RUN_DIR/runs"

# diagnostics
echo "job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION nodes=$SLURM_JOB_NODELIST ranks=$SLURM_NTASKS"
echo "start time=$(date '+%Y-%m-%d %H:%M:%S')"
echo "run directory=$RUN_DIR"
echo "input base=$input_base"
module list 2>&1
nvidia-smi

# build both precisions before any run
for precision in fp32 fp64; do
    cmake -S . -B "$RUN_DIR/$precision" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=100-real \
        -DMBL_PRECISION="${precision^^}" -DMBL_ENABLE_MPI=ON -DBUILD_TESTING=OFF
    cmake --build "$RUN_DIR/$precision" --target cuda_mpi_04 --parallel "$SLURM_CPUS_PER_TASK"
done

# run each size up to the precision cap three times
for precision in fp32 fp64; do
    cd "$RUN_DIR/$precision"
    for n in "${sizes[@]}"; do
        if [ "$n" -gt "${max_size[$precision]}" ]; then break; fi

        # increased step count at smaller grid sizes for reliable measurements
        steps=1000
        if [ "$n" -lt 5000 ]; then steps=10000; fi

        input="$RUN_DIR/runs/${precision}_$n.txt"
        sed -E "s/^(N_[XY]_TOTAL) .*/\1 $n/; s/^N_STEPS .*/N_STEPS $steps/" "$input_base" > "$input"

        for repetition in 1 2 3; do
            log="$RUN_DIR/runs/${precision}_${n}_$repetition.log"

            rc=0
            mpirun --bind-to none --map-by slot -np 1 ./implementations/cuda_mpi/cuda_mpi_04 "$input" > "$log" 2>&1 || rc=$?

            if [ "$rc" -ne 0 ] || grep -q "CUDA error" "$log"; then
                echo "$precision $n x $n failed (mpirun exit code=$rc, log=$log) $(grep -m 1 "CUDA error" "$log")" >&2
                break 2
            fi
            cat "$log"
        done
    done
done

echo "finish time=$(date '+%Y-%m-%d %H:%M:%S')"
