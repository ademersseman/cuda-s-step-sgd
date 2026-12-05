#!/usr/bin/env bash
#SBATCH --account=m4646_g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --job-name=sstep-b8s256-prof
#SBATCH --output=results/nsight_rank8_rank512_b8_s256_eta0032/job-%j.log

set -euo pipefail

project_dir=${SLURM_SUBMIT_DIR}
result_root=${project_dir}/results/nsight_rank8_rank512_b8_s256_eta0032
result_dir=${result_root}/job-${SLURM_JOB_ID}
build_dir=${project_dir}/builds/nsight-rank8-rank512-b8-s256
work_dir=/pscratch/sd/a/ademers/sstep_nsight_b8_s256_${SLURM_JOB_ID}
dataset_dir=${work_dir}/dataset
profile_dir=${work_dir}/profiles
binary=${build_dir}/s_step_sgd
profile_name=rank8_rank512_b8_s256_eta0032

mkdir -p "${result_dir}" "${dataset_dir}" "${profile_dir}"
dcgm_paused=0
cleanup() {
    if ((dcgm_paused)); then
        srun --ntasks-per-node=1 dcgmi profile --resume || true
    fi
    rm -rf "${work_dir}"
}
trap cleanup EXIT

git -C "${project_dir}" rev-parse HEAD > "${result_dir}/git_commit.txt"
git -C "${project_dir}" status --short > "${result_dir}/git_status.txt"
cp "${BASH_SOURCE[0]}" "${result_dir}/profiling_job.sl"

module purge
module load pytorch/2.11.0

# Generate the same four-cycle rank-8/rank-512 training dataset used by the sweeps.
python "${project_dir}/benchmark_scripts/gen_heterogeneous_data.py" \
    --output-dir "${dataset_dir}" \
    --n-train 16777216 --n-test 65536 --hard-test-fraction 0.5 \
    --d 1024 --block-rows 32768 --easy-blocks 64 --hard-blocks 64 \
    --easy-rank 8 --hard-rank 512 --easy-scale 1.0 --hard-scale 1.0 \
    --condition-number 1 --residual-scale 0.02 --deterministic-labels \
    --stream-training --seed 6401 --device cuda \
    > "${result_dir}/dataset-generation.txt"
cp "${dataset_dir}/metadata.json" "${result_dir}/metadata.json"

module purge
module load cudatoolkit/13.2
module load gcc-native/14

nvidia-smi --query-gpu=name,memory.total,driver_version,pci.bus_id \
    --format=csv,noheader > "${result_dir}/gpu.txt"
nsys --version > "${result_dir}/nsys-version.txt"
ncu --version > "${result_dir}/ncu-version.txt"

cmake -S "${project_dir}" -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_CXX_COMPILER="$(command -v g++)" \
    -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" \
    -DCMAKE_CUDA_FLAGS=-lineinfo
cmake --build "${build_dir}" --target s_step_sgd -j 16

cat > "${result_dir}/parameters.txt" <<EOF
Dataset: four 64-block rank-8/rank-512 cycles
Systems window: one 64-block rank-8/rank-512 cycle
batch_size=8
s=256
samples_per_outer_iteration=2048
feature_count=1024
eta=0.032
sampled_features_max=256
leverage_rank=256
leverage_rows=512
sketch_seed=6402
residual_scale=0.02
systems_iterations=2048
compute_iterations=8
compute_launch_count=20
EOF

common_args=(
    --batch-size 8
    --s 256
    --dataset "${dataset_dir}/train.sstep"
    --sampled-features 256
    --leverage-rank 256
    --leverage-rows 512
    --sketch-seed 6402
    --eta 0.032
    --trace-controller
)

# Record the complete CUDA/NVTX timeline across one rank-8/rank-512 cycle.
nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cuda-graph-trace=node \
    --stats=false \
    --force-overwrite=true \
    --output="${profile_dir}/${profile_name}_systems" \
    "${binary}" "${common_args[@]}" --n-iters 2048 \
    > "${result_dir}/systems-program-output.txt"

nsys stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_sum,nvtx_pushpop_sum \
    "${profile_dir}/${profile_name}_systems.nsys-rep" \
    > "${result_dir}/${profile_name}_systems-summary.txt"
cp "${profile_dir}/${profile_name}_systems.nsys-rep" "${result_dir}/"

# Replay only 20 kernels inside recurrence NVTX ranges for detailed counters.
srun --ntasks-per-node=1 dcgmi profile --pause
dcgm_paused=1
srun --ntasks=1 --gpus-per-task=1 ncu \
    --target-processes all \
    --set detailed \
    --replay-mode kernel \
    --clock-control none \
    --cache-control none \
    --nvtx \
    --nvtx-include 'recurrence graph/' \
    --launch-count 20 \
    --force-overwrite \
    --export "${profile_dir}/${profile_name}_compute" \
    "${binary}" "${common_args[@]}" --n-iters 8 \
    > "${result_dir}/compute-program-output.txt" 2>&1
srun --ntasks-per-node=1 dcgmi profile --resume
dcgm_paused=0

ncu --import "${profile_dir}/${profile_name}_compute.ncu-rep" \
    --page details --csv \
    > "${result_dir}/${profile_name}_compute-details.csv"
cp "${profile_dir}/${profile_name}_compute.ncu-rep" "${result_dir}/"

echo "Nsight Systems report: ${result_dir}/${profile_name}_systems.nsys-rep"
echo "Nsight Systems summary: ${result_dir}/${profile_name}_systems-summary.txt"
echo "Nsight Compute report: ${result_dir}/${profile_name}_compute.ncu-rep"
echo "Nsight Compute CSV: ${result_dir}/${profile_name}_compute-details.csv"
