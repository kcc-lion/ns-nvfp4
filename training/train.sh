#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --job-name=nsfp4-train
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=/local/home/%u/logs/%x-%j.out
# Trains train_gpt_simple.py on one GPU with the Newton-Schulz variant given as first argument
# (bf16 or a key of ns.NS_MODES), the precision of the model's linear layers given as optional
# second argument (bf16 or nvfp4) and the seed of the weight initialization given as optional
# third argument (none: not seeded). Saves NS inputs/outputs like collect.sh and writes the
# metrics of the applied updates to run_<job>/inloop.csv.
# usage: sbatch --job-name=nsfp4-<ns_mode> train.sh <ns_mode> [<model_precision> [<seed>]]
set -eu
export NS_MODE=$1
export MODEL_PRECISION=${2:-bf16}
if [ $# -ge 3 ]; then export SEED=$3; fi
out=/local/home/$USER/ns-fp4/run_$SLURM_JOB_ID
export SNAPSHOT_DIR=$out/snapshots
export TORCHINDUCTOR_CACHE_DIR=/local/home/$USER/ns-fp4/cache/inductor
export TRITON_CACHE_DIR=/local/home/$USER/ns-fp4/cache/triton
uv run torchrun --standalone --nproc_per_node=1 train_gpt_simple.py
uv run python inloop_ns.py $SNAPSHOT_DIR $NS_MODE $out/inloop.csv
