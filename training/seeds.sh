#!/bin/bash
# Submits a seed study: seeds 0-2 x {NVFP4, bf16} model x {naive FP4, FP4 adaptive shift, bf16}
# NS, one train.sh job each (18 jobs), with 12 NS iterations (the iteration of the training
# script) or 5 (the Muon quintic). The same seed gives the same initial weights in all settings.
# Optional second argument: a job that has to finish successfully before they start.
# usage (from the project directory): ./seeds.sh <12|5> [<job_id>]
set -eu
declare -A prefix=([12]="" [5]=muon5_)  # NS iterations -> prefix of the variants in ns.NS_MODES
# measured with 12 iterations, metrics included: 2:39-2:52 h and 1:33-1:45 h; 5 iterations are a few minutes faster
declare -A limit=([nvfp4]=03:15:00 [bf16]=02:05:00)
p=${prefix[$1]}
for seed in 0 1 2; do
    for model in nvfp4 bf16; do
        for ns_mode in ${p}fp4 ${p}fp4shift ${p}bf16; do
            name=nsfp4-$ns_mode-s$seed
            if [ $model = nvfp4 ]; then name=nsfp4-nvfp4-$ns_mode-s$seed; fi
            sbatch --job-name=$name --time=${limit[$model]} ${2:+--dependency=afterok:$2} train.sh $ns_mode $model $seed
        done
    done
done
