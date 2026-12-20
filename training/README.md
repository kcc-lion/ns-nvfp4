# Training runs

The scripts behind the 36 training runs in section 4 of the post. A 12-layer GPT (width
768) is trained for 3,250 steps on FineWeb with Muon. Newton–Schulz runs in BF16, in plain
emulated NVFP4 or in emulated NVFP4 with the adaptive shift, and the linear layers of the
model run in BF16 or in emulated NVFP4.

The files are unchanged copies of what we ran. They were written for one Slurm cluster, so
a few paths have to be adapted (see "Adapting the job script"). They have not been run
again from this folder.

## Files

| file | content |
|---|---|
| `train_gpt_simple.py` | training script, a descendant of the NanoGPT speedrun; settings come from environment variables |
| `ns.py` | Newton–Schulz with a selectable precision for each matrix product |
| `fp4.py` | NVFP4 quantization and the emulated matrix product |
| `nvfp4_linear.py` | linear layer with NVFP4 operands in the forward and both backward products (the "NVFP4 model") |
| `inloop_ns.py` | metrics of the updates a run applied, computed from its saved NS inputs and outputs |
| `train.sh` | Slurm job for one run |
| `seeds.sh` | submits the 18 runs of one seed study |
| `plot_seeds.py` | loss tables, update statistics and a plot for one seed study |
| `pyproject.toml`, `uv.lock` | environment: PyTorch 2.10, CUDA 12.6 build |
| `LICENSE-modded-nanogpt` | license of the code that `train_gpt_simple.py` descends from |

## Setup

    uv sync

The training script reads the tokenized FineWeb shards of
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) from `data/fineweb10B/`.
A run of 3,250 steps with 524,288 tokens per step uses the validation shard and the first
18 training shards of 100M tokens each. In a checkout of modded-nanogpt,

    python data/cached_fineweb10B.py 18

downloads them to its `data/fineweb10B/`. Link or copy that folder to `data/fineweb10B/`
here.

## One run

    NS_MODE=muon5_fp4shift MODEL_PRECISION=nvfp4 SEED=0 \
        uv run torchrun --standalone --nproc_per_node=1 train_gpt_simple.py

| variable | values | default |
|---|---|---|
| `NS_MODE` | twelve iterations: `bf16`, `fp4`, `fp4shift`; five iterations: `muon5_bf16`, `muon5_fp4`, `muon5_fp4shift` | `bf16` |
| `MODEL_PRECISION` | `bf16` or `nvfp4` | `bf16` |
| `SEED` | integer | not seeded |
| `SNAPSHOT_DIR` | folder for the NS inputs and outputs of 15 training steps | nothing is saved |
| `TRAIN_STEPS` | number of training steps | 3250 |

- In the post, `bf16` is "BF16", `fp4` is "Plain NVFP4" and `fp4shift` is "Adaptive shift".
- `SEED` fixes the initial weights and, with the NVFP4 model, the random numbers of the
  stochastic rounding. The data order is always the same.
- The validation loss is printed every 125 steps, and every 25 steps in the last tenth of
  the run. The script also writes its own log, with a copy of its code, to
  `logs/<uuid>.txt`.
- A run stops with an error if the validation loss is not finite, or above 6 from step 125
  on.

## The 36 runs

    mkdir -p /local/home/$USER/logs
    ./seeds.sh 12
    ./seeds.sh 5

Each call submits 18 jobs: seeds 0, 1 and 2, the BF16 and the NVFP4 model, and the three
NS variants, with 12 or with 5 iterations. A job trains, saves the NS inputs and outputs of
15 training steps, and then `inloop_ns.py` writes the metrics of those updates (largest
singular value, orthogonality error and others) to `run_<job>/inloop.csv`.

    uv run python plot_seeds.py /local/home/$USER/logs /local/home/$USER/ns-fp4 seeds 12
    uv run python plot_seeds.py /local/home/$USER/logs /local/home/$USER/ns-fp4 seeds5 5

This prints the loss tables and the update statistics of one seed study and writes
`seeds.png`, `seeds_val_losses.csv` and, next to the runs, `inloop_seeds.csv` (or
`seeds5...`). It finds the runs by the names of
their Slurm logs, `nsfp4-[nvfp4-]<ns_mode>-s<seed>-<job>.out`, which `seeds.sh` sets.

## Cost

Measured on one H100, including the metrics at the end of each job:

- **BF16 model:** 1:31 to 1:45 h per run.
- **NVFP4 model:** 2:37 to 2:52 h per run and 31 GiB of GPU memory.
- **Disk:** 7.5 GB of saved matrices per run, 270 GB for all 36. They are only needed for
  `inloop_ns.py`.

The emulation quantizes every operand and then multiplies in BF16 or FP32, so it is slower
than BF16 training. These times say nothing about the speed of NVFP4 hardware.

## The NVFP4 model

`nvfp4_linear.py` follows the recipe of "Pretraining Large Language Models with NVFP4"
(arXiv:2509.25149, section 4).

- **Layers:** the six linear layers (query, key, value, attention projection and the two
  feedforward layers) of the first ten blocks. The last two blocks stay in BF16
  (`bf16_last_blocks` in the training script).
- **Products:** the forward product and both backward products take NVFP4 operands.
  Activations and weights are rounded to nearest, gradients stochastically.
- **Weights:** one scale per 16 × 16 block, so that the forward product and the gradient
  with respect to the input use the same quantized weight.
- **Weight gradient:** both operands are rotated with a random Hadamard transform along
  the token dimension before they are quantized.
- **Not quantized:** embedding, output head, norms, biases, the attention product, the
  FP32 master weights and the optimizer state.

## Adapting the job script

`train.sh` contains what is specific to our cluster:

- the `#SBATCH` header: partition `gpu`, and the log file `/local/home/%u/logs/%x-%j.out`,
  whose folder has to exist before the job starts;
- the output folder `/local/home/$USER/ns-fp4/run_<job>`;
- the two compile cache folders under `/local/home/$USER/ns-fp4/cache`.

## Notes

- `ns.py` and `fp4.py` contain more variants than the post covers: a diagonal split, a
  Hadamard rotation with four-over-six scaling, a fixed shift, stochastic rounding and FP8
  products. The post uses `fp4` and `fp4shift` only.
- `../nvfp4_newton_schulz.py` contains the same plain iteration and adaptive shift in one
  file. On six saved momentum matrices it gives bit-identical iterates to `ns.py`.
- With `NS_MODE=bf16` the training script uses its own twelve-step function
  `zeropower_via_newtonschulz5`, as the original script does.
- Comments that mention `RESULTS.md` or `collect.sh` refer to our lab notes and to a script
  that is not included.

## License

`train_gpt_simple.py` descends from
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) by Keller Jordan and
contributors, which is under the MIT license (`LICENSE-modded-nanogpt`). Our changes to
it are the settings in the config block at the top of the file (`TRAIN_STEPS`,
`SNAPSHOT_DIR`, `NS_MODE`, `MODEL_PRECISION`, `SEED` and the check that stops a collapsed
run) and the code they switch on.
