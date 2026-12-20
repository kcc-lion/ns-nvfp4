"""Seed study (seeds.sh): validation loss and applied-update metrics per model, NS variant and seed.

Finds the runs of one study (12 or 5 NS iterations) by their log names
(nsfp4-[nvfp4-]<ns_mode>-s<seed>-<job>.out), prints the loss tables and the metrics of the
applied updates (<data_dir>/run_<job>/inloop.csv, written by train.sh), and plots the validation
loss of every run minus the mean of the bf16-NS runs of the same model. Runs that have not
finished are shown as far as they got.

usage: python plot_seeds.py <log_dir> <data_dir> <out_prefix> [<12|5>]   (NS iterations, default 12)
writes <out_prefix>.png, <out_prefix>_val_losses.csv and <data_dir>/inloop_<name of out_prefix>.csv
"""

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODELS = {"bf16": "bf16 model", "nvfp4": "NVFP4 model"}
# NS iterations -> prefix of the variants in ns.NS_MODES (seeds.sh) and name in the plot titles
SCHEMES = {"12": ("", "12-step NS"), "5": ("muon5_", "5-step NS (Muon quintic)")}
VARIANTS = {"bf16": "bf16", "fp4": "naive FP4", "fp4shift": "FP4 adaptive shift"}  # the first is the reference
LOG_NAME = re.compile(r"nsfp4-(nvfp4-)?([a-z0-9_]+)-s(\d+)-(\d+)\.out")
LINEAR_BELOW = 0.01  # the symlog axis is linear for loss differences smaller than this
SETTLED = 500  # loss differences are averaged from this training step on
STATIONARY = 100  # training step from which the update statistics are stationary (RESULTS.md, "Findings")
DIVERGED = 1.5  # an update counts as oversized if its largest singular value exceeds this


def val_losses(log_path) -> pd.Series:
    """step -> validation loss (lines 'step:<s>/<total> val_loss:<x>')."""
    found = re.findall(r"^step:(\d+)/\d+ val_loss:([\d.]+)", open(log_path).read(), flags=re.M)
    return pd.Series({int(s): float(x) for s, x in found}, dtype=float)


log_dir, data_dir, out_prefix, *iterations = sys.argv[1:]
prefix, scheme = SCHEMES[iterations[0] if iterations else "12"]
NS = {prefix + key: label for key, label in VARIANTS.items()}  # NS variant of the runs -> label
REFERENCE = next(iter(NS))  # NS variant that the others are compared with
pd.set_option("display.width", 250)
runs = {}  # (model, NS variant, seed) -> job
for path in sorted(Path(log_dir).glob("nsfp4-*.out")):
    match = LOG_NAME.fullmatch(path.name)
    if match and match[2] in NS:
        key = ("nvfp4" if match[1] else "bf16", match[2], int(match[3]))
        assert key not in runs, f"two logs for {key}: jobs {runs[key]} and {match[4]}"
        runs[key] = (int(match[4]), path)
assert runs, f"no seed-study logs in {log_dir}"

losses = pd.DataFrame({key: val_losses(path) for key, (_, path) in runs.items()})
losses.columns.names = ["model", "ns", "seed"]
last_step = losses.index.max()
final = losses.loc[last_step].unstack("seed").reindex(index=[(m, n) for m in MODELS for n in NS])
final["mean"], final["std"] = final.mean(axis=1), final.std(axis=1)  # std: sample standard deviation over the seeds
print(f"== validation loss at step {last_step}\n{final.round(5).to_string()}\n")

# every run against bf16 NS with the same model and seed (same initial weights)
paired = pd.DataFrame({(m, n, s): losses[(m, n, s)] - losses[(m, REFERENCE, s)] for m, n, s in losses.columns
                       if n != REFERENCE and (m, REFERENCE, s) in losses.columns})
if not paired.empty:
    paired.columns.names = ["model", "ns", "seed"]
    jumps = paired.loc[SETTLED:].diff()  # increase between two consecutive evaluations
    summary = pd.DataFrame({"final": paired.loc[last_step], f"mean from step {SETTLED}": paired.loc[SETTLED:].mean(),
                            "largest jump": jumps.max(), "at step": jumps.idxmax()})
    print(f"== validation loss minus bf16 NS with the same model and seed\n{summary.round(5).to_string()}\n")
    by_setting = summary.groupby(level=["model", "ns"])[["final", f"mean from step {SETTLED}"]].agg(["mean", "std"])
    print(f"== the same, mean and standard deviation over the seeds\n{by_setting.round(5).to_string()}\n")

# metrics of the updates each run applied
frames = []
for (model, ns, seed), (job, _) in runs.items():
    file = Path(data_dir) / f"run_{job}" / "inloop.csv"
    if file.exists():  # written at the end of the job
        frames.append(pd.read_csv(file).assign(model=model, ns=ns, seed=seed, job=job))
if frames:
    inloop = pd.concat(frames)
    inloop.to_csv(Path(data_dir) / f"inloop_{Path(out_prefix).name}.csv", index=False)
    late = inloop[inloop.step >= STATIONARY]
    g = late.groupby(["model", "ns", "seed"])
    table = pd.DataFrame({
        f"smax > {DIVERGED}": g.smax.apply(lambda s: (s > DIVERGED).mean()), "smax median": g.smax.median(),
        "smax max": g.smax.max(), "orth median": g.orth.median(), "orth bf16": g.orth_ref.median(),
        "err_polar median": g.err_polar.median(), "err_polar bf16": g.err_polar_ref.median(),
        "align median": g["align"].median(), "align bf16": g.align_ref.median(),
        "err_top median": g.err_top.median(), "err_ref median": g.err_ref.median()})
    print(f"== applied updates, steps from {STATIONARY}, {g.size().iloc[0]} matrices per run; 'bf16': bf16 NS on the same inputs")
    print(table.round(4).to_string(), "\n")

fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 4.5), sharey=True)
top = LINEAR_BELOW  # largest difference shown
for ax, (model, title) in zip(axes, MODELS.items()):
    if (model, REFERENCE) not in losses.columns.droplevel("seed"):
        continue
    reference = losses[model][REFERENCE].mean(axis=1, skipna=False)  # steps that all bf16-NS seeds have reached
    for i, (ns, label) in enumerate(NS.items()):
        seeds = [s for m, n, s in losses.columns if (m, n) == (model, ns)]
        for seed in seeds:
            diff = (losses[(model, ns, seed)] - reference).dropna()
            top = max(top, diff.max())
            ax.plot(diff.index, diff.values, color=f"C{i}", marker="o", markersize=3, linewidth=1,
                    label=label if seed == seeds[0] else None)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="training step", ylabel="validation loss minus mean of the bf16-NS seeds", title=f"{scheme}, {title}")
    ax.set_yscale("symlog", linthresh=LINEAR_BELOW)
    ax.legend(title="Newton-Schulz (one line per seed)", fontsize=8)
axes[0].set_ylim(-LINEAR_BELOW, 1.5 * top)  # shared by the panels
fig.tight_layout()
fig.savefig(f"{out_prefix}.png", dpi=130)
losses.to_csv(f"{out_prefix}_val_losses.csv")
print(f"saved {out_prefix}.png and {out_prefix}_val_losses.csv")
