"""Orthogonality and spectrum of the NS outputs that a training run actually applied.

Reads the snapshots of one run (NS input and applied output of every Muon matrix at the saved
steps) and writes one csv row per step and matrix: the spectrum of the input, the metrics of
the applied output and, with suffix _ref, the same metrics of bf16 NS on the same input (same
coefficients and number of iterations as the run).

usage: python inloop_ns.py <snapshot_dir> <ns_mode> <out_csv> [device]
"""

import sys
from pathlib import Path

import pandas as pd
import torch

from ns import NS_MODES, TRAIN_NS, newton_schulz

TOP_K = 64  # err_top compares outputs inside the top-k singular subspace of the input
THREADS = 4  # with device cpu: the login shell shares its CPUs with everyone's jobs
INF = float("inf")


def rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def output_metrics(O, M, S, polar) -> dict:
    """Metrics of an NS output O for the input M with singular values S and polar factor `polar` (all fp64)."""
    if not O.isfinite().all():
        return dict(smin=INF, smax=INF)
    ev = torch.linalg.eigvalsh(O @ O.mT if O.size(0) <= O.size(1) else O.mT @ O)  # squared singular values
    return dict(smin=ev[0].clamp(min=0).sqrt().item(), smax=ev[-1].sqrt().item(),
                orth=(ev - 1).square().mean().sqrt().item(),  # |O O^T - I|_F / sqrt(m)
                err_polar=rel_err(O, polar),
                align=((O * M).sum() / S.sum()).item())  # share of the nuclear norm of the input that O captures


def main(snapshot_dir, ns_mode, out_csv, device="cuda"):
    torch.set_num_threads(THREADS)
    scheme = TRAIN_NS if ns_mode == "bf16" else {key: NS_MODES[ns_mode][key] for key in ("coeffs", "steps")}
    files = sorted(Path(snapshot_dir).glob("step_*.pt"))
    assert files, f"no snapshots in {snapshot_dir}"
    rows = []
    for file in files:
        snap = torch.load(file, map_location=device)
        for name, M in snap["ns_input"].items():
            if M.abs().max() == 0:  # zero gradient behind the zero-initialized projections (step 1)
                continue
            ref = newton_schulz(M, **scheme).double()  # bf16 NS on the same input
            O = snap["ns_output"][name].double()  # what the run applied (without the shape factor)
            M = M.double()
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            polar = U @ Vh
            top = lambda X: U[:, :TOP_K].mT @ X @ Vh[:TOP_K].mT
            row = dict(step=snap["step"], name=name, rows=M.size(0), cols=M.size(1),
                       stable_rank=((S**2).sum() / S[0]**2).item(), nuclear_rank=(S.sum() / S[0]).item(),
                       sigma_min_rel=(S[-1] / S[0]).item(),
                       **output_metrics(O, M, S, polar),
                       **{f"{key}_ref": value for key, value in output_metrics(ref, M, S, polar).items()})
            if O.isfinite().all():
                row.update(err_ref=rel_err(O, ref), err_top=rel_err(top(O), top(ref)))
            rows.append(row)
        print(f"{file.name}: {len(rows)} rows so far", flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
