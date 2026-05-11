"""Read all open-loop .npz outputs and emit a markdown metrics table.

Usage:
    python aggregate_open_loop.py /workspace/open_loop/*.npz \
        --reference baseline_10 \
        --out OPEN_LOOP_RESULTS.md

For each variant, compares predicted action chunks to:
  1. ground-truth (teleop) chunks — "absolute" quality
  2. the chosen reference variant's predictions on the SAME observations —
     "drift" introduced by the optimization itself

Metrics:
  L1_arm_first16   mean |pred - gt| over the first 16 chunk timesteps, arm dims only (0..11)
  L1_grip_first16  same but gripper dims (12, 13)
  cos_first16      mean cosine similarity over the first 16 chunk steps
  jerk             RMS of the second temporal difference of the predicted chunk
  drift_L1         mean |pred - reference_pred| (if reference variant present)
  drift_cos        cosine sim against reference pred
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

# Dim conventions for the ALOHA 14-DoF action vector.
# 7 dims per arm = 6 joint angles + 1 gripper. Two arms.
# Common convention: dims 0..6 = left arm (joints 0..5 + gripper at 6),
# dims 7..13 = right arm (joints 7..12 + gripper at 13).
GRIPPER_DIMS = (6, 13)
ARM_DIMS = tuple(d for d in range(14) if d not in GRIPPER_DIMS)
FIRST_K = 16  # the first K of the 50-chunk that the robot actually executes


def _l1(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean abs diff over (N, K, D)."""
    return float(np.mean(np.abs(pred - ref)))


def _cos(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean cosine similarity treating each (timestep,) D-vector as one sample."""
    a = pred.reshape(-1, pred.shape[-1])
    b = ref.reshape(-1, ref.shape[-1])
    num = (a * b).sum(axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return float(np.mean(num / den))


def _jerk(pred: np.ndarray) -> float:
    """RMS of second temporal difference, averaged across the chunk."""
    d2 = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
    return float(np.sqrt(np.mean(d2 ** 2)))


def _summarize(name: str, pred: np.ndarray, gt: np.ndarray,
               ref_pred: np.ndarray | None = None) -> Dict[str, float]:
    """Return one row of metrics for a given variant.

    pred, gt: (N, 50, 14)
    """
    pred_k = pred[:, :FIRST_K]
    gt_k = gt[:, :FIRST_K]

    row: Dict[str, float] = {
        "variant": name,
        "n_samples": int(pred.shape[0]),
        "L1_arm_first16": _l1(pred_k[..., ARM_DIMS], gt_k[..., ARM_DIMS]),
        "L1_grip_first16": _l1(pred_k[..., GRIPPER_DIMS], gt_k[..., GRIPPER_DIMS]),
        "cos_first16": _cos(pred_k, gt_k),
        "jerk_chunk": _jerk(pred),
    }
    if ref_pred is not None:
        ref_k = ref_pred[:, :FIRST_K]
        row["drift_L1"] = _l1(pred_k, ref_k)
        row["drift_cos"] = _cos(pred_k, ref_k)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz_files", nargs="+", help="open_loop_*.npz files")
    p.add_argument("--reference", default="baseline_10",
                   help="variant name to use as drift reference; default baseline_10")
    p.add_argument("--out", default="OPEN_LOOP_RESULTS.md")
    args = p.parse_args()

    by_name: Dict[str, Dict[str, np.ndarray]] = {}
    for path in args.npz_files:
        z = np.load(path, allow_pickle=True)
        name = f"{str(z['variant'])}_{int(z['num_steps'])}"
        by_name[name] = {"pred": z["pred"], "gt": z["gt"]}

    if args.reference not in by_name:
        print(f"warning: reference {args.reference!r} not present; skipping drift columns",
              flush=True)
        ref_pred = None
    else:
        ref_pred = by_name[args.reference]["pred"]

    # Sanity check: all variants should have the same number of samples and the
    # same ground-truth (they ran on the same episode specs). If not, drift
    # numbers are meaningless.
    n_per = {k: v["pred"].shape[0] for k, v in by_name.items()}
    if len(set(n_per.values())) != 1:
        print(f"WARNING: variants have different N: {n_per}", flush=True)

    rows: List[Dict[str, float]] = []
    for name, data in by_name.items():
        # Only attach reference drift if shapes match.
        rp = None
        if ref_pred is not None and data["pred"].shape == ref_pred.shape:
            rp = ref_pred
        rows.append(_summarize(name, data["pred"], data["gt"], ref_pred=rp))

    # Sort: baseline first, then alphabetic.
    rows.sort(key=lambda r: (not r["variant"].startswith("baseline"), r["variant"]))

    lines: List[str] = []
    lines.append("# Open-Loop Eval Results\n")
    lines.append(
        f"Reference variant for drift columns: `{args.reference}`. "
        f"`drift_*` is computed only when the variant ran on the same observation set.\n"
    )
    lines.append(
        "- `L1_arm_first16` / `L1_grip_first16`: mean absolute error vs ground-truth teleop, "
        "on the first 16 of the 50-step chunk (what the robot actually executes per query). "
        "Arm dims are 0–5 and 7–12; gripper dims are 6 and 13.\n"
        "- `cos_first16`: mean cosine similarity between predicted and ground-truth action vectors.\n"
        "- `jerk_chunk`: RMS of the second temporal difference over the chunk — smaller is smoother.\n"
        "- `drift_L1` / `drift_cos`: same metrics computed against the *reference* variant's prediction, "
        "isolating the change the optimization induces (not the policy's intrinsic error).\n"
    )
    header = ["variant", "n", "L1_arm_first16", "L1_grip_first16", "cos_first16",
              "jerk_chunk", "drift_L1", "drift_cos"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        cells = [
            r["variant"],
            str(r["n_samples"]),
            f"{r['L1_arm_first16']:.4f}",
            f"{r['L1_grip_first16']:.4f}",
            f"{r['cos_first16']:.4f}",
            f"{r['jerk_chunk']:.4f}",
            f"{r.get('drift_L1', float('nan')):.4f}" if "drift_L1" in r else "—",
            f"{r.get('drift_cos', float('nan')):.4f}" if "drift_cos" in r else "—",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text)
    print(f"\nwritten to {args.out}", flush=True)


if __name__ == "__main__":
    main()
