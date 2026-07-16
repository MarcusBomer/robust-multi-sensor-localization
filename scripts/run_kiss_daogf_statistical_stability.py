#!/usr/bin/env python3
"""Seed-stability check for the KISS-ICP + DA-OGF fusion head.

The main experiments use a fixed leave-one-record-out split.  This script keeps
that data protocol fixed and varies only the MLP initialization seed, then
reports mean/std ATE for learned fusion and DA-OGF.  It is intentionally based
on the KISS-DAOGF cache helpers so the point-cloud frontend remains KISS-ICP.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROTOCOL", "short")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.imu_lidar.degradation import DegradationConfig

from run_degradation_experiments import ALL_SEQS, LOO_SPLITS
from run_kiss_daogf_evaluation import (
    ACTIVE_AUGMENTATION_GRID,
    KISS_CLEAN_MLP_LABEL,
    KISS_DAOGF_LABEL,
    KISS_ROBUST_MLP_LABEL,
    OUT_DIR,
    PROTOCOL,
    ROAD_LABELS,
    TABLE_DIR,
    _eval_daogf,
    _eval_mlp,
    _jsonable,
    _train_clean_model,
    _train_robust_model,
    collect_kiss_degraded,
)


def _parse_seeds() -> list[int]:
    raw = os.environ.get("KISS_DAOGF_SEEDS", "7,42,123")
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("KISS_DAOGF_SEEDS must contain at least one integer seed")
    return seeds


def _summary(per_seed: dict[str, dict]) -> dict:
    methods = [KISS_CLEAN_MLP_LABEL, KISS_ROBUST_MLP_LABEL, KISS_DAOGF_LABEL]
    out: dict[str, dict] = {}
    for method in methods:
        out[method] = {}
        all_vals = []
        for seq in ALL_SEQS:
            vals = [
                per_seed[str(seed)][seq][method]["ate_sim3"]
                for seed in sorted(int(key) for key in per_seed.keys())
            ]
            all_vals.extend(vals)
            out[method][seq] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        out[method]["overall"] = {
            "mean": float(np.mean(all_vals)),
            "std": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0,
        }
    return out


def _write_table(summary: dict) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Seed stability of the KISS-ICP + DA-OGF fusion head. Values are ATE(Sim3) mean$\pm$std in metres over repeated MLP initializations; the leave-one-record split and KISS-ICP frontend are fixed.}",
        r"\label{tab:kiss_daogf_seed_stability}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "c" * (len(ALL_SEQS) + 1) + r"@{}}",
        r"\toprule",
        r"\textbf{Method} & "
        + " & ".join(f"\\textbf{{{ROAD_LABELS[seq]}}}" for seq in ALL_SEQS)
        + r" & \textbf{Overall} \\",
        r"\midrule",
    ]
    for method, seqs in summary.items():
        cells = []
        for seq in [*ALL_SEQS, "overall"]:
            mean = seqs[seq]["mean"]
            std = seqs[seq]["std"]
            cells.append(f"{mean:.2f}$\\pm${std:.2f}")
        lines.append(f"  {method} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_daogf_seed_stability.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    seeds = _parse_seeds()
    epochs = int(os.environ.get("KISS_DAOGF_STAT_EPOCHS", "800"))
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)

    clean_caches = {
        seq: collect_kiss_degraded(seq, "Clean", DegradationConfig(), rng, degrad_rng)
        for seq in ALL_SEQS
    }
    augmentation_caches = {}
    for seq in ALL_SEQS:
        for label, cfg in ACTIVE_AUGMENTATION_GRID:
            augmentation_caches[(seq, label)] = collect_kiss_degraded(seq, label, cfg, rng, degrad_rng)

    per_seed: dict[str, dict] = {}
    for seed in seeds:
        fold_models = {}
        for fold_name, train_seqs, test_seqs in LOO_SPLITS:
            clean_mlp, _clean_ood = _train_clean_model(
                train_seqs,
                clean_caches,
                seed=seed,
                epochs=epochs,
            )
            robust_mlp, robust_ood = _train_robust_model(
                train_seqs,
                augmentation_caches,
                seed=seed,
                epochs=epochs,
            )
            for seq in test_seqs:
                fold_models[seq] = {
                    "fold": fold_name,
                    "clean_mlp": clean_mlp,
                    "robust_mlp": robust_mlp,
                    "robust_ood": robust_ood,
                }

        per_seed[str(seed)] = {}
        for seq in ALL_SEQS:
            models = fold_models[seq]
            cache = clean_caches[seq]
            per_seed[str(seed)][seq] = {
                KISS_CLEAN_MLP_LABEL: _eval_mlp(cache, models["clean_mlp"]),
                KISS_ROBUST_MLP_LABEL: _eval_mlp(cache, models["robust_mlp"]),
                KISS_DAOGF_LABEL: _eval_daogf(
                    cache,
                    models["clean_mlp"],
                    models["robust_mlp"],
                    models["robust_ood"],
                ),
            }
        print(f"seed={seed}: evaluated KISS-DAOGF stability")

    summary = _summary(per_seed)
    results = {
        "description": "Seed-stability evaluation for KISS-ICP + DA-OGF.",
        "protocol": PROTOCOL,
        "seeds": seeds,
        "epochs": epochs,
        "per_seed": per_seed,
        "summary": summary,
    }
    out_json = OUT_DIR / f"kiss_daogf_seed_stability_{PROTOCOL}.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    table_path = _write_table(summary)
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")


if __name__ == "__main__":
    main()
