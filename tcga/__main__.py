"""CLI orchestrator: rotating 3-way TCGA CV + zero-shot CPTAC external validation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd

from .config import ExperimentConfig, normalize_cohort_name, select_device, set_seed
from .data import prepare_cohort_manifest, prepare_cptac_external_manifest
from .models import ALL_MODEL_NAMES, MODEL_LAYERS
from .trainer import evaluate_external_cptac, run_cohort_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m tcga_surv",
        description="Pan-TCGA 3-way CV survival benchmark with optional zero-shot CPTAC external validation.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=["TCGA-KIRC", "TCGA-LUAD", "TCGA-HNSC", "TCGA-PAAD", "TCGA-LUSC"],
        help="One or more TCGA cohorts to loop over.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALL_MODEL_NAMES),
        choices=list(ALL_MODEL_NAMES),
        help="Models to benchmark per cohort (Layers 1A-1B, 2A-2E, 3A-3C).",
    )
    parser.add_argument(
        "--endpoint",
        default="OS",
        choices=["OS", "PFI", "recommended"],
        help="TCGA survival endpoint. Use 'OS' when running matched CPTAC external validation.",
    )
    parser.add_argument(
        "--split-mode",
        default="patient",
        choices=["patient", "site_preserved"],
        help="TCGA CV splitting: 'patient' (standard) or 'site_preserved' (grouped by TSS).",
    )
    parser.add_argument(
        "--external-cptac",
        action="store_true",
        help="Run zero-shot external validation on the matched CPTAC cohort after TCGA training.",
    )
    parser.add_argument(
        "--cptac-labels-csv",
        type=Path,
        default=None,
        help="Optional custom CPTAC survival CSV (e.g., Patho-Bench/PDC). Defaults to open NCI GDC API.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Event-stratified subset size per cohort for quick smoke testing (0 = full cohort).",
    )
    parser.add_argument(
        "--sral-aux-weight",
        type=float,
        default=0.1,
        help="Weight for SRAL adversarial perturbation auxiliary loss (set 0.0 to ablate).",
    )
    parser.add_argument(
        "--acmil-aux-weight",
        type=float,
        default=0.5,
        help="Weight for ACMIL multi-branch survival + attention diversity loss (set 0.0 to ablate).",
    )
    parser.add_argument(
        "--histokernel-rff-dim",
        type=int,
        default=1536,
        help="Total Random Fourier Feature dimensionality for HistoKernel across 3 RBF scales.",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--max-patches-train", type=int, default=2048)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if cached.")
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "run.log", encoding="utf-8"),
        ],
    )


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        cohorts=[normalize_cohort_name(c) for c in args.cohorts],
        models=list(args.models),
        endpoint=args.endpoint,
        split_mode=args.split_mode,
        external_cptac=args.external_cptac,
        cptac_labels_csv=args.cptac_labels_csv,
        max_samples=args.max_samples,
        n_folds=args.n_folds,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        max_patches_train=args.max_patches_train,
        grad_accum_steps=args.grad_accum_steps,
        device=args.device,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        resume=not args.no_resume,
        sral_aux_weight=args.sral_aux_weight,
        acmil_aux_weight=args.acmil_aux_weight,
        histokernel_rff_dim=args.histokernel_rff_dim,
    )

    configure_logging(cfg.output_dir)
    set_seed(cfg.seed)
    logging.info("Using device: %s", select_device(cfg.device))

    all_results: List[dict] = []

    for cohort in cfg.cohorts:
        logging.info("=== Preparing TCGA cohort: %s ===", cohort)
        manifest, resolved_endpoint = prepare_cohort_manifest(cfg, cohort)

        manifest_dir = cfg.output_dir / cohort / f"{resolved_endpoint}_{cfg.split_mode}"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_dir / "tcga_manifest.csv", index=False)

        cptac_bundle = None
        if cfg.external_cptac:
            if resolved_endpoint != "OS":
                logging.warning(
                    "[%s] TCGA endpoint is %s, while CPTAC external validation uses OS. "
                    "Pass --endpoint OS for strictly aligned cross-cohort evaluation.",
                    cohort,
                    resolved_endpoint,
                )
            cptac_bundle = prepare_cptac_external_manifest(cfg, cohort)
            if cptac_bundle is not None:
                cptac_manifest, cptac_cohort = cptac_bundle
                cptac_manifest.to_csv(manifest_dir / f"{cptac_cohort}_external_manifest.csv", index=False)

        for model_name in cfg.models:
            summary = run_cohort_model(cohort, resolved_endpoint, model_name, manifest, cfg)
            if cptac_bundle is not None:
                cptac_manifest, cptac_cohort = cptac_bundle
                ext_summary = evaluate_external_cptac(
                    cohort, cptac_cohort, resolved_endpoint, model_name, cptac_manifest, cfg
                )
                summary = {**summary, **ext_summary}
            all_results.append(summary)

    summary_df = pd.DataFrame(all_results)
    if "layer" not in summary_df.columns:
        summary_df["layer"] = summary_df["model"].map(MODEL_LAYERS)
    summary_path = cfg.output_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    display_cols = [
        "cohort",
        "endpoint",
        "split_mode",
        "layer",
        "model",
        "n_params",
        "mean_c_index",
        "std_c_index",
        "oof_c_index",
        "oof_uno_c",
        "oof_ibs",
        "train_time_sec",
        "infer_ms_per_slide",
    ]
    if "ext_ensemble_c_index" in summary_df.columns:
        display_cols.extend(
            ["ext_cohort", "ext_ensemble_c_index", "ext_uno_c", "ext_ibs"]
        )
    display_cols = [c for c in display_cols if c in summary_df.columns]

    logging.info("\n%s", summary_df[display_cols].to_string(index=False))
    logging.info("Saved unified benchmark table to %s", summary_path)


if __name__ == "__main__":
    main()
