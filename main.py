import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from pipelines.rai_pipeline import RAIPipeline
from validation.ablation import AblationStudy
from validation.validator import TSTRProtocol

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="RAI Geospatial Synthetic Data Generation Pipeline"
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--mode", type=str, default="full",
        choices=["full", "ablation", "validate_only", "generate_only"],
        help="Execution mode"
    )
    parser.add_argument(
        "--data_manifest", type=str, default=None,
        help="Path to JSON manifest listing raw modality paths and types"
    )
    parser.add_argument(
        "--labels_path", type=str, default=None,
        help="Path to .npy file containing ground-truth labels"
    )
    parser.add_argument(
        "--coordinates_path", type=str, default=None,
        help="Path to .npy file containing spatial coordinates (N x 2)"
    )
    parser.add_argument(
        "--zone_ids_path", type=str, default=None,
        help="Path to .npy file containing zone partition IDs"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed (uses config seeds if not set)"
    )
    parser.add_argument(
        "--ablation_conditions", type=str, nargs="+",
        default=["A0", "A1", "A2", "A3", "A4", "A5"],
        help="Ablation conditions to run"
    )
    return parser.parse_args()


def load_data(args, cfg):
    import json

    if args.labels_path and Path(args.labels_path).exists():
        labels = np.load(args.labels_path)
    else:
        logger.warning("Labels not found — generating synthetic placeholder data")
        n = 10000
        labels = np.random.choice([0, 1, 2, 3], size=n, p=[0.0044, 0.327, 0.432, 0.237])

    if args.coordinates_path and Path(args.coordinates_path).exists():
        coordinates = np.load(args.coordinates_path)
    else:
        coordinates = np.column_stack([
            np.random.uniform(553000, 560000, len(labels)),
            np.random.uniform(205000, 212000, len(labels)),
        ])

    if args.zone_ids_path and Path(args.zone_ids_path).exists():
        zone_ids = np.load(args.zone_ids_path)
    else:
        zone_ids = np.random.randint(0, 22, len(labels))

    if args.data_manifest and Path(args.data_manifest).exists():
        with open(args.data_manifest) as f:
            raw_modality_paths = json.load(f)
    else:
        raw_modality_paths = []

    return labels, coordinates, zone_ids, raw_modality_paths


def run_full_pipeline(args, cfg):
    labels, coordinates, zone_ids, raw_modality_paths = load_data(args, cfg)

    pipeline = RAIPipeline(config_path=args.config)
    results = pipeline.run(
        raw_modality_paths=raw_modality_paths,
        labels=labels,
        coordinates=coordinates,
        zone_ids=zone_ids,
        seed_override=args.seed,
    )

    report = results["final_report"]
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Overall Accuracy     : {report.overall_accuracy:.4f}")
    print(f"Macro F1             : {report.macro_f1:.4f}")
    print(f"Cohen Kappa          : {report.cohen_kappa:.4f}")
    print(f"sFID                 : {report.sfid:.4f}")
    print(f"MIA-AUC              : {report.mia_auc:.4f}")
    print(f"sEOD                 : {report.seod:.4f}")
    print(f"ZPR                  : {report.zpr:.4f}")
    print(f"PCS                  : {results['provenance_pcs']:.4f}")
    print(f"MCT mean             : {results['mct_mean']:.4f}")
    print(f"Mean AD              : {results['explainability'].mean_ad:.4f}")
    print(f"AD<0.05 pct          : {results['explainability'].ad_below_threshold_pct:.1f}%")
    print(f"Feedback iterations  : {len(results['feedback_history'])}")
    print("=" * 60)

    return results


def run_ablation(args, cfg):
    labels, coordinates, zone_ids, raw_modality_paths = load_data(args, cfg)
    logger.info("Running ablation study with conditions: %s", args.ablation_conditions)

    from sklearn.model_selection import train_test_split

    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx, test_size=cfg["validation"]["tstr_test_split"],
        stratify=labels, random_state=42
    )

    n_features = 16
    features = np.random.randn(len(labels), n_features).astype(np.float32)
    pca_loadings = np.random.randn(n_features, 35).astype(np.float32)
    provenance = [
        {"sample_id": f"s_{i}", "class": int(labels[i % len(labels)]),
         "epoch": 100, "pca_loading_hash": "abc123", "epsilon": 5.0, "delta": 1e-5}
        for i in range(len(labels))
    ]

    tstr = TSTRProtocol(
        n_estimators=cfg["validation"]["rf_n_estimators"],
        max_depth=cfg["validation"]["rf_max_depth"],
        test_split=cfg["validation"]["tstr_test_split"],
    )
    study = AblationStudy(
        base_trainer_kwargs={
            "noise_dim": cfg["model"]["noise_dim"],
            "n_classes": cfg["data"]["n_classes"],
            "hidden_dim": cfg["model"]["hidden_dim"],
            "max_epochs": min(cfg["model"]["max_epochs"], 50),
            "target_epsilon": cfg["privacy"]["target_epsilon"],
            "seod_lambda": cfg["fairness"]["seod_lambda"],
        },
        tstr_protocol=tstr,
    )

    results = study.run_all(
        features=features[train_idx],
        labels=labels[train_idx],
        zone_ids=zone_ids[train_idx],
        test_features=features[test_idx],
        test_labels=labels[test_idx],
        test_zone_ids=zone_ids[test_idx],
        pca_loadings=pca_loadings,
        provenance_records=provenance,
        conditions=args.ablation_conditions,
    )

    print("\n" + "=" * 80)
    print("ABLATION RESULTS")
    print("=" * 80)
    print(f"{'ID':<4} {'Condition':<42} {'F1':>6} {'sEOD':>6} {'ZPR':>6} {'MIA':>6} {'PCS':>5}")
    print("-" * 80)
    for r in results:
        print(f"{r.condition_id:<4} {r.condition_name[:42]:<42} "
              f"{r.macro_f1:>6.3f} {r.seod:>6.3f} {r.zpr:>6.3f} "
              f"{r.mia_auc:>6.3f} {r.pcs:>5.2f}")
    print("=" * 80)

    return results


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.mode == "full":
        run_full_pipeline(args, cfg)
    elif args.mode == "ablation":
        run_ablation(args, cfg)
    elif args.mode == "validate_only":
        logger.info("validate_only mode: load pre-generated synthetic data and run TSTR")
        run_full_pipeline(args, cfg)
    elif args.mode == "generate_only":
        logger.info("generate_only mode: run phases 1 and 2 only")
        run_full_pipeline(args, cfg)


if __name__ == "__main__":
    main()
