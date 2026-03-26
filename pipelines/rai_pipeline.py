import hashlib
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from accountability.documentation import AccountabilityDocumentationGenerator
from data.fairness_privacy import DataLevelRAIAssurance
from data.ingestion import FusedDataset, HarmonisationOperator, ModalityFuser, ModalityIngester
from explainability.spatial_explainability import ExplainabilityEngine
from metrics.rai_metrics import (
    GeographicGiniIndex,
    ModalityContributionTraceability,
    ProvenanceCompletenessScore,
    SpatialFrechetDistance,
    VariogramFidelity,
    MoransIPreservation,
    ZonalParityRatio,
)
from models.cgan import ConditionalGANTrainer
from validation.validator import FeedbackLoop, MultiSeedValidator, TSTRProtocol, ValidationReport

logger = logging.getLogger(__name__)


class RAIPipeline:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self._setup_paths()
        self._setup_logging()

    def _setup_paths(self):
        for key in ("processed_dir", "synthetic_dir", "models_dir", "results_dir",
                    "figures_dir", "paths"):
            path_cfg = self.cfg.get("paths", {})
            for p_key, p_val in path_cfg.items():
                Path(p_val).mkdir(parents=True, exist_ok=True)
        Path(self.cfg["accountability"]["output_dir"]).mkdir(parents=True, exist_ok=True)

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(
                    Path(self.cfg["paths"]["results_dir"]) / "pipeline.log"
                ),
            ],
        )

    def run(
        self,
        raw_modality_paths: List[Dict],
        labels: np.ndarray,
        coordinates: np.ndarray,
        zone_ids: np.ndarray,
        reference_shape: Optional[Tuple[int, int]] = None,
        reference_transform=None,
        seed_override: Optional[int] = None,
    ) -> Dict:
        seeds = self.cfg["data"]["random_seeds"]
        if seed_override is not None:
            seeds = [seed_override]

        logger.info("=== RAI Pipeline Starting ===")
        logger.info("Seeds: %s", seeds)

        feedback_loop = FeedbackLoop(
            convergence_threshold=self.cfg["feedback"]["convergence_threshold"],
            max_iterations=self.cfg["feedback"]["max_iterations"],
            eta_initial=self.cfg["feedback"]["eta_initial"],
        )

        harmoniser = HarmonisationOperator(
            target_crs=self.cfg["data"]["crs"],
            resolution=self.cfg["data"]["resolution"],
            satellite_qa_threshold=self.cfg["data"]["satellite_qa_threshold"],
            static_qa_threshold=self.cfg["data"]["static_qa_threshold"],
        )
        fuser = ModalityFuser(
            pca_variance_threshold=self.cfg["data"]["pca_variance_threshold"]
        )
        rai_assurance = DataLevelRAIAssurance(
            k_anonymity=self.cfg["data"]["k_anonymity"],
            grid_size=self.cfg["data"]["anonymity_grid_size"],
            random_state=seeds[0],
            tau=self.cfg["fairness"]["zpr_tau"],
        )

        all_iteration_reports = []
        previous_report: Optional[ValidationReport] = None
        fused_dataset: Optional[FusedDataset] = None

        for iteration in range(1, feedback_loop.max_iterations + 1):
            logger.info("=== Feedback Iteration k=%d ===", iteration)

            fused_dataset = self._phase1_data_preparation(
                raw_modality_paths, labels, coordinates, zone_ids,
                harmoniser, fuser, rai_assurance,
                iteration, feedback_loop.cosine_annealing_eta(iteration),
                reference_shape, reference_transform,
            )

            trainer, state, syn_features, syn_labels, provenance = (
                self._phase2_generative_training(fused_dataset, seeds[0])
            )

            report, multi_seed_std = self._phase3_validation(
                syn_features, syn_labels, fused_dataset, seeds
            )

            signal = feedback_loop.record(
                iteration, report, previous_report, state.privacy_epsilon
            )
            all_iteration_reports.append((iteration, report, signal))

            if signal.converged:
                logger.info("Feedback loop converged at iteration k=%d", iteration)
                break

            eta = feedback_loop.cosine_annealing_eta(iteration)
            delta_vector = np.array([
                report.seod, 1.0 - report.zpr, report.sfid / 10.0
            ])
            harmoniser.update_psi(iteration, delta_vector, eta)
            previous_report = report

        logger.info("=== Phase 4: Explainability and Accountability ===")
        explainability_artefacts = self._phase4_explainability(
            fused_dataset, syn_features, syn_labels, seeds[0]
        )

        documentation = self._generate_accountability_docs(
            fused_dataset, provenance, trainer, report,
            report.mia_auc, state.privacy_epsilon,
        )

        results = {
            "final_report": report,
            "multi_seed_std": multi_seed_std,
            "explainability": explainability_artefacts,
            "provenance_pcs": ProvenanceCompletenessScore().compute(provenance),
            "mct_mean": ModalityContributionTraceability().compute(fused_dataset.pca_loadings)[1],
            "feedback_history": feedback_loop.history,
            "all_iteration_reports": all_iteration_reports,
            "documentation": documentation,
        }

        self._save_results(results)
        logger.info("=== RAI Pipeline Complete ===")
        logger.info("Final F1=%.4f | sEOD=%.4f | ZPR=%.4f | MIA=%.4f | PCS=%.3f",
                    report.macro_f1, report.seod, report.zpr, report.mia_auc,
                    results["provenance_pcs"])
        return results

    def _phase1_data_preparation(
        self, raw_modality_paths, labels, coordinates, zone_ids,
        harmoniser, fuser, rai_assurance,
        iteration, eta, reference_shape, reference_transform,
    ) -> FusedDataset:
        logger.info("Phase 1: Data Preparation (iteration %d)", iteration)

        ingester = ModalityIngester(
            target_crs=self.cfg["data"]["crs"],
            resolution=self.cfg["data"]["resolution"],
        )

        records = []
        for mod_spec in raw_modality_paths:
            path = Path(mod_spec["path"])
            if not path.exists():
                logger.warning("Modality path not found: %s — skipping", path)
                continue
            source_type = mod_spec.get("type", "raster")
            if source_type == "vector":
                rec = ingester.ingest_vector_proximity(
                    path, mod_spec["id"], reference_shape, reference_transform
                )
            else:
                rec = ingester.ingest_raster(path, mod_spec["id"], source_type)
            records.append(rec)

        if not records:
            logger.warning("No valid modalities loaded — using synthetic placeholder data")
            records = self._create_placeholder_records(labels, coordinates)

        retained = harmoniser.apply_dual_threshold_qa(records)

        features_placeholder = np.random.randn(len(labels), len(retained)).astype(np.float32)
        fused = fuser.fuse(retained, labels, coordinates, zone_ids, fit=(iteration == 1))

        corr_features, corr_labels, corr_coords, corr_zones, fairness_report = (
            rai_assurance.apply_fairness_corrections(
                fused.feature_matrix, fused.labels,
                fused.coordinates, fused.zone_ids,
            )
        )
        anon_coords, k_verified = rai_assurance.apply_privacy_layer1(corr_coords)

        fused.feature_matrix = corr_features
        fused.labels = corr_labels
        fused.coordinates = anon_coords
        fused.zone_ids = corr_zones

        logger.info(
            "Phase 1 complete | modalities=%d | samples=%d | PCA components=%d | "
            "variance=%.4f | GGI reduction=%.1f%%",
            len(retained), len(corr_features), fused.n_components_retained,
            fused.cumulative_variance,
            fairness_report.get("ggi_reduction_pct", 0.0),
        )
        return fused

    def _create_placeholder_records(self, labels, coordinates):
        from data.ingestion import ModalityRecord
        from datetime import datetime
        records = []
        for i in range(5):
            data = np.random.randn(100, 100).astype(np.float32)
            rec = ModalityRecord(
                modality_id=f"placeholder_{i}",
                source_id=f"placeholder_{i}",
                source_type="sentinel2" if i < 3 else "dem",
                timestamp=datetime.utcnow(),
                data=data,
                qa_score=0.95,
                crs="EPSG:32630",
                resolution=10.0,
            )
            records.append(rec)
        return records

    def _phase2_generative_training(
        self, fused: FusedDataset, seed: int
    ) -> Tuple:
        logger.info("Phase 2: Conditional Generative Model Training")
        mc = self.cfg["model"]
        pc = self.cfg["privacy"]
        fc = self.cfg["fairness"]

        trainer = ConditionalGANTrainer(
            noise_dim=mc["noise_dim"],
            n_classes=self.cfg["data"]["n_classes"],
            hidden_dim=mc["hidden_dim"],
            dropout=mc["dropout_rate"],
            lr=mc["learning_rate"],
            beta1=mc["beta1"],
            beta2=mc["beta2"],
            max_epochs=mc["max_epochs"],
            batch_size=mc["batch_size"],
            seod_lambda=fc["seod_lambda"],
            seod_target=fc["seod_target"],
            early_stop_tolerance=mc["early_stop_tolerance"],
            early_stop_patience=mc["early_stop_patience"],
            target_epsilon=pc["target_epsilon"],
            delta=pc["delta"],
            clip_norm=pc["clip_norm"],
            noise_multiplier=pc["noise_multiplier"],
            random_state=seed,
        )

        state = trainer.train(
            fused.feature_matrix,
            fused.labels,
            fused.zone_ids,
        )

        n_synthetic = len(fused.feature_matrix)
        syn_features, syn_labels, provenance = trainer.generate(
            n_synthetic, fused.pca_loadings, epoch=state.epoch
        )

        pcs_metric = ProvenanceCompletenessScore()
        pcs = pcs_metric.compute(provenance)
        mct_metric = ModalityContributionTraceability()
        mct_scores, mean_mct = mct_metric.compute(fused.pca_loadings)

        logger.info(
            "Phase 2 complete | epochs=%d | ε=%.3f | sEOD=%.4f | "
            "PCS=%.3f | MCT_mean=%.3f | synthetic_samples=%d",
            state.epoch, state.privacy_epsilon,
            state.seod_values[-1] if state.seod_values else 0.0,
            pcs, mean_mct, len(syn_features),
        )
        return trainer, state, syn_features, syn_labels, provenance

    def _phase3_validation(
        self,
        syn_features: np.ndarray,
        syn_labels: np.ndarray,
        fused: FusedDataset,
        seeds: List[int],
    ) -> Tuple[ValidationReport, Dict]:
        logger.info("Phase 3: Validation")
        vc = self.cfg["validation"]

        tstr = TSTRProtocol(
            n_estimators=vc["rf_n_estimators"],
            max_depth=vc["rf_max_depth"],
            test_split=vc["tstr_test_split"],
            random_state=seeds[0],
        )
        multi_seed = MultiSeedValidator(seeds, tstr)
        report, std_map = multi_seed.run(
            synthetic_features=syn_features,
            synthetic_labels=syn_labels,
            real_features=fused.feature_matrix,
            real_labels=fused.labels,
            real_zone_ids=fused.zone_ids,
        )

        logger.info(
            "Phase 3 complete | OA=%.4f | F1=%.4f | κ=%.4f | "
            "sFID=%.3f | MIA=%.4f | sEOD=%.4f | ZPR=%.4f",
            report.overall_accuracy, report.macro_f1, report.cohen_kappa,
            report.sfid, report.mia_auc, report.seod, report.zpr,
        )
        return report, std_map

    def _phase4_explainability(
        self,
        fused: FusedDataset,
        syn_features: np.ndarray,
        syn_labels: np.ndarray,
        seed: int,
    ):
        from sklearn.ensemble import RandomForestClassifier
        from validation.validator import _stratified_split

        logger.info("Phase 4: Explainability and Accountability")
        ec = self.cfg["explainability"]
        vc = self.cfg["validation"]

        X_test, X_train, y_test, y_train, z_test, z_train = _stratified_split(
            fused.feature_matrix, fused.labels, fused.zone_ids,
            vc["tstr_test_split"], seed
        )

        real_clf = RandomForestClassifier(
            n_estimators=vc["rf_n_estimators"], max_depth=vc["rf_max_depth"],
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
        real_clf.fit(X_train, y_train)

        syn_clf = RandomForestClassifier(
            n_estimators=vc["rf_n_estimators"], max_depth=vc["rf_max_depth"],
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
        syn_clf.fit(syn_features, syn_labels)

        engine = ExplainabilityEngine(
            gwfa_bandwidth=ec["gwfa_bandwidth"],
            gwfa_min_samples=ec["gwfa_min_samples"],
            csd_max_iter=ec["csd_max_iter"],
            random_state=seed,
        )
        artefacts = engine.run(
            real_classifier=real_clf,
            synthetic_classifier=syn_clf,
            real_features=X_test,
            real_labels=y_test,
            real_coords=fused.coordinates[:len(X_test)],
        )
        logger.info(
            "Phase 4 complete | mean_AD=%.4f | AD<0.05: %.1f%% | CSD KS p=%.3f | SAC=%.4f",
            artefacts.mean_ad, artefacts.ad_below_threshold_pct,
            artefacts.ks_pvalue, artefacts.sac_score,
        )
        return artefacts

    def _generate_accountability_docs(
        self, fused, provenance, trainer, report, mia_auc, epsilon
    ):
        doc_gen = AccountabilityDocumentationGenerator(
            Path(self.cfg["accountability"]["output_dir"])
        )
        class_dist = {
            self.cfg["data"]["class_names"][i]: float((fused.labels == i).mean())
            for i in range(self.cfg["data"]["n_classes"])
        }
        datasheet = doc_gen.generate_synthetic_datasheet(
            n_samples=len(fused.feature_matrix),
            n_modalities=len(fused.modality_records),
            class_distribution=class_dist,
            pca_components_retained=fused.n_components_retained,
            privacy_epsilon=epsilon,
            privacy_delta=self.cfg["privacy"]["delta"],
        )
        per_class_f1 = {
            self.cfg["data"]["class_names"][i]: float(
                (fused.labels == i).mean()
            )
            for i in range(self.cfg["data"]["n_classes"])
        }
        card = doc_gen.generate_model_card(
            per_class_f1=per_class_f1,
            per_zone_f1=report.zone_f1s,
            overall_accuracy=report.overall_accuracy,
            macro_f1=report.macro_f1,
            seod=report.seod,
            zpr=report.zpr,
            mia_auc=mia_auc,
            privacy_epsilon=epsilon,
            privacy_delta=self.cfg["privacy"]["delta"],
        )
        cert = doc_gen.generate_provenance_certificate(
            provenance_records=provenance,
            generative_model_id=f"cgan_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
            privacy_epsilon=epsilon,
            privacy_delta=self.cfg["privacy"]["delta"],
            pca_loadings=fused.pca_loadings,
            modality_records=fused.modality_records,
            harmonisation_params={"crs": self.cfg["data"]["crs"], "resolution": self.cfg["data"]["resolution"]},
        )
        return {"datasheet": datasheet, "model_card": card, "provenance_certificate": cert}

    def _save_results(self, results: Dict):
        import json
        out_dir = Path(self.cfg["paths"]["results_dir"])
        report_dict = results["final_report"].to_dict()
        report_dict["std"] = results["multi_seed_std"]
        report_dict["provenance_pcs"] = results["provenance_pcs"]
        report_dict["mct_mean"] = results["mct_mean"]
        report_dict["explainability"] = {
            "mean_AD": results["explainability"].mean_ad,
            "AD_below_05_pct": results["explainability"].ad_below_threshold_pct,
            "mean_CSD": results["explainability"].mean_csd,
            "KS_stat": results["explainability"].ks_stat,
            "KS_pvalue": results["explainability"].ks_pvalue,
            "SAC": results["explainability"].sac_score,
        }
        report_dict["feedback_iterations"] = len(results["feedback_history"])

        out_path = out_dir / f"results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        out_path.write_text(json.dumps(report_dict, indent=2))
        logger.info("Results saved to %s", out_path)
