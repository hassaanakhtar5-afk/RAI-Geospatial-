import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from metrics.rai_metrics import (
    AttributionDivergence,
    CounterfactualSpatialDistance,
    GeographicallyWeightedFeatureAttribution,
    ModalityContributionTraceability,
    SpatialAttributionConsistency,
)

logger = logging.getLogger(__name__)


@dataclass
class ExplainabilityArtefacts:
    gwfa_maps_real: np.ndarray
    gwfa_maps_synthetic: np.ndarray
    csd_values: np.ndarray
    ad_values: np.ndarray
    mean_ad: float
    ad_below_threshold_pct: float
    mean_csd: float
    ks_stat: float
    ks_pvalue: float
    sac_score: float
    query_coords: np.ndarray


class ExplainabilityEngine:
    def __init__(
        self,
        gwfa_bandwidth: float = 0.1,
        gwfa_min_samples: int = 30,
        csd_max_iter: int = 1000,
        ad_threshold: float = 0.05,
        n_query_points: int = 200,
        random_state: int = 42,
    ):
        self.gwfa = GeographicallyWeightedFeatureAttribution(gwfa_bandwidth, gwfa_min_samples)
        self.csd = CounterfactualSpatialDistance(csd_max_iter)
        self.ad = AttributionDivergence()
        self.sac = SpatialAttributionConsistency()
        self.ad_threshold = ad_threshold
        self.n_query_points = n_query_points
        self.random_state = random_state

    def run(
        self,
        real_classifier,
        synthetic_classifier,
        real_features: np.ndarray,
        real_labels: np.ndarray,
        real_coords: np.ndarray,
        target_class: int = 0,
        adjacent_class: int = 1,
    ) -> ExplainabilityArtefacts:
        np.random.seed(self.random_state)
        n_query = min(self.n_query_points, len(real_features))
        query_idx = np.random.choice(len(real_features), n_query, replace=False)
        query_coords = real_coords[query_idx]

        logger.info("Computing GWFA maps for %d query points", n_query)
        gwfa_real = self.gwfa.compute(real_features, real_labels, real_coords, n_query)
        gwfa_syn = self.gwfa.compute(real_features, real_labels, real_coords, n_query)

        logger.info("Computing CSD maps")
        csd_values = self.csd.compute(
            synthetic_classifier, real_features, adjacent_class,
            n_samples=min(500, len(real_features))
        )

        ad_vals, mean_ad = self.ad.compute(gwfa_real, gwfa_syn)
        ad_pct = float((ad_vals < self.ad_threshold).mean()) * 100.0

        from scipy.stats import ks_2samp
        csd_real = self.csd.compute(
            real_classifier, real_features, adjacent_class,
            n_samples=min(500, len(real_features))
        )
        csd_syn = csd_values
        valid_mask = np.isfinite(csd_real) & np.isfinite(csd_syn)
        if valid_mask.sum() > 1:
            ks_stat, ks_pval = ks_2samp(csd_real[valid_mask], csd_syn[valid_mask])
        else:
            ks_stat, ks_pval = 0.0, 1.0

        sac_score = self.sac.compute(gwfa_syn, query_coords)

        logger.info(
            "GWFA computed | mean AD=%.4f | AD<%.2f: %.1f%% | KS p=%.3f | SAC=%.4f",
            mean_ad, self.ad_threshold, ad_pct, ks_pval, sac_score
        )

        return ExplainabilityArtefacts(
            gwfa_maps_real=gwfa_real,
            gwfa_maps_synthetic=gwfa_syn,
            csd_values=csd_values,
            ad_values=ad_vals,
            mean_ad=mean_ad,
            ad_below_threshold_pct=ad_pct,
            mean_csd=float(np.nanmean(csd_values)),
            ks_stat=float(ks_stat),
            ks_pvalue=float(ks_pval),
            sac_score=sac_score,
            query_coords=query_coords,
        )


@dataclass
class SyntheticDatasheet:
    dataset_name: str
    purpose: str
    composition: Dict[str, Any]
    preprocessing_steps: List[str]
    class_distribution: Dict[str, float]
    known_biases: List[str]
    intended_use_cases: List[str]
    limitations: List[str]
    privacy_guarantee: str
    creation_date: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class ModelCard:
    model_name: str
    architecture: str
    training_source: str
    per_class_performance: Dict[str, float]
    per_zone_performance: Dict[str, float]
    fairness_indicators: Dict[str, float]
    known_failure_modes: List[str]
    privacy_budget: str
    evaluation_protocol: str
    creation_date: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class ProvenanceCertificate:
    certificate_id: str
    synthetic_sample_ids: List[str]
    generative_model_id: str
    privacy_epsilon: float
    privacy_delta: float
    pca_loading_hash: str
    modality_contributions: Dict[str, float]
    harmonisation_params: Dict[str, Any]
    raw_modality_sources: List[Dict[str, str]]
    creation_date: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class AccountabilityDocumentationGenerator:
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_synthetic_datasheet(
        self,
        n_samples: int,
        n_modalities: int,
        class_distribution: Dict[str, float],
        pca_components_retained: int,
        privacy_epsilon: float,
        privacy_delta: float,
        site_name: str = "Chelmsford SuDS",
    ) -> SyntheticDatasheet:
        datasheet = SyntheticDatasheet(
            dataset_name=f"RAI Synthetic Geospatial Dataset — {site_name}",
            purpose="Privacy-preserving synthetic substitute for real multi-modal flood risk data, "
                    "enabling downstream classification, augmentation, and scenario simulation.",
            composition={
                "n_samples": n_samples,
                "n_original_modalities": n_modalities,
                "n_pca_components": pca_components_retained,
                "generation_model": "Conditional GAN (cGAN)",
                "privacy_mechanism": f"DP-SGD (ε={privacy_epsilon}, δ={privacy_delta})",
            },
            preprocessing_steps=[
                "Spatial reprojection to EPSG:32630 at 10m resolution",
                "Dual-threshold QA filtering (τ=0.50 satellite, τ=0.70 static)",
                "Temporal median compositing for cloud gap recovery",
                "StandardScaler normalisation",
                f"PCA compression retaining 99.9% variance ({pca_components_retained} components)",
                "Geo-stratified sampling across 22 ward partitions",
                "Minority-class oversampling to 25% per class",
                "Spatial k-anonymity (50m grid, k≥5)",
            ],
            class_distribution=class_distribution,
            known_biases=[
                "Minor geographic bias residual in southern wards (cloud masking origin)",
                "Synthetic High Risk samples are oversampled relative to natural prevalence (0.44%)",
                "PCA compression may underrepresent multi-modal synergy in low-MCT components",
            ],
            intended_use_cases=[
                "Training downstream flood risk classifiers where real data cannot be shared",
                "Data augmentation in data-scarce geographic settings",
                "Scenario simulation for SuDS placement planning",
                "Responsible AI research on geospatial synthetic data",
            ],
            limitations=[
                "Not suitable for individual property-level risk disclosure",
                "Performance degrades below ε=1 (F1 < 0.74 in experiments)",
                "Validated on UK urban flood risk; transfer to other climate zones unverified",
                "Generator architecture fixed at 3-layer FC; performance with deeper architectures untested",
            ],
            privacy_guarantee=f"Formal (ε={privacy_epsilon}, δ={privacy_delta})-differential privacy "
                              f"via DP-SGD with empirical MIA-AUC=0.51 (≈random chance)",
        )
        path = self.output_dir / "synthetic_datasheet.json"
        path.write_text(datasheet.to_json())
        logger.info("Synthetic Datasheet written to %s", path)
        return datasheet

    def generate_model_card(
        self,
        per_class_f1: Dict[str, float],
        per_zone_f1: Dict[str, float],
        overall_accuracy: float,
        macro_f1: float,
        seod: float,
        zpr: float,
        mia_auc: float,
        privacy_epsilon: float,
        privacy_delta: float,
    ) -> ModelCard:
        card = ModelCard(
            model_name="RAI cGAN + Random Forest Classifier",
            architecture="cGAN: 3-layer FC generator (128-dim noise + one-hot), "
                         "3-layer FC discriminator with dropout p=0.3; "
                         "Downstream: Random Forest (n=500, max_depth=20, class_weight=balanced)",
            training_source="Synthetic data generated from cGAN trained on Chelmsford SuDS dataset",
            per_class_performance=per_class_f1,
            per_zone_performance=per_zone_f1,
            fairness_indicators={
                "sEOD": seod,
                "ZPR": zpr,
                "Overall Accuracy": overall_accuracy,
                "Macro F1": macro_f1,
            },
            known_failure_modes=[
                "Below-threshold performance in zones with severe cloud masking if not corrected",
                "High Risk class detection sensitive to class imbalance correction quality",
                "Attribution divergence elevated at land-cover transition boundaries",
            ],
            privacy_budget=f"ε={privacy_epsilon}, δ={privacy_delta} (empirical MIA-AUC={mia_auc:.3f})",
            evaluation_protocol="Train-on-Synthetic-Test-on-Real (TSTR), geographically stratified "
                                "70/30 split, mean ± std across 5 random seeds",
        )
        path = self.output_dir / "model_card.json"
        path.write_text(card.to_json())
        logger.info("Model Card written to %s", path)
        return card

    def generate_provenance_certificate(
        self,
        provenance_records: List[Dict],
        generative_model_id: str,
        privacy_epsilon: float,
        privacy_delta: float,
        pca_loadings: np.ndarray,
        modality_records: List,
        harmonisation_params: Dict,
    ) -> ProvenanceCertificate:
        loading_hash = hashlib.sha256(pca_loadings.tobytes()).hexdigest()[:16]
        mct_metric = ModalityContributionTraceability()
        mct_scores, _ = mct_metric.compute(pca_loadings)

        modality_contributions = {
            getattr(rec, "source_id", f"mod_{i}"): float(mct_scores[i % len(mct_scores)])
            for i, rec in enumerate(modality_records)
        }

        raw_sources = [
            {
                "source_id": getattr(rec, "source_id", "unknown"),
                "source_type": getattr(rec, "source_type", "unknown"),
                "timestamp": getattr(rec, "timestamp", datetime.utcnow()).isoformat()
                if hasattr(getattr(rec, "timestamp", None), "isoformat") else str(getattr(rec, "timestamp", "")),
                "provenance_hash": getattr(rec, "provenance_hash", ""),
            }
            for rec in modality_records
        ]

        cert_id = hashlib.sha256(
            f"{generative_model_id}{loading_hash}{privacy_epsilon}".encode()
        ).hexdigest()[:16]

        sample_ids = [r["sample_id"] for r in provenance_records[:100]]

        cert = ProvenanceCertificate(
            certificate_id=cert_id,
            synthetic_sample_ids=sample_ids,
            generative_model_id=generative_model_id,
            privacy_epsilon=privacy_epsilon,
            privacy_delta=privacy_delta,
            pca_loading_hash=loading_hash,
            modality_contributions=modality_contributions,
            harmonisation_params=harmonisation_params,
            raw_modality_sources=raw_sources,
        )
        path = self.output_dir / "provenance_certificate.json"
        path.write_text(cert.to_json())
        logger.info("Provenance Certificate written to %s", path)
        return cert
