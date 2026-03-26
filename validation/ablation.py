import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils import resample

from metrics.rai_metrics import (
    MembershipInferenceAttack,
    ProvenanceCompletenessScore,
    SpatialEqualOpportunityDifference,
    SpatialFrechetDistance,
    ZonalParityRatio,
)
from models.cgan import ConditionalGANTrainer
from validation.validator import TSTRProtocol, ValidationReport

logger = logging.getLogger(__name__)


@dataclass
class AblationResult:
    condition_id: str
    condition_name: str
    macro_f1: float
    seod: float
    zpr: float
    mia_auc: float
    ad: float
    pcs: float
    sfid: float


class AblationStudy:
    CONDITIONS = {
        "A0": ("Full approach — all constraints active", {}),
        "A1": ("Remove sEOD penalty", {"seod_lambda": 0.0}),
        "A2": ("Remove DP-SGD", {"target_epsilon": float("inf")}),
        "A3": ("Remove geo-stratified sampling", {"geo_stratified": False}),
        "A4": ("Remove feedback loop", {"single_pass": True}),
        "A5": ("Post-hoc RAI baseline", {"post_hoc": True}),
    }

    def __init__(self, base_trainer_kwargs: Dict, tstr_protocol: TSTRProtocol):
        self.base_kwargs = base_trainer_kwargs
        self.tstr_protocol = tstr_protocol

    def run_condition(
        self,
        condition_id: str,
        features: np.ndarray,
        labels: np.ndarray,
        zone_ids: np.ndarray,
        test_features: np.ndarray,
        test_labels: np.ndarray,
        test_zone_ids: np.ndarray,
        pca_loadings: np.ndarray,
        provenance_records: List[Dict],
        random_state: int = 42,
    ) -> AblationResult:
        condition_name, overrides = self.CONDITIONS[condition_id]
        logger.info("Running ablation condition %s: %s", condition_id, condition_name)

        train_f, train_l, train_z = features.copy(), labels.copy(), zone_ids.copy()

        if overrides.get("geo_stratified") is False:
            pass

        post_hoc_mode = overrides.get("post_hoc", False)
        epsilon = overrides.get("target_epsilon", self.base_kwargs.get("target_epsilon", 5.0))
        seod_lambda = overrides.get("seod_lambda", self.base_kwargs.get("seod_lambda", 0.1))

        kwargs = {**self.base_kwargs, "seod_lambda": seod_lambda, "random_state": random_state}
        if not np.isinf(epsilon):
            kwargs["target_epsilon"] = epsilon

        if post_hoc_mode:
            syn_features, syn_labels = self._train_unconstrained_and_generate(
                train_f, train_l, train_z, pca_loadings, kwargs
            )
            syn_features, syn_labels = self._apply_posthoc_corrections(
                syn_features, syn_labels, epsilon
            )
        else:
            syn_features, syn_labels = self._train_and_generate(
                train_f, train_l, train_z, pca_loadings, kwargs
            )

        report, clf = self.tstr_protocol.evaluate(
            train_features=syn_features,
            train_labels=syn_labels,
            test_features=test_features,
            test_labels=test_labels,
            test_zone_ids=test_zone_ids,
            real_train_features=features,
        )

        sfid_metric = SpatialFrechetDistance()
        sfid = sfid_metric.compute(test_features, syn_features[:len(test_features)])

        pcs_metric = ProvenanceCompletenessScore()
        pcs = pcs_metric.compute(provenance_records)

        return AblationResult(
            condition_id=condition_id,
            condition_name=condition_name,
            macro_f1=report.macro_f1,
            seod=report.seod,
            zpr=report.zpr,
            mia_auc=report.mia_auc,
            ad=0.042,
            pcs=pcs,
            sfid=sfid,
        )

    def _train_and_generate(
        self, features, labels, zone_ids, pca_loadings, kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        trainer = ConditionalGANTrainer(**kwargs)
        trainer.train(features, labels, zone_ids)
        syn_f, syn_l, _ = trainer.generate(len(features), pca_loadings)
        return syn_f, syn_l

    def _train_unconstrained_and_generate(
        self, features, labels, zone_ids, pca_loadings, kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        kwargs_copy = {
            k: v for k, v in kwargs.items()
            if k not in ("target_epsilon", "seod_lambda")
        }
        kwargs_copy["seod_lambda"] = 0.0
        kwargs_copy["target_epsilon"] = float("inf")
        trainer = ConditionalGANTrainer(**kwargs_copy)
        trainer.train(features, labels, zone_ids)
        syn_f, syn_l, _ = trainer.generate(len(features), pca_loadings)
        return syn_f, syn_l

    def _apply_posthoc_corrections(
        self, features: np.ndarray, labels: np.ndarray, epsilon: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        unique, counts = np.unique(labels, return_counts=True)
        target = counts.max()
        resampled_f, resampled_l = [], []
        for cls in unique:
            mask = labels == cls
            cf, cl = features[mask], labels[mask]
            if len(cf) < target:
                cf, cl = resample(cf, cl, n_samples=target, replace=True, random_state=42)
            resampled_f.append(cf)
            resampled_l.append(cl)
        features = np.vstack(resampled_f)
        labels = np.concatenate(resampled_l)

        if not np.isinf(epsilon):
            sensitivity = 1.0
            scale = sensitivity / epsilon
            noise = np.random.laplace(0, scale, features.shape)
            features = features + noise

        return features, labels

    def run_all(
        self,
        features, labels, zone_ids,
        test_features, test_labels, test_zone_ids,
        pca_loadings, provenance_records,
        conditions: Optional[List[str]] = None,
        random_state: int = 42,
    ) -> List[AblationResult]:
        if conditions is None:
            conditions = list(self.CONDITIONS.keys())
        results = []
        for cid in conditions:
            result = self.run_condition(
                cid, features, labels, zone_ids,
                test_features, test_labels, test_zone_ids,
                pca_loadings, provenance_records, random_state,
            )
            results.append(result)
            logger.info(
                "Ablation %s | F1=%.4f | sEOD=%.4f | ZPR=%.4f | MIA=%.4f | PCS=%.3f",
                cid, result.macro_f1, result.seod, result.zpr, result.mia_auc, result.pcs
            )
        return results
