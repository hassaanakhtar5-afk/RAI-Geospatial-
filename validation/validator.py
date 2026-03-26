import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

from metrics.rai_metrics import (
    AttributionDivergence,
    GeographicGiniIndex,
    MembershipInferenceAttack,
    MoransIPreservation,
    SpatialAttributionConsistency,
    SpatialEqualOpportunityDifference,
    SpatialFrechetDistance,
    VariogramFidelity,
    ZonalParityRatio,
)

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    overall_accuracy: float = 0.0
    macro_f1: float = 0.0
    cohen_kappa: float = 0.0
    sfid: float = 0.0
    variogram_fidelity: float = 0.0
    morans_i_preservation: float = 0.0
    mia_auc: float = 0.5
    seod: float = 0.0
    zpr: float = 0.0
    zone_f1s: Dict[int, float] = field(default_factory=dict)
    spatial_attribution_consistency: float = 0.0
    seed: int = 42

    def to_dict(self) -> Dict:
        return {
            "OA": self.overall_accuracy,
            "macro_F1": self.macro_f1,
            "kappa": self.cohen_kappa,
            "sFID": self.sfid,
            "variogram_fidelity": self.variogram_fidelity,
            "morans_i_preservation": self.morans_i_preservation,
            "MIA_AUC": self.mia_auc,
            "sEOD": self.seod,
            "ZPR": self.zpr,
            "SAC": self.spatial_attribution_consistency,
        }


@dataclass
class FeedbackSignal:
    iteration: int
    delta_combined: float
    f1: float
    seod: float
    zpr: float
    sfid: float
    epsilon_spent: float
    converged: bool = False


class TSTRProtocol:
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 20,
        test_split: float = 0.30,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.test_split = test_split
        self.random_state = random_state

    def evaluate(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        test_features: np.ndarray,
        test_labels: np.ndarray,
        test_zone_ids: np.ndarray,
        real_train_features: Optional[np.ndarray] = None,
        real_train_labels: Optional[np.ndarray] = None,
    ) -> ValidationReport:
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        clf.fit(train_features, train_labels)
        preds = clf.predict(test_features)

        oa = float(accuracy_score(test_labels, preds))
        f1 = float(f1_score(test_labels, preds, average="macro", zero_division=0))
        kappa = float(cohen_kappa_score(test_labels, preds))

        seod_metric = SpatialEqualOpportunityDifference()
        seod = seod_metric.compute(test_labels, preds, test_zone_ids)

        zpr_metric = ZonalParityRatio()
        zpr, zone_f1s = zpr_metric.compute(test_zone_ids, test_labels, preds, global_f1=f1)

        sfid_metric = SpatialFrechetDistance()
        sfid = sfid_metric.compute(test_features, train_features[:len(test_features)])

        mia_metric = MembershipInferenceAttack(random_state=self.random_state)
        if real_train_features is not None:
            mia_auc = mia_metric.evaluate(clf, real_train_features, test_features)
        else:
            mia_auc = 0.5

        report = ValidationReport(
            overall_accuracy=oa,
            macro_f1=f1,
            cohen_kappa=kappa,
            sfid=sfid,
            seod=seod,
            zpr=zpr,
            zone_f1s=zone_f1s,
            mia_auc=mia_auc,
            seed=self.random_state,
        )
        return report, clf


class MultiSeedValidator:
    def __init__(self, seeds: List[int], tstr_protocol: TSTRProtocol):
        self.seeds = seeds
        self.tstr_protocol = tstr_protocol

    def run(
        self,
        synthetic_features: np.ndarray,
        synthetic_labels: np.ndarray,
        real_features: np.ndarray,
        real_labels: np.ndarray,
        real_zone_ids: np.ndarray,
    ) -> Tuple[ValidationReport, Dict[str, float]]:
        reports = []
        test_split = self.tstr_protocol.test_split

        for seed in self.seeds:
            self.tstr_protocol.random_state = seed
            X_test, _, y_test, _, z_test, _ = _stratified_split(
                real_features, real_labels, real_zone_ids, test_split, seed
            )
            report, _ = self.tstr_protocol.evaluate(
                train_features=synthetic_features,
                train_labels=synthetic_labels,
                test_features=X_test,
                test_labels=y_test,
                test_zone_ids=z_test,
                real_train_features=real_features,
                real_train_labels=real_labels,
            )
            reports.append(report)

        aggregated = _aggregate_reports(reports)
        std_map = _std_reports(reports)
        return aggregated, std_map


def _stratified_split(
    features, labels, zone_ids, test_split, random_state
):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(features))
    try:
        train_idx, test_idx = train_test_split(
            idx, test_size=test_split, stratify=labels, random_state=random_state
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            idx, test_size=test_split, random_state=random_state
        )
    return (
        features[test_idx], features[train_idx],
        labels[test_idx], labels[train_idx],
        zone_ids[test_idx], zone_ids[train_idx],
    )


def _aggregate_reports(reports: List[ValidationReport]) -> ValidationReport:
    fields_to_avg = [
        "overall_accuracy", "macro_f1", "cohen_kappa",
        "sfid", "mia_auc", "seod", "zpr",
    ]
    agg = ValidationReport()
    for fname in fields_to_avg:
        vals = [getattr(r, fname) for r in reports]
        setattr(agg, fname, float(np.mean(vals)))
    return agg


def _std_reports(reports: List[ValidationReport]) -> Dict[str, float]:
    fields = [
        "overall_accuracy", "macro_f1", "cohen_kappa",
        "sfid", "mia_auc", "seod", "zpr",
    ]
    return {
        f: float(np.std([getattr(r, f) for r in reports]))
        for f in fields
    }


class FeedbackLoop:
    def __init__(
        self,
        convergence_threshold: float = 0.005,
        max_iterations: int = 10,
        eta_initial: float = 0.1,
    ):
        self.convergence_threshold = convergence_threshold
        self.max_iterations = max_iterations
        self.eta_initial = eta_initial
        self.history: List[FeedbackSignal] = []

    def cosine_annealing_eta(self, iteration: int) -> float:
        return self.eta_initial * 0.5 * (
            1.0 + math.cos(math.pi * iteration / self.max_iterations)
        )

    def compute_delta(
        self,
        current: ValidationReport,
        previous: Optional[ValidationReport],
    ) -> float:
        if previous is None:
            return float("inf")
        delta_f1 = abs(current.macro_f1 - previous.macro_f1)
        delta_seod = abs(current.seod - previous.seod)
        delta_zpr = abs(current.zpr - previous.zpr)
        delta_sfid = abs(current.sfid - previous.sfid) / (previous.sfid + 1e-9)
        return float(delta_f1 + delta_seod + delta_zpr + delta_sfid)

    def should_converge(self, delta: float) -> bool:
        return delta < self.convergence_threshold

    def record(
        self,
        iteration: int,
        report: ValidationReport,
        previous: Optional[ValidationReport],
        epsilon_spent: float,
    ) -> FeedbackSignal:
        delta = self.compute_delta(report, previous)
        converged = self.should_converge(delta)
        signal = FeedbackSignal(
            iteration=iteration,
            delta_combined=delta,
            f1=report.macro_f1,
            seod=report.seod,
            zpr=report.zpr,
            sfid=report.sfid,
            epsilon_spent=epsilon_spent,
            converged=converged,
        )
        self.history.append(signal)
        logger.info(
            "Feedback k=%d | F1=%.4f | sEOD=%.4f | ZPR=%.4f | sFID=%.4f | ε=%.3f | Δ=%.5f | %s",
            iteration, report.macro_f1, report.seod, report.zpr,
            report.sfid, epsilon_spent, delta,
            "CONVERGED" if converged else "continuing",
        )
        return signal
