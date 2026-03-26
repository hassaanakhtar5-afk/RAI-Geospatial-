import logging
from typing import Dict, Tuple

import numpy as np
from sklearn.utils import resample

logger = logging.getLogger(__name__)


class GeographicGiniIndex:
    def compute(self, zone_ids: np.ndarray) -> float:
        unique_zones, counts = np.unique(zone_ids, return_counts=True)
        n = len(counts)
        if n == 0:
            return 0.0
        counts_sorted = np.sort(counts)
        cumulative = np.cumsum(counts_sorted)
        total = cumulative[-1]
        lorenz = cumulative / total
        perfect = np.arange(1, n + 1) / n
        gini = float(1.0 - 2.0 * np.trapz(lorenz, perfect))
        return max(0.0, min(1.0, gini))


class ZonalParityRatio:
    def compute(
        self,
        zone_ids: np.ndarray,
        f1_scores: Dict[int, float],
        global_f1: float,
        tau: float = 0.05,
    ) -> float:
        zones = np.unique(zone_ids)
        if len(zones) == 0:
            return 0.0
        within_threshold = sum(
            1 for z in zones
            if abs(f1_scores.get(int(z), 0.0) - global_f1) <= tau
        )
        return within_threshold / len(zones)


class SpatialEqualOpportunityDifference:
    def compute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        zone_ids: np.ndarray,
        positive_class: int = 0,
    ) -> float:
        zones = np.unique(zone_ids)
        tprs = []
        for z in zones:
            mask = zone_ids == z
            yt = y_true[mask]
            yp = y_pred[mask]
            pos_mask = yt == positive_class
            if pos_mask.sum() == 0:
                continue
            tpr = float((yp[pos_mask] == positive_class).mean())
            tprs.append(tpr)
        if len(tprs) < 2:
            return 0.0
        return float(max(tprs) - min(tprs))


class GeoStratifiedSampler:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def correct_coverage(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        zone_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        unique_zones, zone_counts = np.unique(zone_ids, return_counts=True)
        target_per_zone = int(np.ceil(zone_counts.max()))
        resampled_features, resampled_labels, resampled_zones = [], [], []

        for zone in unique_zones:
            mask = zone_ids == zone
            zf, zl, zz = features[mask], labels[mask], zone_ids[mask]
            n_samples = len(zf)
            if n_samples < target_per_zone:
                zf, zl, zz = resample(
                    zf, zl, zz,
                    n_samples=target_per_zone,
                    replace=True,
                    random_state=self.random_state,
                )
            resampled_features.append(zf)
            resampled_labels.append(zl)
            resampled_zones.append(zz)

        return (
            np.vstack(resampled_features),
            np.concatenate(resampled_labels),
            np.concatenate(resampled_zones),
        )


class MinorityClassOversampler:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def balance(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        zone_ids: np.ndarray,
        target_fraction: float = 0.25,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        unique_classes = np.unique(labels)
        n_total = len(labels)
        target_per_class = int(n_total * target_fraction)
        resampled_features, resampled_labels, resampled_zones = [], [], []

        for cls in unique_classes:
            mask = labels == cls
            cf, cl, cz = features[mask], labels[mask], zone_ids[mask]
            n_current = len(cf)
            if n_current < target_per_class:
                cf, cl, cz = resample(
                    cf, cl, cz,
                    n_samples=target_per_class,
                    replace=True,
                    random_state=self.random_state,
                )
            resampled_features.append(cf)
            resampled_labels.append(cl)
            resampled_zones.append(cz)

        return (
            np.vstack(resampled_features),
            np.concatenate(resampled_labels),
            np.concatenate(resampled_zones),
        )


class SpatialKAnonymity:
    def __init__(self, k: int = 5, grid_size: float = 50.0):
        self.k = k
        self.grid_size = grid_size

    def anonymise(self, coordinates: np.ndarray) -> np.ndarray:
        anonymised = coordinates.copy().astype(np.float64)
        cell_x = np.floor(coordinates[:, 0] / self.grid_size) * self.grid_size
        cell_y = np.floor(coordinates[:, 1] / self.grid_size) * self.grid_size
        anonymised[:, 0] = cell_x + self.grid_size / 2.0
        anonymised[:, 1] = cell_y + self.grid_size / 2.0
        return anonymised

    def verify_k_anonymity(self, anonymised_coords: np.ndarray) -> bool:
        unique, counts = np.unique(anonymised_coords, axis=0, return_counts=True)
        return bool(np.all(counts >= self.k))


class DataLevelRAIAssurance:
    def __init__(
        self,
        k_anonymity: int = 5,
        grid_size: float = 50.0,
        random_state: int = 42,
        tau: float = 0.05,
    ):
        self.ggi = GeographicGiniIndex()
        self.zpr = ZonalParityRatio()
        self.seod = SpatialEqualOpportunityDifference()
        self.geo_sampler = GeoStratifiedSampler(random_state=random_state)
        self.class_sampler = MinorityClassOversampler(random_state=random_state)
        self.anonymiser = SpatialKAnonymity(k=k_anonymity, grid_size=grid_size)
        self.tau = tau

    def apply_fairness_corrections(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        coordinates: np.ndarray,
        zone_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
        ggi_before = self.ggi.compute(zone_ids)
        features, labels, zone_ids = self.geo_sampler.correct_coverage(features, labels, zone_ids)
        features, labels, zone_ids = self.class_sampler.balance(features, labels, zone_ids)
        ggi_after = self.ggi.compute(zone_ids)
        coordinates = resample(
            coordinates, n_samples=len(features),
            replace=True, random_state=42
        ) if len(coordinates) != len(features) else coordinates

        report = {
            "ggi_before": ggi_before,
            "ggi_after": ggi_after,
            "ggi_reduction_pct": (ggi_before - ggi_after) / max(ggi_before, 1e-9) * 100,
            "n_samples_after": len(features),
            "class_distribution": {
                int(c): int((labels == c).sum()) for c in np.unique(labels)
            },
        }
        logger.info("Fairness correction: GGI %.3f -> %.3f (%.1f%% reduction)",
                    ggi_before, ggi_after, report["ggi_reduction_pct"])
        return features, labels, coordinates, zone_ids, report

    def apply_privacy_layer1(
        self, coordinates: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        anonymised = self.anonymiser.anonymise(coordinates)
        verified = self.anonymiser.verify_k_anonymity(anonymised)
        logger.info("Spatial k-anonymity applied. k-compliance verified: %s", verified)
        return anonymised, verified
