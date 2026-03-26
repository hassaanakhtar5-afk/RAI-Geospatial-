import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KernelDensity

logger = logging.getLogger(__name__)


class GeographicGiniIndex:
    def compute(self, zone_ids: np.ndarray) -> float:
        _, counts = np.unique(zone_ids, return_counts=True)
        n = len(counts)
        if n == 0:
            return 0.0
        counts_sorted = np.sort(counts)
        cumulative = np.cumsum(counts_sorted)
        lorenz = cumulative / cumulative[-1]
        perfect = np.arange(1, n + 1) / n
        gini = float(1.0 - 2.0 * np.trapz(lorenz, perfect))
        return max(0.0, min(1.0, gini))


class ZonalParityRatio:
    def compute(
        self,
        zone_ids: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        global_f1: Optional[float] = None,
        tau: float = 0.05,
        average: str = "macro",
    ) -> Tuple[float, Dict[int, float]]:
        zones = np.unique(zone_ids)
        zone_f1s = {}
        for z in zones:
            mask = zone_ids == z
            if mask.sum() < 2:
                continue
            try:
                zf1 = f1_score(y_true[mask], y_pred[mask], average=average, zero_division=0)
            except Exception:
                zf1 = 0.0
            zone_f1s[int(z)] = zf1

        if global_f1 is None:
            global_f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

        within_threshold = sum(
            1 for zf1 in zone_f1s.values() if abs(zf1 - global_f1) <= tau
        )
        zpr = within_threshold / len(zone_f1s) if zone_f1s else 0.0
        return float(zpr), zone_f1s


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
            yt, yp = y_true[mask], y_pred[mask]
            pos = yt == positive_class
            if pos.sum() == 0:
                continue
            tpr = float((yp[pos] == positive_class).mean())
            tprs.append(tpr)
        if len(tprs) < 2:
            return 0.0
        return float(max(tprs) - min(tprs))


class ProvenanceCompletenessScore:
    REQUIRED_KEYS = {"sample_id", "class", "epoch", "pca_loading_hash", "epsilon", "delta"}

    def compute(self, provenance_records: List[Dict]) -> float:
        if not provenance_records:
            return 0.0
        complete = sum(
            1 for rec in provenance_records
            if self.REQUIRED_KEYS.issubset(rec.keys())
            and all(rec[k] is not None for k in self.REQUIRED_KEYS)
        )
        return complete / len(provenance_records)


class ModalityContributionTraceability:
    def compute(self, pca_loadings: np.ndarray) -> Tuple[np.ndarray, float]:
        abs_loadings = np.abs(pca_loadings)
        row_sums = abs_loadings.sum(axis=1, keepdims=True) + 1e-9
        mct_scores = abs_loadings.max(axis=1) / row_sums.squeeze()
        return mct_scores, float(mct_scores.mean())


class SpatialFrechetDistance:
    def compute(
        self, real_features: np.ndarray, synthetic_features: np.ndarray
    ) -> float:
        mu_r, sigma_r = real_features.mean(axis=0), np.cov(real_features.T)
        mu_s, sigma_s = synthetic_features.mean(axis=0), np.cov(synthetic_features.T)
        diff = mu_r - mu_s
        covmean = self._sqrtm(sigma_r @ sigma_s)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = float(diff @ diff + np.trace(sigma_r + sigma_s - 2.0 * covmean))
        return max(0.0, fid)

    def _sqrtm(self, M: np.ndarray) -> np.ndarray:
        from scipy.linalg import sqrtm
        return sqrtm(M)


class VariogramFidelity:
    def __init__(self, n_lags: int = 20, lag_size: float = 100.0):
        self.n_lags = n_lags
        self.lag_size = lag_size

    def _compute_semivariogram(
        self, values: np.ndarray, coords: np.ndarray
    ) -> np.ndarray:
        distances = cdist(coords, coords)
        diffs = (values[:, None] - values[None, :]) ** 2
        semivar = []
        for lag_idx in range(self.n_lags):
            lag_min = lag_idx * self.lag_size
            lag_max = (lag_idx + 1) * self.lag_size
            mask = (distances > lag_min) & (distances <= lag_max)
            if mask.sum() > 0:
                semivar.append(0.5 * diffs[mask].mean())
            else:
                semivar.append(np.nan)
        return np.array(semivar)

    def compute(
        self,
        real_values: np.ndarray,
        synthetic_values: np.ndarray,
        coords: np.ndarray,
        max_points: int = 2000,
    ) -> float:
        if len(real_values) > max_points:
            idx = np.random.choice(len(real_values), max_points, replace=False)
            real_values, synthetic_values, coords = real_values[idx], synthetic_values[idx], coords[idx]
        real_sv = self._compute_semivariogram(real_values, coords)
        syn_sv = self._compute_semivariogram(synthetic_values, coords)
        valid = np.isfinite(real_sv) & np.isfinite(syn_sv) & (real_sv > 0)
        if valid.sum() == 0:
            return 0.0
        fidelity = 1.0 - np.abs(real_sv[valid] - syn_sv[valid]).mean() / (real_sv[valid].mean() + 1e-9)
        return float(np.clip(fidelity, 0.0, 1.0))


class MoransIPreservation:
    def compute(
        self,
        real_labels: np.ndarray,
        synthetic_labels: np.ndarray,
        coords: np.ndarray,
        max_points: int = 2000,
    ) -> float:
        if len(real_labels) > max_points:
            idx = np.random.choice(len(real_labels), max_points, replace=False)
            real_labels = real_labels[idx]
            synthetic_labels = synthetic_labels[idx]
            coords = coords[idx]
        mi_real = self._morans_i(real_labels.astype(float), coords)
        mi_syn = self._morans_i(synthetic_labels.astype(float), coords)
        if abs(mi_real) < 1e-9:
            return 1.0
        return float(np.clip(mi_syn / mi_real, 0.0, 2.0))

    def _morans_i(self, values: np.ndarray, coords: np.ndarray) -> float:
        n = len(values)
        if n < 3:
            return 0.0
        distances = cdist(coords, coords)
        np.fill_diagonal(distances, np.inf)
        W = 1.0 / distances
        np.fill_diagonal(W, 0.0)
        W /= W.sum()
        z = values - values.mean()
        numerator = n * float((z[:, None] * z[None, :] * W).sum())
        denominator = float((z ** 2).sum())
        return numerator / (denominator + 1e-9)


class MembershipInferenceAttack:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def evaluate(
        self,
        model,
        train_features: np.ndarray,
        test_features: np.ndarray,
        n_shadow: int = 5,
    ) -> float:
        n_train = min(len(train_features), 1000)
        n_test = min(len(test_features), 1000)
        idx_train = np.random.choice(len(train_features), n_train, replace=False)
        idx_test = np.random.choice(len(test_features), n_test, replace=False)

        member_features = train_features[idx_train]
        nonmember_features = test_features[idx_test]

        member_preds = self._get_confidence(model, member_features)
        nonmember_preds = self._get_confidence(model, nonmember_features)

        scores = np.concatenate([member_preds, nonmember_preds])
        labels = np.concatenate([
            np.ones(len(member_preds)),
            np.zeros(len(nonmember_preds))
        ])
        try:
            auc = roc_auc_score(labels, scores)
        except Exception:
            auc = 0.5
        return float(auc)

    def _get_confidence(self, model, features: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)
            return probs.max(axis=1)
        return np.zeros(len(features)) + 0.5


class GeographicallyWeightedFeatureAttribution:
    def __init__(self, bandwidth: float = 0.1, min_samples: int = 30):
        self.bandwidth = bandwidth
        self.min_samples = min_samples

    def compute(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        coords: np.ndarray,
        n_query_points: int = 200,
    ) -> np.ndarray:
        n_features = features.shape[1]
        query_idx = np.random.choice(len(features), min(n_query_points, len(features)), replace=False)
        gwfa_maps = np.zeros((len(query_idx), n_features))

        coord_range = coords.max(axis=0) - coords.min(axis=0)
        bw_abs = self.bandwidth * (coord_range.max() + 1e-9)

        for qi, qidx in enumerate(query_idx):
            center = coords[qidx]
            dists = np.linalg.norm(coords - center, axis=1)
            weights = np.exp(-0.5 * (dists / bw_abs) ** 2)
            mask = dists <= 3 * bw_abs
            if mask.sum() < self.min_samples:
                mask = np.argsort(dists)[:self.min_samples]
                mask_arr = np.zeros(len(dists), dtype=bool)
                mask_arr[mask] = True
                mask = mask_arr

            local_X = features[mask]
            local_y = labels[mask]
            local_w = weights[mask]

            if len(np.unique(local_y)) < 2:
                gwfa_maps[qi] = np.zeros(n_features)
                continue

            rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            rf.fit(local_X, local_y, sample_weight=local_w)
            gwfa_maps[qi] = rf.feature_importances_

        return gwfa_maps


class CounterfactualSpatialDistance:
    def __init__(self, max_iter: int = 1000, step_size: float = 0.01):
        self.max_iter = max_iter
        self.step_size = step_size

    def compute(
        self,
        model,
        features: np.ndarray,
        target_class: int,
        n_samples: int = 500,
    ) -> np.ndarray:
        idx = np.random.choice(len(features), min(n_samples, len(features)), replace=False)
        csd_values = np.full(len(idx), np.inf)

        for i, sample_idx in enumerate(idx):
            x = features[sample_idx].copy()
            orig_pred = model.predict([x])[0]
            if orig_pred == target_class:
                csd_values[i] = 0.0
                continue
            x_perturbed = x.copy()
            for _ in range(self.max_iter):
                grad_direction = np.random.randn(len(x))
                grad_direction /= np.linalg.norm(grad_direction) + 1e-9
                x_try = x_perturbed + self.step_size * grad_direction
                pred = model.predict([x_try])[0]
                if pred == target_class:
                    csd_values[i] = float(np.linalg.norm(x_try - x))
                    break
                x_perturbed = x_try

        return csd_values


class AttributionDivergence:
    def compute(
        self,
        gwfa_real: np.ndarray,
        gwfa_synthetic: np.ndarray,
        epsilon: float = 1e-9,
    ) -> Tuple[np.ndarray, float]:
        p = gwfa_real + epsilon
        q = gwfa_synthetic + epsilon
        p = p / p.sum(axis=1, keepdims=True)
        q = q / q.sum(axis=1, keepdims=True)
        n = min(len(p), len(q))
        p, q = p[:n], q[:n]
        kl = (p * np.log(p / q)).sum(axis=1)
        return kl, float(kl.mean())


class SpatialAttributionConsistency:
    def compute(
        self,
        attributions: np.ndarray,
        coords: np.ndarray,
        radius: float = 100.0,
    ) -> float:
        if len(attributions) < 2:
            return 1.0
        n = len(attributions)
        distances = cdist(coords, coords)
        np.fill_diagonal(distances, np.inf)
        neighbour_mask = distances <= radius
        if not neighbour_mask.any():
            return 1.0
        cosine_sims = []
        for i in range(n):
            neighbours = np.where(neighbour_mask[i])[0]
            if len(neighbours) == 0:
                continue
            a_i = attributions[i]
            for j in neighbours:
                a_j = attributions[j]
                norm = (np.linalg.norm(a_i) * np.linalg.norm(a_j)) + 1e-9
                cosine_sims.append(float(np.dot(a_i, a_j) / norm))
        return float(np.mean(cosine_sims)) if cosine_sims else 1.0
