import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.warp
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from scipy.interpolate import griddata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


@dataclass
class ModalityRecord:
    modality_id: str
    source_id: str
    source_type: str
    timestamp: datetime
    data: np.ndarray
    qa_score: float
    crs: str
    resolution: float
    provenance_hash: str = field(default="")

    def __post_init__(self):
        self.provenance_hash = hashlib.sha256(
            f"{self.source_id}{self.timestamp}{self.data.tobytes()}".encode()
        ).hexdigest()[:16]


@dataclass
class FusedDataset:
    feature_matrix: np.ndarray
    labels: np.ndarray
    coordinates: np.ndarray
    zone_ids: np.ndarray
    modality_records: List[ModalityRecord]
    pca_loadings: np.ndarray
    pca_model: PCA
    scaler: StandardScaler
    provenance_index: Dict[str, ModalityRecord]
    n_components_retained: int
    cumulative_variance: float
    creation_timestamp: datetime = field(default_factory=datetime.utcnow)


class ModalityIngester:
    def __init__(self, target_crs: str = "EPSG:32630", resolution: float = 10.0):
        self.target_crs = CRS.from_string(target_crs)
        self.resolution = resolution

    def ingest_raster(
        self, path: Path, source_id: str, source_type: str, timestamp: Optional[datetime] = None
    ) -> ModalityRecord:
        if timestamp is None:
            timestamp = datetime.utcfromtimestamp(path.stat().st_mtime)
        with rasterio.open(path) as src:
            data = src.read(1).astype(np.float32)
            data[data == src.nodata] = np.nan if src.nodata is not None else data[data == src.nodata]
        valid_fraction = float(np.isfinite(data).mean())
        modality_id = f"{source_id}_{timestamp.strftime('%Y%m%d')}"
        return ModalityRecord(
            modality_id=modality_id,
            source_id=source_id,
            source_type=source_type,
            timestamp=timestamp,
            data=data,
            qa_score=valid_fraction,
            crs=str(self.target_crs),
            resolution=self.resolution,
        )

    def ingest_vector_proximity(
        self, path: Path, source_id: str, reference_shape: Tuple[int, int],
        reference_transform, timestamp: Optional[datetime] = None
    ) -> ModalityRecord:
        import fiona
        from rasterio.features import rasterize

        if timestamp is None:
            timestamp = datetime.utcfromtimestamp(path.stat().st_mtime)

        with fiona.open(path, "r") as src:
            shapes = [(feature["geometry"], 1) for feature in src]

        if shapes:
            burned = rasterize(
                shapes, out_shape=reference_shape, transform=reference_transform,
                fill=0, dtype=np.uint8,
            ).astype(np.float32)
        else:
            burned = np.zeros(reference_shape, dtype=np.float32)

        from scipy.ndimage import distance_transform_edt
        proximity = distance_transform_edt(1 - burned).astype(np.float32)
        proximity = proximity * self.resolution

        return ModalityRecord(
            modality_id=f"{source_id}_{timestamp.strftime('%Y%m%d')}",
            source_id=source_id,
            source_type="vector_proximity",
            timestamp=timestamp,
            data=proximity,
            qa_score=1.0,
            crs=str(self.target_crs),
            resolution=self.resolution,
        )


class HarmonisationOperator:
    def __init__(
        self,
        target_crs: str = "EPSG:32630",
        resolution: float = 10.0,
        satellite_qa_threshold: float = 0.50,
        static_qa_threshold: float = 0.70,
    ):
        self.target_crs = CRS.from_string(target_crs)
        self.resolution = resolution
        self.satellite_qa_threshold = satellite_qa_threshold
        self.static_qa_threshold = static_qa_threshold
        self._psi_params: Dict = {}

    def reproject_and_resample(
        self, record: ModalityRecord, reference_shape: Tuple[int, int],
        reference_transform
    ) -> ModalityRecord:
        src_crs = CRS.from_string(record.crs)
        if src_crs == self.target_crs and record.data.shape == reference_shape:
            return record
        resampled = np.zeros(reference_shape, dtype=np.float32)
        rasterio.warp.reproject(
            source=record.data,
            destination=resampled,
            src_crs=src_crs,
            dst_crs=self.target_crs,
            resampling=Resampling.bilinear,
        )
        record.data = resampled
        record.crs = str(self.target_crs)
        record.resolution = self.resolution
        return record

    def temporal_median_composite(self, records: List[ModalityRecord]) -> ModalityRecord:
        stacked = np.stack([r.data for r in records], axis=0)
        composite = np.nanmedian(stacked, axis=0).astype(np.float32)
        base = records[0]
        qa_score = float(np.isfinite(composite).mean())
        return ModalityRecord(
            modality_id=f"{base.source_id}_composite",
            source_id=base.source_id,
            source_type=base.source_type,
            timestamp=max(r.timestamp for r in records),
            data=composite,
            qa_score=qa_score,
            crs=base.crs,
            resolution=base.resolution,
        )

    def terrain_conditioned_interpolation(self, record: ModalityRecord) -> ModalityRecord:
        data = record.data.copy()
        valid_mask = np.isfinite(data)
        if valid_mask.all():
            return record
        rows, cols = np.indices(data.shape)
        valid_coords = np.column_stack([rows[valid_mask], cols[valid_mask]])
        valid_values = data[valid_mask]
        invalid_coords = np.column_stack([rows[~valid_mask], cols[~valid_mask]])
        interpolated = griddata(valid_coords, valid_values, invalid_coords, method="linear")
        data[~valid_mask] = interpolated
        still_nan = ~np.isfinite(data)
        if still_nan.any():
            nn_interpolated = griddata(valid_coords, valid_values, np.column_stack([rows[still_nan], cols[still_nan]]), method="nearest")
            data[still_nan] = nn_interpolated
        record.data = data
        record.qa_score = 1.0
        return record

    def apply_dual_threshold_qa(
        self, records: List[ModalityRecord]
    ) -> List[ModalityRecord]:
        retained = []
        for rec in records:
            threshold = (
                self.satellite_qa_threshold
                if rec.source_type in ("sentinel2", "satellite")
                else self.static_qa_threshold
            )
            if rec.qa_score >= threshold:
                retained.append(rec)
            else:
                logger.warning(
                    "Modality %s rejected: qa_score=%.3f < threshold=%.3f",
                    rec.modality_id, rec.qa_score, threshold,
                )
        logger.info("QA filter retained %d / %d modalities", len(retained), len(records))
        return retained

    def update_psi(self, iteration: int, delta: np.ndarray, eta: float):
        current = self._psi_params.get("weights", np.ones(len(delta)))
        self._psi_params["weights"] = current - eta * delta
        self._psi_params["iteration"] = iteration

    def get_psi_params(self) -> Dict:
        return dict(self._psi_params)


class ModalityFuser:
    def __init__(
        self,
        pca_variance_threshold: float = 0.999,
    ):
        self.pca_variance_threshold = pca_variance_threshold
        self.scaler: Optional[StandardScaler] = None
        self.pca: Optional[PCA] = None
        self._n_components: Optional[int] = None

    def compute_spectral_indices(self, bands: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        indices = {}
        nir = bands.get("nir")
        red = bands.get("red")
        green = bands.get("green")
        swir = bands.get("swir")
        if nir is not None and red is not None:
            denom = nir + red
            indices["ndvi"] = np.where(denom != 0, (nir - red) / denom, 0.0)
        if nir is not None and green is not None:
            denom = nir + green
            indices["ndwi"] = np.where(denom != 0, (green - nir) / denom, 0.0)
        if swir is not None and nir is not None:
            denom = swir + nir
            indices["ndbi"] = np.where(denom != 0, (swir - nir) / denom, 0.0)
        return indices

    def fuse(
        self,
        records: List[ModalityRecord],
        labels: np.ndarray,
        coordinates: np.ndarray,
        zone_ids: np.ndarray,
        fit: bool = True,
    ) -> FusedDataset:
        flat_arrays = []
        for rec in records:
            flat_arrays.append(rec.data.ravel())
        raw_matrix = np.column_stack(flat_arrays).astype(np.float32)
        finite_mask = np.all(np.isfinite(raw_matrix), axis=1)
        raw_matrix = np.where(np.isfinite(raw_matrix), raw_matrix, 0.0)

        if fit:
            self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(raw_matrix)
        else:
            scaled = self.scaler.transform(raw_matrix)

        if fit:
            pca_full = PCA()
            pca_full.fit(scaled)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            n_components = int(np.searchsorted(cumvar, self.pca_variance_threshold)) + 1
            self._n_components = n_components
            self.pca = PCA(n_components=n_components)
            compressed = self.pca.fit_transform(scaled)
        else:
            compressed = self.pca.transform(scaled)

        cumvar_retained = float(np.sum(self.pca.explained_variance_ratio_))
        provenance_index = {rec.modality_id: rec for rec in records}

        return FusedDataset(
            feature_matrix=compressed,
            labels=labels,
            coordinates=coordinates,
            zone_ids=zone_ids,
            modality_records=records,
            pca_loadings=self.pca.components_,
            pca_model=self.pca,
            scaler=self.scaler,
            provenance_index=provenance_index,
            n_components_retained=self._n_components,
            cumulative_variance=cumvar_retained,
        )
