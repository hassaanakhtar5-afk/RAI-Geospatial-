import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class Generator(nn.Module):
    def __init__(self, noise_dim: int, n_classes: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        input_dim = noise_dim + n_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, c], dim=1))


class Discriminator(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        net_input = input_dim + n_classes
        self.net = nn.Sequential(
            nn.Linear(net_input, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, c], dim=1))


@dataclass
class TrainingState:
    epoch: int = 0
    g_losses: List[float] = field(default_factory=list)
    d_losses: List[float] = field(default_factory=list)
    seod_values: List[float] = field(default_factory=list)
    f1_values: List[float] = field(default_factory=list)
    privacy_epsilon: float = 0.0
    converged: bool = False


class SpatialEODPenalty:
    def __init__(self, n_zones: int, positive_class: int = 0):
        self.n_zones = n_zones
        self.positive_class = positive_class

    def compute_batch(
        self,
        y_true: torch.Tensor,
        y_pred_prob: torch.Tensor,
        zone_ids: torch.Tensor,
    ) -> torch.Tensor:
        zones = torch.unique(zone_ids)
        tprs = []
        for z in zones:
            mask = zone_ids == z
            yt = y_true[mask]
            yp = y_pred_prob[mask]
            pos_mask = yt == self.positive_class
            if pos_mask.sum() == 0:
                continue
            tpr = yp[pos_mask].mean()
            tprs.append(tpr)
        if len(tprs) < 2:
            return torch.tensor(0.0, requires_grad=True)
        tprs_tensor = torch.stack(tprs)
        return tprs_tensor.max() - tprs_tensor.min()


class PrivacyAccountant:
    def __init__(self, target_epsilon: float, delta: float, rdp_order: int = 10):
        self.target_epsilon = target_epsilon
        self.delta = delta
        self.rdp_order = rdp_order
        self._epsilon_spent = 0.0

    def update(self, epsilon_spent: float):
        self._epsilon_spent = epsilon_spent

    @property
    def epsilon_spent(self) -> float:
        return self._epsilon_spent

    @property
    def budget_exhausted(self) -> bool:
        return self._epsilon_spent >= self.target_epsilon


class ConditionalGANTrainer:
    def __init__(
        self,
        noise_dim: int = 128,
        n_classes: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        lr: float = 2e-4,
        beta1: float = 0.5,
        beta2: float = 0.999,
        max_epochs: int = 850,
        batch_size: int = 512,
        seod_lambda: float = 0.1,
        seod_target: float = 0.05,
        early_stop_tolerance: float = 0.005,
        early_stop_patience: int = 10,
        target_epsilon: float = 5.0,
        delta: float = 1e-5,
        clip_norm: float = 1.0,
        noise_multiplier: float = 1.1,
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.noise_dim = noise_dim
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.seod_lambda = seod_lambda
        self.seod_target = seod_target
        self.early_stop_tolerance = early_stop_tolerance
        self.early_stop_patience = early_stop_patience
        self.target_epsilon = target_epsilon
        self.delta = delta
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        self.random_state = random_state

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(random_state)
        np.random.seed(random_state)

        self.G: Optional[Generator] = None
        self.D: Optional[Discriminator] = None
        self.state = TrainingState()
        self.privacy_accountant = PrivacyAccountant(target_epsilon, delta)
        self.seod_penalty = SpatialEODPenalty(n_classes=n_classes)

    def _one_hot(self, labels: torch.Tensor) -> torch.Tensor:
        return nn.functional.one_hot(labels.long(), num_classes=self.n_classes).float()

    def _sample_noise(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.noise_dim, device=self.device)

    def _check_early_stop(self, d_losses: List[float]) -> bool:
        if len(d_losses) < self.early_stop_patience:
            return False
        recent = d_losses[-self.early_stop_patience:]
        return float(np.std(recent)) < self.early_stop_tolerance

    def train(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        zone_ids: np.ndarray,
        validation_features: Optional[np.ndarray] = None,
        validation_labels: Optional[np.ndarray] = None,
    ) -> TrainingState:
        output_dim = features.shape[1]
        self.G = Generator(self.noise_dim, self.n_classes, output_dim, self.hidden_dim).to(self.device)
        self.D = Discriminator(output_dim, self.n_classes, self.hidden_dim, self.dropout).to(self.device)

        opt_G = optim.Adam(self.G.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))
        opt_D = optim.Adam(self.D.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))

        X_tensor = torch.tensor(features, dtype=torch.float32)
        y_tensor = torch.tensor(labels, dtype=torch.long)
        z_tensor = torch.tensor(zone_ids, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor, z_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)

        privacy_engine = PrivacyEngine()
        self.D, opt_D, loader = privacy_engine.make_private_with_epsilon(
            module=self.D,
            optimizer=opt_D,
            data_loader=loader,
            target_epsilon=self.target_epsilon,
            target_delta=self.delta,
            epochs=self.max_epochs,
            max_grad_norm=self.clip_norm,
        )

        bce = nn.BCELoss()
        real_label_val = 1.0
        fake_label_val = 0.0

        for epoch in range(self.max_epochs):
            self.G.train()
            self.D.train()
            epoch_d_loss, epoch_g_loss, epoch_seod = [], [], []

            for real_x, real_y, real_z in loader:
                real_x = real_x.to(self.device)
                real_y = real_y.to(self.device)
                real_z = real_z.to(self.device)
                real_c = self._one_hot(real_y)
                bsz = real_x.size(0)

                real_labels = torch.full((bsz, 1), real_label_val, device=self.device)
                fake_labels_t = torch.full((bsz, 1), fake_label_val, device=self.device)

                opt_D.zero_grad()
                d_real = self.D(real_x, real_c)
                loss_real = bce(d_real, real_labels)

                z = self._sample_noise(bsz)
                fake_x = self.G(z, real_c).detach()
                d_fake = self.D(fake_x, real_c)
                loss_fake = bce(d_fake, fake_labels_t)

                seod_val = self.seod_penalty.compute_batch(real_y, d_real.squeeze(), real_z)
                loss_D = loss_real + loss_fake + self.seod_lambda * seod_val
                loss_D.backward()
                opt_D.step()

                opt_G.zero_grad()
                z = self._sample_noise(bsz)
                fake_c = self._one_hot(
                    torch.randint(0, self.n_classes, (bsz,), device=self.device)
                )
                gen_x = self.G(z, fake_c)
                d_gen = self.D(gen_x, fake_c)
                loss_G = bce(d_gen, real_labels)
                loss_G.backward()
                opt_G.step()

                epoch_d_loss.append(float(loss_D.item()))
                epoch_g_loss.append(float(loss_G.item()))
                epoch_seod.append(float(seod_val.item()))

            mean_d = float(np.mean(epoch_d_loss))
            mean_g = float(np.mean(epoch_g_loss))
            mean_seod = float(np.mean(epoch_seod))

            eps = privacy_engine.get_epsilon(self.delta)
            self.privacy_accountant.update(eps)

            self.state.epoch = epoch
            self.state.g_losses.append(mean_g)
            self.state.d_losses.append(mean_d)
            self.state.seod_values.append(mean_seod)
            self.state.privacy_epsilon = eps

            if self.privacy_accountant.budget_exhausted:
                logger.warning("Privacy budget ε=%.3f exhausted at epoch %d. Halting.", eps, epoch)
                break

            if self._check_early_stop(self.state.d_losses) and mean_seod <= self.seod_target:
                logger.info("Early stopping at epoch %d: D_loss std<%.4f, sEOD=%.4f",
                            epoch, self.early_stop_tolerance, mean_seod)
                self.state.converged = True
                break

            if epoch % 50 == 0:
                logger.info("Epoch %d | G=%.4f | D=%.4f | sEOD=%.4f | ε=%.3f",
                            epoch, mean_g, mean_d, mean_seod, eps)

        return self.state

    def generate(
        self,
        n_samples: int,
        pca_loadings: np.ndarray,
        epoch: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        if self.G is None:
            raise RuntimeError("Model has not been trained.")
        self.G.eval()
        per_class = n_samples // self.n_classes
        all_samples, all_labels, provenance = [], [], []

        epoch_tag = epoch if epoch is not None else self.state.epoch

        with torch.no_grad():
            for cls_idx in range(self.n_classes):
                z = self._sample_noise(per_class)
                c = self._one_hot(
                    torch.full((per_class,), cls_idx, dtype=torch.long, device=self.device)
                )
                x_gen = self.G(z, c).cpu().numpy()
                all_samples.append(x_gen)
                all_labels.extend([cls_idx] * per_class)

                for i in range(per_class):
                    pca_weights = pca_loadings.copy()
                    loading_hash = hashlib.sha256(
                        pca_weights.tobytes()
                    ).hexdigest()[:8]
                    sample_id = f"syn_{cls_idx}_{epoch_tag}_{i:06d}"
                    provenance.append({
                        "sample_id": sample_id,
                        "class": cls_idx,
                        "epoch": epoch_tag,
                        "pca_loading_hash": loading_hash,
                        "epsilon": self.state.privacy_epsilon,
                        "delta": self.delta,
                    })

        return (
            np.vstack(all_samples),
            np.array(all_labels),
            provenance,
        )
