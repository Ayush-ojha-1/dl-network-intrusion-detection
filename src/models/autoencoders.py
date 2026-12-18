"""Stage-1 PyTorch Autoencoder architectures and shared training loop."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_loss_fn(loss_name: str) -> nn.Module:
    if loss_name == "huber":
        return nn.HuberLoss(reduction="none")
    if loss_name == "mse":
        return nn.MSELoss(reduction="none")
    raise ValueError(f"Unsupported loss_name: {loss_name}")


class BaseTabularAE(nn.Module):
    """Base class providing uniform parameter counting and batched scoring."""

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def anomaly_score_tensor(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=1)

    @torch.no_grad()
    def predict_scores_and_latents(
        self, X: np.ndarray, batch_size: int = 2048, device: torch.device | str = "cpu"
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (anomaly_scores, latent_embeddings, latency_ms_per_1k_flows)."""
        self.eval()
        dev = torch.device(device)
        self.to(dev)

        scores_list: list[np.ndarray] = []
        latents_list: list[np.ndarray] = []
        start = time.perf_counter()

        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(dev)
            lat = self.encode(xb)
            sc = self.anomaly_score_tensor(xb)
            latents_list.append(lat.cpu().numpy())
            scores_list.append(sc.cpu().numpy())

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ms_per_1k = elapsed_ms / max(len(X) / 1000.0, 1e-9)
        return (
            np.concatenate(scores_list, axis=0).astype(np.float32),
            np.concatenate(latents_list, axis=0).astype(np.float32),
            float(ms_per_1k),
        )


class MLPAutoencoder(BaseTabularAE):
    """Standard MLP Autoencoder baseline (no denoising noise)."""

    def __init__(self, input_dim: int, latent_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.noise_std = 0.0
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x))


class DenoisingAutoencoder(MLPAutoencoder):
    """Deep Denoising Autoencoder (DAE) with Gaussian input corruption during training."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        dropout: float = 0.1,
        noise_std: float = 0.05,
    ):
        super().__init__(input_dim=input_dim, latent_dim=latent_dim, dropout=dropout)
        self.noise_std = noise_std


class VariationalAutoencoder(BaseTabularAE):
    """Tabular Variational Autoencoder (VAE) with probabilistic latent bottleneck."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        dropout: float = 0.1,
        beta: float = 0.1,
    ):
        super().__init__()
        self.beta = beta
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def encode_params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_params(x)
        return mu

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def forward_vae(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_params(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recon, _, _ = self.forward_vae(x)
        return recon

    def anomaly_score_tensor(self, x: torch.Tensor) -> torch.Tensor:
        recon, mu, logvar = self.forward_vae(x)
        recon_err = ((x - recon) ** 2).mean(dim=1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=1)
        return recon_err + self.beta * kl


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResidualAutoencoder(BaseTabularAE):
    """Residual MLP Autoencoder with skip connections for deeper feature extraction."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        noise_std: float = 0.05,
    ):
        super().__init__()
        self.noise_std = noise_std
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            _ResBlock(hidden_dim, dropout=dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            _ResBlock(hidden_dim, dropout=dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x))


def build_neural_model(name: str, input_dim: int, latent_dim: int = 16) -> BaseTabularAE:
    registry = {
        "mlp_ae": lambda: MLPAutoencoder(input_dim=input_dim, latent_dim=latent_dim),
        "dae": lambda: DenoisingAutoencoder(input_dim=input_dim, latent_dim=latent_dim, noise_std=0.05),
        "vae": lambda: VariationalAutoencoder(input_dim=input_dim, latent_dim=latent_dim, beta=0.1),
        "res_ae": lambda: ResidualAutoencoder(input_dim=input_dim, latent_dim=latent_dim, noise_std=0.05),
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Expected one of {list(registry)}")
    return registry[name]()


def train_autoencoder(
    model: BaseTabularAE,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    loss_name: str = "huber",
    patience: int = 5,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Train a Stage-1 autoencoder strictly on Benign data with early stopping."""
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(X_train) > batch_size,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val)),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    criterion = _build_loss_fn(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for (xb,) in train_loader:
            xb = xb.to(dev)
            noise_std = getattr(model, "noise_std", 0.0)
            xb_in = xb + noise_std * torch.randn_like(xb) if noise_std > 0 else xb

            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, VariationalAutoencoder):
                recon, mu, logvar = model.forward_vae(xb_in)
                recon_loss = criterion(recon, xb).mean()
                kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
                loss = recon_loss + model.beta * kl_loss
            else:
                recon = model(xb_in)
                loss = criterion(recon, xb).mean()

            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(xb)
            train_n += len(xb)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(dev)
                if isinstance(model, VariationalAutoencoder):
                    recon, mu, logvar = model.forward_vae(xb)
                    recon_loss = criterion(recon, xb).mean()
                    kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
                    vloss = recon_loss + model.beta * kl_loss
                else:
                    recon = model(xb)
                    vloss = criterion(recon, xb).mean()
                val_loss_sum += float(vloss.item()) * len(xb)
                val_n += len(xb)

        train_loss = train_loss_sum / max(train_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "train_time_sec": float(time.perf_counter() - start_time),
        "epochs_ran": len(history),
        "best_val_loss": float(best_val_loss),
        "parameters": int(model.count_parameters()),
        "history": history,
    }

