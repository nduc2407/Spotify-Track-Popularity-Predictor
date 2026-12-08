"""Multimodal Neural Architecture (Section 6.2).

Architecture:
  Tabular (Blocks A-D) -> MLP Encoder ----┐
  Lyrics  (Block E)    -> Linear + Norm --┼-> Fusion (Concat or Gated Attention) -> MLP Head -> Popularity
  Audio   (Block F)    -> Linear + Norm --┘

Includes Modality Dropout during training so the network degrades gracefully when lyrics or
30s preview audio are missing at inference time.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class GatedModalityFusion(nn.Module):
    """Attention-gated fusion weighting each active modality representation dynamically."""

    def __init__(self, n_modalities: int, proj_dim: int) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(n_modalities * proj_dim + n_modalities, n_modalities * 16),
            nn.GELU(),
            nn.Linear(n_modalities * 16, n_modalities),
        )
        self.out_dim = n_modalities * proj_dim + proj_dim

    def forward(
        self, embeddings: list[torch.Tensor], presence_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse modality embeddings [B, D] using presence_mask [B, M]."""
        stacked = torch.stack(embeddings, dim=1)  # [B, M, D]
        flat = stacked.reshape(stacked.size(0), -1)  # [B, M*D]
        logits = self.gate_net(torch.cat([flat, presence_mask], dim=-1))  # [B, M]
        # Mask out absent/dropped modalities prior to softmax
        masked_logits = logits.masked_fill(presence_mask <= 0.0, -1e9)
        weights = torch.softmax(masked_logits, dim=-1)  # [B, M]
        # Safety if all modalities were masked simultaneously (prevented during modality dropout)
        weights = torch.nan_to_num(weights, nan=1.0 / len(embeddings))

        attended = torch.sum(stacked * weights.unsqueeze(-1), dim=1)  # [B, D]
        gated_concat = (stacked * weights.unsqueeze(-1)).reshape(stacked.size(0), -1)  # [B, M*D]
        return torch.cat([gated_concat, attended], dim=-1), weights


class MultimodalFusionNet(nn.Module):
    """Three-branch multimodal network for Tabular (A-D), Lyrics (E), and Audio Signal (F)."""

    def __init__(
        self,
        tabular_dim: int,
        lyrics_dim: int = 0,
        audio_dim: int = 0,
        tabular_hidden_dims: list[int] | None = None,
        projection_dim: int = 64,
        fusion_type: str = "gated_attention",
        modality_dropout_prob: float = 0.2,
        head_hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.tabular_dim = tabular_dim
        self.lyrics_dim = lyrics_dim
        self.audio_dim = audio_dim
        self.projection_dim = projection_dim
        self.fusion_type = fusion_type
        self.modality_dropout_prob = modality_dropout_prob

        self.active_names: list[str] = []
        self.encoders = nn.ModuleDict()

        if tabular_dim > 0:
            self.active_names.append("tabular")
            hidden = tabular_hidden_dims or [128, 64]
            layers: list[nn.Module] = []
            prev = tabular_dim
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)])
                prev = h
            layers.append(nn.Linear(prev, projection_dim))
            layers.append(nn.LayerNorm(projection_dim))
            self.encoders["tabular"] = nn.Sequential(*layers)

        if lyrics_dim > 0:
            self.active_names.append("lyrics")
            self.encoders["lyrics"] = nn.Sequential(
                nn.Linear(lyrics_dim, projection_dim),
                nn.LayerNorm(projection_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if audio_dim > 0:
            self.active_names.append("audio")
            self.encoders["audio"] = nn.Sequential(
                nn.Linear(audio_dim, projection_dim),
                nn.LayerNorm(projection_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if not self.active_names:
            raise ValueError("MultimodalFusionNet requires at least one non-empty modality.")

        n_mod = len(self.active_names)
        if fusion_type == "gated_attention" and n_mod > 1:
            self.fusion: GatedModalityFusion | None = GatedModalityFusion(n_mod, projection_dim)
            fused_dim = self.fusion.out_dim
        else:
            self.fusion = None
            fused_dim = n_mod * projection_dim

        self.head = nn.Sequential(
            nn.Linear(fused_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    def _apply_modality_dropout(self, presence: torch.Tensor) -> torch.Tensor:
        """Randomly drop modalities during training while always keeping >= 1 modality active per sample."""
        if not self.training or self.modality_dropout_prob <= 0.0 or presence.size(1) <= 1:
            return presence
        keep_draw = (torch.rand_like(presence) >= self.modality_dropout_prob).float()
        dropped = presence * keep_draw
        # Guarantee at least one originally present modality survives per row
        none_left = dropped.sum(dim=1, keepdim=True) == 0
        return torch.where(none_left, presence, dropped)

    def forward(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = next(iter(inputs.values())).size(0)
        device = next(self.parameters()).device

        projected: list[torch.Tensor] = []
        presence_cols: list[torch.Tensor] = []

        for name in self.active_names:
            x = inputs[name].to(device)
            # Detect naturally missing modality rows (all zeros)
            is_present = (x.abs().sum(dim=-1) > 1e-8).float()
            # Tabular is always treated as structurally present if configured
            if name == "tabular":
                is_present = torch.ones(batch_size, device=device)
            emb = self.encoders[name](x)
            projected.append(emb)
            presence_cols.append(is_present)

        presence_mask = torch.stack(presence_cols, dim=1)  # [B, M]
        effective_mask = self._apply_modality_dropout(presence_mask)

        masked_projected = [
            emb * effective_mask[:, idx : idx + 1] for idx, emb in enumerate(projected)
        ]

        if self.fusion is not None:
            fused, gates = self.fusion(masked_projected, effective_mask)
        else:
            fused = torch.cat(masked_projected, dim=-1)
            gates = effective_mask / torch.clamp(effective_mask.sum(dim=-1, keepdim=True), min=1.0)

        out = self.head(fused).squeeze(-1)
        return out, gates


class MultimodalPopularityPredictor:
    """Scikit-style trainer wrapping MultimodalFusionNet with AdamW, Huber/MSE, and early stopping."""

    def __init__(
        self,
        tabular_hidden_dims: list[int] | None = None,
        projection_dim: int = 64,
        fusion_type: str = "gated_attention",
        modality_dropout_prob: float = 0.2,
        head_hidden_dim: int = 64,
        dropout: float = 0.2,
        loss_name: str = "huber",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        epochs: int = 35,
        patience: int = 6,
        seed: int = 42,
    ) -> None:
        self.tabular_hidden_dims = tabular_hidden_dims or [128, 64]
        self.projection_dim = projection_dim
        self.fusion_type = fusion_type
        self.modality_dropout_prob = modality_dropout_prob
        self.head_hidden_dim = head_hidden_dim
        self.dropout = dropout
        self.loss_name = loss_name
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.net_: MultimodalFusionNet | None = None
        self.history_: list[dict[str, float]] = []

    def freeze_non_tabular_encoders(self, freeze: bool = True) -> None:
        """Stage 1 / Stage 2 fine-tuning hook for pretrained lyrics/audio projection layers."""
        if self.net_ is None:
            return
        for mod_name in ("lyrics", "audio"):
            if mod_name in self.net_.encoders:
                for param in self.net_.encoders[mod_name].parameters():
                    param.requires_grad = not freeze

    def fit(
        self,
        train_modalities: dict[str, np.ndarray],
        y_train: np.ndarray,
        val_modalities: dict[str, np.ndarray] | None = None,
        y_val: np.ndarray | None = None,
    ) -> MultimodalPopularityPredictor:
        torch.manual_seed(self.seed)
        tab = np.nan_to_num(train_modalities.get("tabular", np.zeros((len(y_train), 0))), nan=0.0)
        lyr = np.nan_to_num(train_modalities.get("lyrics", np.zeros((len(y_train), 0))), nan=0.0)
        aud = np.nan_to_num(train_modalities.get("audio", np.zeros((len(y_train), 0))), nan=0.0)

        self.net_ = MultimodalFusionNet(
            tabular_dim=tab.shape[1],
            lyrics_dim=lyr.shape[1],
            audio_dim=aud.shape[1],
            tabular_hidden_dims=self.tabular_hidden_dims,
            projection_dim=self.projection_dim,
            fusion_type=self.fusion_type,
            modality_dropout_prob=self.modality_dropout_prob,
            head_hidden_dim=self.head_hidden_dim,
            dropout=self.dropout,
        )

        criterion: nn.Module = (
            nn.HuberLoss(delta=10.0) if self.loss_name == "huber" else nn.MSELoss()
        )
        optimizer = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        ds = TensorDataset(
            torch.as_tensor(tab, dtype=torch.float32),
            torch.as_tensor(lyr, dtype=torch.float32),
            torch.as_tensor(aud, dtype=torch.float32),
            torch.as_tensor(y_train, dtype=torch.float32),
        )
        loader = DataLoader(
            ds, batch_size=min(self.batch_size, max(1, len(y_train))), shuffle=True
        )

        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        stale_epochs = 0
        self.history_ = []

        for epoch in range(self.epochs):
            self.net_.train()
            train_loss_sum = 0.0
            n_seen = 0
            for b_tab, b_lyr, b_aud, b_y in loader:
                optimizer.zero_grad()
                batch_in: dict[str, torch.Tensor] = {}
                if tab.shape[1] > 0:
                    batch_in["tabular"] = b_tab
                if lyr.shape[1] > 0:
                    batch_in["lyrics"] = b_lyr
                if aud.shape[1] > 0:
                    batch_in["audio"] = b_aud
                preds, _ = self.net_(batch_in)
                loss = criterion(preds, b_y)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(b_y)
                n_seen += len(b_y)

            epoch_train_loss = train_loss_sum / max(n_seen, 1)
            record = {"epoch": float(epoch), "train_loss": epoch_train_loss}

            if val_modalities is not None and y_val is not None and len(y_val) > 0:
                val_preds = self.predict(val_modalities)
                val_loss = float(np.mean((val_preds - y_val) ** 2))
                record["val_mse"] = val_loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.net_.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        self.history_.append(record)
                        break

            self.history_.append(record)

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict_with_gates(
        self, modalities: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return clipped popularity predictions [N] and modality attention weights [N, M]."""
        if self.net_ is None:
            raise RuntimeError("MultimodalPopularityPredictor must be fitted first.")
        self.net_.eval()
        n = len(next(iter(modalities.values())))
        inputs: dict[str, torch.Tensor] = {}
        for name in self.net_.active_names:
            arr = np.nan_to_num(modalities.get(name, np.zeros((n, 0))), nan=0.0)
            inputs[name] = torch.as_tensor(arr, dtype=torch.float32)

        with torch.no_grad():
            preds, gates = self.net_(inputs)
        clipped = np.clip(preds.cpu().numpy(), 0.0, 100.0).astype(np.float32)
        return clipped, gates.cpu().numpy().astype(np.float32)

    def predict(self, modalities: dict[str, np.ndarray]) -> np.ndarray:
        preds, _ = self.predict_with_gates(modalities)
        return preds
