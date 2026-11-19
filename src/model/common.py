"""Shared network builders, state loss, and Koopman operator interface."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def activation_from_name(name: str) -> type[nn.Module]:
    table: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
        "elu": nn.ELU,
    }
    key = str(name).lower()
    if key not in table:
        raise ValueError(f"Unsupported activation: {name}")
    return table[key]


def build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    *,
    activation: type[nn.Module] = nn.SiLU,
    dropout: float = 0.0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(in_dim)
    for h in hidden_dims:
        h = int(h)
        if h <= 0:
            raise ValueError("hidden layer widths must be positive")
        layers.extend((nn.Linear(prev, h), activation()))
        if dropout > 0:
            layers.append(nn.Dropout(float(dropout)))
        prev = h
    layers.append(nn.Linear(prev, int(out_dim)))
    return nn.Sequential(*layers)


def state_space_mse(prediction, target, group_sizes=None):
    """Average group MSEs equally, independent of each group's channel count."""
    if group_sizes is None:
        return F.mse_loss(prediction, target)
    if (not group_sizes or any(type(size) is not int or size < 1 for size in group_sizes)
            or sum(group_sizes) != target.shape[-1]):
        raise ValueError("state_mse_group_sizes must be positive integers summing to the state dimension")
    predictions = prediction.split(group_sizes, dim=-1)
    targets = target.split(group_sizes, dim=-1)
    return torch.stack([F.mse_loss(p, t) for p, t in zip(predictions, targets)]).mean()


class KoopmanCore(nn.Module):
    """Common decoder and operator interface for the two model classes."""

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def latent_dim(self) -> int:
        return self._latent_dim

    @property
    def K(self) -> torch.Tensor:
        """Koopman matrix compatibility alias for diagnostics and callers."""
        return self.koopman_operator.weight

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def apply_operator(self, z: torch.Tensor, K: Optional[torch.Tensor] = None,
                       effective_K: Optional[torch.Tensor] = None) -> torch.Tensor:
        operator = self.K if K is None else K
        return self.apply_batched_operator(z, operator if effective_K is None else effective_K)

    def ambient_dictionary(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return self.encoder(x)

    @staticmethod
    def apply_batched_operator(z, operator):
        return z @ operator.T if operator.ndim == 2 else torch.einsum("...ij,...j->...i", operator, z)
