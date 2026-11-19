"""Baseline Koopman autoencoder and its sequence loss."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.utils import reencode_candidates
from src.model.linear_decoder import build_linear_decoder
from src.model.common import KoopmanCore, activation_from_name, build_mlp, state_space_mse


class KoopmanAutoencoder(KoopmanCore):
    """Encode observations, evolve a global linear latent state, and decode."""

    model_type = "global_koopman"

    def __init__(
        self,
        *,
        state_dim: int,
        latent_dim: int = 16,
        encoder_hidden_dims: Sequence[int] = (64, 64),
        activation: str = "silu",
        dropout: float = 0.0,
        operator_init_scale: float = 0.99,
        operator_init_noise: float = 0.01,
        # Current train.py reads this attribute and forwards it to rollout().
        # "latent" is the training rollout; "reencode" is an inference option.
        rollout_mode: str = "latent",
        reencode_every: int = 1,
    ) -> None:
        super().__init__()

        self._state_dim = int(state_dim)
        self._latent_dim = int(latent_dim)
        self.encoder_hidden_dims = tuple(int(v) for v in encoder_hidden_dims)
        self.activation_name = str(activation).lower()
        self.dropout = float(dropout)
        self.operator_init_scale = float(operator_init_scale)
        self.operator_init_noise = float(operator_init_noise)
        self.rollout_mode = str(rollout_mode).lower()
        self.reencode_candidates = reencode_candidates(reencode_every)
        self.reencode_every = self.reencode_candidates[0]

        if self._state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self._latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if self.dropout < 0:
            raise ValueError("dropout must be nonnegative")
        if self.rollout_mode not in {"latent", "reencode"}:
            raise ValueError(
                "rollout_mode must be 'latent' or 'reencode'"
            )

        if self.reencode_every < 1:
            raise ValueError("reencode_every must be at least 1")
        act = activation_from_name(self.activation_name)
        self.dictionary_dim = self._latent_dim

        self.encoder = build_mlp(
            self._state_dim,
            self.encoder_hidden_dims,
            self._latent_dim,
            activation=act,
            dropout=self.dropout,
        )
        self.decoder = build_linear_decoder(self._latent_dim, self._state_dim)

        # A distinct layer makes the E -> K -> D structure explicit and allows
        # hooks or a separate optimizer to target only the Koopman operator.
        operator_dim = self._latent_dim
        initial_K = self.operator_init_scale * torch.eye(operator_dim)
        initial_K += self.operator_init_noise * torch.randn_like(initial_K)
        self.koopman_operator = nn.Linear(
            operator_dim, operator_dim, bias=False
        )
        with torch.no_grad():
            self.koopman_operator.weight.copy_(initial_K)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(
        self,
        x_t: torch.Tensor,
        x_tp1: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        z_t = self.encode(x_t)
        x_hat_t = self.decode(z_t)
        z_hat_tp1 = self.apply_operator(z_t)
        x_hat_tp1 = self.decode(z_hat_tp1)

        out: dict[str, torch.Tensor] = {
            "x_t": x_t,
            "z_t": z_t,
            # Alias useful for generic latent-space diagnostics.
            "z_ambient_t": z_t,
            "x_hat_t": x_hat_t,
            "z_hat_tp1": z_hat_tp1,
            "x_hat_tp1": x_hat_tp1,
        }

        if x_tp1 is not None:
            z_tp1 = self.encode(x_tp1)
            out["x_tp1"] = x_tp1
            out["z_tp1"] = z_tp1
            out["z_ambient_tp1"] = z_tp1

        return out

    def rollout(
        self,
        x0: torch.Tensor,
        steps: int,
        *,
        include_initial: bool = False,
        rollout_mode: Optional[str] = None,
        reencode_every: Optional[int] = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        """
        Autonomous global-KAE rollout.

        Modes
        -----
        latent:
            z_0 = E(x_0), z_{t+1}=K z_t.  No re-encoding.
            This is the standard global Koopman-AE rollout.

        reencode:
            after every reencode_every-th prediction, set z=E(x) before the
            next K step.  reencode_every=1 re-encodes after every prediction.
        """
        if steps <= 0:
            raise ValueError("steps must be positive")

        mode = self.rollout_mode if rollout_mode is None else str(rollout_mode).lower()
        interval = self.reencode_every if reencode_every is None else int(reencode_every)
        if interval < 1:
            raise ValueError("reencode_every must be at least 1")
        if mode not in {"latent", "reencode"}:
            raise ValueError(
                f"Unsupported rollout_mode={mode!r}; expected 'latent' or 'reencode'"
            )

        z = self.encode(x0)
        x = x0

        xs: list[torch.Tensor] = []
        zs: list[torch.Tensor] = []

        if include_initial:
            xs.append(x)
            zs.append(z)

        for _step in range(int(steps)):
            z_pred = self.apply_operator(z)
            x_pred = self.decode(z_pred)

            xs.append(x_pred)
            zs.append(z_pred)

            should_reencode = (
                mode == "reencode"
                and (_step + 1) % interval == 0
                and (_step + 1) < int(steps)
            )
            z = self.encode(x_pred) if should_reencode else z_pred

        z_roll = torch.stack(zs, dim=1)
        return {
            "x_rollout": torch.stack(xs, dim=1),
            "z_rollout": z_roll,
            "z_ambient_rollout": z_roll,
        }


def koopman_sequence_loss(
    model: KoopmanAutoencoder,
    sequence: torch.Tensor,
    *,
    l_KAE: float = 1.0,
    prediction_steps: Optional[int] = None,
    linearity_steps: Optional[int] = None,
    state_mse_group_sizes: Optional[Sequence[int]] = None,
    rollout_mode: Optional[str] = None,
    **_: object,
) -> dict[str, torch.Tensor]:
    """Weight reconstruction, prediction, and latent linearity equally.

    Latent targets remain attached so the encoder and Koopman operator learn
    jointly. The rollout either stays latent or periodically reencodes states.
    """
    if sequence.ndim != 3 or sequence.shape[1] < 2:
        raise ValueError("sequence must have shape (B,T,state_dim) with T>=2")

    B, T, D = sequence.shape
    xflat = sequence.reshape(B * T, D)
    z_flat = model.encode(xflat)
    z_obs = z_flat.reshape(B, T, model.latent_dim)
    batch_K = model.K

    x0 = sequence[:, 0]
    z0 = z_obs[:, 0]
    l_recon = state_space_mse(model.decode(z0), x0, state_mse_group_sizes)

    max_h = T - 1
    sp = max_h if prediction_steps is None else min(int(prediction_steps), max_h)
    sl = max_h if linearity_steps is None else min(int(linearity_steps), max_h)
    if sp < 1 or sl < 1:
        raise ValueError("prediction_steps and linearity_steps must be >=1")

    mode = model.rollout_mode if rollout_mode is None else str(rollout_mode).lower()
    if mode not in {"latent", "reencode"}:
        raise ValueError(f"Unsupported rollout_mode={mode!r}")
    interval = int(model.reencode_every)

    hmax = max(sl, sp)
    latent_steps = []
    linearity_targets = []
    projected_decodes: dict[int, torch.Tensor] = {}
    z = z0
    for step in range(1, hmax + 1):
        z_pred_step = model.apply_operator(z, batch_K)
        latent_steps.append(z_pred_step)
        linearity_targets.append(z_obs[:, step])
        should_reencode = (
            mode == "reencode"
            and step % interval == 0
            and step < hmax
        )
        if should_reencode:
            x_projected = model.decode(z_pred_step)
            projected_decodes[step - 1] = x_projected
            z = model.encode(x_projected)
        else:
            z = z_pred_step
    z_pred = torch.stack(latent_steps, dim=1)

    l_lin = F.mse_loss(
        z_pred[:, :sl], torch.stack(linearity_targets[:sl], dim=1)
    )
    missing = [h for h in range(sp) if h not in projected_decodes]
    decoded_missing = (
        model.decode(
            z_pred[:, missing].reshape(B * len(missing), model.latent_dim),
        ).reshape(B, len(missing), D)
        if missing else None
    )
    missing_positions = {h: i for i, h in enumerate(missing)}
    decoded = torch.stack(
        [
            projected_decodes[h]
            if h in projected_decodes
            else decoded_missing[:, missing_positions[h]]
            for h in range(sp)
        ],
        dim=1,
    )
    l_pred = state_space_mse(decoded, sequence[:, 1 : sp + 1], state_mse_group_sizes)

    total = float(l_KAE) * (l_recon + l_pred + l_lin)
    terms = {
        "loss": total,
        "reconstruction": l_recon,
        "prediction": l_pred,
        "linearity": l_lin,
    }
    return terms
