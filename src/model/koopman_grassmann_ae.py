"""State-conditioned Grassmann Koopman autoencoder and its sequence loss."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.utils import reencode_candidates
from src.model.linear_decoder import build_linear_decoder
from src.model.common import KoopmanCore, activation_from_name, build_mlp, state_space_mse


class GrassmannKoopmanAutoencoder(KoopmanCore):
    """Select a state-conditioned subspace of a learned ambient dictionary."""

    model_type = "grassmann_koopman"

    def __init__(
        self,
        *,
        state_dim: int,
        latent_dim: int = 16,
        grassmann_subspace_dim: int = 4,
        subspace_selector_network_hidden_dims: Optional[Sequence[int]] = None,
        subspace_selector_network_activation: Optional[str] = None,
        grassmann_parameterization: str = "householder",
        grassmann_num_reflections: Optional[int] = None,
        encoder_hidden_dims: Sequence[int] = (64, 64),
        activation: str = "silu",
        dropout: float = 0.0,
        operator_init_scale: float = 0.99,
        operator_init_noise: float = 0.01,
        # Current train.py reads this attribute and forwards it to rollout().
        # "latent" is the training rollout; "reencode" is an inference option.
        rollout_mode: str = "latent",
        reencode_every: int = 1,
        subspace_update_every: int = -1,
    ) -> None:
        super().__init__()

        if subspace_selector_network_hidden_dims is None:
            subspace_selector_network_hidden_dims = (32,)

        self._state_dim = int(state_dim)
        self._latent_dim = int(latent_dim)
        self.encoder_hidden_dims = tuple(int(v) for v in encoder_hidden_dims)
        self.activation_name = str(activation).lower()
        self.subspace_selector_network_activation_name = str(
            activation if subspace_selector_network_activation is None
            else subspace_selector_network_activation
        ).lower()
        self.dropout = float(dropout)
        self.operator_init_scale = float(operator_init_scale)
        self.operator_init_noise = float(operator_init_noise)
        self.rollout_mode = str(rollout_mode).lower()
        self.reencode_candidates = reencode_candidates(reencode_every)
        self.reencode_every = self.reencode_candidates[0]
        self.subspace_update_every = int(subspace_update_every)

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
        if self.subspace_update_every == 0 or self.subspace_update_every < -1:
            raise ValueError(
                "subspace_update_every must be -1 or a positive integer"
            )
        act = activation_from_name(self.activation_name)
        selector_act = activation_from_name(
            self.subspace_selector_network_activation_name
        )

        encoder_body, encoder_output_dim = self._configure_grassmann(
            latent_dim=self._latent_dim,
            encoder_hidden_dims=self.encoder_hidden_dims,
            grassmann_subspace_dim=grassmann_subspace_dim,
            subspace_selector_network_hidden_dims=(
                subspace_selector_network_hidden_dims
            ),
            grassmann_parameterization=grassmann_parameterization,
            grassmann_num_reflections=grassmann_num_reflections,
            activation_factory=selector_act,
            dropout=self.dropout,
        )

        self.encoder = build_mlp(
            self._state_dim,
            encoder_body,
            encoder_output_dim,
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

    def _configure_grassmann(
        self, *, latent_dim: int,
        encoder_hidden_dims: Sequence[int],
        grassmann_subspace_dim: int = 4,
        subspace_selector_network_hidden_dims: Sequence[int] = (32,),
        grassmann_parameterization: str = "householder",
        grassmann_num_reflections: Optional[int] = None,
        activation_factory=None, dropout: float = 0.0, **_: object,
    ):
        self.dictionary_dim = int(latent_dim)
        self.grassmann_rank = int(grassmann_subspace_dim)
        self.subspace_dim = self.grassmann_rank
        self.grassmann_parameterization = str(grassmann_parameterization).lower()
        self.grassmann_num_reflections = int(
            self.grassmann_rank if grassmann_num_reflections is None
            else grassmann_num_reflections
        )
        self.subspace_selector_network_hidden_dims = tuple(
            int(v) for v in subspace_selector_network_hidden_dims
        )
        if not 2 <= self.grassmann_rank < self.dictionary_dim:
            raise ValueError(
                "requires 2 <= grassmann_subspace_dim < latent_dim"
            )
        if self.grassmann_parameterization not in {"householder", "qr"}:
            raise ValueError(
                "grassmann_parameterization must be 'householder' or 'qr'"
            )
        if self.grassmann_num_reflections < 1:
            raise ValueError("grassmann_num_reflections must be positive")
        activation_factory = nn.SiLU if activation_factory is None else activation_factory
        layers = []
        width = self.state_dim
        for hidden in self.subspace_selector_network_hidden_dims:
            layers.extend((nn.Linear(width, hidden), activation_factory()))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            width = hidden
        output_width = (
            self.grassmann_num_reflections * (self.dictionary_dim - 1)
            if self.grassmann_parameterization == "householder"
            else self.dictionary_dim * self.grassmann_rank
        )
        output = nn.Linear(width, output_width)
        layers.append(output)
        self.subspace_net = nn.Sequential(*layers)
        with torch.no_grad():
            nn.init.normal_(output.weight, std=0.02)
            nn.init.normal_(output.bias, std=0.02)
        return tuple(int(v) for v in encoder_hidden_dims), int(latent_dim)

    def predict_subspace(self, x: torch.Tensor) -> torch.Tensor:
        if self.grassmann_parameterization == "householder":
            vectors = self.predict_reflection_vectors(x)
            return self.basis_from_context(vectors, dtype=x.dtype)
        shape = (*x.shape[:-1], self.dictionary_dim, self.grassmann_rank)
        raw = self.subspace_net(x).reshape(shape).float()
        q = torch.linalg.qr(raw, mode="reduced").Q
        if not torch.isfinite(q).all():
            raise FloatingPointError("Non-finite state-conditioned Grassmann QR basis")
        return q.to(dtype=x.dtype)

    def basis_from_context(
        self, context: torch.Tensor, *, dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Extract a basis from already-predicted vectors without rerunning G."""
        if self.grassmann_parameterization != "householder":
            return context if dtype is None else context.to(dtype)
        seed = torch.zeros(
            *context.shape[:-2], self.dictionary_dim, self.grassmann_rank,
            device=context.device, dtype=context.dtype,
        )
        diagonal = torch.arange(self.grassmann_rank, device=context.device)
        seed[..., diagonal, diagonal] = 1.0
        basis = self._apply_reflections(seed, context, forward=True)
        return basis if dtype is None else basis.to(dtype)

    def predict_reflection_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """Return nonzero Householder normals shaped [..., reflections, D]."""
        if self.grassmann_parameterization != "householder":
            raise RuntimeError("reflection vectors require Householder parameterization")
        raw = self.subspace_net(x).reshape(
            *x.shape[:-1], self.grassmann_num_reflections,
            self.dictionary_dim - 1,
        )
        fixed = torch.ones(*raw.shape[:-1], 1, device=raw.device, dtype=raw.dtype)
        return torch.cat((raw, fixed), dim=-1)

    @staticmethod
    def _apply_reflections(
        values: torch.Tensor, vectors: torch.Tensor, *, forward: bool,
        inverse_norms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply H1..Hs (forward) or Hs..H1 without materializing H."""
        result = values
        indices = range(vectors.shape[-2]) if forward else range(vectors.shape[-2]-1, -1, -1)
        for index in indices:
            vector = vectors[..., index, :]
            inverse_norm = (
                vector.square().sum(-1, keepdim=True)
                .clamp_min(1.0e-12).reciprocal()
                if inverse_norms is None else inverse_norms[..., index, :]
            )
            if result.shape[-1] == vector.shape[-1]:
                inner = (result * vector).sum(-1, keepdim=True)
                result = result - 2.0 * vector * inner * inverse_norm
            else:
                inner = torch.einsum("...d,...dr->...r", vector, result)
                result = result - (
                    2.0 * vector.unsqueeze(-1) * inner.unsqueeze(-2)
                    * inverse_norm.unsqueeze(-1)
                )
        return result

    def project_with_reflections(
        self, psi: torch.Tensor, vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Q M_r Q^T psi implicitly for row-oriented observations."""
        inverse_norms = vectors.square().sum(-1, keepdim=True).clamp_min(
            1.0e-12
        ).reciprocal()
        transformed = self._apply_reflections(
            psi, vectors, forward=False, inverse_norms=inverse_norms
        )
        masked = transformed.clone()
        masked[..., self.grassmann_rank:] = 0.0
        return self._apply_reflections(
            masked, vectors, forward=True, inverse_norms=inverse_norms
        ).to(psi.dtype)

    def project_at_state(self, x: torch.Tensor, psi: Optional[torch.Tensor] = None):
        psi = self.encoder(x) if psi is None else psi
        if self.grassmann_parameterization == "householder":
            vectors = self.predict_reflection_vectors(x)
            return self.project_with_reflections(psi, vectors), vectors, psi
        basis = self.predict_subspace(x)
        return self.project_with_basis(psi, basis), basis, psi

    @staticmethod
    def project_with_basis(psi: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Project one or more dictionary states with one window-fixed basis."""
        coordinates = torch.einsum("...dr,...d->...r", basis, psi)
        return torch.einsum("...dr,...r->...d", basis, coordinates)

    def encode_training_window(self, sequence):
        """Select one subspace at the window start and hold it for all targets."""
        batch, time, state_dim = sequence.shape
        psi = self.ambient_dictionary(sequence.reshape(-1, state_dim)).reshape(
            batch, time, self.dictionary_dim,
        )
        _, context, _ = self.project_at_state(sequence[:, 0], psi[:, 0])
        return self.project_dictionary(psi, basis=context[:, None]), context

    def _encode_representation(self, x: torch.Tensor) -> torch.Tensor:
        return self.project_at_state(x)[0]

    def project_dictionary(self, psi: torch.Tensor, basis=None, x: Optional[torch.Tensor] = None):
        if basis is None:
            if x is None:
                raise ValueError("state x is required to predict a state-conditioned subspace")
            return self.project_at_state(x, psi)[0]
        if (self.grassmann_parameterization == "householder"
                and basis.shape[-2:] == (
                    self.grassmann_num_reflections, self.dictionary_dim
                )):
            return self.project_with_reflections(psi, basis)
        coords = torch.einsum("...dr,...d->...r", basis, psi)
        return torch.einsum("...dr,...r->...d", basis, coords)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_representation(x)

    def forward(
        self,
        x_t: torch.Tensor,
        x_tp1: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        z_t, _, psi_t = self.project_at_state(x_t)
        z_hat_tp1 = self.apply_operator(z_t)
        out = {
            "x_t": x_t, "z_t": z_t, "z_ambient_t": psi_t,
            "x_hat_t": self.decode(z_t), "z_hat_tp1": z_hat_tp1,
            "x_hat_tp1": self.decode(z_hat_tp1),
        }
        if x_tp1 is not None:
            psi_tp1 = self.ambient_dictionary(x_tp1)
            z_tp1 = self.project_dictionary(psi_tp1, x=x_tp1)
            out.update(x_tp1=x_tp1, z_tp1=z_tp1, z_ambient_tp1=psi_tp1)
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
        Autonomous Grassmann KAE rollout.

        Modes
        -----
        latent:
            z_0 = E(x_0), z_{t+1}=K z_t.  No re-encoding.
            The initial state selects the Grassmann subspace.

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

        z0 = self.encode(x0)
        z_roll, x_roll = state_conditioned_rollout_recurrence(
            self, z0, int(steps), operator=self.K,
            rollout_mode=mode, reencode_every=interval,
            subspace_update_every=self.subspace_update_every,
        )
        if include_initial:
            z_roll = torch.cat((z0.unsqueeze(1), z_roll), dim=1)
            x_roll = torch.cat((x0.unsqueeze(1), x_roll), dim=1)
        return {
            "x_rollout": x_roll,
            "z_rollout": z_roll,
            "z_ambient_rollout": z_roll,
        }



def state_conditioned_rollout_recurrence(
    model, initial, steps, *, operator, rollout_mode,
    reencode_every, subspace_update_every=-1,
):
    """Shared predicted-state recurrence for training and autonomous rollout."""
    mode = str(rollout_mode).lower()
    if mode not in {"latent", "reencode"}:
        raise ValueError(
            f"Unsupported rollout_mode={mode!r}; expected 'latent' or 'reencode'"
        )
    interval = int(reencode_every)
    if interval < 1:
        raise ValueError("reencode_every must be at least 1")
    subspace_interval = int(subspace_update_every)
    if subspace_interval == 0 or subspace_interval < -1:
        raise ValueError(
            "subspace_update_every must be -1 or a positive integer"
        )
    horizon = int(steps)
    if horizon < 1:
        raise ValueError("steps must be positive")

    if mode == "latent" and subspace_interval == -1:
        predictions = []
        current = initial
        for _ in range(horizon):
            current = model.apply_operator(current, operator, effective_K=operator)
            predictions.append(current)
        predicted = torch.stack(predictions, dim=1)
        return predicted, model.decoder(predicted)

    current = initial
    predictions = []
    decoded = []
    for step in range(1, horizon + 1):
        predicted = model.apply_operator(
            current, operator, effective_K=operator
        )
        predicted_state = model.decoder(predicted)
        predictions.append(predicted)
        decoded.append(predicted_state)

        should_reencode = (
            mode == "reencode"
            and step % interval == 0
            and step < horizon
        )
        should_update_subspace = (
            subspace_interval > 0
            and step % subspace_interval == 0
            and step < horizon
        )
        if should_reencode:
            current = model.encode(predicted_state)
        elif should_update_subspace:
            current = model.project_dictionary(
                predicted, x=predicted_state,
            )
        else:
            current = predicted

    return torch.stack(predictions, dim=1), torch.stack(decoded, dim=1)

def grassmann_temporal_tv(projectors: torch.Tensor) -> torch.Tensor:
    """Mean adjacent chordal distance, averaged over time and trajectory rows."""
    if projectors.ndim != 4 or projectors.shape[-1] != projectors.shape[-2]:
        raise ValueError(
            "projectors must have shape [trajectory, time, dimension, dimension]"
        )
    if projectors.shape[1] < 2:
        return projectors.sum() * 0.0
    # Keeping trajectory and time as separate axes is essential: flattening
    # them before differencing would introduce false trial-boundary penalties.
    consecutive_differences = projectors[:, 1:] - projectors[:, :-1]
    return torch.linalg.matrix_norm(
        consecutive_differences, ord="fro"
    ).mean() / (2.0 ** 0.5)

def koopman_sequence_loss(model, sequence, *, l_KAE=1.0,
        prediction_steps=None,
        linearity_steps=None,
        temporal_consistency_weight=0.0,
        state_mse_group_sizes=None,
        rollout_mode=None, **_):
    if sequence.ndim != 3 or sequence.shape[1] < 2:
        raise ValueError("sequence must have shape [batch,time,state]")
    batch, time, state_dim = sequence.shape
    flat_x = sequence.reshape(-1, state_dim)
    observed, _ = model.encode_training_window(sequence)
    sp = min(time-1, time-1 if prediction_steps is None else int(prediction_steps))
    sl = min(time-1, time-1 if linearity_steps is None else int(linearity_steps))
    operator = model.K
    horizon = max(sp, sl)
    mode = model.rollout_mode if rollout_mode is None else str(rollout_mode).lower()
    initial = observed[:, 0]
    predicted, states = state_conditioned_rollout_recurrence(
        model, initial, horizon, operator=operator,
        rollout_mode=mode, reencode_every=model.reencode_every,
        subspace_update_every=model.subspace_update_every,
    )
    reconstruction = state_space_mse(model.decoder(initial), sequence[:, 0], state_mse_group_sizes)
    prediction = state_space_mse(states[:, :sp], sequence[:, 1:sp+1], state_mse_group_sizes)
    linearity = F.mse_loss(predicted[:, :sl], observed[:, 1:sl+1])
    zero = reconstruction.new_zeros(())
    # Ground-truth projector variation is a regularizer only: these projectors
    # never replace the initial projector or enter the latent prediction recurrence.
    if float(temporal_consistency_weight):
        truth_bases = model.predict_subspace(flat_x).reshape(
            batch, time, model.dictionary_dim, model.grassmann_rank,
        )
        truth_projectors = truth_bases @ truth_bases.transpose(-2, -1)
        temporal_consistency = grassmann_temporal_tv(truth_projectors)
    else:
        temporal_consistency = zero
    total = (
        float(l_KAE) * (reconstruction + prediction + linearity)
        + float(temporal_consistency_weight) * temporal_consistency
    )
    return {
        "loss": total,
        "reconstruction": reconstruction,
        "prediction": prediction,
        "linearity": linearity,
        "temporal_consistency": temporal_consistency,
    }
