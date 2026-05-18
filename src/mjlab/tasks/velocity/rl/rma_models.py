"""RMA model building blocks for teacher-student pipelines.

These modules are lightweight helpers that can be reused when integrating a
custom distillation runner.
"""

from __future__ import annotations

import torch
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict
from torch import nn
from typing_extensions import cast

_ACTION_OUTPUT_CLIP = 5.0


class TeacherEncoderMLP(nn.Module):
  """Encode privileged observations into a compact latent."""

  def __init__(
    self,
    privileged_obs_dim: int,
    latent_dim: int = 32,
    hidden_dims: tuple[int, ...] = (256, 128),
  ) -> None:
    super().__init__()
    dims = (privileged_obs_dim, *hidden_dims, latent_dim)
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:], strict=False):
      layers.append(nn.Linear(in_dim, out_dim))
      if out_dim != latent_dim:
        layers.append(nn.ELU())
    self.net = nn.Sequential(*layers)

  def forward(self, privileged_obs: torch.Tensor) -> torch.Tensor:
    return self.net(privileged_obs)


class StudentLatentAdapter(nn.Module):
  """Map actor observations to teacher latent space."""

  def __init__(
    self,
    actor_obs_dim: int,
    latent_dim: int = 32,
    hidden_dims: tuple[int, ...] = (256, 128),
  ) -> None:
    super().__init__()
    dims = (actor_obs_dim, *hidden_dims, latent_dim)
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:], strict=False):
      layers.append(nn.Linear(in_dim, out_dim))
      if out_dim != latent_dim:
        layers.append(nn.ELU())
    self.net = nn.Sequential(*layers)

  def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
    return self.net(actor_obs)


class RmaTeacherActorModel(nn.Module):
  """Actor model that appends a privileged teacher latent to actor observations.

  RSL-RL still sees this as a normal actor: it receives the full observation
  dict, samples actions, exposes distribution helpers, and owns all trainable
  parameters. Internally, the model encodes the configured privileged
  observation group and feeds ``[actor_obs, privileged_latent]`` to an MLP.
  """

  is_recurrent: bool = False

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    rma_latent_dim: int = 32,
    rma_teacher_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    rma_privileged_obs_group: str = "privileged",
  ) -> None:
    super().__init__()

    if rma_privileged_obs_group not in obs:
      raise ValueError(
        f"RMA privileged observation group '{rma_privileged_obs_group}' not found. "
        f"Available groups: {list(obs.keys())}"
      )

    self.actor_obs_groups = list(obs_groups[obs_set])
    self.privileged_obs_group = rma_privileged_obs_group
    self.rma_latent_dim = rma_latent_dim

    actor_obs_dim = sum(obs[group].shape[-1] for group in self.actor_obs_groups)
    privileged_obs_dim = obs[rma_privileged_obs_group].shape[-1]

    self.teacher_encoder = TeacherEncoderMLP(
      privileged_obs_dim=privileged_obs_dim,
      latent_dim=rma_latent_dim,
      hidden_dims=tuple(rma_teacher_hidden_dims),
    )

    fake_obs = TensorDict(
      {
        "rma_actor": torch.zeros(
          *obs[self.actor_obs_groups[0]].shape[:-1],
          actor_obs_dim + rma_latent_dim,
          device=obs.device,
        )
      },
      batch_size=obs.batch_size,
      device=obs.device,
    )
    self.model = MLPModel(
      fake_obs,
      {"actor": ["rma_actor"]},
      "actor",
      output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

  def _combined_actor_obs(self, obs: TensorDict) -> torch.Tensor:
    actor_terms = [cast(torch.Tensor, obs[group]) for group in self.actor_obs_groups]
    actor_obs = torch.cat(actor_terms, dim=-1)
    privileged_obs = cast(torch.Tensor, obs[self.privileged_obs_group])
    latent = self.teacher_encoder(privileged_obs)
    combined = torch.cat((actor_obs, latent), dim=-1)
    return torch.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)

  def _as_model_obs(self, obs: TensorDict) -> TensorDict:
    combined_obs = self._combined_actor_obs(obs)
    return TensorDict(
      {"rma_actor": combined_obs},
      batch_size=combined_obs.shape[:-1],
      device=combined_obs.device,
    )

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    self._sanitize_distribution_params()
    model_obs = self._as_model_obs(obs)
    latent = self.model.get_latent(model_obs, masks, hidden_state)
    mlp_output = self.model.mlp(latent)
    mlp_output = self._sanitize_action_output(mlp_output)

    distribution = self.model.distribution
    if distribution is None:
      return mlp_output
    if stochastic_output:
      distribution.update(mlp_output)
      output = distribution.sample()
    else:
      output = distribution.deterministic_output(mlp_output)
    return self._sanitize_action_output(output)

  @staticmethod
  def _sanitize_action_output(output: torch.Tensor) -> torch.Tensor:
    output = torch.nan_to_num(
      output, nan=0.0, posinf=_ACTION_OUTPUT_CLIP, neginf=-_ACTION_OUTPUT_CLIP
    )
    return torch.clamp(output, -_ACTION_OUTPUT_CLIP, _ACTION_OUTPUT_CLIP)

  def _sanitize_distribution_params(self) -> None:
    distribution = getattr(self.model, "distribution", None)
    if distribution is None:
      return

    with torch.no_grad():
      std_param = getattr(distribution, "std_param", None)
      if isinstance(std_param, torch.Tensor):
        std_param.nan_to_num_(nan=1.0, posinf=1.0, neginf=1.0)
        std_range = getattr(distribution, "std_range", (1e-6, 1e6))
        std_param.clamp_(float(std_range[0]), float(std_range[1]))

      log_std_param = getattr(distribution, "log_std_param", None)
      if isinstance(log_std_param, torch.Tensor):
        log_std_param.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        log_std_range = getattr(distribution, "log_std_range", (-20.0, 20.0))
        log_std_param.clamp_(float(log_std_range[0]), float(log_std_range[1]))

  def update_normalization(self, obs: TensorDict) -> None:
    self.model.update_normalization(self._as_model_obs(obs))

  def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
    self.model.reset(dones, hidden_state)

  def get_hidden_state(self):
    return self.model.get_hidden_state()

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    self.model.detach_hidden_state(dones)

  @property
  def output_mean(self) -> torch.Tensor:
    return self.model.output_mean

  @property
  def output_std(self) -> torch.Tensor:
    return self.model.output_std

  @property
  def output_entropy(self) -> torch.Tensor:
    return self.model.output_entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    return self.model.output_distribution_params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    return self.model.get_output_log_prob(outputs)

  def get_kl_divergence(
    self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
  ) -> torch.Tensor:
    return self.model.get_kl_divergence(old_params, new_params)

  def as_jit(self) -> nn.Module:
    return self.model.as_jit()

  def as_onnx(self, verbose: bool) -> nn.Module:
    return self.model.as_onnx(verbose)
