from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> dict[str, torch.Tensor]:
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to
  # simpler terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  # Compute per-terrain-type mean levels.
  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
  }

  # In curriculum mode num_cols == num_terrains (one column per type),
  # so the column index directly maps to the sub-terrain name.
  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  num_cols = terrain_origins.shape[1]
  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_terrain_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask])

  return result


class adaptive_terrain_particles:
  """Particle-filter terrain curriculum for fixed generated terrain grids.

  The paper-style particle is represented by a discrete generated terrain patch:
  ``(terrain_type, terrain_level)``. Traversability is estimated from the previous
  episode's projected velocity along the commanded xy direction. New terrain
  assignments are sampled from particles whose traversability lies near the target
  interval, then optionally perturbed by a local random walk in difficulty.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise ValueError("adaptive_terrain_particles requires generated terrain.")
    terrain_generator = terrain.cfg.terrain_generator
    if terrain_generator is None:
      raise ValueError("adaptive_terrain_particles requires a terrain generator.")

    self.device = env.device
    self.num_rows, self.num_cols = terrain.terrain_origins.shape[:2]
    self.terrain_names = list(terrain_generator.sub_terrains.keys())
    level_prior = torch.linspace(
      0.85,
      0.35,
      self.num_rows,
      device=self.device,
    ).unsqueeze(1)
    self.traversability = level_prior.expand(self.num_rows, self.num_cols).clone()
    self.visit_counts = torch.zeros((self.num_rows, self.num_cols), device=self.device)
    self.success_counts = torch.zeros(
      (self.num_rows, self.num_cols), device=self.device
    )

    params = cfg.params
    self.traversability_min = float(params.get("traversability_min", 0.5))
    self.traversability_max = float(params.get("traversability_max", 0.9))
    self.speed_threshold = float(params.get("speed_threshold", 0.2))
    self.command_threshold = float(params.get("command_threshold", 0.05))
    self.transition_prob = float(params.get("transition_prob", 0.8))
    self.replay_prob = float(params.get("replay_prob", 0.05))
    self.ema_alpha = float(params.get("ema_alpha", 0.05))
    self.weight_sigma = float(params.get("weight_sigma", 0.2))
    self.tracking_error_std = float(params.get("tracking_error_std", 0.8))
    self.min_good_particle_frac = float(params.get("min_good_particle_frac", 0.05))
    self.min_sample_level = int(params.get("min_sample_level", 0))
    self.max_sample_level = int(params.get("max_sample_level", self.num_rows - 1))
    self.max_sample_level = min(self.max_sample_level, self.num_rows - 1)
    self.min_sample_level = max(0, min(self.min_sample_level, self.max_sample_level))

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
    **_,
  ) -> dict[str, torch.Tensor]:
    if isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    if env_ids.numel() == 0:
      return self._log_state(env)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    old_levels = terrain.terrain_levels[env_ids].clone()
    old_types = terrain.terrain_types[env_ids].clone()
    valid = self._update_traversability(
      env, asset, command, command_name, env_ids, old_levels, old_types
    )

    new_levels, new_types = self._sample_particles(int(env_ids.numel()))
    terrain.terrain_levels[env_ids] = new_levels
    terrain.terrain_types[env_ids] = new_types
    terrain.env_origins[env_ids] = terrain.terrain_origins[new_levels, new_types]

    state = self._log_state(env)
    state["valid_episodes"] = (
      valid.float().mean() if valid.numel() > 0 else torch.tensor(0.0)
    )
    state["sampled_level_mean"] = new_levels.float().mean()
    state["sampled_level_max"] = new_levels.float().max()
    return state

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    del env_ids

  def _update_traversability(
    self,
    env: ManagerBasedRlEnv,
    asset: Entity,
    command: torch.Tensor,
    command_name: str,
    env_ids: torch.Tensor,
    old_levels: torch.Tensor,
    old_types: torch.Tensor,
  ) -> torch.Tensor:
    elapsed = env.episode_length_buf[env_ids].float() * env.step_dt
    cmd_xy = command[env_ids, :2]
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    valid = (elapsed > 0.0) & (cmd_norm > self.command_threshold)
    if not valid.any():
      return valid

    command_term = env.command_manager.get_term(command_name)
    tracking_error = None
    if command_term is not None:
      tracking_error = command_term.metrics.get("error_vel_xy")

    if tracking_error is not None and command_term is not None:
      error = tracking_error[env_ids[valid]]
      max_command_time = float(command_term.cfg.resampling_time_range[1])
      mean_error = error * max_command_time / elapsed[valid].clamp(min=env.step_dt)
      sample = torch.exp(-torch.square(mean_error / self.tracking_error_std))
    else:
      direction = cmd_xy[valid] / cmd_norm[valid].unsqueeze(1)
      displacement = (
        asset.data.root_link_pos_w[env_ids[valid], :2]
        - env.scene.env_origins[env_ids[valid], :2]
      )
      projected_speed = torch.sum(displacement * direction, dim=1) / elapsed[valid]
      sample = (projected_speed > self.speed_threshold).float()

    levels = old_levels[valid].long()
    types = old_types[valid].long()
    flat_indices = levels * self.num_cols + types

    flat_visit = self.visit_counts.flatten()
    flat_success = self.success_counts.flatten()
    flat_traversability = self.traversability.flatten()
    flat_visit.index_add_(0, flat_indices, torch.ones_like(sample))
    flat_success.index_add_(0, flat_indices, sample)

    previous = flat_traversability[flat_indices]
    updated = (1.0 - self.ema_alpha) * previous + self.ema_alpha * sample
    flat_traversability[flat_indices] = updated
    return valid

  def _sample_particles(self, num_envs: int) -> tuple[torch.Tensor, torch.Tensor]:
    weights = self._particle_weights().flatten()
    if torch.sum(weights) <= 0.0:
      weights = torch.ones_like(weights)
    weights = weights / torch.sum(weights)

    uniform_count = int(round(num_envs * self.replay_prob))
    adaptive_count = num_envs - uniform_count
    adaptive = torch.multinomial(weights, adaptive_count, replacement=True)
    if uniform_count > 0:
      replay = torch.randint(
        0, self.num_rows * self.num_cols, (uniform_count,), device=self.device
      )
      selected = torch.cat((adaptive, replay), dim=0)
    else:
      selected = adaptive

    levels = torch.div(selected, self.num_cols, rounding_mode="floor").long()
    types = torch.remainder(selected, self.num_cols).long()
    levels = self._transition_levels(levels, types)
    return levels, types

  def _particle_weights(self) -> torch.Tensor:
    in_band = (self.traversability >= self.traversability_min) & (
      self.traversability <= self.traversability_max
    )
    if in_band.float().mean() < self.min_good_particle_frac:
      levels = torch.arange(self.num_rows, device=self.device, dtype=torch.float32)
      level_bias = torch.exp(-0.75 * (levels - float(self.min_sample_level)).clamp(0))
      weights = level_bias.unsqueeze(1).expand(self.num_rows, self.num_cols).clone()
      level_mask = torch.zeros_like(weights)
      level_mask[self.min_sample_level : self.max_sample_level + 1, :] = 1.0
      return weights * level_mask

    center = 0.5 * (self.traversability_min + self.traversability_max)
    band_half_width = 0.5 * (self.traversability_max - self.traversability_min)
    distance = torch.clamp(
      torch.abs(self.traversability - center) - band_half_width, min=0.0
    )
    weights = torch.exp(-torch.square(distance / self.weight_sigma))

    level_mask = torch.zeros_like(weights)
    level_mask[self.min_sample_level : self.max_sample_level + 1, :] = 1.0
    return weights * level_mask

  def _transition_levels(
    self, levels: torch.Tensor, types: torch.Tensor
  ) -> torch.Tensor:
    transition = torch.rand(levels.shape, device=self.device) < self.transition_prob
    if not transition.any():
      return levels

    trav = self.traversability[levels, types]
    random_direction = torch.where(
      torch.rand(levels.shape, device=self.device) < 0.5,
      torch.full_like(levels, -1),
      torch.ones_like(levels),
    )
    directed = torch.where(
      trav > self.traversability_max,
      torch.ones_like(levels),
      torch.where(
        trav < self.traversability_min, torch.full_like(levels, -1), random_direction
      ),
    )
    new_levels = torch.where(transition, levels + directed, levels)
    return torch.clamp(new_levels, self.min_sample_level, self.max_sample_level)

  def _log_state(self, env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
    weights = self._particle_weights()
    prob = weights.flatten()
    if torch.sum(prob) > 0:
      prob = prob / torch.sum(prob)
      entropy = -torch.sum(prob * torch.log(torch.clamp(prob, min=1e-8)))
      entropy = entropy / math.log(float(prob.numel()))
    else:
      entropy = torch.tensor(0.0, device=env.device)

    in_band = (self.traversability >= self.traversability_min) & (
      self.traversability <= self.traversability_max
    )
    state: dict[str, torch.Tensor] = {
      "traversability_mean": torch.mean(self.traversability),
      "good_particle_frac": in_band.float().mean(),
      "weight_entropy": entropy,
      "visits": torch.sum(self.visit_counts),
    }

    for col, name in enumerate(self.terrain_names[: self.num_cols]):
      state[f"{name}/traversability"] = torch.mean(self.traversability[:, col])
    return state


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter >= stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }
