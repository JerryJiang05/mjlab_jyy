from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor, RayCastSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _command_magnitude(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  return linear_norm + angular_norm


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking commanded base xy linear velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  lin_vel_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  return torch.exp(-lin_vel_error / std**2)


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking commanded yaw angular velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  ang_vel_error = torch.square(command[:, 2] - actual[:, 2])
  return torch.exp(-ang_vel_error / std**2)


def lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,#           
) -> torch.Tensor:
  """Penalize base linear velocity along z-axis."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize base angular velocity in roll/pitch axes."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def base_height_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize squared error between base height and target."""
  asset: Entity = env.scene[asset_cfg.name]
  if asset_cfg.body_ids:
    body_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :].squeeze(1)
    height = body_pos[:, 2]
  else:
    height = asset.data.root_link_pos_w[:, 2]
  return torch.square(height - target_height)


def base_height_above_terrain_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize squared base height error relative to scanned terrain height."""
  sensor: RayCastSensor = env.scene[sensor_name]
  data = sensor.data
  frame_z = data.frame_pos_w[:, :, 2:3]
  hit_z = data.hit_pos_w[..., 2].view(
    data.distances.shape[0], sensor.num_frames, sensor.num_rays_per_frame
  )
  heights = (frame_z - hit_z).view(data.distances.shape[0], -1)
  valid = data.distances >= 0
  heights = torch.where(valid, heights, torch.zeros_like(heights))
  counts = valid.float().sum(dim=1).clamp(min=1.0)
  height = heights.sum(dim=1) / counts
  return torch.square(height - target_height)


def joint_power(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize absolute joint mechanical power."""
  asset: Entity = env.scene[asset_cfg.name]
  # Use joint-space actuator generalized force so dimensions align with
  # ``joint_vel`` even when actuator count differs from joint count.
  torque = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.abs(torque * joint_vel), dim=1)


def joint_pos_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str | None = None,
  velocity_threshold: float = 0.5,
  command_threshold: float = 0.1,
  stand_still_scale: float = 5.0,
) -> torch.Tensor:
  """Penalize absolute joint deviation from defaults.

  When command magnitude is below ``command_threshold``, an additional
  ``stand_still_scale`` multiplier is applied if speed is also below
  ``velocity_threshold``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  current = asset.data.joint_pos[:, asset_cfg.joint_ids]
  target = default_joint_pos[:, asset_cfg.joint_ids]
  penalty = torch.sum(torch.abs(current - target), dim=1)

  if command_name is None:
    return penalty

  total_command = _command_magnitude(env, command_name)
  low_cmd = total_command < command_threshold
  very_low_cmd = total_command < velocity_threshold
  scale = torch.where(low_cmd & very_low_cmd, stand_still_scale, 1.0)
  return penalty * scale


class joint_mirror:
  """Penalize left-right asymmetry on configured mirrored joint pairs."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    mirror_joints: list[tuple[str, str, int]] = cfg.params["mirror_joints"]
    asset: Entity = env.scene[asset_cfg.name]

    lhs_ids: list[int] = []
    rhs_ids: list[int] = []
    signs: list[float] = []
    for lhs_name, rhs_name, sign in mirror_joints:
      lhs_id, _ = asset.find_joints(lhs_name)
      rhs_id, _ = asset.find_joints(rhs_name)
      lhs_ids.append(lhs_id[0])
      rhs_ids.append(rhs_id[0])
      signs.append(float(sign))

    self._lhs_ids = torch.tensor(lhs_ids, device=env.device, dtype=torch.long)
    self._rhs_ids = torch.tensor(rhs_ids, device=env.device, dtype=torch.long)
    self._signs = torch.tensor(signs, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    mirror_joints,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del mirror_joints  # Resolved during initialization.
    asset: Entity = env.scene[asset_cfg.name]
    lhs = asset.data.joint_pos[:, self._lhs_ids]
    rhs = asset.data.joint_pos[:, self._rhs_ids]
    error = lhs - self._signs * rhs
    return torch.mean(torch.square(error), dim=1)


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint deviation from default when command is near zero."""
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None

  current = asset.data.joint_pos[:, asset_cfg.joint_ids]
  target = default_joint_pos[:, asset_cfg.joint_ids]
  deviation = torch.sum(torch.abs(current - target), dim=1)

  total_command = _command_magnitude(env, command_name)
  is_standing = (total_command < command_threshold).float()
  return deviation * is_standing


def undesired_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 1.0,
) -> torch.Tensor:
  """Penalize non-foot contact events above a force threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  if force is not None:
    force_mag = torch.norm(force, dim=-1)
    return torch.sum((force_mag > threshold).float(), dim=1)
  found = sensor.data.found
  assert found is not None
  return torch.sum((found > 0).float(), dim=1)


def contact_forces(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 100.0,
) -> torch.Tensor:
  """Penalize foot contact force magnitude above threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  force_mag = torch.norm(force, dim=-1)
  return torch.sum(torch.clamp(force_mag - threshold, min=0.0), dim=1)


def feet_contact_without_cmd(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """Reward foot contacts only when commanded speed is near zero."""
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  in_contact = torch.sum((found > 0).float(), dim=1)
  total_command = _command_magnitude(env, command_name)
  standing = (total_command < command_threshold).float()
  return in_contact * standing


class feet_gait:
  """Reward synchronized contact state for configured foot pairs."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor_name: str = cfg.params["sensor_name"]
    pair_names: list[tuple[str, str]] = cfg.params["synced_feet_pair_names"]
    sensor: ContactSensor = env.scene[sensor_name]
    primary_names = sensor.primary_names

    pair_indices: list[tuple[int, int]] = []
    for lhs_name, rhs_name in pair_names:
      lhs_idx = primary_names.index(lhs_name)
      rhs_idx = primary_names.index(rhs_name)
      pair_indices.append((lhs_idx, rhs_idx))
    self._pair_indices = pair_indices


  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    synced_feet_pair_names,
    command_name: str = "twist",
    command_threshold: float = 0.1,
  ) -> torch.Tensor:
    del synced_feet_pair_names
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    in_contact = (found > 0).float()

    reward = torch.zeros((env.num_envs,), device=env.device)
    for lhs_idx, rhs_idx in self._pair_indices:
      reward += 1.0 - torch.abs(in_contact[:, lhs_idx] - in_contact[:, rhs_idx])
      
    total_command = _command_magnitude(env, command_name)
    active = (total_command > command_threshold).float()
    
    return (reward / max(len(self._pair_indices), 1)) * active


def feet_air_time_variance(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize uneven foot air-time across legs."""
  sensor: ContactSensor = env.scene[sensor_name]
  current_air_time = sensor.data.current_air_time
  assert current_air_time is not None
  return torch.var(current_air_time, dim=1, unbiased=False)


def feet_duty_ratio(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  target: float = 0.55,
  min_phase_time: float = 0.05,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Penalize deviation from a target stance duty ratio."""
  sensor: ContactSensor = env.scene[sensor_name]
  last_contact_time = sensor.data.last_contact_time
  last_air_time = sensor.data.last_air_time
  assert last_contact_time is not None
  assert last_air_time is not None

  period = last_contact_time + last_air_time
  valid = (last_contact_time > min_phase_time) & (last_air_time > min_phase_time)
  duty = last_contact_time / torch.clamp(period, min=1.0e-6)
  error = torch.square(duty - target) * valid.float()
  cost = torch.sum(error, dim=1) / torch.clamp(torch.sum(valid.float(), dim=1), min=1.0)

  valid_duty = duty[valid]
  if valid_duty.numel() > 0:
    env.extras["log"]["Metrics/duty_ratio_mean"] = torch.mean(valid_duty)

  if command_name is not None:
    active = (_command_magnitude(env, command_name) > command_threshold).float()
    cost = cost * active
  return cost


def feet_height(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Penalize deviation from target foot height above terrain."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"feet_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  error = torch.square(sensor.data.heights - target_height)
  cost = torch.mean(error, dim=1)
  if command_name is None:
    return cost

  total_command = _command_magnitude(env, command_name)
  active = (total_command > command_threshold).float()
  return cost * active

class feet_out_of_phase:
  """Reward alternating (out-of-phase) contact state for configured foot pairs.
  Useful for enforcing trot gaits by anti-syncing adjacent legs.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor_name: str = cfg.params["sensor_name"]
    pair_names: list[tuple[str, str]] = cfg.params["anti_synced_feet_pair_names"]
    sensor: ContactSensor = env.scene[sensor_name]
    primary_names = sensor.primary_names

    pair_indices: list[tuple[int, int]] = []
    for lhs_name, rhs_name in pair_names:
      lhs_idx = primary_names.index(lhs_name)
      rhs_idx = primary_names.index(rhs_name)
      pair_indices.append((lhs_idx, rhs_idx))
    self._pair_indices = pair_indices

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    anti_synced_feet_pair_names,
    command_name: str = "twist",       # [新增]
    command_threshold: float = 0.1,    # [新增]
  ) -> torch.Tensor:
    del anti_synced_feet_pair_names  # Resolved during initialization.
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    in_contact = (found > 0).float()

    reward = torch.zeros((env.num_envs,), device=env.device)
    for lhs_idx, rhs_idx in self._pair_indices:
      # 当一条腿接触地面(1)而另一条腿在空中(0)时，差的绝对值为 1，获得最大奖励。
      # 如果同时在空中(0-0=0)或同时在地面(1-1=0)，则没有奖励。
      reward += torch.abs(in_contact[:, lhs_idx] - in_contact[:, rhs_idx])
      
    # [新增] 计算当前指令大小，只有在运动时才给予奖励
    total_command = _command_magnitude(env, command_name)
    active = (total_command > command_threshold).float()
    
    return (reward / max(len(self._pair_indices), 1)) * active


class upright:
  """Reward for keeping the base upright.

  Without ``terrain_sensor_names``, penalizes tilt relative to world up (correct for
  flat ground).

  With ``terrain_sensor_names``, penalizes tilt relative to the terrain surface normal.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._terrain_sensor_names: tuple[str, ...] | None = cfg.params.get(
      "terrain_sensor_names"
    )
    self._debug_vis_enabled = True
    self._env = env
    self._asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    terrain_sensor_names: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]

    if asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
      body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    else:
      body_quat_w = asset.data.root_link_quat_w  # [B, 4]

    if terrain_sensor_names is not None:
      terrain_normal = terrain_normal_from_sensors(env, terrain_sensor_names)  # [B, 3]
      # Project terrain normal into body frame. When aligned with the terrain surface
      # this should be (0, 0, 1); XY measures tilt.
      target_b = quat_apply_inverse(body_quat_w, terrain_normal)  # [B, 3]
      xy_squared = torch.sum(torch.square(target_b[:, :2]), dim=1)
    else:
      gravity_w = asset.data.gravity_vec_w  # [3]
      projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
      xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)

    return torch.exp(-xy_squared / std**2)

  def reset(self, env_ids: torch.Tensor) -> None:
    del env_ids  # Unused.

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    if not self._debug_vis_enabled or self._terrain_sensor_names is None:
      return

    env = self._env
    asset: Entity = env.scene[self._asset_cfg.name]

    env_indices = list(visualizer.get_env_indices(env.num_envs))
    if not env_indices:
      return

    terrain_normal = terrain_normal_from_sensors(env, self._terrain_sensor_names)
    if self._asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, self._asset_cfg.body_ids, :].squeeze(
        1
      )
    else:
      body_quat_w = asset.data.root_link_quat_w
    up_local = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
      body_quat_w[:, :3]
    )
    body_up_w = quat_apply(body_quat_w, up_local)

    positions = asset.data.root_link_pos_w.cpu().numpy()
    offset = np.array([0.0, 0.3, 0.0])
    terrain_normal_np = terrain_normal.cpu().numpy()
    body_up_np = body_up_w.cpu().numpy()
    scale = 0.25

    for i in env_indices:
      origin = positions[i] + offset
      # Terrain normal (magenta).
      visualizer.add_arrow(
        start=origin,
        end=origin + terrain_normal_np[i] * scale,
        color=(0.8, 0.2, 0.8, 0.8),
        width=0.01,
      )
      # Body up (orange).
      visualizer.add_arrow(
        start=origin,
        end=origin + body_up_np[i] * scale,
        color=(1.0, 0.5, 0.0, 0.8),
        width=0.01,
      )


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.sum(dim=-1).float()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  command_name: str | None = None,
  command_threshold: float = 0.5,
) -> torch.Tensor:
  """Reward feet air time."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
  reward = torch.sum(in_range.float(), dim=1)
  in_air = current_air_time > 0
  num_in_air = torch.sum(in_air.float())
  mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(
    num_in_air, min=1
  )
  env.extras["log"]["Metrics/air_time_mean"] = mean_air_time
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def feet_air_time_on_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  threshold: float,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward step air time on first foot contact, matching IsaacLab JC05P."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  last_air_time = sensor_data.last_air_time
  assert last_air_time is not None
  first_contact = sensor.compute_first_contact(env.step_dt)
  
  # 限制最大滞空时间，防止机器人通过长时间悬空刷分
  max_air_time = 0.25# 限制最大滞空时间，防止机器人通过长时间悬空刷分，逼近真实的 Trot 步态滞空时间 
  clipped_air_time = torch.clamp(last_air_time, max=max_air_time)
  reward = torch.sum((clipped_air_time - threshold) * first_contact.float(), dim=1)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  reward *= (torch.linalg.norm(command, dim=1) > command_threshold).float()

  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  in_air = current_air_time > 0
  num_in_air = torch.sum(in_air.float())
  mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(
    num_in_air, min=1
  )
  env.extras["log"]["Metrics/air_time_mean"] = mean_air_time
  return reward


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"feet_clearance requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
  )
  foot_height = height_sensor.data.heights  # [B, F]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, F, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, F]
  delta = torch.abs(foot_height - target_height)  # [B, F]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor), (
      f"feet_swing_height requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
    )
    num_feet = height_sensor.num_frames
    self.peak_heights = torch.zeros(
      (env.num_envs, num_feet), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
  ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    foot_heights = height_sensor.data.heights
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))
