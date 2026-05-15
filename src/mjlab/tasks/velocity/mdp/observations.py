from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def base_attitude(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Base roll, pitch, yaw attitude."""
  asset: Entity = env.scene["robot"]
  roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  return torch.stack((roll, pitch, yaw), dim=-1)


def foot_positions_in_base_frame(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Foot positions relative to the base frame in FL, FR, RL, RR order."""
  asset: Entity = env.scene["robot"]
  body_names = asset.body_names
  foot_names = ("FL_foot_link", "FR_foot_link", "RL_foot_link", "RR_foot_link")
  foot_ids = [body_names.index(name) for name in foot_names if name in body_names]
  if not foot_ids:
    return torch.zeros(env.num_envs, 12, device=env.device)

  foot_pos_w = asset.data.body_link_pos_w[:, foot_ids, :]
  base_pos_w = asset.data.root_link_pos_w
  base_quat_w = asset.data.root_link_quat_w
  num_feet = len(foot_ids)

  foot_pos_rel = foot_pos_w - base_pos_w.unsqueeze(1)
  foot_pos_base = quat_apply_inverse(
    base_quat_w.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4),
    foot_pos_rel.reshape(-1, 3),
  ).reshape(env.num_envs, num_feet, 3)

  if num_feet < 4:
    padding = torch.zeros(env.num_envs, 4 - num_feet, 3, device=env.device)
    foot_pos_base = torch.cat((foot_pos_base, padding), dim=1)
  return foot_pos_base[:, :4, :].reshape(env.num_envs, 12)


def joint_pos_error(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint position target error, matching the IsaacLab history convention."""
  asset: Entity = env.scene["robot"]
  return asset.data.joint_pos_target - asset.data.joint_pos


def foot_height(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Per-foot vertical clearance above terrain.

  Returns:
    Tensor of shape [B, F] where F is the number of frames (feet).
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"foot_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  return sensor.data.heights


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def foot_contact_force_magnitudes(
  env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
  """Normalized foot contact force magnitudes in FL, FR, RL, RR order."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  force_norms = torch.norm(sensor_data.force, dim=-1)
  if force_norms.shape[1] < 4:
    padding = torch.zeros(env.num_envs, 4 - force_norms.shape[1], device=env.device)
    force_norms = torch.cat((force_norms, padding), dim=1)
  return torch.tanh(force_norms[:, :4] / 100.0)


def terrain_height_scan_around_feet(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  num_samples_per_foot: int = 9,
) -> torch.Tensor:
  """Terrain height samples around each foot from the base-mounted scanner."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, RayCastSensor)
  local_offsets = getattr(sensor, "_local_offsets", None)
  if local_offsets is None:
    return torch.zeros(env.num_envs, 4 * num_samples_per_foot, device=env.device)

  foot_positions = foot_positions_in_base_frame(env).reshape(env.num_envs, 4, 3)
  foot_xy = foot_positions[:, :, :2]
  ray_xy = local_offsets[:, :2]
  ray_xy_batch = ray_xy.unsqueeze(0).expand(env.num_envs, -1, -1)
  sample_count = min(num_samples_per_foot, ray_xy.shape[0])
  nearest_indices = torch.topk(
    torch.cdist(foot_xy, ray_xy_batch), k=sample_count, dim=-1, largest=False
  ).indices

  data = sensor.data
  relative_heights = data.pos_w[:, 2].unsqueeze(1) - data.hit_pos_w[..., 2]
  relative_heights = torch.nan_to_num(relative_heights, nan=0.0, posinf=0.0, neginf=0.0)
  miss_mask = data.distances < 0
  relative_heights = torch.where(
    miss_mask, torch.zeros_like(relative_heights), relative_heights
  )

  gathered_heights = torch.gather(
    relative_heights.unsqueeze(1).expand(-1, foot_xy.shape[1], -1),
    2,
    nearest_indices,
  )
  if sample_count < num_samples_per_foot:
    padding = torch.zeros(
      env.num_envs,
      foot_xy.shape[1],
      num_samples_per_foot - sample_count,
      device=env.device,
    )
    gathered_heights = torch.cat((gathered_heights, padding), dim=-1)
  return gathered_heights[:, :4, :num_samples_per_foot].reshape(env.num_envs, -1)


def base_external_disturbance(env: ManagerBasedRlEnv) -> torch.Tensor:
  """External force and velocity-push disturbances applied to the base."""
  force_buf = getattr(env, "base_force_disturbance_buf", None)
  push_buf = getattr(env, "base_push_disturbance_buf", None)
  if force_buf is None:
    force_buf = torch.zeros(env.num_envs, 3, device=env.device)
  if push_buf is None:
    push_buf = torch.zeros(env.num_envs, 3, device=env.device)
  return torch.cat((force_buf, push_buf), dim=-1)


def env_extrinsics(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Classic RMA privileged vector matching IsaacLab's 60-dim layout."""
  static_extrinsics = getattr(env, "extrinsics_buf", None)
  if static_extrinsics is None:
    static_extrinsics = torch.zeros(env.num_envs, 10, device=env.device)

  return torch.cat(
    (
      static_extrinsics,
      foot_contact(env, "feet_ground_contact"),
      foot_contact_force_magnitudes(env, "feet_ground_contact"),
      terrain_height_scan_around_feet(env, sensor_name),
      base_external_disturbance(env),
    ),
    dim=-1,
  )
