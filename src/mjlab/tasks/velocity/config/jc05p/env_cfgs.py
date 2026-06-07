"""JC05P velocity environment configurations."""

import math
from copy import deepcopy

from mjlab.asset_zoo.robots import (
  JC05P_ACTION_SCALE,
  JC05PV2_ACTION_SCALE,
  get_jc05p_robot_cfg,
  get_jc05pv2_robot_cfg,
)
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.quadruped.env_cfgs import (
  make_quadruped_velocity_env_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import HfPyramidSlopedTerrainCfg
from mjlab.terrains.terrain_generator import FlatPatchSamplingCfg


def _jc05p_foot_sites() -> tuple[str, ...]:
  return ("FL_foot_site", "FR_foot_site", "RL_foot_site", "RR_foot_site")


def _jc05p_foot_bodies() -> tuple[str, ...]:
  return ("FL_foot_link", "FR_foot_link", "RL_foot_link", "RR_foot_link")


def jc05p_rough_env_cfg(
  play: bool = False,
  *,
  robot_cfg: EntityCfg | None = None,
  action_scale: dict[str, float] | None = None,
  base_height_target: float = 0.60,
) -> ManagerBasedRlEnvCfg:
  """Create JC05P rough terrain velocity config."""
  robot_cfg = robot_cfg or get_jc05p_robot_cfg()
  action_scale = action_scale or JC05P_ACTION_SCALE
  cfg = make_quadruped_velocity_env_cfg(
    robot_cfg=robot_cfg,
    action_scale=action_scale,
    root_body_name="base_link",
    foot_site_names=_jc05p_foot_sites(),
    foot_body_names=_jc05p_foot_bodies(),
    play=play,
  )

  # Keep JC05P collision settings conservative to avoid GPU OOM in Warp
  # narrowphase allocations (especially at high env counts).
  cfg.sim.mujoco.ccd_iterations = 16
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.sim.nconmax = 64
  cfg.sim.njmax = 512

  # Foot sites are close to the terrain contact patch. On stair edges the site can
  # be slightly inside terrain, so start foot-height rays above the foot and still
  # compute clearance from the physical foot-site z in TerrainHeightSensor.
  foot_height_sensor = next(
    s for s in (cfg.scene.sensors or ()) if s.name == "foot_height_scan"
  )
  assert isinstance(foot_height_sensor, TerrainHeightSensorCfg)
  if isinstance(foot_height_sensor.pattern, GridPatternCfg):
    foot_height_sensor.pattern.z_offset = 0.25
    foot_height_sensor.max_distance = 1.5

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    spawn_patch_cfg = FlatPatchSamplingCfg(
      num_patches=16,
      patch_radius=0.35,
      max_height_diff=0.04,
    )
    for terrain_name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
      sub_terrain = cfg.scene.terrain.terrain_generator.sub_terrains.get(terrain_name)
      if isinstance(sub_terrain, HfPyramidSlopedTerrainCfg):
        sub_terrain.slope_range = (0.0, 0.45)
    for sub_terrain in cfg.scene.terrain.terrain_generator.sub_terrains.values():
      sub_terrain.flat_patch_sampling = {"spawn": spawn_patch_cfg}
    cfg.events["reset_base"].func = mdp.reset_root_state_from_flat_patches
    cfg.events["reset_base"].params["patch_name"] = "spawn"

  # Use body-based contacts for JC05P because rear leg collision geoms are partially
  # named and front leg collision geoms are unnamed in source XML.
  feet_ground_sensor = next(
    s for s in (cfg.scene.sensors or ()) if s.name == "feet_ground_contact"
  )
  assert isinstance(feet_ground_sensor, ContactSensorCfg)
  feet_ground_sensor.primary = ContactMatch(
    mode="body",
    pattern=_jc05p_foot_bodies(),
    entity="robot",
  )

  non_foot_body_names = tuple(
    f"{leg}_{segment}_link"
    for leg in ("FL", "FR", "RL", "RR")
    for segment in ("abad", "thigh", "calf")
  )
  body_ground_touch = ContactSensorCfg(
    name="body_ground_touch",
    primary=ContactMatch(mode="body", pattern=non_foot_body_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (body_ground_touch,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = action_scale

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  #twist_cmd.rel_standing_envs = 0.02
  # +++ 替换为这段新代码 +++
  twist_cmd.rel_standing_envs = 0.15  # 让更多环境处于静止，强制网络重视站立惩罚
  twist_cmd.rel_heading_envs = 0.0
  twist_cmd.rel_forward_envs = 0.0
  twist_cmd.heading_command = False
  twist_cmd.ranges.lin_vel_x = (-0.8, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-0.2, 0.2)
  twist_cmd.ranges.heading = None

  if play:
    # In viewer/debug mode, avoid sampling zero-velocity standing envs so the
    # default tracked env is more likely to move.
    twist_cmd.rel_standing_envs = 0.0

  cfg.curriculum.pop("command_vel", None)
  if (
    cfg.scene.terrain is not None
    and cfg.scene.terrain.terrain_generator is not None
    and "terrain_levels" in cfg.curriculum
  ):
    cfg.curriculum["adaptive_terrain"] = cfg.curriculum.pop("terrain_levels")
    cfg.curriculum["adaptive_terrain"].func = mdp.adaptive_terrain_particles
    cfg.curriculum["adaptive_terrain"].params = {
      "command_name": "twist",
      "traversability_min": 0.5,
      "traversability_max": 0.95,
      "speed_threshold": 0.2,
      "command_threshold": 0.05,
      "transition_prob": 0.8,
      "replay_prob": 0.15,
      "ema_alpha": 0.05,
      "weight_sigma": 0.2,
      "tracking_error_std": 0.8,
      "min_good_particle_frac": 0.05,
      "min_sample_level": 0,
      "max_sample_level": 9,
    }

  # Domain randomization for robustness. JC05P foot geoms are unnamed in the
  # source XML, so select them by stable per-robot geom ids.
  foot_friction_cfg = cfg.events["foot_friction"].params["asset_cfg"]
  foot_friction_cfg.geom_names = None
  foot_friction_cfg.geom_ids = [5, 9, 13, 17]
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (0.0, 0.0),
      "roll": (0.0, 0.0),
      "pitch": (0.0, 0.0),
      "yaw": (-0.35, 0.35),
    }
  cfg.events["loaded_mass"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "add",
      "ranges": (0.0, 20.0),
    },
  )

  # JC05P XML exposes gyro/accelerometer sensors but no velocimeter. Use entity
  # root velocities for base velocity observations instead of built-in sensors.
  for obs_group in ("actor", "critic"):
    cfg.observations[obs_group].terms["base_lin_vel"].func = envs_mdp.base_lin_vel
    cfg.observations[obs_group].terms["base_lin_vel"].params = {}
    cfg.observations[obs_group].terms["base_ang_vel"].func = envs_mdp.base_ang_vel
    cfg.observations[obs_group].terms["base_ang_vel"].params = {}

  # Match the JC05P IsaacLab policy surface (141-dim proprioception):
  # attitude, angular velocity, joint state, short proprioceptive histories,
  # foot positions, and velocity command.
  base_ang_vel_term = deepcopy(cfg.observations["actor"].terms["base_ang_vel"])
  joint_pos_term = deepcopy(cfg.observations["actor"].terms["joint_pos"])
  joint_vel_term = deepcopy(cfg.observations["actor"].terms["joint_vel"])
  actions_term = deepcopy(cfg.observations["actor"].terms["actions"])
  command_term = deepcopy(cfg.observations["actor"].terms["command"])
  cfg.observations["actor"].terms = {
    "base_attitude": ObservationTermCfg(func=mdp.base_attitude),
    "base_ang_vel": base_ang_vel_term,
    "joint_pos": joint_pos_term,
    "joint_vel": joint_vel_term,
    "raw_action_history": actions_term,
    "joint_pos_error_history": ObservationTermCfg(
      func=mdp.joint_pos_error,
      history_length=3,
    ),
    "joint_vel_history": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      history_length=3,
    ),
    "foot_positions": ObservationTermCfg(func=mdp.foot_positions_in_base_frame),
    "velocity_commands": command_term,
  }
  cfg.observations["actor"].enable_corruption = False
  cfg.observations["actor"].terms["base_ang_vel"].scale = 0.25
  cfg.observations["actor"].terms["joint_vel"].scale = 0.05
  cfg.observations["actor"].terms["raw_action_history"].history_length = 2
  cfg.observations["critic"].terms["base_ang_vel"].scale = 0.25
  cfg.observations["critic"].terms["joint_vel"].scale = 0.05
  cfg.observations["actor"].nan_policy = "warn"
  cfg.observations["actor"].nan_check_per_term = True
  cfg.observations["critic"].nan_policy = "warn"
  cfg.observations["critic"].nan_check_per_term = True

  # Fully mirror IsaacLab JC05P reward structure (more_gait_reward profile).
  for reward_name in (
    "upright",
    "pose",
    "body_ang_vel",
    "angular_momentum",
    "dof_pos_limits",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "soft_landing",
    "self_collisions",
    "foot_slip",
  ):
    cfg.rewards.pop(reward_name, None)

  cfg.rewards["track_lin_vel_xy_exp"] = cfg.rewards.pop("track_linear_velocity")
  cfg.rewards["track_ang_vel_z_exp"] = cfg.rewards.pop("track_angular_velocity")
  cfg.rewards["track_lin_vel_xy_exp"].weight = 5.0# 绝对的最高优先级：必须往前跑！
  cfg.rewards["track_lin_vel_xy_exp"].params["std"] = 0.5
  cfg.rewards["track_ang_vel_z_exp"].weight = 1.5
  cfg.rewards["track_ang_vel_z_exp"].params["std"] = 0.5

  cfg.rewards["lin_vel_z_l2"] = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-1.5)
  
  cfg.rewards["ang_vel_xy_l2"] = RewardTermCfg(
    func=mdp.ang_vel_xy_l2, 
    weight=-0.8, # 从 -0.2 加重到 -0.8，严厉抑制因为瘸腿导致的代偿性躯干摇晃
  )
  
  cfg.rewards["flat_orientation_l2"] = RewardTermCfg(
    func=envs_mdp.flat_orientation_l2,
    weight=-2.5,
  )
  cfg.rewards["base_height_l2"] = RewardTermCfg(
    func=mdp.base_height_above_terrain_l2,
    weight=-0.5,
    params={
      "target_height": base_height_target,
      "sensor_name": "terrain_scan",
    },
  )

  cfg.rewards["joint_torques_l2"] = RewardTermCfg(
    func=envs_mdp.joint_torques_l2,
    weight=-3e-5,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=".*")},
  )
  cfg.rewards["calf_joint_torques_l2"] = RewardTermCfg(
    func=envs_mdp.joint_torques_l2,
    weight=-1e-6,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=".*_calf_joint")},
  )
  cfg.rewards["joint_vel_l2"] = RewardTermCfg(
    func=envs_mdp.joint_vel_l2,
    weight=-0.001,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
  )
  cfg.rewards["joint_acc_l2"] = RewardTermCfg(
    func=envs_mdp.joint_acc_l2,
    weight=-2e-7,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
  )
  cfg.rewards["joint_power"] = RewardTermCfg(
    func=mdp.joint_power,
    weight=-2e-5,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        actuator_names=".*",
        joint_names=(".*",),
      )
    },
  )

  cfg.rewards["joint_pos_limits"] = RewardTermCfg(
    func=envs_mdp.joint_pos_limits,
    weight=-10.0,
  )

  cfg.rewards["abad_joint_pos_penalty"] = RewardTermCfg(
    func=mdp.joint_pos_penalty,
    weight=-4.0, # 极重惩罚，彻底打断它通过劈叉或侧偏来代偿平衡的念头
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_abad_joint",)),
      "command_name": "twist",
      "velocity_threshold": 0.5,
      "command_threshold": 0.1,
      "stand_still_scale": 5.0,
    },
  )

  cfg.rewards["thigh_joint_pos_penalty"] = RewardTermCfg(
    func=mdp.joint_pos_penalty,
    weight=-1.0,# 激活大腿关节惩罚，防止过度蜷缩
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint",)),
      "command_name": "twist",
      "velocity_threshold": 0.5,
      "command_threshold": 0.1,
      "stand_still_scale": 5.0,
    },
  )
  cfg.rewards["calf_joint_pos_penalty"] = RewardTermCfg(
    func=mdp.joint_pos_penalty,
    weight=-1.0,# 激活小腿关节惩罚，强制恢复左右侧腿型的对称性
                # 施加重压，严禁大腿关节# 施加重压，严禁小腿（膝关节）异常弯曲摆
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
      "command_name": "twist",
      "velocity_threshold": 0.5,
      "command_threshold": 0.1,
      "stand_still_scale": 5.0,
    },
  )

  cfg.rewards["joint_mirror"] = RewardTermCfg(
    func=mdp.joint_mirror,
    weight=-3.0, # 施加毁灭性惩罚，强制左右完全对称
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "mirror_joints": [
        ("FL_abad_joint", "FR_abad_joint", -1),
        ("FL_thigh_joint", "FR_thigh_joint", +1), # 【恢复约束】前腿大腿必须对称
        ("FL_calf_joint", "FR_calf_joint", +1),   # 【恢复约束】前腿小腿必须对称
        ("RL_abad_joint", "RR_abad_joint", -1),
        ("RL_thigh_joint", "RR_thigh_joint", +1), # 【恢复约束】后腿大腿必须对称
        ("RL_calf_joint", "RR_calf_joint", +1),   # 【恢复约束】后腿小腿必须对称
      ],
    },
  )

  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.stand_still,
    weight=-3.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )

  cfg.rewards["action_rate_l2"].func = mdp.clipped_action_rate_l2
  cfg.rewards["action_rate_l2"].weight = -0.03
  cfg.rewards["action_rate_l2"].params = {"clip": 2.0}

  # +++ 替换为这段新代码 +++
  cfg.rewards["feet_air_time"] = RewardTermCfg(
    func=mdp.feet_air_time_on_contact,
    weight=1.5,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold": 0.15,  # 【关键修改】降低阈值到 0.15s，使其在 0.15~0.25s 之间能获得真正的正向奖励
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  cfg.rewards["feet_contact_without_cmd"] = RewardTermCfg(
    func=mdp.feet_contact_without_cmd,
    weight=2.0,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.2,
    },
  )
  cfg.rewards["feet_gait"] = RewardTermCfg(
    func=mdp.feet_gait,
    weight=1.5,
    params={
      "sensor_name": "feet_ground_contact",
      "synced_feet_pair_names": [
        ("FL_foot_link", "RR_foot_link"),
        ("FR_foot_link", "RL_foot_link"),
      ],
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  cfg.rewards["feet_anti_sync"] = RewardTermCfg(
    func=mdp.feet_out_of_phase,
    weight=1.5,
    params={
      "sensor_name": "feet_ground_contact",
      "anti_synced_feet_pair_names": [
        ("FL_foot_link", "FR_foot_link"), # 前腿左右反相
        ("RL_foot_link", "RR_foot_link"), # 【关键修改】补上后腿左右反相
        ("FL_foot_link", "RL_foot_link"), # 左侧前后反相
        ("FR_foot_link", "RR_foot_link"), # 【关键修改】补上右侧前后反相
      ],
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )


  cfg.rewards["feet_duty_ratio"] = RewardTermCfg(
    func=mdp.feet_duty_ratio,
    weight=-1.0,# 适度放松占空比高压
    params={
      "sensor_name": "feet_ground_contact",
      "target": 0.55,
      "min_phase_time": 0.05,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  cfg.rewards["feet_slide"] = RewardTermCfg(
    func=mdp.feet_slip,
    weight=-0.2,# 从 -0.03 增加到 -1.0，只要支撑腿敢滑行就严惩
                # 降低打滑惩罚，消除它对迈步落地的恐惧
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.05,
      "asset_cfg": SceneEntityCfg("robot", site_names=_jc05p_foot_sites()),
    },
  )
  cfg.rewards["feet_air_time_variance"] = RewardTermCfg(
    func=mdp.feet_air_time_variance,
    weight=-6.0,# 极致打压左右脚/前后脚行为不一致
    params={"sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["feet_height"] = RewardTermCfg(
    func=mdp.feet_height,
    weight=0.0,
    params={
      "sensor_name": "foot_height_scan",
      "target_height": 0.1,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  cfg.rewards["feet_clearance"] = RewardTermCfg(
    func=mdp.feet_clearance,
    weight=-0.35,
    params={
      "height_sensor_name": "foot_height_scan",
      "target_height": 0.10,
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=_jc05p_foot_sites()),
    },
  )
  cfg.rewards["feet_swing_height"] = RewardTermCfg(
    func=mdp.feet_swing_height,
    weight=-2.0,# 施加重罚，严禁超过目标高度的高抬腿行为
    params={
      "sensor_name": "feet_ground_contact",
      "height_sensor_name": "foot_height_scan",
      "target_height": 0.10,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )

  cfg.rewards["undesired_contacts"] = RewardTermCfg(
    func=mdp.undesired_contacts,
    weight=-0.3,
    params={
      "sensor_name": body_ground_touch.name,
      "threshold": 1.0,
    },
  )
  cfg.rewards["contact_forces"] = RewardTermCfg(
    func=mdp.contact_forces,
    weight=-1e-4,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold": 100.0,
    },
  )

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": body_ground_touch.name, "force_threshold": 10.0},
  )
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=envs_mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )
  cfg.terminations["root_below_origin"] = TerminationTermCfg(
    func=mdp.root_height_below_env_origin,
    params={"minimum_height": 0.15},
  )
  cfg.terminations["nan_state"] = TerminationTermCfg(
    func=envs_mdp.nan_detection,
  )

  # Match IsaacLab's 60-dim Classic-RMA privileged vector instead of feeding
  # the full base height scanner as privileged state.
  cfg.observations["privileged"] = ObservationGroupCfg(
    terms={
      "extrinsics": ObservationTermCfg(
        func=mdp.env_extrinsics,
        params={"sensor_name": "terrain_scan"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
    nan_policy="warn",
    nan_check_per_term=True,
  )

  return cfg


def jc05p_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create JC05P flat terrain velocity config."""
  cfg = jc05p_rough_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("adaptive_terrain", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)

  return cfg


def jc05pv2_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create JC05P V2 rough terrain velocity config."""
  return jc05p_rough_env_cfg(
    play=play,
    robot_cfg=get_jc05pv2_robot_cfg(),
    action_scale=JC05PV2_ACTION_SCALE,
    base_height_target=0.59,
  )


def jc05pv2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create JC05P V2 flat terrain velocity config."""
  cfg = jc05pv2_rough_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("adaptive_terrain", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)

  return cfg
