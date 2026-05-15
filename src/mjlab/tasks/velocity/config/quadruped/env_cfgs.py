"""Generic quadruped velocity environment configuration templates."""

from mjlab.asset_zoo.robots import GO1_ACTION_SCALE, get_go1_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def make_quadruped_velocity_env_cfg(
  *,
  robot_cfg: EntityCfg,
  action_scale: dict[str, float],
  root_body_name: str,
  foot_geom_names: tuple[str, ...] | None = None,
  foot_site_names: tuple[str, ...] | None = None,
  foot_body_names: tuple[str, ...] | None = None,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a reusable quadruped velocity training configuration.

  The returned config assumes the base velocity task layout from
  ``make_velocity_env_cfg`` and specializes it for a quadruped robot by
  wiring the robot asset, contact sensors, foot height scan, and core
  reward/event parameters.

  Args:
    robot_cfg: Robot entity configuration to place in ``cfg.scene.entities``.
    action_scale: Per-joint action scale used by the joint position action.
    root_body_name: The body used for viewing, COM, and terrain raycast frame.
    foot_geom_names: Optional geoms that should count as foot-ground contacts.
    foot_site_names: Optional site names used by the foot height scan.
    foot_body_names: Optional body names used for contacts and height scan when
      sites/geoms are unavailable.
    play: Whether to apply evaluation/play overrides.
  """
  cfg = make_velocity_env_cfg()

  cfg.scene.entities = {"robot": robot_cfg}

  # Keep the terrain raycast anchored to the robot root body.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = root_body_name

  # Wire foot height scan to sites when available, otherwise to foot bodies.
  for sensor in cfg.scene.sensors or ():
    if sensor.name != "foot_height_scan":
      continue
    assert isinstance(sensor, TerrainHeightSensorCfg)
    if foot_site_names is not None:
      sensor.frame = tuple(
        ObjRef(type="site", name=site_name, entity="robot")
        for site_name in foot_site_names
      )
    elif foot_body_names is not None:
      sensor.frame = tuple(
        ObjRef(type="body", name=body_name, entity="robot")
        for body_name in foot_body_names
      )

  if foot_geom_names is not None:
    feet_primary = ContactMatch(mode="geom", pattern=foot_geom_names, entity="robot")
  elif foot_body_names is not None:
    feet_primary = ContactMatch(mode="body", pattern=foot_body_names, entity="robot")
  else:
    raise ValueError("Either foot_geom_names or foot_body_names must be provided.")

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=feet_primary,
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=root_body_name, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=root_body_name, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = action_scale

  cfg.viewer.body_name = root_body_name

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.1

  if "foot_friction" in cfg.events and foot_geom_names is not None:
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_geom_names

  if "base_com" in cfg.events:
    cfg.events["base_com"].params["asset_cfg"].body_names = (root_body_name,)

  # Keep the default velocity reward structure, but tune the pose prior so it
  # is less brittle for quadruped locomotion.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip.*": 0.25,
    r".*thigh.*": 0.35,
    r".*knee.*": 0.45,
    r".*calf.*": 0.25,
    r".*foot.*": 0.2,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip.*": 0.35,
    r".*thigh.*": 0.45,
    r".*knee.*": 0.6,
    r".*calf.*": 0.3,
    r".*foot.*": 0.25,
  }

  if "upright" in cfg.rewards:
    cfg.rewards["upright"].params["asset_cfg"].body_names = (root_body_name,)
    cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  if "body_ang_vel" in cfg.rewards:
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (root_body_name,)

  if foot_site_names is not None:
    for reward_name in ("foot_clearance", "foot_slip"):
      if reward_name in cfg.rewards:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = foot_site_names
  else:
    for reward_name in ("foot_clearance", "foot_slip", "foot_swing_height"):
      cfg.rewards.pop(reward_name, None)

  if "body_ang_vel" in cfg.rewards:
    cfg.rewards["body_ang_vel"].weight = 0.0
  if "angular_momentum" in cfg.rewards:
    cfg.rewards["angular_momentum"].weight = 0.0
  if "air_time" in cfg.rewards:
    cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )

  cfg.terminations.pop("fell_over", None)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": feet_ground_cfg.name},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if (
      cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    ):
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_go1_quadruped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create a ready-to-train Unitree Go1 quadruped velocity configuration."""
  return make_quadruped_velocity_env_cfg(
    robot_cfg=get_go1_robot_cfg(),
    action_scale=GO1_ACTION_SCALE,
    root_body_name="trunk",
    foot_geom_names=tuple(f"{leg}_foot_collision" for leg in ("FR", "FL", "RR", "RL")),
    foot_site_names=("FR", "FL", "RR", "RL"),
    play=play,
  )
