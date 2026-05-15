"""JC05P constants."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

JC05P_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "jc05p" / "xmls" / "jc05p.xml"
)
assert JC05P_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(JC05P_XML))


JC05P_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_abad_joint",),
      stiffness=200.0,
      damping=5.0,
      effort_limit=300.0,
      armature=0.0,
      frictionloss=0.0,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_thigh_joint",),
      stiffness=350.0,
      damping=8.0,
      effort_limit=400.0,
      armature=0.001,
      frictionloss=0.03,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_calf_joint",),
      stiffness=350.0,
      damping=9.0,
      effort_limit=400.0,
      armature=0.001,
      frictionloss=0.04,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.61),
  joint_pos={
    "FL_abad_joint": 0.02,
    "RL_abad_joint": 0.02,
    "FR_abad_joint": -0.02,
    "RR_abad_joint": -0.02,
    ".*_thigh_joint": 0.05,
    ".*_calf_joint": -0.20,
  },
  joint_vel={".*": 0.0},
)


def get_jc05p_robot_cfg() -> EntityCfg:
  """Get a fresh JC05P robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=JC05P_ARTICULATION,
  )


JC05P_ACTION_SCALE: dict[str, float] = {
  ".*_abad_joint": 0.125,
  ".*_thigh_joint": 0.25,
  ".*_calf_joint": 0.25,
}
