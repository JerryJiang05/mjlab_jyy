from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import RmaTeacherRunner, VelocityOnPolicyRunner

from .env_cfgs import (
  jc05p_flat_env_cfg,
  jc05p_rough_env_cfg,
  jc05pv2_flat_env_cfg,
  jc05pv2_rough_env_cfg,
)
from .rl_cfg import (
  jc05p_ppo_runner_cfg,
  jc05p_rma_teacher_runner_cfg,
  jc05pv2_ppo_runner_cfg,
  jc05pv2_rma_teacher_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-JC05P",
  env_cfg=jc05p_rough_env_cfg(),
  play_env_cfg=jc05p_rough_env_cfg(play=True),
  rl_cfg=jc05p_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-JC05P",
  env_cfg=jc05p_flat_env_cfg(),
  play_env_cfg=jc05p_flat_env_cfg(play=True),
  rl_cfg=jc05p_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-JC05P-RMA",
  env_cfg=jc05p_rough_env_cfg(),
  play_env_cfg=jc05p_rough_env_cfg(play=True),
  rl_cfg=jc05p_rma_teacher_runner_cfg(),
  runner_cls=RmaTeacherRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-JC05P-RMA",
  env_cfg=jc05p_flat_env_cfg(),
  play_env_cfg=jc05p_flat_env_cfg(play=True),
  rl_cfg=jc05p_rma_teacher_runner_cfg(),
  runner_cls=RmaTeacherRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-JC05PV2",
  env_cfg=jc05pv2_rough_env_cfg(),
  play_env_cfg=jc05pv2_rough_env_cfg(play=True),
  rl_cfg=jc05pv2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-JC05PV2",
  env_cfg=jc05pv2_flat_env_cfg(),
  play_env_cfg=jc05pv2_flat_env_cfg(play=True),
  rl_cfg=jc05pv2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-JC05PV2-RMA",
  env_cfg=jc05pv2_rough_env_cfg(),
  play_env_cfg=jc05pv2_rough_env_cfg(play=True),
  rl_cfg=jc05pv2_rma_teacher_runner_cfg(),
  runner_cls=RmaTeacherRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-JC05PV2-RMA",
  env_cfg=jc05pv2_flat_env_cfg(),
  play_env_cfg=jc05pv2_flat_env_cfg(play=True),
  rl_cfg=jc05pv2_rma_teacher_runner_cfg(),
  runner_cls=RmaTeacherRunner,
)
