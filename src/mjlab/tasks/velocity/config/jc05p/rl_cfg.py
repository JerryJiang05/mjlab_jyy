"""RL configuration for JC05P velocity task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def jc05p_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create PPO runner config for JC05P velocity locomotion."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="jc05p_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=5_000,
  )


def jc05p_rma_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RMA teacher PPO runner config for JC05P velocity locomotion."""
  cfg = jc05p_ppo_runner_cfg()
  cfg.experiment_name = "jc05p_velocity_rma_teacher"
  cfg.obs_groups = {
    "actor": ("actor",),
    "critic": ("actor", "privileged"),
  }
  return cfg


def jc05pv2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create PPO runner config for JC05P V2 velocity locomotion."""
  cfg = jc05p_ppo_runner_cfg()
  cfg.experiment_name = "jc05pv2_velocity"
  return cfg


def jc05pv2_rma_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RMA teacher PPO runner config for JC05P V2 velocity locomotion."""
  cfg = jc05p_rma_teacher_runner_cfg()
  cfg.experiment_name = "jc05pv2_velocity_rma_teacher"
  return cfg
