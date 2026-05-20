"""Train JC05P RMA student adapter (Step 2 distillation).

Loads a frozen teacher policy + encoder produced by Step 1 (teacher PPO
training) and trains a ``StudentLatentAdapter`` that maps actor
observations to the teacher latent space via MSE loss.

Usage::

    uv run python scripts/train_jc05p_student.py \\
        --teacher-checkpoint logs/rsl_rl/jc05p_velocity_rma_teacher/.../model_20000.pt

    # Additional options
    uv run python scripts/train_jc05p_student.py \\
        --teacher-checkpoint <path> \\
        --num-envs 256 \\
        --num-iterations 5000 \\
        --latent-dim 32 \\
        --lr 1e-3 \\
        --log-dir logs/rma_student/jc05p \\
        --wandb-project jc05_mjlab \\
        --device cuda:0
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path


def main() -> None:
  parser = argparse.ArgumentParser(
    description="RMA Step 2: train JC05P student adapter via imitation."
  )
  parser.add_argument(
    "--teacher-checkpoint",
    type=str,
    default=None,
    help="Path to model_XXXX.pt from Step 1 teacher training.",
  )
  parser.add_argument(
    "--task",
    type=str,
    default="Mjlab-Velocity-Rough-JC05P-RMA",
    choices=[
      "Mjlab-Velocity-Rough-JC05P-RMA",
      "Mjlab-Velocity-Flat-JC05P-RMA",
      "Mjlab-Velocity-Rough-JC05P",
      "Mjlab-Velocity-Flat-JC05P",
      "Mjlab-Velocity-Rough-JC05PV2-RMA",
      "Mjlab-Velocity-Flat-JC05PV2-RMA",
      "Mjlab-Velocity-Rough-JC05PV2",
      "Mjlab-Velocity-Flat-JC05PV2",
    ],
    help="Task ID to build the environment.",
  )
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--num-iterations", type=int, default=5000)
  parser.add_argument(
    "--num-steps-per-env",
    type=int,
    default=24,
    help="Rollout steps collected before each supervised student update.",
  )
  parser.add_argument("--latent-dim", type=int, default=32)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument(
    "--student-model",
    type=str,
    default="tcn",
    choices=("mlp", "tcn"),
    help="Student adapter architecture.",
  )
  parser.add_argument(
    "--student-history-steps",
    type=int,
    default=6,
    help="History length used by temporal student model (TCN).",
  )
  parser.add_argument(
    "--student-tcn-channels",
    type=int,
    nargs="+",
    default=[128, 128],
    help="TCN channel sizes for temporal student model.",
  )
  parser.add_argument(
    "--student-tcn-kernel-size",
    type=int,
    default=3,
    help="TCN kernel size for temporal student model.",
  )
  parser.add_argument(
    "--student-rollout-policy",
    type=str,
    default="teacher",
    choices=("teacher", "zero"),
    help="Policy used to collect Step-2 distillation data.",
  )
  parser.add_argument("--save-interval", type=int, default=500)
  parser.add_argument(
    "--log-interval",
    type=int,
    default=100,
    help="Print student imitation progress every N updates.",
  )
  parser.add_argument(
    "--logger",
    choices=("wandb", "none"),
    default="wandb",
    help="Metric logger. Use 'none' to disable W&B logging.",
  )
  parser.add_argument("--wandb-project", type=str, default="mjlab")
  parser.add_argument("--run-name", type=str, default="")
  parser.add_argument("--wandb-tags", nargs="*", default=[])
  parser.add_argument(
    "--log-dir",
    type=str,
    default=None,
    help="Root directory for student checkpoints. Defaults to logs/rma_student/<task>.",
  )
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  import mjlab.tasks  # noqa: F401  – populate registry
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from mjlab.tasks.velocity.rl import RmaStudentImitationRunner

  env_cfg = load_env_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs

  device = args.device
  if not device.startswith("cuda"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
  else:
    gpu_id = device.split(":")[-1] if ":" in device else "0"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_id)
  os.environ.setdefault("MUJOCO_GL", "egl")

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  rl_cfg = load_rl_cfg(args.task)
  train_cfg = asdict(rl_cfg)
  train_cfg["rma_latent_dim"] = args.latent_dim
  train_cfg["rma_student_lr"] = args.lr
  train_cfg["num_steps_per_env"] = args.num_steps_per_env
  train_cfg["rma_student_model"] = args.student_model
  train_cfg["rma_student_history_steps"] = args.student_history_steps
  train_cfg["rma_student_tcn_channels"] = list(args.student_tcn_channels)
  train_cfg["rma_student_tcn_kernel_size"] = args.student_tcn_kernel_size
  train_cfg["rma_student_rollout_policy"] = args.student_rollout_policy

  env_wrapped = RslRlVecEnvWrapper(env)

  log_root = args.log_dir or f"logs/rma_student/{args.task}"
  run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.run_name:
    run_name += f"_{args.run_name}"
  log_dir = str(Path(log_root) / run_name)

  wandb_run = None
  if args.logger == "wandb":
    import wandb

    wandb_run = wandb.init(
      project=args.wandb_project,
      name=run_name,
      tags=list(args.wandb_tags),
      dir=log_dir,
      config={
        "task": args.task,
        "teacher_checkpoint": args.teacher_checkpoint,
        "num_envs": args.num_envs,
        "num_iterations": args.num_iterations,
        "num_steps_per_env": args.num_steps_per_env,
        "latent_dim": args.latent_dim,
        "lr": args.lr,
        "student_model": args.student_model,
        "student_history_steps": args.student_history_steps,
        "student_tcn_channels": list(args.student_tcn_channels),
        "student_tcn_kernel_size": args.student_tcn_kernel_size,
        "student_rollout_policy": args.student_rollout_policy,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
        "device": args.device,
      },
    )

  runner = RmaStudentImitationRunner(
    env=env_wrapped,
    train_cfg=train_cfg,
    log_dir=log_dir,
    device=device,
    teacher_checkpoint=args.teacher_checkpoint,
    wandb_run=wandb_run,
  )

  print(
    f"[train_jc05p_student] Starting student imitation training.\n"
    f"  task         : {args.task}\n"
    f"  num_envs     : {args.num_envs}\n"
    f"  iterations   : {args.num_iterations}\n"
    f"  steps/env    : {args.num_steps_per_env}\n"
    f"  latent_dim   : {args.latent_dim}\n"
    f"  lr           : {args.lr}\n"
    f"  student model: {args.student_model}\n"
    f"  rollout pol. : {args.student_rollout_policy}\n"
    f"  log_dir      : {log_dir}\n"
    f"  teacher ckpt : {args.teacher_checkpoint}"
  )

  runner.learn(
    num_learning_iterations=args.num_iterations,
    save_interval=args.save_interval,
    log_interval=args.log_interval,
  )
  if wandb_run is not None:
    wandb_run.finish()
  env.close()


if __name__ == "__main__":
  main()
