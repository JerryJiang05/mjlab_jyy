"""RMA teacher and student runners.

Two-stage training pipeline:

Step 1 – Teacher training (``RmaTeacherRunner``):
    PPO on-policy training where the policy additionally receives a latent
    vector produced by a ``TeacherEncoderMLP`` that encodes the privileged
    ("critic") observations.  The encoder is trained jointly with the
    policy through the policy gradient.  At the end of each checkpoint save
    the encoder weights are written alongside the policy as
    ``teacher_encoder.pt``.

Step 2 – Student imitation (``RmaStudentImitationRunner``):
    Loads a frozen teacher policy + encoder from Step 1.  Trains a
    ``StudentLatentAdapter`` that maps *actor* observations (no privileged
    signal) to the teacher latent space using supervised MSE loss.  The
    policy weights are frozen; only the adapter is updated.  Once trained
    the adapter can be packaged with the frozen policy for deployment.

Usage::

    # Step 1
    runner = RmaTeacherRunner(env, train_cfg, log_dir, device)
    runner.learn(num_learning_iterations=20_000)

    # Step 2
    runner = RmaStudentImitationRunner(
        env, train_cfg, log_dir, device,
        teacher_checkpoint="logs/.../model_20000.pt",
    )
    runner.learn(num_learning_iterations=5_000)
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn, optim

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.velocity.rl.rma_models import (
  StudentLatentAdapter,
  StudentTemporalConvAdapter,
  TeacherEncoderMLP,
)

if TYPE_CHECKING:
  from rsl_rl.env import VecEnv


# ---------------------------------------------------------------------------
# Step 1: Teacher runner
# ---------------------------------------------------------------------------


class RmaTeacherRunner(MjlabOnPolicyRunner):
  """PPO on-policy runner with a teacher encoder.

  Adds a ``TeacherEncoderMLP`` on top of the base runner and appends the
  encoded latent to the actor observations before each policy update.  The
  encoder is trained jointly with the policy via PPO.

  The privileged (critic) observations are used only to compute the latent.
  Their encoded representation is detached from the value-function path so
  the encoder gradient comes entirely through the policy.

  Expects the environment to expose:
    - obs_dict["actor"]    – ego-centric observations (actor policy input)
    - obs_dict["critic"]   – privileged observations (encoder input)

  Constructor arguments mirror :class:`~mjlab.rl.runner.MjlabOnPolicyRunner`.
  One extra key is read from ``train_cfg``:
    ``rma_latent_dim`` (int, default 32): dimensionality of the encoded latent.
  """

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    train_cfg.setdefault("rma_latent_dim", 32)
    train_cfg["actor"]["class_name"] = (
      "mjlab.tasks.velocity.rl.rma_models:RmaTeacherActorModel"
    )
    train_cfg["actor"]["rma_latent_dim"] = train_cfg["rma_latent_dim"]
    train_cfg["actor"].setdefault("rma_teacher_hidden_dims", [256, 128])
    train_cfg["actor"].setdefault("rma_privileged_obs_group", "privileged")
    super().__init__(env, train_cfg, log_dir, device)
    self._rma_latent_dim: int = train_cfg.get("rma_latent_dim", 32)
    self._teacher_encoder: torch.nn.Module | None = getattr(
      self.alg._raw_actor, "teacher_encoder", None
    )
    self._install_nan_safe_optimizer_step()

  # ------------------------------------------------------------------
  # Private helpers
  # ------------------------------------------------------------------

  @staticmethod
  def _sanitize_module_state(module: torch.nn.Module) -> None:
    with torch.no_grad():
      for parameter in module.parameters():
        if parameter.grad is not None:
          parameter.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        parameter.nan_to_num_(nan=0.0, posinf=1.0, neginf=-1.0)

  @staticmethod
  def _sanitize_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    for state in optimizer.state.values():
      for value in state.values():
        if isinstance(value, torch.Tensor):
          value.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

  def _sanitize_training_state(self) -> None:
    self._sanitize_module_state(self.alg._raw_actor)
    self._sanitize_module_state(self.alg._raw_critic)
    self._sanitize_optimizer_state(self.alg.optimizer)

  def _install_nan_safe_optimizer_step(self) -> None:
    optimizer = self.alg.optimizer
    raw_step = optimizer.step

    def nan_safe_step(*args, **kwargs):
      self._sanitize_training_state()
      result = raw_step(*args, **kwargs)
      self._sanitize_training_state()
      return result

    optimizer.step = nan_safe_step

  def _get_obs_dims(self) -> tuple[int, int]:
    """Return (actor_obs_dim, privileged_obs_dim)."""
    obs = self.env.get_observations()
    actor_dim = obs["actor"].shape[-1] if isinstance(obs, dict) else obs.shape[-1]
    privileged_dim = obs["critic"].shape[-1] if isinstance(obs, dict) else 0
    return actor_dim, privileged_dim

  # ------------------------------------------------------------------
  # Public API
  # ------------------------------------------------------------------

  def save(self, path: str, infos=None) -> None:
    super().save(path, infos)
    if self._teacher_encoder is not None:
      enc_path = str(Path(path).parent / "teacher_encoder.pt")
      torch.save(self._teacher_encoder.state_dict(), enc_path)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    try:
      infos = super().load(
        path, load_cfg=load_cfg, strict=strict, map_location=map_location
      )
    except RuntimeError as exc:
      message = str(exc)
      if "teacher_encoder" in message and "size mismatch" in message:
        obs = self.env.get_observations()
        privileged_dim = obs["privileged"].shape[-1] if isinstance(obs, dict) else 0
        raise RuntimeError(
          "RMA teacher checkpoint is incompatible with the current privileged "
          f"observation shape ({privileged_dim} dims). This usually means the "
          "checkpoint was trained before the JC05P privileged observation was "
          "changed from the old 216-dim height-scan layout to the IsaacLab-style "
          "60-dim extrinsics layout. Retrain the teacher with the current config, "
          "or use the old config when playing that old checkpoint."
        ) from exc
      raise
    self._teacher_encoder = getattr(self.alg._raw_actor, "teacher_encoder", None)
    return infos


# ---------------------------------------------------------------------------
# Step 2: Student imitation runner
# ---------------------------------------------------------------------------


class RmaStudentImitationRunner:
  """Supervised imitation runner for RMA Step 2 student training.

  Loads a frozen teacher encoder from a Step-1 checkpoint and trains a
  ``StudentLatentAdapter`` that maps actor observations to the teacher latent
  space using MSE loss.

  Parameters
  ----------
  env:
      Vectorised environment (rsl_rl ``VecEnv`` interface).
  train_cfg:
      Training configuration dict.  The following keys are recognised:

      ``rma_latent_dim`` (int, default 32)
          Latent dimensionality shared between teacher encoder and adapter.
      ``rma_student_lr`` (float, default 1e-3)
          Learning rate for the student adapter.
      ``rma_student_hidden_dims`` (list[int], default [256, 128])
          Hidden layer sizes for the student adapter MLP.
          ``rma_student_model`` (str, default "tcn")
          Student adapter architecture. One of {"mlp", "tcn"}.
        ``rma_student_history_steps`` (int, default 6)
          Temporal history length used when ``rma_student_model="tcn"``.
        ``rma_student_tcn_channels`` (list[int], default [128, 128])
          TCN channel sizes used when ``rma_student_model="tcn"``.
        ``rma_student_tcn_kernel_size`` (int, default 3)
          TCN kernel size used when ``rma_student_model="tcn"``.
          ``rma_student_rollout_policy`` (str, default "teacher")
            Rollout policy used to collect Step-2 distillation data.
            One of {"teacher", "zero"}.
      ``rma_teacher_encoder_path`` (str or None)
          Explicit path to ``teacher_encoder.pt``.  If *None* the runner
          looks for ``teacher_encoder.pt`` in the same directory as
          ``teacher_checkpoint``.
      ``num_steps_per_env`` (int, default 24)
          Rollout horizon used to collect each training batch.
  log_dir:
      Directory used for checkpoints and logging.
  device:
      Torch device string, e.g. ``"cuda:0"``.
  teacher_checkpoint:
      Path to the Step-1 policy checkpoint (``model_XXXX.pt``).
  """

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
    teacher_checkpoint: str | None = None,
    wandb_run=None,
  ) -> None:
    self.env = env
    self.cfg = train_cfg
    self.device = device
    self.log_dir = log_dir
    self.wandb_run = wandb_run
    self.current_learning_iteration: int = 0

    latent_dim: int = train_cfg.get("rma_latent_dim", 32)
    student_lr: float = train_cfg.get("rma_student_lr", 1e-3)
    student_hidden: tuple[int, ...] = tuple(
      train_cfg.get("rma_student_hidden_dims", [256, 128])
    )
    self.student_model_type: str = str(train_cfg.get("rma_student_model", "tcn"))
    self.student_history_steps: int = int(train_cfg.get("rma_student_history_steps", 6))
    student_tcn_channels: tuple[int, ...] = tuple(
      train_cfg.get("rma_student_tcn_channels", [128, 128])
    )
    student_tcn_kernel_size: int = int(train_cfg.get("rma_student_tcn_kernel_size", 3))
    self.student_rollout_policy: str = str(
      train_cfg.get("rma_student_rollout_policy", "teacher")
    )

    # Determine observation dimensions from the environment.
    obs = self.env.get_observations()
    actor_obs, privileged_obs = self._split_obs_groups(obs)
    actor_dim: int = actor_obs.shape[-1]
    privileged_dim: int = privileged_obs.shape[-1]

    # Build teacher encoder (frozen) and student adapter (trainable).
    self.teacher_encoder = TeacherEncoderMLP(
      privileged_obs_dim=privileged_dim,
      latent_dim=latent_dim,
    ).to(device)
    if self.student_model_type == "tcn":
      self.student_adapter = StudentTemporalConvAdapter(
        actor_obs_dim=actor_dim,
        latent_dim=latent_dim,
        history_steps=self.student_history_steps,
        channels=student_tcn_channels,
        kernel_size=student_tcn_kernel_size,
      ).to(device)
    elif self.student_model_type == "mlp":
      self.student_adapter = StudentLatentAdapter(
        actor_obs_dim=actor_dim,
        latent_dim=latent_dim,
        hidden_dims=student_hidden,
      ).to(device)
    else:
      raise ValueError(
        f"Unsupported rma_student_model={self.student_model_type!r}. "
        "Expected 'mlp' or 'tcn'."
      )

    # Load teacher encoder weights if a checkpoint is provided.
    if teacher_checkpoint is not None:
      enc_path = str(
        train_cfg.get("rma_teacher_encoder_path")
        or Path(teacher_checkpoint).parent / "teacher_encoder.pt"
      )
      if os.path.exists(enc_path):
        self.teacher_encoder.load_state_dict(
          torch.load(enc_path, map_location=device, weights_only=True)
        )
        print(f"[RmaStudentImitationRunner] Loaded teacher encoder: {enc_path}")
      else:
        print(
          f"[RmaStudentImitationRunner] WARNING: teacher encoder not "
          f"found at {enc_path}. Training from random init."
        )

    # Freeze teacher encoder.
    self.teacher_encoder.eval()
    for p in self.teacher_encoder.parameters():
      p.requires_grad_(False)

    self._teacher_policy = None
    self._teacher_runner: RmaTeacherRunner | None = None
    if self.student_rollout_policy == "teacher":
      if teacher_checkpoint is None:
        raise ValueError(
          "rma_student_rollout_policy='teacher' requires teacher_checkpoint."
        )
      teacher_runner = RmaTeacherRunner(
        env=self.env,
        train_cfg=deepcopy(train_cfg),
        log_dir=None,
        device=device,
      )
      teacher_runner.load(
        teacher_checkpoint,
        load_cfg={"actor": True},
        strict=True,
        map_location=device,
      )
      self._teacher_policy = teacher_runner.get_inference_policy(device=device)
      self._teacher_runner = teacher_runner
    elif self.student_rollout_policy != "zero":
      raise ValueError(
        f"Unsupported rma_student_rollout_policy={self.student_rollout_policy!r}. "
        "Expected 'teacher' or 'zero'."
      )

    self.optimizer: optim.Optimizer = optim.Adam(
      self.student_adapter.parameters(), lr=student_lr
    )

  # ------------------------------------------------------------------
  # Learning loop
  # ------------------------------------------------------------------

  def learn(
    self,
    num_learning_iterations: int,
    save_interval: int = 500,
    log_interval: int | None = None,
  ) -> None:
    """Run the supervised imitation loop.

    Parameters
    ----------
    num_learning_iterations:
        Number of gradient update steps to perform.
    save_interval:
        Save a checkpoint every ``save_interval`` steps.
    log_interval:
        Print progress every ``log_interval`` steps.  If ``None``, choose a
        conservative interval from the total iteration count.
    """
    num_steps: int = self.cfg.get("num_steps_per_env", 24)
    loss_fn = nn.MSELoss()

    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations

    obs = self.env.get_observations()
    if not self._has_obs_group(obs, "actor"):
      raise RuntimeError(
        "RmaStudentImitationRunner requires a multi-group observation "
        "dict with at least 'actor' and 'privileged'/'critic' keys."
      )

    log_interval = log_interval or max(min(num_learning_iterations // 20, 100), 1)

    for it in range(start_it, total_it):
      # ---- collect a batch of observations ----------------------------
      actor_obs_list: list[torch.Tensor] = []
      privileged_obs_list: list[torch.Tensor] = []
      rollout_obs = obs

      with torch.inference_mode():
        for _ in range(num_steps):
          n_envs = self.env.num_envs
          if self.student_rollout_policy == "teacher":
            assert self._teacher_policy is not None
            actions = self._teacher_policy(rollout_obs)
            actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
          else:
            actions = torch.zeros(n_envs, self.env.num_actions, device=self.env.device)
          rollout_obs, _rewards, _dones, _extras = self.env.step(actions)
          actor_obs, privileged_obs = self._split_obs_groups(rollout_obs)
          actor_obs_list.append(actor_obs.to(self.device))
          privileged_obs_list.append(privileged_obs.to(self.device))
      obs = rollout_obs

      actor_obs_seq = torch.stack(actor_obs_list, dim=1)  # [N, T, F]
      privileged_obs_seq = torch.stack(privileged_obs_list, dim=1)  # [N, T, P]

      n_envs, n_steps, _ = actor_obs_seq.shape
      privileged_obs = privileged_obs_seq.view(-1, privileged_obs_seq.shape[-1])

      # ---- supervised step --------------------------------------------
      self.student_adapter.train()
      with torch.no_grad():
        target_latent = self.teacher_encoder(privileged_obs)

      if isinstance(self.student_adapter, StudentTemporalConvAdapter):
        actor_windows = self._build_history_windows(
          actor_obs_seq, self.student_adapter.history_steps
        )
        pred_latent = self.student_adapter(actor_windows)
      else:
        actor_obs = actor_obs_seq.view(-1, actor_obs_seq.shape[-1])
        pred_latent = self.student_adapter(actor_obs)

      assert pred_latent.shape == target_latent.shape, (
        f"Student/teacher latent shape mismatch: {tuple(pred_latent.shape)} vs "
        f"{tuple(target_latent.shape)} (N={n_envs}, T={n_steps})."
      )
      loss = loss_fn(pred_latent, target_latent)

      self.optimizer.zero_grad()
      loss.backward()
      self.optimizer.step()

      self.current_learning_iteration = it
      if self.wandb_run is not None:
        self.wandb_run.log(
          {
            "Student/imitation_loss": loss.item(),
            "Student/learning_rate": self.optimizer.param_groups[0]["lr"],
            "Student/iteration": it + 1,
          },
          step=it + 1,
        )

      # ---- logging / checkpointing ------------------------------------
      if it == start_it or (it + 1) % log_interval == 0:
        print(
          f"[RmaStudent] iter {it + 1}/{total_it}  imitation_loss={loss.item():.6f}"
        )

      if self.log_dir is not None and (it + 1) % save_interval == 0:
        self.save(os.path.join(self.log_dir, f"student_{it + 1}.pt"))

    # Final save.
    if self.log_dir is not None:
      self.save(
        os.path.join(
          self.log_dir,
          f"student_{self.current_learning_iteration}.pt",
        )
      )

  # ------------------------------------------------------------------
  # Checkpoint helpers
  # ------------------------------------------------------------------

  @staticmethod
  def _has_obs_group(obs: Any, key: str) -> bool:
    try:
      return key in obs.keys()
    except AttributeError:
      try:
        return key in obs
      except TypeError:
        return False

  @classmethod
  def _split_obs_groups(cls, obs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if not cls._has_obs_group(obs, "actor"):
      raise RuntimeError(
        "RmaStudentImitationRunner requires an observation object with an "
        "'actor' group."
      )

    priv_key = "privileged" if cls._has_obs_group(obs, "privileged") else "critic"
    if not cls._has_obs_group(obs, priv_key):
      raise RuntimeError(
        "RmaStudentImitationRunner requires a 'privileged' or 'critic' "
        "observation group."
      )
    return obs["actor"], obs[priv_key]

  @staticmethod
  def _build_history_windows(
    actor_obs_seq: torch.Tensor,
    history_steps: int,
  ) -> torch.Tensor:
    """Build causal fixed-length windows from [N, T, F] -> [N*T, H, F]."""
    n_envs, n_steps, feat_dim = actor_obs_seq.shape
    padded = torch.cat(
      [
        actor_obs_seq[:, :1, :].expand(n_envs, history_steps - 1, feat_dim),
        actor_obs_seq,
      ],
      dim=1,
    )
    windows = [padded[:, t : t + history_steps, :] for t in range(n_steps)]
    stacked = torch.stack(windows, dim=1)  # [N, T, H, F]
    return stacked.view(n_envs * n_steps, history_steps, feat_dim)

  def save(self, path: str) -> None:
    """Save student adapter weights."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(self.student_adapter.state_dict(), path)
    print(f"[RmaStudentImitationRunner] Saved student adapter: {path}")

  def load(self, path: str) -> None:
    """Load student adapter weights."""
    self.student_adapter.load_state_dict(
      torch.load(path, map_location=self.device, weights_only=True)
    )
    print(f"[RmaStudentImitationRunner] Loaded student adapter: {path}")
