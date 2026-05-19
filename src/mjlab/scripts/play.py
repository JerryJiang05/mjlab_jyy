"""Script to play RL agent with RSL-RL."""

import os
import sys
import time as _time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

import torch
import tyro
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.velocity.rl import StudentLatentAdapter, StudentTemporalConvAdapter
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import PolicyProtocol
from mjlab.viewer.viser.viewer import CheckpointManager, format_time_ago


def _parse_wandb_dt(value: str | datetime) -> datetime:
  """Parse a W&B datetime string (or pass through a datetime object)."""
  if isinstance(value, str):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
  return value


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  registry_name: str | None = None
  wandb_run_path: str | None = None
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within the W&B run to load (e.g. 'model_4000.pt')."""
  checkpoint_file: str | None = None
  student_checkpoint_file: str | None = None
  """Optional RMA student adapter checkpoint to pair with the loaded teacher actor."""
  student_debug: bool = False
  """Log student-vs-teacher latent diagnostics during play (RMA student mode)."""
  student_debug_interval: int = 200
  """Play steps between student debug log prints."""
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  log_root: str = "logs/rsl_rl"
  """Root directory under which experiment logs are written."""

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def _infer_student_adapter_dims(
  state_dict: dict[str, torch.Tensor],
) -> tuple[int, int, tuple[int, ...]]:
  layer_indices = sorted(
    {
      int(key.split(".", 2)[1])
      for key in state_dict
      if key.startswith("net.") and key.endswith(".weight")
    }
  )
  if not layer_indices:
    raise RuntimeError("Student adapter checkpoint has no net.<idx>.weight keys.")

  first_weight = state_dict[f"net.{layer_indices[0]}.weight"]
  last_weight = state_dict[f"net.{layer_indices[-1]}.weight"]
  actor_obs_dim = int(first_weight.shape[1])
  latent_dim = int(last_weight.shape[0])
  hidden_dims = tuple(
    int(state_dict[f"net.{idx}.weight"].shape[0]) for idx in layer_indices[:-1]
  )
  return actor_obs_dim, latent_dim, hidden_dims


def _infer_student_tcn_dims(
  state_dict: dict[str, torch.Tensor],
) -> tuple[int, int, int, tuple[int, ...], int]:
  conv_indices = sorted(
    {
      int(key.split(".", 2)[1])
      for key in state_dict
      if key.startswith("conv_stack.") and key.endswith(".weight")
    }
  )
  if not conv_indices:
    raise RuntimeError(
      "Temporal student checkpoint has no conv_stack.<idx>.weight keys."
    )
  first_weight = state_dict[f"conv_stack.{conv_indices[0]}.weight"]
  actor_obs_dim = int(first_weight.shape[1])
  kernel_size = int(first_weight.shape[2])
  channels = tuple(
    int(state_dict[f"conv_stack.{idx}.weight"].shape[0]) for idx in conv_indices
  )
  if "head.weight" not in state_dict:
    raise RuntimeError("Temporal student checkpoint missing head.weight")
  latent_dim = int(state_dict["head.weight"].shape[0])
  history_steps = int(state_dict.get("_history_steps_tensor", torch.tensor(6)).item())
  return actor_obs_dim, latent_dim, history_steps, channels, kernel_size


def _load_student_adapter(
  path: str, device: str
) -> StudentLatentAdapter | StudentTemporalConvAdapter:
  state_dict = torch.load(path, map_location=device, weights_only=True)
  if any(key.startswith("conv_stack.") for key in state_dict):
    actor_obs_dim, latent_dim, history_steps, channels, kernel_size = (
      _infer_student_tcn_dims(state_dict)
    )
    adapter = StudentTemporalConvAdapter(
      actor_obs_dim=actor_obs_dim,
      latent_dim=latent_dim,
      history_steps=history_steps,
      channels=channels,
      kernel_size=kernel_size,
    ).to(device)
  else:
    actor_obs_dim, latent_dim, hidden_dims = _infer_student_adapter_dims(state_dict)
    adapter = StudentLatentAdapter(
      actor_obs_dim=actor_obs_dim,
      latent_dim=latent_dim,
      hidden_dims=hidden_dims,
    ).to(device)
  adapter.load_state_dict(state_dict)
  adapter.eval()
  return adapter


class RmaStudentPolicy:
  """Inference policy that replaces privileged teacher latent with student latent."""

  def __init__(
    self,
    teacher_actor: torch.nn.Module,
    adapter: StudentLatentAdapter | StudentTemporalConvAdapter,
    env: RslRlVecEnvWrapper | None = None,
    debug: bool = False,
    debug_interval: int = 200,
  ):
    if not hasattr(teacher_actor, "actor_obs_groups") or not hasattr(
      teacher_actor, "model"
    ):
      raise RuntimeError(
        "RMA student play requires a teacher actor with actor_obs_groups/model. "
        "Load an RMA teacher checkpoint with --checkpoint-file."
      )
    self.teacher_actor = teacher_actor.eval()
    self.adapter = adapter.eval()
    self.actor_obs_groups = cast(list[str], teacher_actor.actor_obs_groups)
    self.privileged_obs_group = cast(
      str, getattr(teacher_actor, "privileged_obs_group", "privileged")
    )
    self.model = cast(Any, teacher_actor.model)
    self.teacher_encoder = cast(Any, getattr(teacher_actor, "teacher_encoder", None))
    self.sanitize_action_output = cast(Any, teacher_actor._sanitize_action_output)
    self.env = env
    self.debug = debug
    self.debug_interval = max(int(debug_interval), 1)
    self._step_count = 0
    self._actor_history: torch.Tensor | None = None

  def _student_latent(self, actor_obs: torch.Tensor) -> torch.Tensor:
    if isinstance(self.adapter, StudentTemporalConvAdapter):
      history_steps = self.adapter.history_steps
      reset_mask: torch.Tensor | None = None
      if self.env is not None and hasattr(self.env, "episode_length_buf"):
        episode_length = self.env.episode_length_buf.to(device=actor_obs.device)
        reset_mask = episode_length <= 1

      if (
        self._actor_history is None
        or self._actor_history.shape[0] != actor_obs.shape[0]
        or self._actor_history.shape[-1] != actor_obs.shape[-1]
        or self._actor_history.shape[1] != history_steps
      ):
        self._actor_history = (
          actor_obs.unsqueeze(1)
          .expand(actor_obs.shape[0], history_steps, actor_obs.shape[-1])
          .clone()
        )
      else:
        self._actor_history = torch.roll(self._actor_history, shifts=-1, dims=1)
        self._actor_history[:, -1, :] = actor_obs
        if reset_mask is not None and torch.any(reset_mask):
          self._actor_history[reset_mask] = (
            actor_obs[reset_mask].unsqueeze(1).expand(-1, history_steps, -1)
          )
      return self.adapter(self._actor_history)
    return self.adapter(actor_obs)

  def _maybe_debug_latent(
    self,
    obs_td: TensorDict,
    student_latent: torch.Tensor,
  ) -> None:
    if not self.debug:
      return
    if self.teacher_encoder is None:
      return
    if self.privileged_obs_group not in obs_td.keys():
      return
    if self._step_count % self.debug_interval != 0:
      return
    privileged_obs = cast(torch.Tensor, obs_td[self.privileged_obs_group])
    with torch.no_grad():
      teacher_latent = self.teacher_encoder(privileged_obs)
      mse = torch.mean((student_latent - teacher_latent) ** 2).item()
      cos = (
        torch.nn.functional.cosine_similarity(student_latent, teacher_latent, dim=-1)
        .mean()
        .item()
      )
    print(
      "[RmaStudentPolicy] latent_debug "
      f"step={self._step_count} mse={mse:.6f} cos={cos:.6f}"
    )

  def __call__(self, obs: torch.Tensor) -> torch.Tensor:
    self._step_count += 1
    obs_td = cast(TensorDict, obs)
    actor_terms = [cast(torch.Tensor, obs_td[group]) for group in self.actor_obs_groups]
    actor_obs = torch.cat(actor_terms, dim=-1)
    student_latent = self._student_latent(actor_obs)
    self._maybe_debug_latent(obs_td, student_latent)
    combined = torch.cat((actor_obs, student_latent), dim=-1)
    combined = torch.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
    model_obs = TensorDict(
      {"rma_actor": combined},
      batch_size=combined.shape[:-1],
      device=combined.device,
    )

    latent = self.model.get_latent(model_obs)
    mlp_output = self.model.mlp(latent)
    mlp_output = self.sanitize_action_output(mlp_output)
    distribution = self.model.distribution
    if distribution is None:
      return mlp_output
    distribution.update(mlp_output)
    output = distribution.deterministic_output(mlp_output)
    return self.sanitize_action_output(output)


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
      # Check if the registry name includes alias, if not, append ":latest".
      registry_name = cfg.registry_name
      if ":" not in registry_name:
        registry_name = registry_name + ":latest"
      import wandb

      api = wandb.Api()
      artifact = api.artifact(registry_name)
      motion_cmd.motion_file = str(Path(artifact.download()) / "motion.npz")
    else:
      if cfg.motion_file is not None:
        print(f"[INFO]: Using motion file from CLI: {cfg.motion_file}")
        motion_cmd.motion_file = cfg.motion_file
      else:
        import wandb

        api = wandb.Api()
        if cfg.wandb_run_path is None and cfg.checkpoint_file is not None:
          raise ValueError(
            "Tracking tasks require `motion_file` when using `checkpoint_file`, "
            "or provide `wandb_run_path` so the motion artifact can be resolved."
          )
        if cfg.wandb_run_path is not None:
          wandb_run = api.run(str(cfg.wandb_run_path))
          art = next(
            (a for a in wandb_run.used_artifacts() if a.type == "motions"), None
          )
          if art is None:
            raise RuntimeError("No motion artifact found in the run.")
          motion_cmd.motion_file = str(Path(art.download()) / "motion.npz")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path(cfg.log_root) / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    if cfg.student_checkpoint_file is not None:
      student_path = Path(cfg.student_checkpoint_file)
      if not student_path.exists():
        raise FileNotFoundError(f"Student checkpoint file not found: {student_path}")
      student_adapter = _load_student_adapter(str(student_path), device)
      policy = cast(
        PolicyProtocol,
        RmaStudentPolicy(
          runner.alg._raw_actor,
          student_adapter,
          env=env,
          debug=cfg.student_debug,
          debug_interval=cfg.student_debug_interval,
        ),
      )
      print(f"[INFO]: Loaded RMA student adapter: {student_path.name}")
    else:
      policy = runner.get_inference_policy(device=device)

  # Build checkpoint manager for hot-swapping checkpoints in the viewer.
  ckpt_manager: CheckpointManager | None = None
  if TRAINED_MODE and resume_path is not None:
    _ckpt_runner = runner  # pyright: ignore[reportPossiblyUnboundVariable]

    def _reload_policy(path: str):
      _ckpt_runner.load(
        path,
        load_cfg={"actor": True},
        strict=True,
        map_location=device,
      )
      if cfg.student_checkpoint_file is not None:
        student_adapter = _load_student_adapter(cfg.student_checkpoint_file, device)
        return cast(
          PolicyProtocol,
          RmaStudentPolicy(
            _ckpt_runner.alg._raw_actor,
            student_adapter,
            env=env,
            debug=cfg.student_debug,
            debug_interval=cfg.student_debug_interval,
          ),
        )
      return _ckpt_runner.get_inference_policy(device=device)

    if cfg.wandb_run_path is None:
      ckpt_dir = resume_path.parent

      def fetch_available_local() -> list[tuple[str, str]]:
        now = _time.time()
        entries: list[tuple[str, str, int]] = []
        for f in sorted(ckpt_dir.glob("*.pt")):
          try:
            step = int(f.stem.split("_")[1])
          except (IndexError, ValueError):
            step = 0
          ago = format_time_ago(int(now - f.stat().st_mtime))
          entries.append((f.name, ago, step))
        entries.sort(key=lambda x: x[2])
        return [(name, t) for name, t, _ in entries]

      ckpt_manager = CheckpointManager(
        current_name=resume_path.name,
        fetch_available=fetch_available_local,
        load_checkpoint=lambda name: _reload_policy(str(ckpt_dir / name)),
      )
    else:
      import wandb

      api = wandb.Api()
      run_path = str(cfg.wandb_run_path)
      wandb_run = api.run(run_path)
      _log_root = log_root_path  # pyright: ignore[reportPossiblyUnboundVariable]

      def fetch_available_wandb() -> list[tuple[str, str]]:
        wandb_run.load()
        now = datetime.now(tz=timezone.utc)
        entries: list[tuple[str, str, int]] = []
        for f in wandb_run.files():
          if not f.name.endswith(".pt"):
            continue
          try:
            step = int(f.name.split("_")[1].split(".")[0])
          except (IndexError, ValueError):
            step = 0
          ago = format_time_ago(
            int((now - _parse_wandb_dt(f.updated_at)).total_seconds())
          )
          entries.append((f.name, ago, step))
        entries.sort(key=lambda x: x[2])
        return [(name, t) for name, t, _ in entries]

      ckpt_manager = CheckpointManager(
        current_name=resume_path.name,
        fetch_available=fetch_available_wandb,
        load_checkpoint=lambda name: _reload_policy(
          str(get_wandb_checkpoint_path(_log_root, Path(run_path), name)[0])
        ),
        run_name=_parse_wandb_dt(wandb_run.created_at).strftime("%Y-%m-%d_%H-%M-%S"),
        run_url=wandb_run.url,
        run_status=wandb_run.state,
      )

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    ViserPlayViewer(env, policy, checkpoint_manager=ckpt_manager).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  maybe_print_top_level_help("play")

  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
