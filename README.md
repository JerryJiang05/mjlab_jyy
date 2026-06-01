![JC05P rough terrain](docs/source/_static/content/rough_terrain.png)

# JC05P mjlab

This repository is a JC05P-focused fork of mjlab. It keeps mjlab's manager-based MuJoCo Warp training stack and adds JC05P velocity-tracking tasks, RMA teacher/student runners, IsaacLab-aligned observations and rewards, and an adaptive rough-terrain curriculum.

The main tasks are:

```text
Mjlab-Velocity-Flat-JC05P-RMA
Mjlab-Velocity-Rough-JC05P-RMA
```   

The RMA teacher policy uses 141-dim proprioceptive actor observations plus a 32-dim latent encoded from a 60-dim privileged extrinsics vector. The critic uses actor observations plus privileged observations.

## Setup

Use `uv run` for commands in this repository.

```bash
git clone git@github.com:Nomimomi/jc05_mjlab.git
cd jc05_mjlab
uv run list-envs | grep JC05P
```

Training needs an NVIDIA GPU. CPU is useful for small smoke tests and playback, but full training should run on CUDA.

## Train JC05P

Flat terrain teacher training:

```bash
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --env.scene.num-envs 1024 \
  --agent.max-iterations 25000
```

Rough terrain teacher training with the adaptive terrain curriculum:

```bash
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Rough-JC05P-RMA \
  --env.scene.num-envs 512 \
  --agent.max-iterations 25000
```

The wrapper defaults to the rough RMA task and injects a conservative env count when you do not provide one:

```bash
uv run python scripts/train_jc05p_teacher.py
```

Useful overrides:

```bash
# Give the run a readable suffix in logs and W&B.
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --agent.run-name flat_teacher_full_speed

# Write logs somewhere else.
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --log-root /tmp/mjlab_logs

# Use CPU for a small debug run.
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --env.scene.num-envs 4 \
  --agent.max-iterations 2 \
  --gpu-ids None
```

Checkpoints are saved under:

```text
logs/rsl_rl/jc05p_velocity_rma_teacher/<timestamp>/model_<iter>.pt
```

## Play A Checkpoint

Use the Viser viewer for browser-based visualization:

```bash
uv run play Mjlab-Velocity-Flat-JC05P-RMA \
  --checkpoint-file logs/rsl_rl/jc05p_velocity_rma_teacher/<run>/model_1000.pt \
  --viewer viser \
  --num-envs 8 \
  --no-terminations True
```

For rough terrain:

```bash
uv run play Mjlab-Velocity-Rough-JC05P-RMA \
  --checkpoint-file logs/rsl_rl/jc05p_velocity_rma_teacher/2026-05-28_11-40-45/model_9999.pt \
  --viewer viser \
  --num-envs 8 \
  --no-terminations True
```

If GPU memory is tight during playback, run on CPU:

```bash
uv run play Mjlab-Velocity-Flat-JC05P-RMA \
  --checkpoint-file logs/rsl_rl/jc05p_velocity_rma_teacher/<run>/model_1000.pt \
  --viewer viser \
  --num-envs 1 \
  --device cpu \
  --no-terminations True
```

The Viser viewer supports checkpoint hot-swapping from the same checkpoint directory. For quick MDP sanity checks without a trained policy:

```bash
uv run play Mjlab-Velocity-Flat-JC05P-RMA --agent zero --viewer viser --num-envs 1
uv run play Mjlab-Velocity-Flat-JC05P-RMA --agent random --viewer viser --num-envs 1
```

## Weights & Biases

The default logger is W&B. Log in once before training:

```bash
uv run wandb login
```

Choose a project, run name, and tags from the CLI:

```bash
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --env.scene.num-envs 1024 \
  --agent.max-iterations 25000 \
  --agent.wandb-project jc05_mjlab \
  --agent.run-name flat_teacher_full_speed \
  --agent.wandb-tags jc05p flat rma_teacher
```

By default, checkpoints are uploaded to W&B when they are saved. To keep metric logging but avoid uploading model files:

```bash
uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --agent.upload-model False
```

To disable online W&B logging for local debugging:

```bash
WANDB_MODE=offline uv run python scripts/train_jc05p_teacher.py \
  Mjlab-Velocity-Flat-JC05P-RMA \
  --env.scene.num-envs 16 \
  --agent.max-iterations 10
```

Play directly from a W&B run by passing the run path. If no checkpoint name is provided, mjlab downloads the latest `model_*.pt` from that run:

```bash
uv run play Mjlab-Velocity-Flat-JC05P-RMA \
  --checkpoint-file logs/rsl_rl/jc05p_velocity_rma_teacher/2026-05-27_23-58-40/model_15700.pt \
  --viewer viser \
  --num-envs 8 \
  --no-terminations True
```

To load a specific checkpoint from W&B:

```bash
uv run play Mjlab-Velocity-Flat-JC05P-RMA \
  --wandb-run-path <entity>/jc05_mjlab/<run_id> \
  --wandb-checkpoint-name model_5000.pt \
  --viewer viser \
  --num-envs 8
```

## Current JC05P Training Details

Command sampling starts from the full range:

```text
lin_vel_x: [-0.8, 0.8]
lin_vel_y: [-0.4, 0.4]
ang_vel_z: [-0.2, 0.2]
```

Flat training has no terrain curriculum. Rough training uses an adaptive terrain-particle curriculum inspired by automatic terrain curriculum learning: each particle is a `(terrain_type, terrain_level)` pair, traversability is estimated from projected speed along the command direction, and resets are biased toward particles whose traversability is in the target challenge band `[0.5, 0.9]`.

PPO is configured with:

```text
num_steps_per_env = 24
num_learning_epochs = 5
num_mini_batches = 4
learning_rate = 1e-3
init_std = 1.0
entropy_coef = 0.01
save_interval = 100
```

Observation layout:

```text
actor:      141 dims
privileged:  60 dims
critic:     201 dims = actor + privileged
policy MLP input: 173 dims = actor + 32-dim teacher latent
```

## Development

```bash
make check      # format, lint, ty, pyright
make test-fast  # targeted fast tests
make test       # full test suite
```

## Upstream

This fork is based on [mujocolab/mjlab](https://github.com/mujocolab/mjlab), which combines Isaac Lab-style manager APIs with MuJoCo Warp. Upstream documentation is available at [mujocolab.github.io/mjlab](https://mujocolab.github.io/mjlab/).

## License

mjlab is licensed under the [Apache License, Version 2.0](LICENSE). Some utilities under `src/mjlab/utils/lab_api/` are forked from NVIDIA Isaac Lab and retain their original BSD-3-Clause license headers.
