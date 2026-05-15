"""Train JC05P velocity task teacher policy (RMA Step 1).

Thin wrapper around ``mjlab.scripts.train`` that pre-selects the JC05P
rough-terrain RMA task ID.  Pass ``Mjlab-Velocity-Flat-JC05P-RMA`` as the first
positional argument to switch to flat terrain.  All other ``train.py``
flags work as normal.

Usage::

    # Rough terrain (default)
    uv run python scripts/train_jc05p_teacher.py

    # Flat terrain
    uv run python scripts/train_jc05p_teacher.py Mjlab-Velocity-Flat-JC05P-RMA

    # With extra flags
    uv run python scripts/train_jc05p_teacher.py \\
        Mjlab-Velocity-Rough-JC05P-RMA \\
        --agent.max-iterations 10000

  By default this wrapper sets ``--env.scene.num_envs 2048`` for safer GPU memory
  usage. Override it explicitly to use a different value.
"""

import sys

_DEFAULT_TASK = "Mjlab-Velocity-Rough-JC05P-RMA"
_DEFAULT_NUM_ENVS = "2048"


def _maybe_inject_task() -> None:
  """Inject the default task ID when the caller did not provide one."""
  if not sys.argv[1:] or sys.argv[1].startswith("--"):
    sys.argv.insert(1, _DEFAULT_TASK)


def _has_num_envs_arg(argv: list[str]) -> bool:
  prefixes = (
    "--env.scene.num_envs",
    "--env.scene.num-envs",
  )
  return any(arg == p or arg.startswith(f"{p}=") for arg in argv for p in prefixes)


def _maybe_inject_num_envs() -> None:
  """Inject a conservative default env count unless the user overrides it."""
  if _has_num_envs_arg(sys.argv[1:]):
    return
  sys.argv.extend(["--env.scene.num_envs", _DEFAULT_NUM_ENVS])


if __name__ == "__main__":
  _maybe_inject_task()
  _maybe_inject_num_envs()
  from mjlab.scripts.train import main

  main()
