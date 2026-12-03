"""Stand-in for mujoco_py, on PYTHONPATH only for the image jobs (scripts/submit_img_rl.sh).

robomimic 0.3.0's robosuite wrapper does `import mujoco_py` at module level, but only uses
mujoco_py.builder.MujocoException (EnvRobosuite.rollout_exceptions, never called by flowq/img_rl.py).
robosuite 1.4.1 itself simulates and renders with the `mujoco` package, so the old MuJoCo 2.1
bindings are not needed.
"""


class _Builder:
    class MujocoException(Exception):
        pass


builder = _Builder()
