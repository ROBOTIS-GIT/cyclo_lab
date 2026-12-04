# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Kiwoong Park

"""Optional CCD workspace limit for Newton's MuJoCo Warp backend."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg


@configclass
class LimitedCCDSolverCfg(MJWarpSolverCfg):
    # Like Isaac's built-in manager, load runtime dependencies after Kit starts.
    class_type: str = "cyclo_lab.utils.mjwarp_memory_manager:LimitedCCDManager"
    nccdmax: int | None = None


def set_ccd_capacity(physics, nccdmax):
    """Apply an explicit current-run limit without changing contact/constraint buffers."""
    solver = getattr(physics, "solver_cfg", None)
    if not isinstance(solver, MJWarpSolverCfg) or solver.use_mujoco_cpu or not solver.use_mujoco_contacts:
        raise ValueError("--nccdmax requires Newton MuJoCo Warp with MuJoCo contacts")
    if nccdmax < 1:
        raise ValueError("--nccdmax must be positive")
    settings = vars(solver).copy()
    settings.pop("class_type")
    settings["nccdmax"] = nccdmax
    physics.solver_cfg = LimitedCCDSolverCfg(**settings)
