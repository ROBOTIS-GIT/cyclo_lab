# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Kiwoong Park

"""Optional CCD workspace limit for Newton's MuJoCo Warp backend."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg


@configclass
class LimitedCCDSolverCfg(MJWarpSolverCfg):
    # Resolved by name after Kit starts, like Isaac's built-in manager; see __getattr__.
    class_type: str = "cyclo_lab.utils.newton_ccd:LimitedCCDManager"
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


def __getattr__(name):
    # The manager imports the physics runtime, which must not load before Kit starts,
    # so it is defined on first lookup rather than at import.
    if name != "LimitedCCDManager":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

    class LimitedCCDManager(NewtonMJWarpManager):
        @classmethod
        def _create_solver(cls, model, solver_cfg):
            solver = super()._create_solver(model, solver_cfg)
            # Newton does not expose nccdmax in its constructor. Warp allocates the
            # CCD workspaces when stepping/capturing, after this manager creates data.
            data = solver.mjw_data
            capacity = data.nworld * solver_cfg.nccdmax
            if capacity > data.naconmax:
                raise ValueError("--nccdmax exceeds the contact capacity per environment")
            data.naccdmax = capacity
            return solver

    globals()[name] = LimitedCCDManager
    return LimitedCCDManager
