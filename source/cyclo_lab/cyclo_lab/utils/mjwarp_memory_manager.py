# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Kiwoong Park

"""Set Newton's optional CCD workspace limit before physics graph capture."""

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
