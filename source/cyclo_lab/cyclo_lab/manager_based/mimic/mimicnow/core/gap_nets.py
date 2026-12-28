# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) tools/fit_leg_gap.py and tools/fit_body_gaps.py.
# See LICENSE.mimicnow for the upstream Apache-2.0 license.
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
# Author: Eunsung Kim

"""Fit the gap networks of ``self_collision``: joint angles -> signed distance of the robot's collision bodies.

* ``leg_gap_net.pt``: the smallest gap between a left-leg and a right-leg body, from the twelve leg joints;
* ``body_gap_net.pt``: the gap of every colliding body pair that the library brings within 10 cm.

Labels are MuJoCo's ``mj_geomDistance`` on the MJCF's collision geoms, clipped to [-0.08, 0.10] m, on frames of the
motion library with Gaussian joint noise plus poses drawn uniformly in the joint limits. Labelling runs on the CPU.
"""
import multiprocessing as mp
import os
import time
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch

from .robot import JOINT_NAMES, NUM_J
from .self_collision import BodyGapNet, LegGapNet

RANGE = (-0.08, 0.10)
DMAX = RANGE[1]
LEG_JOINTS = [i for i, n in enumerate(JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))]
_M = {}


def _is_leg(name, side):
    return side in name and any(k in name for k in ("hip", "knee", "ankle"))


def collision_pairs(model):
    """Body pairs that MuJoCo lets collide: both have collision geoms and neither is the other's parent link."""
    geoms = {}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] and (model.geom_contype[g] or model.geom_conaffinity[g]):
            geoms.setdefault(int(model.geom_bodyid[g]), []).append(g)
    weld, parent = model.body_weldid, model.body_parentid
    excluded = {frozenset((int(s) >> 16, int(s) & 0xFFFF)) for s in model.exclude_signature}
    pairs = []
    for a in geoms:
        for b in geoms:
            wa, wb = weld[a], weld[b]
            if (a < b and wa != wb and weld[parent[wa]] != wb and weld[parent[wb]] != wa
                    and frozenset((a, b)) not in excluded):
                pairs.append((a, b))
    return pairs, geoms


def _init(m):
    pairs, geoms = collision_pairs(m)
    rows = [(x, y, k) for k, (a, b) in enumerate(pairs) for x in geoms[a] for y in geoms[b]]
    sides = [(_is_leg(m.body(a).name, "left"), _is_leg(m.body(a).name, "right"),
              _is_leg(m.body(b).name, "left"), _is_leg(m.body(b).name, "right")) for a, b in pairs]
    legs = [k for k, (al, ar, bl, br) in enumerate(sides) if (al and br) or (ar and bl)]
    ga, gb, pair = np.array(rows).T
    _M.update(m=m, d=mujoco.MjData(m), ga=ga, gb=gb, pair=pair, count=len(pairs), legs=legs, rng=np.random.default_rng(0),
              reach=m.geom_rbound[ga] + m.geom_rbound[gb], adr=[m.joint(n).qposadr[0] for n in JOINT_NAMES])


def _distance(m, d, a, b, rng):
    s = mujoco.mj_geomDistance(m, d, a, b, DMAX, None)
    if s != 0:
        return s
    # The solver can return a false zero for separate meshes: repeat with one mesh moved by about 0.1 mm or more.
    x = d.geom_xpos[b].copy()
    for t in range(20):
        d.geom_xpos[b] = x + rng.normal(size=3) * 1e-4 * (1 + t)
        s = mujoco.mj_geomDistance(m, d, a, b, DMAX, None)
        if s != 0:
            break
    d.geom_xpos[b] = x
    return s


def _labels(q_all, columns=None):
    """Gap of every body pair per pose; with ``columns``: of those pairs, then the smallest gap between the legs."""
    m, d, ga, gb, pair, reach = (_M[k] for k in ("m", "d", "ga", "gb", "pair", "reach"))
    out = np.full((len(q_all), _M["count"]), DMAX, np.float32)
    d.qpos[:] = m.qpos0
    for row, q in zip(out, q_all):
        d.qpos[_M["adr"]] = q
        mujoco.mj_kinematics(m, d)
        for j in (np.linalg.norm(d.geom_xpos[ga] - d.geom_xpos[gb], axis=1) - reach < DMAX).nonzero()[0]:
            row[pair[j]] = min(row[pair[j]], _distance(m, d, int(ga[j]), int(gb[j]), _M["rng"]))
    return out if columns is None else np.concatenate((out[:, columns], out[:, _M["legs"]].min(1, keepdims=True)), 1)


def _fit(net, X, Y, Xv, Yv, lo, hi, steps, label):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, Xv, Yv = (t.to(dev) for t in (X, Y.clamp(*RANGE), Xv, Yv.clamp(*RANGE)))
    net.lo.copy_(lo)
    net.span.copy_(hi - lo)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (8192,), device=dev)
        y = Y[i]
        loss = ((1. + 4. * (y < 0.06)) * torch.nn.functional.smooth_l1_loss(net(X[i]), y, beta=0.005, reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        near = Yv < 0.06
        error = float((net(Xv) - Yv).abs()[near].mean()) if bool(near.any()) else 0.
    print(f"[INFO] {label} gap network: validation error below 6 cm {1e3 * error:.2f} mm", flush=True)
    return {"state": {k: v.cpu() for k, v in net.state_dict().items()}, "near_contact_error_m": error}


def fit(q, limits, mjcf_path, out_dir, samples=2_000_000, steps=20_000, workers=None):
    """``q``: joint angles of every library frame (N, NUM_J); ``limits``: (lo, hi) of the joints."""
    started = time.monotonic()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    q = np.asarray(q, np.float32)
    lo, hi = (torch.as_tensor(x, dtype=torch.float32) for x in limits)
    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    names = [(m.body(a).name, m.body(b).name) for a, b in collision_pairs(m)[0]]

    def sample(n):
        near = torch.from_numpy(q[rng.choice(len(q), n - n // 8)])
        near = near + torch.randn_like(near) * torch.from_numpy(
            rng.choice(np.float32([0., 0.05, 0.1, 0.2, 0.3]), (len(near), 1)))
        return torch.cat((near, lo + (hi - lo) * torch.rand(n // 8, NUM_J))).clamp(lo, hi)

    X, Xv = sample(samples), sample(samples // 10)
    # fork: the workers only use NumPy and MuJoCo, must not import the training stack again, and share the parent's
    # model (each loading the meshes itself would take about 0.5 GB per worker).
    with mp.get_context("fork").Pool(workers or min(os.cpu_count() or 1, 32), _init, (m,)) as pool:
        def label(Z, columns=None):
            chunks = np.array_split(Z.numpy().astype(np.float64), max(1, len(Z) // 2000))
            return torch.from_numpy(np.concatenate(pool.map(partial(_labels, columns=columns), chunks)))
        reference = label(torch.from_numpy(q[:: max(1, len(q) // 200_000)]))
        keep = (reference.amin(0) < DMAX - 1e-3).nonzero().flatten()
        # Keep only the used pairs of the samples: all of them would take several GB.
        Y, Yv = label(X, keep.numpy()), label(Xv, keep.numpy())
    print(f"[INFO] Gap labels: {len(X):,} poses, {len(names)} body pairs, {time.monotonic() - started:.0f} s", flush=True)
    out_dir = Path(out_dir)
    torch.save(_fit(LegGapNet(), X[:, LEG_JOINTS], Y[:, -1], Xv[:, LEG_JOINTS], Yv[:, -1],
                    lo[LEG_JOINTS], hi[LEG_JOINTS], 2 * steps, "Leg"), out_dir / "leg_gap_net.pt")
    Y, Yv = Y[:, :-1], Yv[:, :-1]
    # Pairs that no pose separates (bodies two joints apart) stay in the file but carry no cost.
    structural = (torch.maximum(Y.amax(0), Yv.amax(0)) < 0.03).nonzero().flatten().tolist()
    net = BodyGapNet(len(keep))
    fitted = _fit(net, X, Y, Xv, Yv, lo, hi, steps, "Body")
    torch.save(fitted | {"n_pairs": len(keep), "width": 512, "pair_names": [names[int(i)] for i in keep],
                         "structural": structural}, out_dir / "body_gap_net.pt")
    print(f"[INFO] Gap networks: {len(keep)} body pairs, {time.monotonic() - started:.0f} s", flush=True)
