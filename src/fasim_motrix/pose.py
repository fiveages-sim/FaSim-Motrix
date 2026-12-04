"""Runtime pose / DoF helpers after SceneData creation."""

from __future__ import annotations

import math

import numpy as np


def wrap_revolute_dof_pos(model, data, *, period: float = 2.0 * math.pi) -> int:
    """Wrap 1-DoF hinge positions into ``(-π, π]``.

    FaSim USD / usd2msd often stores hinge rest poses as ``±2π`` (same SE(3) as
    ``0``). PositionActuator targets default to ``0``, so the controller fights
    the wrapped-equivalent angle (e.g. Golf ``head_joint1`` tilts). Rewriting
    ``q`` into the principal range removes that bias for head, wheels, etc.

    Returns the number of joints whose DoF position changed.
    """
    half = 0.5 * period
    changed = 0
    for name in model.joint_names:
        joint = model.get_joint(name)
        if joint.num_dof_pos != 1:
            continue
        q = float(np.asarray(joint.get_dof_pos(data), dtype=np.float64).reshape(-1)[0])
        q_wrapped = (q + half) % period - half
        if abs(q_wrapped - q) < 1e-9:
            continue
        joint.set_dof_pos(data, np.asarray([q_wrapped], dtype=np.float64))
        changed += 1
        short = name.rsplit("/", 1)[-1]
        print(f"wrap dof: {short}  {q:+.6f} -> {q_wrapped:+.6f}")
    return changed
