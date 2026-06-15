"""Tissue architecture & apical-basal polarity.

Epithelial tissues are organised on a **basement membrane**: cells anchor to it and
form a polarised monolayer, with a basal surface toward the membrane and an apical
surface toward the lumen. Here the basement membrane is a plane at y = membrane_y;
cells are pulled to a resting height above it (so they settle into a sheet rather
than a clump), and each cell's apical-basal axis is the membrane normal.

`basement_force` is applied through `cell_step`'s `extra_force`; `apical_basal_axis`
is the polarity read-out (generalises to the local normal for a curved membrane).
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


def basement_force(
    pos: Float[Array, "M 2"],
    alive: Bool[Array, " M"],
    *,
    membrane_y: float,
    rest_height: float,
    strength: float,
) -> Float[Array, "M 2"]:
    """Anchorage force pulling each cell toward the resting height above the
    basement membrane (a spring in y toward membrane_y + rest_height), forming a
    monolayer. No lateral (x) component."""
    target = membrane_y + rest_height
    fy = -strength * (pos[:, 1] - target)
    fx = jnp.zeros_like(fy)
    f = jnp.stack([fx, fy], axis=-1)
    return f * alive[:, None].astype(pos.dtype)


def apical_basal_axis(
    pos: Float[Array, "M 2"],
    *,
    membrane_normal: tuple = (0.0, 1.0),
) -> Float[Array, "M 2"]:
    """Per-cell apical-basal polarity unit vector (apical points away from the
    basement membrane, i.e. along its outward normal)."""
    m = pos.shape[0]
    nrm = jnp.asarray(membrane_normal, dtype=pos.dtype)
    nrm = nrm / (jnp.linalg.norm(nrm) + 1e-9)
    return jnp.broadcast_to(nrm, (m, 2))
