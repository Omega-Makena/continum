"""Microenvironment reaction-diffusion fields on a spatial grid.

Tissues are organised by diffusible fields — morphogens that pattern fate, oxygen
and nutrients delivered by vessels, secreted signals. These live on a 2-D grid and
evolve by reaction-diffusion (diffusion + production − decay), coupled to the cell
agents: cells *sample* the field at their position and *deposit* into it (secretion,
oxygen consumption). This hybrid discrete-cell / continuum-field coupling is the
backbone of the tissue level; ECM, vasculature, and patterning all build on it.

No-flux (Neumann) boundaries. All operations are fixed-shape and jit-friendly.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


class Grid(eqx.Module):
    """Spatial grid geometry: an n×n lattice with spacing dx, origin at a corner."""

    n: int = eqx.field(static=True)
    dx: float = 1.0
    origin: tuple = (-8.0, -8.0)

    @property
    def extent(self) -> float:
        return self.n * self.dx


def laplacian(f: Float[Array, "n n"], dx: float) -> Float[Array, "n n"]:
    """5-point Laplacian with no-flux (edge-padded) boundaries."""
    fp = jnp.pad(f, 1, mode="edge")
    return (
        fp[2:, 1:-1] + fp[:-2, 1:-1] + fp[1:-1, 2:] + fp[1:-1, :-2] - 4.0 * fp[1:-1, 1:-1]
    ) / (dx ** 2)


def rd_step(
    field: Float[Array, "n n"],
    *,
    diffusion: float,
    decay: float,
    source: Float[Array, "n n"],
    dx: float,
    dt: float,
) -> Float[Array, "n n"]:
    """One explicit reaction-diffusion step: df = (D·∇²f − decay·f + source) dt."""
    return jnp.clip(
        field + dt * (diffusion * laplacian(field, dx) - decay * field + source),
        0.0, None,
    )


def _indices(pos: Float[Array, "M 2"], grid: Grid):
    gi = jnp.clip(jnp.round((pos[:, 0] - grid.origin[0]) / grid.dx), 0, grid.n - 1).astype(jnp.int32)
    gj = jnp.clip(jnp.round((pos[:, 1] - grid.origin[1]) / grid.dx), 0, grid.n - 1).astype(jnp.int32)
    return gi, gj


def sample(field: Float[Array, "n n"], pos: Float[Array, "M 2"], grid: Grid) -> Float[Array, " M"]:
    """Read the field value at each cell position (nearest grid node)."""
    gi, gj = _indices(pos, grid)
    return field[gi, gj]


def deposit(
    field: Float[Array, "n n"],
    pos: Float[Array, "M 2"],
    amount: Float[Array, " M"],
    alive: Bool[Array, " M"],
    grid: Grid,
) -> Float[Array, "n n"]:
    """Scatter-add a per-cell `amount` into the grid node under each live cell
    (e.g. secretion, or negative for consumption)."""
    gi, gj = _indices(pos, grid)
    lin = gi * grid.n + gj
    flat = field.reshape(-1)
    flat = flat.at[lin].add(amount * alive.astype(field.dtype))
    return flat.reshape(field.shape)


def gradient_at(field: Float[Array, "n n"], pos: Float[Array, "M 2"], grid: Grid) -> Float[Array, "M 2"]:
    """Central-difference field gradient sampled at each cell (for chemotaxis)."""
    fp = jnp.pad(field, 1, mode="edge")
    gx = (fp[2:, 1:-1] - fp[:-2, 1:-1]) / (2.0 * grid.dx)
    gy = (fp[1:-1, 2:] - fp[1:-1, :-2]) / (2.0 * grid.dx)
    gi, gj = _indices(pos, grid)
    return jnp.stack([gx[gi, gj], gy[gi, gj]], axis=-1)


def zeros(grid: Grid) -> Float[Array, "n n"]:
    return jnp.zeros((grid.n, grid.n))
