"""Tests for the microenvironment reaction-diffusion fields."""

import jax.numpy as jnp
import numpy as np

from biotwin.tissue.fields import (
    Grid,
    deposit,
    gradient_at,
    laplacian,
    rd_step,
    sample,
    zeros,
)

GRID = Grid(n=17, dx=1.0, origin=(-8.0, -8.0))   # node (8,8) is the origin (0,0)


def test_deposit_then_sample_roundtrip():
    field = zeros(GRID)
    pos = jnp.array([[0.0, 0.0], [3.0, -2.0]])
    alive = jnp.array([True, True])
    field = deposit(field, pos, jnp.array([5.0, 2.0]), alive, GRID)
    vals = np.asarray(sample(field, pos, GRID))
    assert vals[0] == 5.0 and vals[1] == 2.0


def test_dead_cell_deposits_nothing():
    field = zeros(GRID)
    pos = jnp.array([[0.0, 0.0]])
    field = deposit(field, pos, jnp.array([5.0]), jnp.array([False]), GRID)
    assert float(jnp.sum(field)) == 0.0


def test_diffusion_spreads_and_conserves_mass():
    field = zeros(GRID).at[8, 8].set(10.0)
    m0 = float(jnp.sum(field))
    for _ in range(20):
        field = rd_step(field, diffusion=0.2, decay=0.0,
                        source=zeros(GRID), dx=1.0, dt=0.1)
    assert float(field[8, 9]) > 0.0                 # spread to neighbour
    assert float(field[8, 8]) < 10.0                # centre dropped
    assert abs(float(jnp.sum(field)) - m0) < 1e-3   # no-flux conserves mass (decay=0)


def test_rd_reaches_steady_gradient_from_source():
    src = zeros(GRID).at[8, 8].set(5.0)             # fixed source at origin
    field = zeros(GRID)
    for _ in range(400):
        field = rd_step(field, diffusion=1.0, decay=0.2, source=src, dx=1.0, dt=0.05)
    near = float(sample(field, jnp.array([[1.0, 0.0]]), GRID)[0])
    far = float(sample(field, jnp.array([[6.0, 0.0]]), GRID)[0])
    assert near > far > 0.0                          # monotone decreasing gradient


def test_gradient_points_up_a_linear_field():
    # field increasing along +x -> gradient ~ (+,0)
    xs = jnp.arange(GRID.n, dtype=jnp.float32)[:, None] * jnp.ones((1, GRID.n))
    grad = np.asarray(gradient_at(xs, jnp.array([[0.0, 0.0]]), GRID))
    assert grad[0, 0] > 0.9 and abs(grad[0, 1]) < 1e-5


def test_laplacian_zero_on_constant():
    f = jnp.full((GRID.n, GRID.n), 3.0)
    assert float(jnp.max(jnp.abs(laplacian(f, 1.0)))) < 1e-5
