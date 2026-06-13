"""Tests for the 2-scale SDE substrate (Phase-0 exit-checklist item).

Verifies: Euler–Maruyama solve shape/finiteness/determinism; diffusion genuinely
injects variance (vs a zero-noise control); drift coupling propagates fast→slow;
Ogata thinning reproduces Poisson statistics; the full drift+diffusion+jump model
runs and its jump count responds to the intensity.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biotwin.dynamics_core.sde import (
    TwoScaleParams,
    TwoScaleToyModel,
    constant_rate,
    diffusion,
    drift,
    integrate_sde,
    sample_thinned_times,
)


# --------------------------------------------------------------------------- #
# integrate_sde
# --------------------------------------------------------------------------- #
def test_integrate_shape_and_finite():
    p = TwoScaleParams()
    ts = jnp.linspace(0.0, 5.0, 50)
    ys = integrate_sde(
        lambda t, y, a: drift(t, y, p),
        lambda t, y, a: diffusion(t, y, p),
        y0=jnp.array([1.0, 0.5]),
        t0=0.0, t1=5.0, save_ts=ts, key=jax.random.PRNGKey(0),
    )
    assert ys.shape == (50, 2)
    assert bool(jnp.all(jnp.isfinite(ys)))


def test_integrate_deterministic_given_key():
    p = TwoScaleParams()
    ts = jnp.linspace(0.0, 3.0, 20)
    f = lambda t, y, a: drift(t, y, p)
    g = lambda t, y, a: diffusion(t, y, p)
    a = integrate_sde(f, g, jnp.array([0.0, 0.0]), 0.0, 3.0, ts, jax.random.PRNGKey(7))
    b = integrate_sde(f, g, jnp.array([0.0, 0.0]), 0.0, 3.0, ts, jax.random.PRNGKey(7))
    c = integrate_sde(f, g, jnp.array([0.0, 0.0]), 0.0, 3.0, ts, jax.random.PRNGKey(8))
    np.testing.assert_allclose(np.asarray(a), np.asarray(b))
    assert not np.allclose(np.asarray(a), np.asarray(c))


def test_diffusion_injects_variance():
    """Endpoint variance across seeds must be ~0 with sigma=0 and clearly >0 with noise."""
    ts = jnp.array([4.0])

    def endpoint_var(p, n=40):
        f = lambda t, y, a: drift(t, y, p)
        g = lambda t, y, a: diffusion(t, y, p)
        ends = [
            integrate_sde(f, g, jnp.array([0.0, 0.0]), 0.0, 4.0, ts,
                          jax.random.PRNGKey(i))[-1]
            for i in range(n)
        ]
        return float(np.var(np.asarray(ends)[:, 0]))  # x_fast variance

    noiseless = endpoint_var(TwoScaleParams(sigma_fast=0.0, sigma_slow=0.0))
    noisy = endpoint_var(TwoScaleParams(sigma_fast=0.4, sigma_slow=0.05))
    assert noiseless < 1e-6
    assert noisy > 1e-2


def test_drift_coupling_fast_to_slow():
    """With up_gain>0 and a positive fast set-point, the slow state should be
    driven upward relative to up_gain=0 (bottom-up aggregation)."""
    ts = jnp.array([20.0])
    coupled = TwoScaleParams(mu_fast=1.0, up_gain=0.05, sigma_fast=0.0, sigma_slow=0.0)
    uncoupled = TwoScaleParams(mu_fast=1.0, up_gain=0.0, sigma_fast=0.0, sigma_slow=0.0)
    f_c = lambda t, y, a: drift(t, y, coupled)
    g_c = lambda t, y, a: diffusion(t, y, coupled)
    f_u = lambda t, y, a: drift(t, y, uncoupled)
    g_u = lambda t, y, a: diffusion(t, y, uncoupled)
    k = jax.random.PRNGKey(0)
    slow_c = float(integrate_sde(f_c, g_c, jnp.array([0.0, 0.0]), 0.0, 20.0, ts, k)[-1, 1])
    slow_u = float(integrate_sde(f_u, g_u, jnp.array([0.0, 0.0]), 0.0, 20.0, ts, k)[-1, 1])
    assert slow_c > slow_u + 0.05


# --------------------------------------------------------------------------- #
# thinning
# --------------------------------------------------------------------------- #
def test_thinning_recovers_poisson_mean():
    rate, T, n = 2.0, 5.0, 400          # expected jumps = 10
    counts = [
        len(sample_thinned_times(constant_rate(rate), 0.0, T, lam_max=rate,
                                 key=jax.random.PRNGKey(i)))
        for i in range(n)
    ]
    mean = float(np.mean(counts))
    assert abs(mean - rate * T) < 1.0     # within ~3 SE (sd ~ sqrt(10)/sqrt(400)=0.16)


def test_thinning_rejects_intensity_above_bound():
    with pytest.raises(ValueError, match="thinning bound"):
        sample_thinned_times(constant_rate(5.0), 0.0, 1.0, lam_max=1.0,
                             key=jax.random.PRNGKey(0))


def test_thinning_zero_rate_no_jumps():
    assert sample_thinned_times(constant_rate(0.0), 0.0, 10.0, lam_max=1.0,
                                key=jax.random.PRNGKey(0)) == []


# --------------------------------------------------------------------------- #
# full model
# --------------------------------------------------------------------------- #
def test_model_simulate_runs_and_is_finite():
    model = TwoScaleToyModel()
    traj = model.simulate(jnp.array([0.0, 0.0]), 0.0, 10.0,
                          jax.random.PRNGKey(0), n_save=100)
    assert traj.ts.shape == (100,)
    assert traj.ys.shape == (100, 2)
    assert bool(jnp.all(jnp.isfinite(traj.ys)))
    assert traj.n_jumps >= 0


def test_model_simulate_deterministic_given_key():
    model = TwoScaleToyModel()
    a = model.simulate(jnp.array([0.0, 0.0]), 0.0, 3.0, jax.random.PRNGKey(3), n_save=20)
    b = model.simulate(jnp.array([0.0, 0.0]), 0.0, 3.0, jax.random.PRNGKey(3), n_save=20)
    np.testing.assert_allclose(np.asarray(a.ys), np.asarray(b.ys))
    assert a.jump_times == b.jump_times


def test_model_jump_count_responds_to_intensity():
    """Higher baseline hazard -> more jumps on average. (Kept light: per-event
    diffeqsolve dispatch is the Phase-0 bottleneck; production batches via scan.)"""
    def mean_jumps(lam_base, n=6):
        m = TwoScaleToyModel(lam_base=lam_base)
        return np.mean([
            m.simulate(jnp.array([0.0, 0.0]), 0.0, 6.0,
                       jax.random.PRNGKey(i), n_save=15).n_jumps
            for i in range(n)
        ])
    low = mean_jumps(0.02)
    high = mean_jumps(2.0)
    assert high > low
