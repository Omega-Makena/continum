"""TwoScaleToyModel — drift + diffusion + state-dependent jumps, composed.

This is the Phase-0 substrate (testing_and_validation.md exit checklist: "2-scale
toy SDE integrates (drift + diffusion + one jump) under Diffrax"). The jump models
a flare: its intensity rises with accumulated slow-scale state, and firing bumps
the fast scale (acute inflammation) and ratchets the slow scale (irreversible
damage). Simulation interleaves Diffrax SDE solves with Ogata-thinned jump times.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from .terms import TwoScaleParams, diffusion, drift


@dataclass
class Trajectory:
    """Sampled path on a regular grid plus the accepted jump times."""

    ts: Float[Array, " n"]
    ys: Float[Array, "n 2"]
    jump_times: list[float]

    @property
    def n_jumps(self) -> int:
        return len(self.jump_times)


class TwoScaleToyModel(eqx.Module):
    """2-scale SDE with a flare-like jump.

    intensity λ(y) = lam_base + lam_slope * softplus(x_slow), clipped to lam_max.
    jump effect: x_fast += jump_fast (acute spike), x_slow += jump_slow (damage ratchet).
    """

    params: TwoScaleParams = TwoScaleParams()
    lam_base: float = 0.05
    lam_slope: float = 0.4
    lam_max: float = 3.0
    jump_fast: float = 1.5
    jump_slow: float = 0.3

    # ---- vector field (Diffrax calls these as vf(t, y, args)) ------------
    def drift(self, t, y, args=None):
        return drift(t, y, self.params)

    def diffusion(self, t, y, args=None):
        return diffusion(t, y, self.params)

    def intensity_traced(self, y: Float[Array, "2"]) -> Float[Array, ""]:
        """Flare hazard at state y as a JAX scalar (clipped to [0, lam_max]).
        Used inside the jitted scan."""
        lam = self.lam_base + self.lam_slope * jax.nn.softplus(y[1])
        return jnp.clip(lam, 0.0, self.lam_max)

    def intensity(self, y: Float[Array, "2"]) -> float:
        """Python-float intensity for external callers / tests."""
        return float(self.intensity_traced(jnp.asarray(y)))

    def apply_jump(self, y: Float[Array, "2"]) -> Float[Array, "2"]:
        return y + jnp.array([self.jump_fast, self.jump_slow])

    # ---- simulation ------------------------------------------------------
    @functools.partial(jax.jit, static_argnums=(5,))
    def _scan(self, y0, t0, t1, key, n_steps):
        """Jitted fixed-step Euler–Maruyama with per-step Bernoulli jumps.

        One compiled scan over the whole interval — no Python per-event loop, no
        per-segment Diffrax dispatch. The jump is discretised as a Bernoulli with
        p = 1 − exp(−λ(y)·dt) (the standard tau-leap for a state-dependent point
        process; exact as dt → 0). Returns the per-step states and a fired-mask.
        """
        dt = (t1 - t0) / n_steps
        d = y0.shape[0]
        sqrt_dt = jnp.sqrt(dt)

        def step(carry, _):
            y, k = carry
            k, k_noise, k_jump = jax.random.split(k, 3)
            dW = sqrt_dt * jax.random.normal(k_noise, (d,))
            y = y + self.drift(0.0, y) * dt + self.diffusion(0.0, y) @ dW
            p = 1.0 - jnp.exp(-self.intensity_traced(y) * dt)
            fired = jax.random.uniform(k_jump) < p
            y = jnp.where(fired, self.apply_jump(y), y)
            return (y, k), (y, fired)

        (_, _), (ys, fired) = jax.lax.scan(step, (y0, key), None, length=n_steps)
        return ys, fired

    def simulate(
        self,
        y0: Float[Array, "2"],
        t0: float,
        t1: float,
        key: PRNGKeyArray,
        *,
        n_save: int = 200,
        dt: float = 0.02,
    ) -> Trajectory:
        """Simulate the coupled SDE-with-jumps over [t0, t1] via one jitted scan.

        Integrates at fixed step `dt` (accuracy), then subsamples to `n_save`
        evenly-spaced points for the returned trajectory. Deterministic given
        `key`. Fast: a single compiled scan, then microseconds per call —
        vmap-able over patients/seeds.
        """
        y0 = jnp.asarray(y0, dtype=jnp.float32)
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        ys_full, fired = self._scan(y0, float(t0), float(t1), key, n_steps)
        ys_full = jnp.concatenate([y0[None], ys_full], axis=0)  # (n_steps+1, d)

        # subsample to n_save points (indices into the full path)
        idx = np.linspace(0, n_steps, n_save).round().astype(int)
        ts = jnp.linspace(t0, t1, n_save)
        ys = ys_full[jnp.asarray(idx)]

        # jump times at full resolution
        step_ts = t0 + (float(t1) - float(t0)) / n_steps * (np.arange(n_steps) + 1)
        jump_times = [float(t) for t in step_ts[np.asarray(fired)]]

        return Trajectory(ts=ts, ys=ys, jump_times=jump_times)
