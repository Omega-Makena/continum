"""SDE term builders for a 2-scale biological toy.

State layout: y = [x_fast, x_slow] (each scalar in the toy; the design generalises
to per-scale vectors). The drift encodes local dynamics plus the ScaleCoupling
(bottom-up aggregation Up, top-down modulation Down) of dynamics_core.md §3. The
diffusion is per-scale (diagonal) continuous biological noise.

These are pure functions of (t, y, params) so they slot directly into Diffrax
terms and remain JIT-friendly.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class TwoScaleParams(eqx.Module):
    """Mechanistic parameters of the 2-scale toy. In production these are pulled
    from the ParameterRegistry (with units/sources); here they are the toy values
    a Phase-0 calibration would populate."""

    # local relaxation rates (1/time) — fast relaxes quickly, slow slowly
    k_fast: float = 2.0
    k_slow: float = 0.05
    # set-points the local dynamics relax toward
    mu_fast: float = 0.0
    mu_slow: float = 0.0
    # coupling: top-down (slow modulates fast set-point) and bottom-up (fast
    # accumulation drives slow drift)
    down_gain: float = 0.5     # slow -> fast
    up_gain: float = 0.02      # fast -> slow
    # diffusion (noise std per unit sqrt-time), per scale
    sigma_fast: float = 0.3
    sigma_slow: float = 0.05

    @property
    def dim(self) -> int:
        return 2


def drift(t: Float[Array, ""], y: Float[Array, "2"], p: TwoScaleParams) -> Float[Array, "2"]:
    """f(y, θ): local Ornstein-Uhlenbeck relaxation + scale coupling.

    fast: relaxes to (mu_fast + down_gain * x_slow)   ← top-down modulation
    slow: relaxes to mu_slow, nudged by up_gain * x_fast ← bottom-up aggregation
    """
    x_fast, x_slow = y[0], y[1]
    target_fast = p.mu_fast + p.down_gain * x_slow
    dfast = -p.k_fast * (x_fast - target_fast)
    dslow = -p.k_slow * (x_slow - p.mu_slow) + p.up_gain * x_fast
    return jnp.stack([dfast, dslow])


def diffusion(t: Float[Array, ""], y: Float[Array, "2"], p: TwoScaleParams) -> Float[Array, "2 2"]:
    """g(y, θ): diagonal diffusion matrix. Diffrax's ControlTerm contracts this
    (2x2) with the Brownian increment (2,) to give the stochastic step (2,)."""
    return jnp.diag(jnp.array([p.sigma_fast, p.sigma_slow]))
