"""Diffrax SDE integration (drift + diffusion).

A convenience wrapper over a Diffrax Euler–Maruyama solve for a single interval.
The production path (`model.simulate`) instead uses a fixed-step jitted `lax.scan`
with per-step Bernoulli jumps, which avoids per-call dispatch overhead and is
vmap-able; this module is retained for one-shot integration and tests. Stiff-solver
knobs and the StiffnessGuard live in coupling/ (not here).
"""

from __future__ import annotations

from collections.abc import Callable

import diffrax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

DriftFn = Callable[[Float[Array, ""], Float[Array, " d"], object], Float[Array, " d"]]
DiffusionFn = Callable[[Float[Array, ""], Float[Array, " d"], object], Float[Array, "d d"]]


def integrate_sde(
    drift: DriftFn,
    diffusion: DiffusionFn,
    y0: Float[Array, " d"],
    t0: float,
    t1: float,
    save_ts: Float[Array, " n"],
    key: PRNGKeyArray,
    args: object = None,
    *,
    dt0: float = 0.01,
    brownian_tol: float = 1e-3,
    max_steps: int = 1_000_000,
) -> Float[Array, "n d"]:
    """Integrate dy = drift dt + diffusion dW from t0 to t1 (Euler–Maruyama),
    returning the state at each time in `save_ts`.

    `save_ts` must lie within [t0, t1] and be sorted. Deterministic given `key`.
    """
    y0 = jnp.asarray(y0)            # follow the global x64/x32 default
    d = y0.shape[0]

    # VirtualBrownianTree requires tol < (t1 - t0); inter-jump segments can be
    # much narrower than the default tol, so clamp it to the interval width.
    width = float(t1) - float(t0)
    tol = min(brownian_tol, max(width / 8.0, 1e-12))
    # Build the tree over a slightly widened range: save points at exactly t1 (and
    # float32-rounded times) can land an epsilon outside [t0, t1] and Diffrax
    # refuses to evaluate the Brownian path outside its declared range.
    margin = max(width * 1e-4, 1e-5)
    brownian = diffrax.VirtualBrownianTree(
        t0 - margin, t1 + margin, tol=tol, shape=(d,), key=key
    )
    terms = diffrax.MultiTerm(
        diffrax.ODETerm(drift),
        diffrax.ControlTerm(diffusion, brownian),
    )
    sol = diffrax.diffeqsolve(
        terms,
        diffrax.Euler(),
        t0=t0,
        t1=t1,
        dt0=dt0,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(ts=save_ts),
        max_steps=max_steps,
    )
    return sol.ys


def integrate_to(
    drift: DriftFn,
    diffusion: DiffusionFn,
    y0: Float[Array, " d"],
    t0: float,
    t1: float,
    key: PRNGKeyArray,
    args: object = None,
    *,
    dt0: float = 0.01,
    brownian_tol: float = 1e-3,
) -> Float[Array, " d"]:
    """Integrate and return only the endpoint state at t1 (used between jumps)."""
    ys = integrate_sde(
        drift, diffusion, y0, t0, t1, jnp.asarray([t1]), key, args,
        dt0=dt0, brownian_tol=brownian_tol,
    )
    return ys[-1]
