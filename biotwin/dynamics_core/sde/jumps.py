"""State-dependent jump process via Ogata thinning.

The jump intensity λ(y, θ) is the object the twin exists to estimate — flare
hazard, resistance-emergence rate (dynamics_core.md §2). We sample jump times by
thinning a dominating homogeneous Poisson process of rate `lam_max`: propose
candidates at rate lam_max, accept each with probability λ(y)/lam_max.

`sample_thinned_times` is intensity-as-a-function-of-time (state path supplied by
the caller); `model.simulate` closes over the SDE solve to provide that state.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
from jaxtyping import PRNGKeyArray


def sample_thinned_times(
    rate_fn: Callable[[float], float],
    t0: float,
    t1: float,
    lam_max: float,
    key: PRNGKeyArray,
    *,
    max_candidates: int = 100_000,
) -> list[float]:
    """Return accepted jump times in [t0, t1] for intensity `rate_fn(t)` bounded
    above by `lam_max`. `rate_fn(t)` must satisfy 0 <= rate_fn(t) <= lam_max.

    Pure-Python loop (jump counts are small); uses JAX PRNG for reproducibility.
    """
    if lam_max <= 0:
        return []
    times: list[float] = []
    t = float(t0)
    k = key
    for _ in range(max_candidates):
        k, k_exp, k_u = jax.random.split(k, 3)
        # next candidate from homogeneous Poisson(lam_max): exponential gap
        gap = float(jax.random.exponential(k_exp) / lam_max)
        t = t + gap
        if t >= t1:
            break
        rate = float(rate_fn(t))
        if rate < 0.0 or rate > lam_max + 1e-9:
            raise ValueError(
                f"intensity {rate:.4g} at t={t:.4g} violates [0, lam_max={lam_max}] "
                "(thinning bound). Raise lam_max."
            )
        if float(jax.random.uniform(k_u)) <= rate / lam_max:
            times.append(t)
    return times


def constant_rate(rate: float) -> Callable[[float], float]:
    """Helper: a time-homogeneous intensity (used in tests and cold-start)."""
    return lambda _t: rate
