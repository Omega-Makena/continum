"""Coevolving morphological-network dynamics (one jitted scan).

Dynamics ON the network: per-node kinetic SDE (reused from sde/terms) + graph-
Laplacian transport across edges. Dynamics OF the network: Hebbian weight
plasticity + decay, stochastic edge pruning (a structural point-process), and
geometry/atrophy drift of node coordinates. See blueprint/morphological_dynamics.md.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from ..sde.terms import drift as node_drift_fn
from .graph import (
    MorphParams,
    MorphState,
    algebraic_connectivity,
    edge_count,
    total_weight,
)

_EPS = 1e-4


@dataclass
class MorphTrajectory:
    """Subsampled morphological trajectory + final state."""

    ts: Float[Array, " n"]
    W_series: Float[Array, "n N N"]
    X_series: Float[Array, "n N k"]
    kin_series: Float[Array, "n N 2"]
    final: MorphState

    def edge_count_series(self) -> np.ndarray:
        return np.array([edge_count(W) for W in self.W_series])

    def total_weight_series(self) -> np.ndarray:
        return np.array([total_weight(W) for W in self.W_series])

    def algebraic_connectivity_series(self) -> np.ndarray:
        return np.array([algebraic_connectivity(W) for W in self.W_series])


class MorphologyModel(eqx.Module):
    """A coevolving spatial-graph morphological model."""

    params: MorphParams = MorphParams()

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, state0: MorphState, t0, t1, n_steps, key):
        p = self.params
        dt = (t1 - t0) / n_steps
        sqrt_dt = jnp.sqrt(dt)
        node_drift = jax.vmap(lambda y: node_drift_fn(0.0, y, p.node))  # (N,2)->(N,2)

        def step(carry, _):
            st, k = carry
            k, k_noise, k_jump, k_prune = jax.random.split(k, 4)
            W, X, kin = st.W, st.X, st.kin
            n = W.shape[0]

            # --- dynamics ON the network: kinetics + graph transport ---------
            rowsum = jnp.sum(W, axis=1)
            transport = (W @ kin) - rowsum[:, None] * kin       # Σ_j W_ij (kin_j - kin_i)
            dkin = node_drift(kin) + p.transport * transport
            noise = sqrt_dt * p.node_sigma * jax.random.normal(k_noise, (n, 2))
            kin = kin + dkin * dt + noise

            # per-node flare jump (Bernoulli tau-leap)
            lam = jnp.clip(p.lam_base + p.lam_slope * jax.nn.softplus(kin[:, 1]),
                           0.0, p.lam_max)
            fired = jax.random.uniform(k_jump, (n,)) < (1.0 - jnp.exp(-lam * dt))
            kin = kin + fired[:, None] * jnp.array([p.jump_fast, p.jump_slow])

            # --- dynamics OF the network: plasticity, pruning, geometry ------
            f = jax.nn.relu(kin[:, 0])                          # fast-state activity
            coact = jnp.outer(f, f)                             # Hebbian coactivity
            W = W + dt * (p.hebb * coact - p.decay * W)
            W = jnp.clip(W, 0.0, p.w_max)
            W = 0.5 * (W + W.T)
            W = W - jnp.diag(jnp.diag(W))                       # no self-loops

            # stochastic pruning of weak edges (symmetric decisions)
            u = jax.random.uniform(k_prune, (n, n))
            u = jnp.triu(u, 1)
            u = u + u.T
            p_prune = (p.prune_thresh > W) * (1.0 - jnp.exp(-p.prune_rate * dt))
            pruned = (u < p_prune) & (W > _EPS)
            W = jnp.where(pruned, 0.0, W)

            # geometry drift: atrophy proportional to slow-state damage
            damage = jax.nn.relu(kin[:, 1])
            X = X - dt * p.atrophy * damage[:, None] * X

            st2 = MorphState(W=W, X=X, kin=kin)
            return (st2, k), st2

        (final, _), traj = jax.lax.scan(step, (state0, key), None, length=n_steps)
        return final, traj

    def simulate(
        self,
        state0: MorphState,
        t0: float,
        t1: float,
        key: PRNGKeyArray,
        *,
        n_save: int = 100,
        dt: float = 0.05,
    ) -> MorphTrajectory:
        """Coevolve the morphological network over [t0, t1]; return a subsampled
        trajectory + final state. One compiled scan — fast and vmap-able."""
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        final, traj = self._scan(state0, float(t0), float(t1), n_steps, key)
        idx = np.linspace(0, n_steps - 1, n_save).round().astype(int)
        sel = jnp.asarray(idx)
        return MorphTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            W_series=traj.W[sel],
            X_series=traj.X[sel],
            kin_series=traj.kin[sel],
            final=final,
        )
