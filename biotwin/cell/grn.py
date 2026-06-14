"""Configurable gene-regulatory network.

A general sigmoidal GRN over arbitrary N genes:

    dg_i/dt = alpha_i + beta_i * sigmoid( steepness * (Σ_j W_ij g_j - theta_i) )
              - gamma_i * g_i

W is a signed regulatory matrix (W_ij = effect of gene j on gene i; + activation,
- repression), so any network topology — feed-forward loops, toggles, oscillators,
multistable differentiation circuits — is expressible by choosing W/theta. Cell
fate is read out from the dominant gene (the attractor the cell occupies).

This replaces the hardcoded two-gene toggle with a real, configurable engine; the
toggle is now just one `GRNSpec` factory.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

# Fate labels: 0 = progenitor/uncommitted, 1..G = committed to gene k-1 dominant.
PROGENITOR = 0


class GRNSpec(eqx.Module):
    """A gene-regulatory network specification (n_genes = G)."""

    W: Float[Array, "G G"]       # signed regulatory weights
    alpha: Float[Array, " G"]    # basal production
    beta: Float[Array, " G"]     # max regulated production
    gamma: Float[Array, " G"]    # degradation
    theta: Float[Array, " G"]    # regulatory thresholds
    steepness: float = 6.0       # sigmoid slope

    @property
    def n_genes(self) -> int:
        return self.W.shape[0]


def grn_drift(
    gene: Float[Array, "M G"],
    spec: GRNSpec,
    signal: Float[Array, "M G"] | float = 0.0,
) -> Float[Array, "M G"]:
    """dg/dt for the whole population (M cells, G genes). `signal` adds exogenous
    regulatory input (paracrine/juxtacrine ligands acting on the network)."""
    reg = gene @ spec.W.T                         # (M, G): Σ_j W_ij g_j
    # theta is a bias: production is ON when (regulatory input + bias) > 0.
    # Repression-dominant genes use a positive bias (default-on), self-activating
    # winner-take-all genes a negative bias (default-off).
    activation = jax.nn.sigmoid(spec.steepness * (reg + spec.theta))
    production = spec.alpha + spec.beta * activation + signal
    return production - spec.gamma * gene


def cell_fate(gene: Float[Array, "M G"], margin: float) -> Array:
    """Fate read-out: the dominant gene's index (1-based), or PROGENITOR if no gene
    leads by `margin`."""
    top = jnp.max(gene, axis=-1)
    arg = jnp.argmax(gene, axis=-1)
    # second-highest, to require a clear winner
    masked = gene.at[jnp.arange(gene.shape[0]), arg].set(-jnp.inf)
    second = jnp.max(masked, axis=-1)
    committed = (top - second) > margin
    return jnp.where(committed, arg + 1, PROGENITOR).astype(jnp.int32)


# --------------------------------------------------------------------------- #
# network factories
# --------------------------------------------------------------------------- #
def toggle_switch(repression: float = 4.0, *, self_act: float = 0.0, alpha=0.05,
                  beta=1.0, gamma=1.0, theta=1.0, steepness=6.0) -> GRNSpec:
    """Bistable fate switch: two mutually-repressive genes (positive bias = each
    default-on, repressed by the other) with optional self-activation. Cells with
    any fate bias (from noise, asymmetric division, or a signal) sharpen into one
    of the two committed fates."""
    W = jnp.asarray([[self_act, -repression], [-repression, self_act]], dtype=jnp.float32)
    return GRNSpec(
        W=W,
        alpha=jnp.full((2,), float(alpha)),
        beta=jnp.full((2,), float(beta)),
        gamma=jnp.full((2,), float(gamma)),
        theta=jnp.full((2,), float(theta)),
        steepness=steepness,
    )


def multi_fate(n_fates: int, *, self_act=4.0, cross_rep=4.0, alpha=0.05, beta=1.0,
               gamma=1.0, theta=-1.0, steepness=6.0) -> GRNSpec:
    """A winner-take-all differentiation circuit: each fate gene self-activates and
    represses the others — a multistable network with `n_fates` attractors plus an
    uncommitted (all-low) progenitor state (negative bias = default-off)."""
    W = np.full((n_fates, n_fates), -cross_rep, dtype=np.float32)
    np.fill_diagonal(W, self_act)
    return GRNSpec(
        W=jnp.asarray(W),
        alpha=jnp.full((n_fates,), float(alpha)),
        beta=jnp.full((n_fates,), float(beta)),
        gamma=jnp.full((n_fates,), float(gamma)),
        theta=jnp.full((n_fates,), float(theta)),
        steepness=steepness,
    )
