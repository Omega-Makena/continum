"""biotwin dynamics_core — PROCESS 2 (JAX + Diffrax + Equinox).

Maintains the continuous-time multi-scale posterior and rolls it forward under
interventions. The substrate is a stochastic differential equation with drift,
diffusion, and jumps (blueprint/dynamics_core.md §2) — NOT a deterministic ODE,
because flare/resistance *hazard* (the jump intensity) is the decision-relevant
quantity a mean path cannot represent.

This package is JAX-only and must never import embedding_service.
"""
