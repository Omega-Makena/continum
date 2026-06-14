"""Cell-state machine: proliferation / quiescence / senescence / apoptosis / necrosis.

A cell's behavioural state is determined each step from its internal condition and
environment:
  - PROLIFERATING — cycling normally.
  - QUIESCENT (G0) — reversible arrest from low energy or contact inhibition.
  - SENESCENT — irreversible cycle exit after the replicative division limit.
  - APOPTOTIC — programmed death (death-signal / stress driven); then cleared.
  - NECROTIC — death by energy collapse (starvation); then cleared.

Terminal states (senescent / apoptotic / necrotic) are sticky. Only PROLIFERATING
cells advance the cycle and divide; apoptotic/necrotic cells are removed by the
death-execution process in the population step.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

PROLIFERATING, QUIESCENT, SENESCENT, APOPTOTIC, NECROTIC = 0, 1, 2, 3, 4


class CellStateParams:
    """Plain container of thresholds (kept simple; CellParams composes these)."""

    def __init__(self, quiescence_energy=0.25, contact_inhibit=8.0,
                 max_divisions=12, necrosis_energy=0.08,
                 apoptosis_threshold=0.6, death_exec_rate=3.0):
        self.quiescence_energy = quiescence_energy
        self.contact_inhibit = contact_inhibit
        self.max_divisions = max_divisions
        self.necrosis_energy = necrosis_energy
        self.apoptosis_threshold = apoptosis_threshold
        self.death_exec_rate = death_exec_rate


def update_cstate(
    cstate: Int[Array, " M"],
    energy: Float[Array, " M"],
    crowding: Float[Array, " M"],
    divisions: Int[Array, " M"],
    apoptotic_signal: Float[Array, " M"],
    *,
    quiescence_energy: float,
    contact_inhibit: float,
    max_divisions: int,
    necrosis_energy: float,
    apoptosis_threshold: float,
) -> Int[Array, " M"]:
    """Recompute each cell's behavioural state. Terminal states are sticky."""
    necrotic = energy < necrosis_energy
    senescent = divisions >= max_divisions
    apoptotic = apoptotic_signal > apoptosis_threshold
    quiescent = (energy < quiescence_energy) | (crowding > contact_inhibit)

    fresh = jnp.where(
        necrotic, NECROTIC,
        jnp.where(senescent, SENESCENT,
                  jnp.where(apoptotic, APOPTOTIC,
                            jnp.where(quiescent, QUIESCENT, PROLIFERATING))),
    ).astype(jnp.int32)

    terminal = (cstate == NECROTIC) | (cstate == APOPTOTIC) | (cstate == SENESCENT)
    return jnp.where(terminal, cstate, fresh)


def is_proliferating(cstate: Int[Array, " M"]) -> Bool[Array, " M"]:
    return cstate == PROLIFERATING


def is_dying(cstate: Int[Array, " M"]) -> Bool[Array, " M"]:
    """Apoptotic or necrotic cells are slated for removal."""
    return (cstate == APOPTOTIC) | (cstate == NECROTIC)
