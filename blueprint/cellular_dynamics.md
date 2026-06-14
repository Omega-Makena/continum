# Cellular Dynamics — Building From the Cells Up

**(new foundational substrate layer — fixes A20)**

The morphological and kinetic layers were modelled at *abstract nodes*. But biology
is built from cells, and so is this twin: the **fundamental simulated unit is the
cell**. Kinetics are *intracellular* (a gene-regulatory network), and tissue /
organ / morphological structure **emerge** from populations of cells — they are not
primary, hand-set objects. This layer is the base; everything above is built up
from it.

---

## 1. The A20 correction

| | Before (abstract nodes) | Now (cells up) |
|---|---|---|
| Base unit | a graph node with a 2-vector | a **cell** with intracellular GRN state, a fate, a position, a cycle clock, alive/dead |
| Kinetics | abstract "fast/slow" | **intracellular** reaction network (real subcellular scale) |
| Tissue / morphology | a hand-set graph | **emergent** from a cell population (cells = nodes; division/death change topology) |
| Differentiation | n/a | falls out of a multistable intracellular network |

Grounding in cells is what ties the model to single-cell data (scRNA-seq is a
read-out of a cell's intracellular state) and makes structural change biologically
literal: a pruned tissue edge is a **cell death** or lost contact; a new edge is a
**division** or new contact.

---

## 2. The cell

Each cell carries:
- **Intracellular GRN state** `gene ∈ R^G_{≥0}` — the subcellular kinetics. Phase-0 uses the canonical **two-gene toggle switch** (mutually repressive genes), the textbook bistable differentiation motif.
- **Fate** `ctype` — read out from which attractor the GRN occupies (high-a → fate A, high-b → fate B, else progenitor). Differentiation is therefore *emergent*, not a rule.
- **Position** `pos` — geometry (for spatial signalling / morphology).
- **Cycle clock** `age` — gates division.
- **alive** — occupancy.

Intracellular dynamics are an SDE (Euler–Maruyama), reusing the substrate pattern
from `dynamics_core/sde`: `dg = f_GRN(g, θ) dt + g_noise dW`. Lateral (paracrine)
signalling couples cells mean-field (Notch/Delta-like lateral inhibition →
fate diversity); spatial-neighbour signalling is the next step.

---

## 3. The population (cellular simulation)

A **fixed-capacity, `alive`-masked** population evolved in one jitted `lax.scan`.
Variable cell number — the hard part of agent-based models in JAX — is handled by
the mask: division activates a dead slot (k-th divider → k-th free slot, a
fixed-shape match), death clears one. Per step:

1. intracellular GRN update (masked to live cells);
2. cycle-clock advance + fate read-out (differentiation);
3. apoptosis (stochastic death);
4. division (eligible cells fill dead slots; daughters inherit parent state + asymmetry noise).

Capacity is a hard bound on cell count. The whole thing stays one compiled scan,
so it is fast and `vmap`-able over patients/conditions.

---

## 4. How the upper scales build on this

- **Tissue / morphology** (`morphological_dynamics.md`): the cell population *is* the spatial graph — cells are nodes, contacts are edges. Topology now changes **organically** (division adds nodes, death removes them) rather than via abstract pruning/sprouting. The morphology layer is re-grounded as the emergent tissue-scale description of a cell population.
- **Organ / system / organism**: aggregate statistics and coupled tissues, up the scale hierarchy.
- The existing morphology code is not wasted: it becomes the lens on the cell population's collective structure.

---

## 5. Recovery & scarcity reuse

- **GRN recovery:** feeding per-cell time series into `scarcity.engine.OnlineDiscoveryEngine` recovers the intracellular regulatory network (the same machinery that recovered the planted clique in `recovery/`). The *regulatory topology* is the recoverable form; rate constants are magnitude.
- **Cell–cell graph:** the emergent contact graph persists in `BioHypergraphStore`.
- **Fate manifold:** maps onto the cohort/meta layer — fate-transition magnitudes are cohort-supplied; which fates exist (the manifold's topology) is recoverable.
- **Data tie:** scRNA-seq / proteomics (the cellular-scale modalities in `data_infrastructure.md`) are direct observations of the intracellular state.

---

## 6. Status — cellular level COMPLETE

The cellular level is built to the full definition of done — all seven subsystems,
integrated into one jitted population scan, each tested (`biotwin/cell/`):

1. **Configurable GRN** (`grn.py`) — general sigmoidal N-gene network (signed
   regulatory matrix); `toggle_switch` and `multi_fate` factories; fate read-out.
2. **Metabolism** (`metabolism.py`) — crowding → local nutrient → energy charge.
3. **Cell cycle + growth** (`cycle.py`) — G1/S/G2/M phases, energy/size-gated G1
   restriction checkpoint, volume growth, division on M completion.
4. **State machine** (`statemachine.py`) — proliferation / quiescence / senescence
   (replicative limit) / apoptosis (overcrowding + spontaneous) / necrosis
   (starvation); terminal states sticky; death execution.
5. **Signalling** (`signalling.py`) — juxtacrine lateral inhibition + paracrine
   diffusible ligand field with receptor response into the GRN.
6. **Mechanics** (`mechanics.py`) — adhesion / repulsion (volume exclusion) /
   chemotaxis; overdamped motion; daughters mechanically separate.
7. **Population** (`population.py`) — fixed-capacity `alive`-masked buffer; all of
   the above in one compiled scan; division via fixed-shape birth matching.

Verified: configurable multistable networks reach distinct fates; crowding lowers
nutrient/energy; starvation suppresses growth and drives necrosis; the replicative
limit produces senescence; juxtacrine signalling anticorrelates neighbour fates;
overlapping cells repel; the population grows/bounds/is deterministic; and the
emergent tissue graph (cells → contacts) tracks the population.

This area is **done**. Next level up the hierarchy: **Tissues**.
