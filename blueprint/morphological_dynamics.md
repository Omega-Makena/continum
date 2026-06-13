# Morphological Network Dynamics

**(new substrate layer — fixes A19)**

The original dynamics core modelled biology as **kinetic pathway simulation**: rates and
concentrations evolving on a *fixed* interaction topology. That is a magnitude machine — and by
`organizational_identity.md`, magnitudes are exactly what does *not* recover per-patient under
scarcity. The diseases this twin targets are **morphological**: neurodegeneration is connectome
degradation, cancer is spatial architecture + clonal geometry + vascular/immune topology, autoimmune
damage is tissue-architecture destruction + immune spatial networks. Their recoverable, persistent
signature is **form** — the network's topology and geometry — not the reaction rates on it.

So morphology is not an add-on beside kinetics. It is the **primary, recoverable layer**; kinetics
ride on it as the cohort-supplied magnitude layer. This doc defines it.

---

## 1. Why kinetics-only fails (the A19 argument)

| | Kinetic pathway sim | Morphological network |
|---|---|---|
| Models | rates, concentrations, fluxes | topology, geometry, connectivity |
| Theory class | **magnitude** (not recoverable at N=1) | **form** (recoverable at N=1) |
| Assumes | well-mixed, fixed topology | structure is itself the state, and it evolves |
| Disease fit | sub-cellular reactions | connectome / TME / tissue architecture |

A well-mixed kinetic model literally cannot represent "this patient's left-hippocampal connectivity
is degrading" or "this tumour is immune-excluded (cold) at the margin" — both are *structural* facts.
Those are the clinically and theoretically recoverable phenotypes.

---

## 2. Representation: hybrid spatial-graph (chosen)

The morphological state is a **spatial graph** whose topology *and* geometry evolve:

```
M(t) = ( V, X(t), E(t), W(t) )
  V      fixed node set (regions / cell-populations / clones / tissue compartments)
  X(t)   node coordinates in R^k   — geometry (morphogenesis, atrophy, growth)
  E(t)   edge set                  — topology (synapses, vessels, adjacency, interactions)
  W(t)   edge weights              — connection strength / flux capacity / similarity
```

Each node also carries a **kinetic state** `x_i(t)` — this is where the SDE substrate
(`dynamics_core.md` §2, already built) lives, now *per node* rather than as a global well-mixed
vector. Topology is explicit (graph) and geometry is explicit (coordinates), so the same object
covers connectomes (topology-dominant), tissue patterning (geometry-dominant), and everything between.

---

## 3. Two coupled dynamics — "on" and "of" the network

This is an **adaptive (coevolving) network**: dynamics happen *on* the graph, and the graph itself
changes, each driving the other.

### 3a. Dynamics ON the network (kinetics + transport)

Per-node reaction (the existing SDE) plus graph-coupled transport (diffusion across edges):

```
dx_i = f(x_i, θ) dt                              # local reaction (kinetic SDE)
     + Σ_j W_ij(t) · D · (x_j − x_i) dt          # transport on the graph (graph Laplacian)
     + g(x_i, θ) dW_i                            # diffusion (noise)
     + J(x_i) dN(λ_i(x))                         # jumps (flare/seizure/clone)
```

The transport term is graph diffusion — directly `scarcity.engine.operators.diffusion_sketch` /
`signed_message_passing` (Tier-2 relational).

### 3b. Dynamics OF the network (morphogenesis)

Topology, weights, and geometry evolve, driven by node states + a structural prior + stochastic
structural events:

```
dW_ij = h(x_i, x_j, W_ij; prior) dt              # weight plasticity (Hebbian-like) + decay
edge birth/death  ~ point process, intensity κ(x_i, x_j, ‖X_i−X_j‖, W_ij)   # pruning / sprouting
dX_i = m(x_i, neighbours) dt                     # geometry drift: growth / atrophy / migration
```

- **Weight plasticity** `h`: strengthen co-active / co-dependent edges, decay unused ones — connectome plasticity, vascular remodelling, evolving cell-cell coupling.
- **Topology jumps** `κ`: edge pruning (synaptic loss, vessel regression, immune-contact loss) and sprouting (angiogenesis, tertiary lymphoid structure formation) as a marked point process — the *structural* analogue of the kinetic flare jump.
- **Geometry drift** `m`: atrophy (CNS), tumour growth/invasion (oncology), tissue distortion (fibrosis). Slow scale.

The structural **prior** comes from the knowledge layer (population connectome / pathway adjacency)
and is *soft* — the patient's `PatientGraphPatch` (`dynamics_core.md` §6) overrides it where their
morphology genuinely differs.

---

## 4. Multi-scale placement

Morphology and kinetics are not competing — they occupy different scales of the existing hierarchy:

| Scale | Dominant substrate |
|---|---|
| subcellular / cellular | **kinetic** (reaction SDE at nodes) |
| tissue / organ / system | **morphological network** (the spatial graph evolves) |
| organism | functional readout of the morphology + kinetics |

The `ScaleCouplingOperator` (`dynamics_core.md` §3) now couples kinetic node-state (fast scales) to
morphological structure (slow scales): inflammation kinetics drive tissue remodelling (kinetics →
morphology); morphology constrains transport and reaction locality (morphology → kinetics).

---

## 5. Per-head morphological networks

- **CNS** — structural/morphometric-similarity connectome: nodes = atlas regions, edges = connectivity/morphometric covariance, weights = tract/edge integrity. Neurodegeneration = weight decay + edge pruning + regional atrophy (geometry). The recoverable per-patient signature = the connectome topology and its integrity, not aggregation rate constants.
- **Oncology** — spatial tumour/TME graph: nodes = clones + niches + immune/vascular compartments, geometry = spatial layout, edges = spatial adjacency + interaction. Hot vs cold = immune-infiltration *topology*; invasion = geometry drift; resistance = clonal subgraph emergence (topology jump).
- **Autoimmune** — tissue-damage architecture + immune spatial networks: nodes = tissue compartments + immune aggregates (germinal centres, tertiary lymphoid structures), edges = damage propagation + immune contact. Damage accrual = an irreversible (ratchet) topology/weight change; flares perturb it.

The **shared immune core** (`disease_heads.md`) is itself partly morphological — immune cell spatial
organisation is shared structure across heads.

---

## 6. Recovery & scarcity (why this is the recoverable layer)

- **Topology recovers first.** `scarcity.engine.OnlineDiscoveryEngine` recovering a typed dependency graph *is* morphological-network recovery from data — the `GRAPH` and `SIMILARITY` relation types are explicitly network-structural. Morphometric similarity networks are built exactly this way.
- **Recoverability hierarchy on morphology** (`organizational_identity.md` §5): unweighted topology (which edges exist) recovers first; weighted topology second; fine geometry and three-way structural interactions last / cohort-supplied. The `IdentifiabilityChecker` tags morphological dimensions the same way it tags kinetic ones.
- **Morphological metrics** (degree, modularity, characteristic path length, small-worldness, edge-integrity, infiltration index) are the per-patient *organizational signature* — robust, low-dimensional, recoverable. These are the honest per-patient outputs; geometry rates and reaction magnitudes are cohort-borrowed (`parameter_calibration.md`).

---

## 7. Scarcity reuse (stronger here than for kinetics)

| Need | scarcity module |
|---|---|
| Evolving graph **state** (edges, hyperedges, weights, CI, regimes, decay) | `engine.store.HypergraphStore` (`REUSE_MAP.md` §3a) |
| Dynamics **on** the graph (transport, message passing, diffusion, walks) | `engine.operators` Tier-2 relational (`diffusion_sketch`, `signed_message_passing`, `random_walk_with_restart`, `community_aware_pooling`, `hyperedge_reducer`) |
| Morphological-network **recovery** from data | `engine.OnlineDiscoveryEngine` + `GRAPH`/`SIMILARITY` relation types |
| Per-node **kinetics** | the biotwin JAX/Diffrax SDE substrate (`dynamics_core/sde`, already built) — reused as node dynamics |
| Geometry drift / spatial PDE-on-graph | JAX/Diffrax (biotwin-new), but solved *on the graph* so it reuses the relational operators for the spatial coupling |

So the kinetic SDE work is not discarded: it becomes the per-node `f`, `g`, `λ` inside the
morphological network. The net-new build is the **structural dynamics** (3b) and the **graph-coupled
transport** (3a) — and most of (3a) is Tier-2 relational reuse.

---

## 8. Phase-0 morphological toy (exit-checklist addition)

Smallest honest demonstration: a 6–12 node spatial graph (toy connectome) with
- per-node 2-scale kinetic SDE (the existing `TwoScaleToyModel`, vectorised over nodes),
- graph-Laplacian transport coupling neighbours,
- Hebbian-like weight plasticity + a pruning point-process (one structural jump type),
- slow geometry drift (atrophy).

Tests: topology metrics evolve sensibly (pruning lowers degree/raises path length); coactivity
strengthens weights; the morphological state round-trips through `HypergraphStore`; the recovered
graph (via the discovery engine on simulated node series) matches the planted topology above chance.
This sits alongside the kinetic 2-scale toy in `testing_and_validation.md`.

---

## 9. What this changes elsewhere

- `dynamics_core.md`: the substrate is now **two coupled layers** (kinetic-on-network + morphology-of-network); the global latent vector becomes per-node state on the spatial graph.
- `disease_heads.md`: each head specifies its morphological network (§5).
- `organizational_identity.md`: morphology is the canonical example of recoverable *form*; the form/magnitude table gains a morphology row.
- `tree.md`: new package `dynamics_core/morphology/` (spatial graph state + structural dynamics) `[NEW+REUSE]` over HypergraphStore + Tier-2 operators; `dynamics_core/sde/` is recast as node kinetics.
- `data_infrastructure.md`: imaging modalities (WSI, MRI/connectome, spatial transcriptomics) are the morphological *observations*; molecular modalities feed node kinetics.
