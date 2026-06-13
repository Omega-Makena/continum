# Disease Heads & Shared Immune Core

Three disease heads consume a shared immune/inflammatory latent core. This document gives each head
real biological content (the original spec named them but did not say what they model), commits to
the shared-core ambiguity in `OPEN_QUESTIONS.md` #5, and states each head's clinically meaningful
output quantity.

> **Each head is a morphological network, not just a kinetic pathway** (`morphological_dynamics.md`,
> A19). Per head the morphology is: CNS — the structural/morphometric-similarity connectome; Oncology
> — the spatial tumour/TME graph (clones, niches, vascular + immune topology); Autoimmune —
> tissue-damage architecture + immune spatial aggregates (germinal centres, TLS). Kinetics run per
> node on these graphs. The sections below describe the kinetic content; the network each runs on is
> in `morphological_dynamics.md` §5.

```
                 SharedImmuneCore  (option B: shared low-dim subspace)
                        │  immune context vector c(t)
        ┌───────────────┼────────────────┐
        ▼               ▼                 ▼
    CNSHead         OncologyHead     AutoimmuneHead
```

---

## Shared Immune Core — commit to option B

`OPEN_QUESTIONS.md` #5 left three options open. **We commit to (B): a shared low-dimensional immune
subspace.** Each head projects into and reads from a common basis (cytokine milieu, innate/adaptive
balance, regulatory tone), but keeps a head-specific projection. Rationale:

- (A) shared parameters over-regularises — the immune signature of a glioma TME and of lupus are genuinely different *expressions* of overlapping biology, not identical vectors.
- (C) shared-input-only lets the heads drift into incompatible immune representations, which breaks the whole point of a shared core (cross-disease transfer, e.g. checkpoint-inhibitor autoimmunity).
- (B) is the principled middle: shared basis, head-specific loading. Keep the ablation hook so A can be adopted if it proves sufficient.

The core emits an immune context vector `c(t)` that enters each head's drift as a `Down`-modulation
(top-down) term. The clinically important cross-talk this enables: **immune-related adverse events**
— an oncology intervention (checkpoint inhibitor) raising autoimmune-head flare hazard through the
shared core. That edge is the reason the core is shared at all.

---

## CNSHead

**Models:** neurodegeneration + neuroinflammation + network/connectome dynamics.

- **Subcellular/cellular:** protein aggregation load (e.g. tau/α-syn/amyloid as latent burden factors), microglial activation state, synaptic density proxy.
- **Tissue/organ:** regional atrophy and connectome edge integrity (anchored to atlas regions via the knowledge layer); the organ-scale state is a coarse connectome whose edges degrade over the slow SDE.
- **System/organism:** cognitive/functional scores, gait, sleep architecture from wearables.

**Stochastic events (`dN`):** acute decompensations (seizure, delirium episode), step-changes in
decline. These are exactly why CNS needs the jump term, not a smooth ODE.

**Output quantities:** projected rate of functional decline with uncertainty; time-to-functional-
milestone (competing risk against death); seizure/relapse hazard where relevant.

**Naive-assumption note:** neurodegeneration is slow *and* punctuated; the QSS scale-separation in
`dynamics_core.md` §3 is safe here *between* events but invalid *during* an acute event — the
StiffnessGuard is load-bearing for CNS.

---

## OncologyHead

**Models:** clonal evolution + tumour microenvironment (TME) + treatment resistance.

- **The clonal state is intrinsically a branching stochastic process**, not a continuous vector. We represent the dominant clones as a small set of latent subpopulations with fractions on a simplex; clone emergence (a resistant subclone appearing) is a **jump** event with state-dependent intensity; selection under therapy is drift. This is the single clearest case for the A1 SDE+jump model: "probability a resistant clone is present by month 6 under regimen X" is the decision-relevant number and is meaningless in a deterministic ODE.
- **TME:** immune infiltration / exclusion, hypoxia, angiogenesis — coupled to the shared immune core (cold vs hot tumour).
- **Resistance:** modelled as the selection coefficient of resistant clones rising under sustained drug pressure; links directly to `polypharmacy.md` (combination therapy exists precisely to suppress single-agent resistance, which a single-agent operator model cannot represent).

**Output quantities:** response probability and depth; time-to-progression (competing risk vs
toxicity-driven discontinuation and death); probability of resistant-clone emergence per candidate
regimen — the core input to treatment rehearsal.

---

## AutoimmuneHead

**Models:** flare–remission dynamics + autoreactivity + epitope spreading.

- **Flare onset is a regime switch** — a jump between a low-inflammation remission regime and a high-inflammation flare regime, with hazard `λ_flare(x, θ)` driven by autoreactivity load, triggers (infection/stress as `u`), and regulatory tone from the shared core.
- **Epitope spreading:** slow broadening of the autoreactive target set; modelled as slow drift expanding the autoreactivity factor, which raises baseline flare hazard over years.
- **Damage accrual:** flares leave irreversible organ damage — a ratchet (monotone) latent factor feeding the organ-scale absorbing hazards in `dynamics_core.md` §4.

**Output quantities:** flare hazard over horizon; expected damage accrual under a given
immunosuppression regimen; remission probability and durability (the sticky `DURABLE_REMISSION`
state).

---

## Cross-head transfer & federation

Because the immune core is shared (option B), cohort signal learned on one head's patients informs
the core for all heads. This is the mechanism that makes small-N heads (rare autoimmune disease)
borrow strength from large-N heads (common cancers) **through the immune subspace only** — never by
sharing disease-specific parameters. Federation (`docs/REUSE_MAP.md`) carries *core-subspace*
deltas with the same DP/trust/k-anonymity gating as everything else (see `clinical_governance.md`).

---

## Open items inherited

- Shared-core option (OPEN_QUESTIONS #5): **resolved here to option B**; keep ablation hook for A.
- Identifiability (OPEN_QUESTIONS #1): per-head, the clone-fraction and flare-regime parameters are the *least* identifiable at N=1 and must be pinned to cohort priors until the bootstrap cohort (see `cold_start_and_data_acquisition.md`) provides them.
