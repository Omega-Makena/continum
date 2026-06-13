# biotwin Architecture

## Overview

`biotwin` is a hierarchical, continuous-time biological digital twin spanning three disease domains: **CNS conditions**, **cancer (oncology)**, and **autoimmune disease**. It lives alongside the existing `scarcity/` codebase and reuses scarcity infrastructure by direct import — no forking, no copying.

---

## Two-Process Design

The system is split into two processes that **never share a runtime**. The only data crossing the boundary is the persisted `EmbeddingArtifact` on disk.

```
┌─────────────────────────────────────────────────────────────┐
│  PROCESS 1: embedding_service  (PyTorch, OFFLINE)           │
│                                                             │
│  Raw modality data                                          │
│     │                                                       │
│     ▼                                                       │
│  preprocessing/  ──► encoders/ (frozen pretrained)         │
│                                                             │
│  Output: EmbeddingArtifact (.npz + .json) written to disk  │
│          ┌──────────────────────────────────────────────┐  │
│          │  patient_id, modality_id, biological_scale,  │  │
│          │  embedding, uncertainty, missingness_mask,   │  │
│          │  timestamp, scale_tag, quality_score,        │  │
│          │  provenance, version                         │  │
│          └──────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────┘
                                      │ disk / artifact store
                                      ▼
┌─────────────────────────────────────────────────────────────┐
│  PROCESS 2: dynamics_core  (JAX + Diffrax + Equinox)        │
│                                                             │
│  ArtifactReader ──► EmbeddingArtifact                       │
│       │                                                     │
│       ▼                                                     │
│  SurpriseTrigger  (innovation / prediction error / KL)      │
│       │  SurpriseSignal fires?                              │
│       ▼                                                     │
│  AssimilationStrategy  ◄── StructuredPrior (cohort model)   │
│       │                                                     │
│       ▼                                                     │
│  FilterStep (predict → update)  via JAX/Diffrax stiff ODE   │
│       │                                                     │
│       ▼                                                     │
│  PatientStateStore.apply_update(LatentUpdate)               │
│       │                                                     │
│       ▼                                                     │
│  PatientState (multi-scale latent state)                    │
└─────────────────────────────────────────────────────────────┘
```

---

## Biological-Scale Hierarchy

Six nested scales, each with its own latent space and characteristic timescale:

| Scale | Timescale | Example modalities |
|---|---|---|
| `subcellular` | ms | Genomics, epigenomics, liquid biopsy |
| `cellular` | minutes | scRNA-seq, proteomics, metabolomics |
| `tissue` | hours | Histopathology WSI, bulk transcriptomics |
| `organ` | days | MRI/CT/PET, ECG, EEG, microbiome |
| `system` | weeks | Wearables, gait, neuroimmune axes |
| `organism` | months–years | EHR/FHIR, labs, QoL, cognitive scores |

Adjacent scales are coupled by `ScaleCouplingOperator` (bottom-up aggregation + top-down modulation). The ODE is **stiff**: subcellular millisecond events are numerically coupled to organism-scale year-long degeneration.

---

## Temporal Axis

- **Continuous-time** latent ODE integrated via Diffrax (stiff solver: Kvaerno5 default).
- **Irregular sampling** and **missingness** are the norm — the solver handles arbitrary observation gaps via `SaveAt` event specifications.
- **Online behaviour = DATA ASSIMILATION**, not online training.
  - Cohort / population parameters are learned **offline** (rare re-fit).
  - Patient latent state and patient-specific posteriors are updated **online**, event-driven by `SurpriseSignal`.

---

## Update Trigger: Surprise / Model Discrepancy

Assimilation fires on **model discrepancy** — not on raw data arrival or data magnitude.

Three trigger types (see `biotwin/assimilation/trigger/`):

1. **INNOVATION** — filter innovation `||obs − prediction|| / expected_noise > threshold`
2. **PREDICTION_ERROR** — forward-rollout RMSE on a held-out window exceeds threshold
3. **KL_DIVERGENCE** — `KL(posterior ∥ prior) > threshold` (nats)

---

## Cohort Model: Hierarchical Bayesian

Three regimes, one code path (configured via `CohortConfig.regime`):

| Regime | N | Prior source |
|---|---|---|
| `cold_start` | 1 | Knowledge layer (KEGG/Reactome/PPI/GRN) |
| `small_n` | 2–50 | Partial pooling + weak cohort signal |
| `full_cohort` | >50 | Full hierarchical Bayes (NumPyro / Blackjax) |

The `CohortModelOptimizer` satisfies the `OptimizerCompatible` protocol (same interface as `scarcity.meta.OnlineReptileOptimizer`) so the reused scarcity.meta wiring drives it without modification. "Domain" in scarcity maps to "patient" (or "disease head") in biotwin.

---

## Disease Structure

```
SharedImmuneCore  (shared latent subspace: cytokines, innate/adaptive balance)
       │
       ├─► CNSHead         (neurodegeneration, neuropsychiatry, connectome)
       ├─► OncologyHead    (clonal evolution, TME, treatment resistance)
       └─► AutoimmuneHead  (flare-remission, autoreactivity, epitope spreading)
```

---

## Knowledge Layer

**Role**: structural prior only — constrains the latent space and seeds cold-start priors.  
**NOT** an observation input.

Sources:
- **KEGG / Reactome** — metabolic and signalling pathways
- **SNOMED CT / GO / HPO** — disease and phenotype ontologies
- **DrugBank** — drug-target interactions
- **PPI / GRN** — protein-protein interaction and gene regulatory networks

All stored in `BioHypergraphStore` (adapter over `scarcity.engine.store.HypergraphStore`).

---

## Scarcity Reuse Summary

| Scarcity module | How reused in biotwin |
|---|---|
| `scarcity.runtime` | `EventBus` wrapped by `BioEventBus`; `Telemetry`/`DriftMonitor` (Page-Hinkley) reused for organizational-drift monitoring |
| `scarcity.governor.DynamicResourceGovernor` | Solver + `StiffnessGuard` registered as DRG subsystems; VRAM throttle on stiff SDE |
| `scarcity.federation.*` | Full hierarchical FL: gossip + client-level local DP, secure aggregation, two-layer + central DP, robust aggregation (KRUM/Bulyan/trimmed_mean), trust, replay guard, privacy accountant — only clinical packet shapes added |
| `scarcity.meta.*` | **Substantive magnitude-supply layer**: `AdaptationEngine` (episodic warm-start), `CrossDomainMetaLearner` (learning-to-learn), `OnlineReptileOptimizer`, `integrative_meta` (Tier-5 governance). `CohortModelOptimizer` satisfies `OptimizerCompatible`. (NOT "interface reference only.") |
| `scarcity.fmi.*` | Private cross-site meta-prior transport (`MetaPriorUpdate`, `WarmStartProfile`) — knowledge-level, no raw data |
| `scarcity.engine` (discovery) | `OnlineDiscoveryEngine` + 15 typed relationship hypotheses (rigorous online stats), `HypergraphStore` (CI/stability/regime), `Evaluator` (uncertainty), robust stats |
| `scarcity.engine` (downstream ML) | `anomaly` (streaming RRCF), `simulation.PolicySimulator` (graph shock propagation), `forecasting` (VARX+GARCH heteroskedastic intervals), `operators` (4 tiers incl. `counterfactual_lite`) |
| `scarcity.stream.*` | Async ingestion (PI-controller backpressure), windowing, `ReplayManager` (underpins version-migration replay) |
| `scarcity.synthetic.*` | Cohort-generation + scenario/ground-truth-benchmark **framework** reused for cold-start synthetic patients (biological content model is new) |
| `scarcity.causal.run_causal` | Delegated from `ClinicalCausalAdapter`; new code = clinical estimand specs only |

See `docs/REUSE_MAP.md` for the full inventory and per-module reuse mapping.

---

## Key Precision Points

- **"Data assimilation"** ≠ "online training". Never call state updates "online training".
- `EmbeddingArtifact` is the **sole** inter-process contract.  `dynamics_core` never imports `embedding_service`.
- The flat N=1 patient model is a **strict special case** of the hierarchical cohort model, not a separate implementation.
