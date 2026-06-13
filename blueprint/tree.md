# Package Tree (target) — with build classification

The layout the blueprint implies. This is the **who-builds-what** artifact: every package is tagged
so design and `docs/REUSE_MAP.md` agree before any code is written.

Legend:
- `[ADAPTER]` — thin wrapper over a scarcity module; **we write glue, not algorithms.**
- `[NEW]` — genuinely biotwin-new (no scarcity equivalent).
- `[NEW+REUSE]` — new orchestration that *calls into* scarcity for the heavy lifting.

Nothing here lives in `scarcity/` — biotwin imports scarcity, never the reverse, never edits it.

```
biotwin/
├── core/
│   ├── contracts/            [NEW]        EmbeddingArtifact, PatientState, LatentUpdate,
│   │                                      SurpriseSignal, StructuredPrior, OptimizerCompatible,
│   │                                      BiologyVersion. The one inter-process contract.
│   ├── bus/                  [ADAPTER]    over scarcity.runtime.EventBus; + BIOLOGICAL_TOPICS,
│   │                                      MeasurementRequest topic
│   └── storage/              [ADAPTER]    over scarcity.engine.store.HypergraphStore (CI/stability/
│                                          regime) + append-only replayable artifact store
│
├── embedding_service/        # PROCESS 1 (PyTorch, offline)
│   ├── ingest/               [ADAPTER]    over scarcity.stream (StreamSource/Window/Replay) +
│   │                                      IdentityResolution [NEW]  ── A14
│   ├── preprocessing/        [NEW]        per-modality
│   ├── encoders/             [NEW]        frozen biological encoders + EncoderCard + OOD ref stats
│   └── qc/                   [NEW+REUSE]  QC/OOD gates [NEW] using engine.robustness (Winsorizer/
│                                          MAD/Huber) + runtime.DriftMonitor (Page-Hinkley)  ── A11
│
├── dynamics_core/            # PROCESS 2 (JAX + Diffrax + Equinox)
│   ├── state/                [NEW]        multi-scale latent + absorbing-state layer  ── A2
│   ├── sde/                  [NEW]        drift + diffusion + jump terms (no scarcity equiv)  ── A1
│   ├── coupling/             [NEW]        ScaleCouplingOperator + QSS + StiffnessGuard
│   ├── observation/          [NEW]        H_modality; pattern-mixture missingness  ── A9
│   ├── assimilation/
│   │   ├── trigger/          [NEW+REUSE]  ordering [NEW]; residual scoring → engine.anomaly (RRCF)
│   │   ├── filter/           [NEW]        EKF / EnKF / learned strategies (JAX)
│   │   └── active_sensing/   [NEW+REUSE]  info-gain ranking [NEW] over PolicySimulator+forecasting; A10
│   └── counterfactual/       [NEW+REUSE]  ClinicalCausalAdapter→causal.run_causal;
│                                          directional→engine.simulation.PolicySimulator;
│                                          mechanistic→engine.operators Tier-3 (counterfactual_lite)
│
├── heads/                    [NEW]        shared_immune_core (option B) + cns/ oncology/ autoimmune/
│
├── pharmacology/             [NEW]        pk/ pd/ regimen/ (PK time-course, PD interactions)  A3,A13
│
├── calibration/              # the MAGNITUDE-SUPPLY layer
│   ├── registry/             [NEW]        ParameterRecord (units/source/range mandatory)  ── A5
│   ├── warm_start/           [ADAPTER]    over scarcity.meta.AdaptationEngine + EpisodicMemory
│   ├── cross_domain/         [ADAPTER]    over scarcity.meta.CrossDomainMetaLearner
│   ├── uncertainty/          [ADAPTER]    over scarcity.engine.forecasting (VARX+GARCH bands)
│   └── sensitivity/          [NEW]        stiff/sloppy analysis
│
├── cohort/
│   ├── model/                [NEW+REUSE]  CohortModelOptimizer (OptimizerCompatible) driving
│   │                                      scarcity.meta.OnlineReptileOptimizer wiring
│   └── sources/              [NEW+REUSE]  CohortSource registry [NEW] + synthetic rung over
│                                          scarcity.synthetic framework  ── A6
│
├── companion/                [NEW]        patient/ clinician/ safety/ crisis/ grounding/  ── A4
│                                          (safety filters are deterministic code; chat is an LLM app)
│
├── governance/
│   ├── samd/                 [NEW]        intended-use, classification records  ── A7
│   ├── validation/           [NEW]        per-claim evidence ledger, IdentifiabilityChecker
│   ├── privacy/              [NEW+REUSE]  k-anonymity gate [NEW] over federation.buffer.
│   │                                      PrivacyAccountant + secure_aggregation  ── A15
│   └── gates/                [NEW]        enforced switches (cold_start disable, stale-version block)
│
├── versioning/               # ── A8, A12
│   ├── biology_version/      [NEW]        structured (code, params, kg, substrate)
│   ├── migration/            [NEW+REUSE]  replay via scarcity.stream.ReplayManager; project [NEW]
│   └── patches/              [NEW]        PatientGraphPatch lifecycle
│
├── federation/               [ADAPTER]    clinical packets over scarcity.federation (hierarchical,
│                                          gossip+localDP, secure agg, central DP) + scarcity.fmi
│                                          (MetaPriorUpdate/WarmStartProfile transport)
├── governor/                 [ADAPTER]    DRG registration of stiff-SDE solver + StiffnessGuard
├── monitoring/               [ADAPTER]    over scarcity.runtime.Telemetry/DriftMonitor
├── knowledge/                [NEW+REUSE]  KG ingestion/versioning [NEW] over BioHypergraphStore
└── ui/                       [NEW+REUSE]  patient/clinician frontends [NEW]; operator console may
                                           base on scarcity.dashboard.create_app  ── A18
```

## What this means for build effort

- **Anomaly detection, directional simulation, forecasting-with-uncertainty, federation+DP, causal estimands, async ingestion, robust stats, drift detection, meta warm-start, synthetic benchmarks** are all `[ADAPTER]` or the reuse half of `[NEW+REUSE]` — **scarcity already implements the algorithm.** We do not rebuild these.
- The genuinely `[NEW]` core is: the **SDE substrate** (drift/diffusion/jump, scale coupling, absorbing states), the **biological encoders + QC/OOD gates**, the **disease heads + immune core**, **pharmacology PK/PD**, the **parameter registry**, the **companion safety/crisis layer**, **governance gates + SaMD/validation**, **version migration**, and the **patient/clinician UI**.
- Everything `[NEW]` is biology/clinical/safety domain content. Everything `[ADAPTER]` is plumbing onto a built engine. That split is the point of this rewrite.

## Cross-reference: assumption → package

| Assumption | Primary package | Build class |
|---|---|---|
| A1 SDE+jumps | `dynamics_core/sde/` | NEW |
| A2 absorbing states | `dynamics_core/state/` | NEW |
| A3 polypharmacy | `pharmacology/` | NEW |
| A4 companion safety | `companion/` | NEW |
| A5 calibration registry | `calibration/registry/` | NEW (supply layers ADAPTER) |
| A6 bootstrap cohort | `cohort/sources/` | NEW+REUSE |
| A7 governance | `governance/` | NEW |
| A8 version migration | `versioning/` | NEW+REUSE |
| A9 MNAR | `dynamics_core/observation/` | NEW |
| A10 active sensing | `dynamics_core/assimilation/active_sensing/` | NEW+REUSE |
| A11 QC before surprise | `embedding_service/qc/` | NEW+REUSE |
| A12 patient topology | `versioning/patches/` + `dynamics_core/coupling/` | NEW |
| A13 PK/PD delay | `pharmacology/pk/` | NEW |
| A14 identity | `embedding_service/ingest/` | NEW (ingest ADAPTER) |
| A15 k-anonymity | `governance/privacy/` | NEW+REUSE |
| A16 form vs magnitude | `calibration/` (+ `organizational_identity.md`) | ADAPTER (meta/fmi/forecasting) |
| A17 consumer-depth governance | `dynamics_core/counterfactual/` + `governance/gates/` | NEW |
| A18 UI/UX | `ui/` | NEW+REUSE |
```
