# biotwin → scarcity Reuse Map

This document maps every biotwin subsystem onto the scarcity capability it reuses.

> **Rule:** Import from scarcity; never copy or fork scarcity code; never edit scarcity files.

> **Rewrite note (current):** the previous version of this map materially *undersold* scarcity — it
> listed `scarcity.meta` as "interface reference only," claimed a `scarcity.simulation.*` economics
> package was excluded (that package does not exist in this repo; the real `scarcity.engine.simulation`
> is a graph shock-propagator and **is** reused), and omitted `fmi/`, `stream/`, `engine/operators/`,
> `engine.anomaly`, `engine.forecasting`, `engine.robustness`, and `runtime` telemetry entirely. This
> version is a full inventory built by reading the source, not the prior summary. See
> `blueprint/organizational_identity.md` §6 for why the magnitude-supply layer (`meta` + `fmi` +
> `engine.forecasting`) is central rather than incidental.

---

## 0. Capability inventory (what scarcity actually provides)

Eleven packages, ~33k LOC. The biotwin builds *on top of* this; it does not rebuild it.

| Package | What it is | Maturity (per source) |
|---|---|---|
| `runtime` | EventBus pub/sub + Telemetry (EMA latency, EWMA error, **Page-Hinkley drift detection**), `DriftMonitor`, `LatencyTracker`; psutil/pynvml resource metrics | Production |
| `governor` | `DynamicResourceGovernor`: async control loop, sensors, resource profiler/forecaster, policy rules, actuators, subsystem registry, monitor, hooks | Production |
| `engine` | The online relationship-discovery engine + discovery-adjacent ML (anomaly, forecasting, simulation, robust stats, hypergraph store, GPU kernels, 4-tier operators) | Production (v2/v4 hardened) |
| `meta` | Meta-learning: Reptile optimizer, episodic-memory adaptation, cross-domain learning-to-learn, domain servers, Tier-5 meta-governance | Production |
| `fmi` | Federation–Meta Interface: standardised meta-prior packets + routing/validation/aggregation/emission, knowledge-level only, DRG-aware | Production |
| `federation` | Hierarchical FL: domain baskets, gossip + local DP, secure aggregation, two-layer aggregation + central DP, trust, replay guard, privacy accountant | Production |
| `causal` | Production causal-inference pipeline (`run_causal`): estimand specs, identification, estimation (DoWhy/EconML-style), refuters/validation, artifacts, time-series guards | Production |
| `stream` | Async ingestion with PI-controller rate regulation/backpressure, windowing, schema, sharding, cache, replay, stream federation | Production |
| `synthetic` | Cohort/behaviour simulator: account/content/behaviour generators, scenario + **policy-event injector**, synthetic ground-truth benchmark generator | Production (domain = social/econ; framework reusable) |
| `dashboard` | ASGI app skeleton (`create_app`, simulation manager attach) | Skeleton |
| `tests` | 36 test modules + fixtures across the above | — |

---

## 1. Runtime — bus + telemetry

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/core/bus/adapter.py` | `scarcity.runtime.EventBus`, `get_bus`, `reset_bus` | Full pub/sub broker, topic registration | `BIOLOGICAL_TOPICS` constants (incl. `MeasurementRequest` for active sensing), `BioEventBus` wrapper |
| `biotwin/monitoring/drift.py` | `scarcity.runtime.Telemetry`, `DriftMonitor`, `LatencyTracker` | **Page-Hinkley drift detection**, EMA/EWMA metrics, GPU/CPU telemetry | Biological-metric registration; ties drift alarms to `version_migration.md` staleness checks |

> Correction vs old map: telemetry/`DriftMonitor` was absent. It is directly reusable for
> "organizational drift" monitoring (`blueprint/organizational_identity.md` §2.4) — Page-Hinkley on
> recovered-edge stability flags when a patient's organization is rewriting.

---

## 2. Governor — DRG over the stiff solver

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/governor/registration.py` | `scarcity.governor.DynamicResourceGovernor`, `DRGConfig`, `SubsystemHandle` | Full async resource governance: sensors, profiler/forecaster, policy rules, actuators, monitor, hooks | `DRGSolverHandle`; `SolverSubsystemConfig` (rtol/atol bounds, trajectory count, batch size); VRAM estimation hook; `StiffnessGuard` registration (`dynamics_core.md` §3) |

---

## 3. Engine — recovery layer (form/direction) + discovery-adjacent ML

The engine is the largest reuse surface and was the most under-described. It splits into the
**recovery layer** (the paper's organizational recovery) and **discovery-adjacent ML** that the
biotwin downstream tasks consume directly.

### 3a. Recovery: the discovery engine

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/recovery/engine.py` | `scarcity.engine.OnlineDiscoveryEngine` (a.k.a. `Engine`), `Hypothesis`, `RelationshipType`, `HypothesisState` | Full streaming orchestrator: hypothesis pool → measurement → grouping; `MetaController` lifecycle (TENTATIVE→ACTIVE→DECAYING→DEAD); `HypothesisArbiter` conflict resolution; `AdaptiveGrouper` | Mapping of biological factors → engine variables; small-data-mode config for N=1 patients |
| (same) | `scarcity.engine.relationships` (10 core: causal/correlational/temporal/functional/equilibrium/compositional/competitive/synergistic/probabilistic/structural) + `relationships_extended` (5: mediating/moderating/graph/similarity/logical) | **15 typed hypotheses with rigorous online statistics**: F/t-tests with p-values, online RLS, transfer entropy, Engle-Granger/ADF, KS + Jensen-Shannon, ANOVA + η², CUSUM, Nadaraya-Watson | Biological type priors per relation (knowledge-seeded) |
| (same) | `scarcity.engine.store.HypergraphStore` | Evolving graph memory: `EdgeRec` with EMA effect, variance, **stability + CI bounds**, regime IDs, decay, schema versioning; hyperedges/partitions/indexing | `BioGraphType` enum; typed hyperedge factories; `PatientGraphPatch` overlay (`dynamics_core.md` §6) |
| (same) | `scarcity.engine.evaluator.Evaluator`, `bandit_router.BanditRouter`, `encoder`, `robustness` (`OnlineWinsorizer`, `OnlineMAD`, Huber) | Predictive-gain + **uncertainty + stability** scoring; bandit exploration; online path encoding; robust outlier statistics | Robust stats feed the QC/OOD gate (`data_infrastructure.md` §2 / **A11**) |

> Calibration note: the paper's six-step post-hoc calibration (permutation p-values → BH-FDR →
> block-bootstrap stability → `Score = z·π`) is realised through the engine's `evaluator`/`discovery`
> scoring (stability, CI, significance components observed in source). Any full standalone calibration
> harness is analysis-tier tooling layered on these outputs — **mandatory before a recovered
> biological edge is trusted** (`assimilation_and_counterfactual.md` §1).

### 3b. Discovery-adjacent ML — the downstream tasks the biotwin already gets

These were the biggest omissions. The biotwin blueprint scaffolded anomaly detection, directional
simulation, and magnitude forecasting as *new* — they substantially exist here.

| biotwin use | scarcity import | Reused | Newly written |
|---|---|---|---|
| Residual/structural anomaly detection (`assimilation_and_counterfactual.md`, blueprint §5 analogue) | `scarcity.engine.anomaly` | **Streaming RRCF CoDispersion** (Numba), immune to masking by anomaly swarms | Graph-conditioned residual wrapper over recovered biological edges |
| Directional treatment rehearsal / shock propagation (`assimilation_and_counterfactual.md` §3) | `scarcity.engine.simulation.PolicySimulator` | Propagates shocks through the discovered hypothesis graph using edge direction + sign; **small-data TENTATIVE fallback** | `BiologicalShock`/`BiologicalPolicy` mapping; competing-risk-aware output |
| Magnitude supply with honest uncertainty (`parameter_calibration.md` §3b) | `scarcity.engine.forecasting` | **Online Bayesian VARX + GARCH(1,1)** → heteroskedastic intervals that widen under scarcity | Biological state-vector mapping; band feeds `ui_ux.md` §2 provenance rendering |

### 3c. Operators — 4 tiers of GPU primitives

| biotwin use | scarcity import | Reused |
|---|---|---|
| Online feature ops | `scarcity.engine.operators` Tier 0 (`attn_*`, sketch, `r2_gain`/`nll_gain`/`granger_step`, `page_hinkley`/`sign_agreement`/`spearman_concordance`) | Mathematical primitives, evaluation, stability/drift |
| Structural/relational features | Tier 1 (`temporal_fusion`, `regime_gate`, `denoise_lite`), Tier 2 (`signed_message_passing`, `random_walk_with_restart`, `diffusion_sketch`, `relational_attention`) | Composite + graph-reasoning features |
| Mechanistic counterfactual support (Phase 2) | Tier 3 (`directional_causality`, **`counterfactual_lite`**, `causal_graph_propagation`, `temporal_causal_fusion`) | Counterfactual/causal operators — back `MechanisticCounterfactualAdapter` |
| Cross-scale fusion | Tier 4 (`multi_modal_fusion`, `hierarchical_context_integrator`, `forecast_integrator`, `adaptive_meta_aggregator`) | Multi-modal/hierarchical integration |

### 3d. GPU / scale

`scarcity.engine.gpu_engine`, `gpu_batch_rls`, `gpu_hypothesis_pool`, `vectorized_core` provide
batched/GPU hypothesis evaluation — relevant to the stiffness/compute budget concern
(`OPEN_QUESTIONS.md` #4) for batching patients.

---

## 4. Meta — the magnitude-supply layer (NOT "interface reference only")

This is the correction that prompted the rewrite. `scarcity.meta` is reused **substantively** as the
engine that supplies magnitudes to data-poor patients (`blueprint/organizational_identity.md` §6b,
`parameter_calibration.md` §3b).

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/calibration/warm_start.py` | `scarcity.meta.AdaptationEngine`, `EpisodicMemory`, `ContextEncoder` | Context-encode → top-k episodic retrieval of similar domains → similarity-weighted parameter-delta blend → adapt; Reptile fallback on memory miss | Patient context featurisation; biological parameter keys |
| `biotwin/cohort_model/inference/interface.py` | `scarcity.meta.OnlineReptileOptimizer`, `MetaScheduler`, `MetaPacketValidator`, `MetaStorageManager` | Global-prior maintenance, adaptive β, **rollback + backup versions**, scheduling, validation, storage | `CohortModelOptimizer` (satisfies `OptimizerCompatible`); three-regime hierarchical Bayes |
| `biotwin/calibration/cross_domain.py` | `scarcity.meta.CrossDomainMetaLearner`, `CrossDomainMetaAggregator`, `DomainMetaLearner` | **Learning-to-learn**: cross-domain prior that sharpens with episode saturation (0→1); trimmed-mean/median fallback aggregation | Maps "domain"→"patient"/"disease head"; recoverability-hierarchy gating (`organizational_identity.md` §5) |
| `biotwin/governance/meta_governance.py` | `scarcity.meta.integrative_meta` (Tier-5) | Online rule-based meta-governance: telemetry aggregation, health eval, controller/evaluator/DRG adjustment, safety enforcement | Clinical-safety policy rules (`clinical_governance.md` §7 gates) |

> "Domain" in scarcity meta maps to "patient" (or "disease head") in biotwin at call sites — no
> scarcity edits.

---

## 5. FMI — private cross-site prior transport (was entirely absent)

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/federation/meta_priors.py` | `scarcity.fmi.FMIService`, `MetaPriorUpdate`, `WarmStartProfile`, `MetaSignalPack`, `PolicyOutcomePack`, `ConceptCausalSummary`, `FMIEncoder`, `FMIValidator`, `FMIRouter`, `FMIAggregator`, `FMIEmitter` | Knowledge-level meta-prior packets + routing/validation/aggregation/emission; **no raw data**; DRG-aware | Clinical packet profile classes; k-anonymity gate before emission (`clinical_governance.md` §5 / **A15**) |

> This is the mechanism by which a rare-disease head borrows magnitude priors across sites without
> sharing patient data — the privacy-preserving half of the cold-start solution
> (`cold_start_and_data_acquisition.md`).

---

## 6. Federation — transport, robust aggregation, privacy

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/federation/clinical_packets.py` | `scarcity.federation.HierarchicalFederation(+Config)`, `FederatedAggregator`, `AggregationMethod` (trimmed_mean/KRUM/Bulyan), `PrivacyGuard`, `TrustScorer`, `PacketValidator`, `secure_aggregation.SecureAggClient`/`SecureAggCoordinator` | Domain baskets + **gossip with client-level local DP** + staleness buffers + two-layer aggregation + **central DP**; secure aggregation (ephemeral key pairs); robust Byzantine aggregation | `CohortParamDelta` payload; `PatientLevelPrivacyRecord` audit log; `ClinicalFederationWiring` |
| (same) | `scarcity.federation.buffer.PrivacyAccountant`, `ReplayGuard`, `TriggerEngine`; `gossip.MaterialityDetector`, `LocalDPMechanism`, `PeerSampler` | (ε,δ) accounting, replay defence, materiality-gated push, per-client participation caps | Per-patient privacy-budget burn-down surfaced to operator console (`ui_ux.md` §8) |
| (same) | `scarcity.federation.DomainServer(+Registry)`, `GlobalMetaMemory`, `packets.*` (`PathPack`, `EdgeDelta`, `AdaptationRequest/Response`, `DomainSyncPacket`), `ws_transport` | Domain-server elevation, global meta-memory snapshots, packet schemas, websocket transport | Clinical packet shapes only |

---

## 7. Causal — statistical estimands (Phase 1)

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/causal/adapter/clinical_estimands.py` | `scarcity.causal.run_causal`, `EstimandSpec`, `EstimandType`, `RuntimeSpec`, `TimeSeriesPolicy`, `CausalRunResult`, `FeatureBuilder`, `Identifier`, `Validator` | Full DoWhy/EconML-style pipeline: identification, estimation (`EstimatorFactory`), refuters/validation, artifacts, **time-series validation guards**, parallel chunked runs | `ClinicalEstimandSpec` (ATE/CATE for treatment rehearsal), `ClinicalCausalAdapter`, `TreatmentType` enum |

> Phase 2 mechanistic counterfactuals additionally use `engine.operators` Tier 3 (§3c). The
> `kshiked/causal_adapter/` named in the original architecture spec does **not exist** in this repo —
> see `docs/OPEN_QUESTIONS.md` #7.

---

## 8. Stream — ingestion (was absent)

| biotwin module | scarcity import | Reused | Newly written |
|---|---|---|---|
| `biotwin/embedding_service/ingest/stream.py` | `scarcity.stream.StreamSource` (PI-controller rate regulation/backpressure), `WindowBuilder`, `SchemaManager`, `StreamSharder`, `CacheManager`, `ReplayManager`, `StreamFederator` | Async ingestion, windowing, schema management, sharding, cache, **replay** (basis for version-migration re-derivation), stream federation | Modality adapters; `IdentityResolution` (`data_infrastructure.md` §4 / **A14**) |

> `ReplayManager` underpins `version_migration.md`'s replay-from-artifacts migration path.

---

## 9. Synthetic — cohort bootstrap (reframed, not "not applicable")

| biotwin use | scarcity import | Reused | Newly written |
|---|---|---|---|
| Cold-start synthetic patient cohorts (`cold_start_and_data_acquisition.md` §2 rung 3) | `scarcity.synthetic.SyntheticPipeline`, `ScenarioManager`, `PolicyEventInjector`, `benchmark_generator` | Cohort/behaviour-generation **framework**, scenario/event injection, synthetic ground-truth SCM generator (for identifiability + calibration testing) | Biological generative process (the SDE of `dynamics_core.md`) as the content model; honesty label "synthetic — not clinical evidence" |

> Correction vs old map ("economic generator; not applicable"): the *domain content* is social/econ,
> but the *generation + scenario + ground-truth-benchmark framework* is exactly what Phase-0 needs to
> stress-test identifiability and calibration before any patient (`testing_and_validation.md`).

---

## 10. What is genuinely NOT reused

| Scarcity module | Reason |
|---|---|
| `scarcity.dashboard` (as-is) | ASGI skeleton; the biotwin operator/clinician consoles (`ui_ux.md`) are new surfaces, though they may reuse `create_app` as a base. |
| Social/econ *content* of `scarcity.synthetic` (accounts, content, Kenya policy vocab) | Domain-specific; the *framework* is reused (§9), the content is replaced by the biological generative model. |
| KShield / Sentinel security dashboards (if present elsewhere) | Out of scope this phase. |

> There is **no** `scarcity.simulation.*` economics package (SFCEconomy / MultiSectorSFCEngine /
> Phillips/Taylor/Okun / KNBS IO tables) in this repository. The previous map listed it as excluded;
> it simply does not exist here. The simulation that exists — `scarcity.engine.simulation` — is a
> graph shock-propagator and **is reused** (§3b).

---

## Summary of corrections made in this rewrite

1. `meta` reclassified from "interface reference only" → **substantive magnitude-supply layer** (§4).
2. Added `fmi` (§5), `stream` (§8), `engine.operators` 4 tiers (§3c), `engine.anomaly`/`forecasting`/`simulation`/`robustness` (§3b), `runtime` telemetry/drift (§1), `engine.store` CI/stability (§3a) — all previously absent.
3. Removed the non-existent `scarcity.simulation.*` exclusion; documented the real `engine.simulation` as reused (§10, §3b).
4. Reframed `synthetic` from "not applicable" → cold-start cohort framework (§9).
5. Added the capability inventory (§0) so the scope of what biotwin stands on is explicit.
