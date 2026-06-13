# Assimilation & Counterfactual

Two responsibilities of the dynamics core: (1) fold new observations into the posterior
(assimilation), and (2) roll the posterior forward under hypothetical interventions
(counterfactual / treatment rehearsal). This doc fixes **A10** (one-way contract / no active
sensing) and **A11** (surprise upstream of QC) and deepens **A9** (MNAR).

> **Reuse posture (who builds what).** Most of this is *adapter work over existing scarcity modules*,
> not new ML. Surprise/anomaly scoring → `scarcity.engine.anomaly` (streaming RRCF). Directional
> rehearsal → `scarcity.engine.simulation.PolicySimulator`. Mechanistic counterfactuals →
> `scarcity.engine.operators` Tier 3 (`counterfactual_lite`, `directional_causality`,
> `causal_graph_propagation`). Statistical estimands → `scarcity.causal.run_causal`. See
> `docs/REUSE_MAP.md` §3b, §3c, §7. The biotwin-new parts are: the QC/OOD-before-surprise *ordering*,
> the biological observation model, the active-sensing back-channel, and competing-risk framing.

---

## 1. The assimilation pipeline (ordering matters)

The original design fired "surprise" on innovation magnitude. That is unsafe: a corrupted scan or an
out-of-distribution embedding produces a *large* innovation and would trigger a confident, wrong
update. Correct ordering:

```
EmbeddingArtifact
   │
   ▼
[1] QC gate          — reject/flag artifacts failing quality_score / schema / provenance checks
   │
   ▼
[2] OOD gate         — Mahalanobis-in-embedding-space vs encoder training dist; inflate uncertainty,
   │                    set provenance flag (OPEN_QUESTIONS #3). Hard-OOD → quarantine, do not assimilate.
   ▼
[3] Surprise trigger — innovation / prediction-error / KL, computed AFTER noise inflation
   │                    (so OOD inputs can't masquerade as genuine surprise). Residual anomaly
   │                    scoring reuses scarcity.engine.anomaly (streaming RRCF CoDispersion).
   ▼
[4] Assimilation     — FilterStep: predict (SDE flow) → update (Bayesian)
   │
   ▼
[5] Identifiability   — IdentifiabilityChecker; unidentified directions shrink to cohort mean
   │                    (OPEN_QUESTIONS #1), not allowed to drift on one observation
   ▼
PatientState update + audit record
```

Steps [1]–[2] are the **A11** fix and live conceptually in `data_infrastructure.md`; they gate
whether [3] even runs.

### Surprise trigger types (unchanged, recalibrated)

INNOVATION / PREDICTION_ERROR / KL_DIVERGENCE as in `docs/ARCHITECTURE.md`. Thresholds
(`innovation_snr=3.0`, `pred_err=2.0`, `kl=1.0 nat`) are placeholders (OPEN_QUESTIONS #9) — see
`parameter_calibration.md` for how they get real values. **At cold-start the noise model *is* the
prior**, so "surprise relative to prediction" is ill-defined; in the `cold_start` regime the trigger
falls back to a fixed observation-count / time cadence until the posterior has enough data to make
innovation meaningful.

### Burst / cooldown (OPEN_QUESTIONS #10)

Replace the flat `cooldown_s=60` with a **per-scale token bucket**: bursty fast-scale modalities
(wearables during admission) drain a budget that refills at the scale's characteristic timescale, so
a hospital-stay burst yields one assimilation per clinically meaningful window, not per packet.

---

## 2. MNAR / informative missingness (deepens A9)

Missingness is modelled, not ignored:

- The observation model is **pattern-mixture**: latent read-out conditions on *which* modalities are present, because presence is informative (a test was ordered because something was suspected).
- `LOST_TO_FOLLOWUP` is an explicit absorbing state (`dynamics_core.md` §4) whose hazard correlates with latent severity, so disappearance is informative rather than neutral.
- This is a Phase-2 modelling commitment; Phase-1 ships with the missingness *pattern as an input feature* (the minimal fix) and a documented bias caveat surfaced to clinical governance.

---

## 3. Counterfactual / treatment rehearsal

Two paradigms, as flagged in `OPEN_QUESTIONS.md` #6:

- **Phase 1 — statistical:** `ClinicalCausalAdapter` over `scarcity.causal.run_causal` (full DoWhy/EconML pipeline: identification, estimation, refuters, time-series guards — `REUSE_MAP.md` §7). ATE/CATE estimands for treatment comparisons where cohort data supports them. Thin wrapper only.
- **Phase 1 — directional (the trustworthy-at-N=1 path):** `scarcity.engine.simulation.PolicySimulator` already propagates a shock through the discovered hypothesis graph using edge direction + sign, with a small-data TENTATIVE fallback. This *is* the directional treatment-rehearsal engine (the paper's 91%-coherence §6 result; `organizational_identity.md` §4). The biotwin work is mapping `BiologicalShock`/`BiologicalPolicy` onto it and adding competing-risk output — **not** writing a propagator.
- **Phase 2 — mechanistic:** the latent SDE *is* a structural causal model. A counterfactual is: fix the posterior at `t`, set `u(t..t+H)` to the candidate regimen, and integrate forward — producing full trajectory distributions, absorbing-event probabilities, and (crucially) the **resistance/flare hazards** that statistical estimands cannot give. `MechanisticCounterfactualAdapter` builds on `scarcity.engine.operators` Tier 3 (`counterfactual_lite`, `directional_causality`, `causal_graph_propagation`, `temporal_causal_fusion`) rather than from scratch. **Per `organizational_identity.md` §4, this deep path must source magnitudes from the meta-prior (`scarcity.meta`/`fmi`), never free-estimate them per-patient.**

Both must report counterfactuals as **distributions with competing-risk probabilities**, never a
single mean path (`dynamics_core.md` §4). Treatment rehearsal output is an input to the companion
assistant and is gated by `clinical_governance.md` — it is decision-*support*, not a decision.

**Polypharmacy:** rehearsal candidates are *regimens* (combinations + schedules), not single agents.
The `u(t)` they map to is built by `polypharmacy.md`'s PK/PD layer.

---

## 4. Active sensing — the missing back-channel (fixes A10)

A twin that only listens is half a twin. The most valuable thing it can output is *what to measure
next*. We add a back-channel that does **not** violate the one-way `EmbeddingArtifact` contract:

- The dynamics core never imports `embedding_service`. Instead it emits a `MeasurementRequest` event on `BioEventBus` (a new biological topic).
- A `MeasurementRequest` ranks candidate observations by **expected information gain** about a decision-relevant quantity (e.g. which lab/scan most reduces variance on flare hazard or resistance probability), subject to cost/risk/availability.
- Who consumes it depends on tier: in the research tier it can drive an automated acquisition queue; in the clinical tier it is a *suggestion* surfaced to the clinician through the companion assistant ("the twin's flare-risk estimate is most uncertain; a CRP + anti-dsDNA would sharpen it"). It never orders a test.

This is optimal experimental design layered on the existing filter — the value-of-information
computation reuses the same forward-rollout machinery as counterfactuals (`PolicySimulator` +
`engine.forecasting` for the variance-reduction estimate). The back-channel topic rides
`scarcity.runtime.EventBus`; only the `MeasurementRequest` schema and the info-gain ranking are new.

---

## Open items inherited

- Trigger thresholds (OPEN_QUESTIONS #9) → `parameter_calibration.md`.
- Cold-start prior strength (OPEN_QUESTIONS #8) → interacts with the cold-start surprise fallback above.
