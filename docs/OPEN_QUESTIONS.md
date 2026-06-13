# Open Questions

Design decisions flagged here rather than silently baked in. Each entry has a status and a recommendation where one exists.

---

## 1. Identifiability at N=1

**Problem**: The multi-scale latent model has O(latent_dim × n_scales) free parameters per patient. At N=1 (cold-start), almost none of these are identifiable from data alone. Knowledge-layer priors constrain some dimensions, but the effective rank of the Fisher information matrix will be much less than the parameter count.

**Risk**: The filter may produce confident-looking posteriors that are entirely prior-driven (i.e. the data contribution is negligible), giving the illusion of learning.

**Recommendations to evaluate**:
- Set a hard identifiability budget per scale (e.g. top-K principal components of the knowledge prior information matrix).
- Enforce that `IdentifiabilityChecker` runs before any clinical output is generated.
- Consider hierarchical shrinkage so that unidentified directions collapse to the population mean rather than drifting.
- Evaluate whether 6 scales are all simultaneously identifiable or whether some should be "frozen" until N grows.

**Status**: Unresolved. `biotwin/validation/identifiability/checker.py` scaffolded; analysis deferred.

---

## 2. Missing-Not-At-Random (MNAR)

**Problem**: Missingness in clinical data is almost never at random. Lab tests are ordered *because* clinicians suspect abnormality; imaging is ordered *because* of symptom escalation. A missingness mask that treats absent data as uninformative will systematically bias the latent state.

**Risk**: The filter will under-estimate disease severity in patients who have less data, precisely because sicker patients tend to have more data.

**Recommendations to evaluate**:
- Model the missingness mechanism jointly with the observation model (pattern mixture or selection model).
- At minimum, include the missingness pattern itself as a feature (informative missingness).
- The `missingness_mask` field in `EmbeddingArtifact` is a necessary but not sufficient fix.

**Status**: Unresolved. Current design treats missingness as MAR. Flag for Phase 2 modelling.

---

## 3. Encoder Distribution Shift

**Problem**: Frozen pretrained encoders were trained on distributions that differ from the deployment population (different hospital systems, sequencing platforms, scanner manufacturers, imaging protocols). Distribution shift degrades embedding quality in ways that are not captured by the `quality_score` field.

**Risk**: `EmbeddingArtifact.uncertainty` understates true uncertainty when the encoder is out-of-distribution. The filter trusts the embedding too much.

**Recommendations to evaluate**:
- Add an OOD detector per encoder (e.g. Mahalanobis distance in embedding space from training distribution).
- When OOD is detected, inflate `uncertainty` proportionally and set a flag in `provenance`.
- Consider periodic encoder recalibration (not fine-tuning — just output recalibration) per institution.

**Status**: Unresolved. No OOD detection scaffolded yet.

---

## 4. Stiffness / Compute Budget

**Problem**: The biological ODE is stiff across ~10 orders of magnitude in timescale (1ms neural → 30M s / year degeneration). Stiff ODE solvers (Kvaerno3/5) are expensive; VRAM spikes are hard to predict; JIT compilation times with Diffrax+Equinox can be long.

**Specific concerns**:
- Batching patients: can we batch across patients in one `diffeqsolve` call without exceeding VRAM? Likely not for large batches with full 6-scale hierarchy.
- Adjoint sensitivity: adjoint is memory-efficient but slower per step; direct backprop through the trajectory may be impractical at full scale.
- JIT warm-up: first JIT compile may take minutes for the full hierarchy; must be separated from online assimilation latency.

**Recommendations to evaluate**:
- Profile stiff vs explicit on a 2-scale toy model before committing to 6-scale design.
- Consider a **scale-separation approximation**: solve fast scales quasi-statically and only integrate the slow ODE fully.
- Register solver knobs with DRG (done in `biotwin/governor/`) to allow runtime degradation under pressure.

**Status**: Partially addressed (DRG registration scaffolded). Profiling deferred.

---

## 5. Shared Immune Core: Shared Subspace vs Shared Parameters

**Problem**: The architecture specifies a "shared immune/inflammatory latent core" consumed by all three disease heads. It is ambiguous whether this means:
- **(A) Shared parameters**: all three heads use the same immune-core weight matrix (enforces identical representation).
- **(B) Shared subspace**: each head projects into a common low-dimensional immune subspace (more flexible; allows head-specific immune representations that overlap in a shared basis).
- **(C) Shared input only**: the immune context vector is computed once and passed as input to all three heads (no parameter sharing beyond the common encoder).

**Trade-offs**: Option A is most constrained (fewest params, most regularisation); option C is least constrained (but risks the three heads learning divergent immune representations). Option B is a principled middle ground.

**Recommendation**: Default to option B (shared subspace via a shared linear projection) pending ablation. Flag if ablation shows A is sufficient.

**Status**: Unresolved. `SharedImmuneCore` scaffolded without committing to option.

---

## 6. Causal / SCM Commitment: Phase 1 vs Phase 2

**Problem**: The `ClinicalCausalAdapter` wraps `scarcity.causal.run_causal` (DoWhy/EconML). This provides correlational and interventional effect estimates under the standard potential-outcomes / SCM framework. However:
- The biotwin latent ODE is itself a mechanistic model that can produce counterfactuals by simulation. This is a different — and potentially more powerful — counterfactual paradigm.
- Committing to the DoWhy/EconML approach now may constrain the design for the stronger mechanistic counterfactuals in Phase 2.

**Question**: How far should Phase 1 commit to the statistical causal inference (DoWhy) approach vs leaving room for latent-ODE-based counterfactuals?

**Recommendation**: Keep the `ClinicalCausalAdapter` as a thin adapter for now (Phase 1: statistical estimands only). Add a `MechanisticCounterfactualAdapter` stub in Phase 2 once the ODE is implemented.

**Status**: Phase 1 design uses DoWhy wrapper only. Phase 2 path not yet designed.

---

## 7. kshiked/causal_adapter/ — Missing Package

**Problem**: The architecture specification lists `kshiked/causal_adapter/` as a package to import from. **This package does not exist in the repository.** The `kshiked/` package is entirely absent.

**Action required**: Clarify whether `kshiked/` was:
- (a) Renamed or merged into `scarcity/causal/` (most likely).
- (b) Planned but not yet created.
- (c) In a different repository.

**Current design**: `biotwin/causal/adapter/clinical_estimands.py` imports only from `scarcity.causal`. If `kshiked/causal_adapter/` is created later, the adapter can be updated without changing the interface.

**Status**: Blocking clarification needed before Phase 2 causal work begins.

---

## 8. Cold-Start Prior Strength

**Problem**: In the N=1 cold-start regime, the structured prior from the knowledge layer is the only constraint. If this prior is too vague (low precision), the filter is unconstrained and the latent state will overfit the first few observations. If too tight, genuine patient-specific signal is suppressed.

**The `precision_scale = 0.1` default** in `KnowledgePriorConfig` is a guess. It needs empirical calibration against real patient cohorts.

**Status**: Default set arbitrarily. Calibration deferred to validation phase.

---

## 9. Assimilation Trigger Thresholds

**Problem**: The trigger thresholds in `TriggerConfig` (`innovation_snr_threshold=3.0`, `prediction_error_threshold=2.0`, `kl_threshold=1.0 nat`) are educated guesses. Too low → assimilation fires too often (expensive, noisy updates). Too high → genuine state changes are missed.

**Status**: Defaults are placeholders. Must be calibrated on real patient trajectories.

---

## 10. Continuous vs Event-Driven Embedding Arrival

**Problem**: The `SurpriseTrigger` cooldown (`cooldown_s=60.0`) prevents rapid re-triggering for the same patient+scale. But some modalities arrive in bursts (e.g. wearable data during a hospital stay). The interaction between burst arrival and cooldown logic has not been designed.

**Status**: Unresolved. Cooldown mechanism is a stub; burst-handling policy deferred.
