# Data Infrastructure

The fast process (Process 1): turn raw multimodal clinical data into `EmbeddingArtifact`s, plus the
storage, identity, and quality machinery the slow process depends on. Fixes **A11** (QC/OOD before
surprise), **A14** (identity), and supports **A9** (informative missingness).

> **Reuse posture.** Ingestion is `scarcity.stream` (async `StreamSource` with PI-controller
> backpressure, `WindowBuilder`, `SchemaManager`, `ReplayManager`) — not new (`REUSE_MAP.md` §8).
> Robust QC statistics are `scarcity.engine.robustness` (`OnlineWinsorizer`/`OnlineMAD`/Huber).
> Distribution-drift monitoring is `scarcity.runtime.DriftMonitor` (Page-Hinkley). Biotwin-new:
> the biological encoders, the OOD detector, `IdentityResolution`, and the QC/OOD→surprise ordering.

---

## 1. Pipeline

```
raw modality data ──► ingest/validate ──► preprocessing ──► frozen encoder ──► QC + OOD ──► EmbeddingArtifact ──► artifact store
       (scarcity.stream)                                    (engine.robustness)            (replayable; engine.store CI)
```

The `EmbeddingArtifact` (defined in `biotwin/core/contracts/`) carries: `patient_id, modality_id,
biological_scale, embedding, uncertainty, missingness_mask, timestamp, scale_tag, quality_score,
provenance, version`. It is the **sole** inter-process contract; the dynamics core never imports the
embedding service.

---

## 2. QC + OOD as a first-class stage (fixes A11)

Quality is not just a scalar passed downstream and trusted. Two gates produce structured signals the
filter's surprise logic depends on:

- **QC gate:** schema validity, provenance completeness, modality-specific sanity (e.g. sequencing depth, image artifact detection, signal dropout for wearables/ECG). Failing artifacts are quarantined, not silently dropped — a missing-because-bad observation is informative (`A9`).
- **OOD gate:** per-encoder out-of-distribution detector (Mahalanobis distance from the encoder's training distribution). On flag: inflate `uncertainty`, set a `provenance` OOD flag. Hard-OOD → quarantine. This is the concrete fix for `OPEN_QUESTIONS.md` #3 — the original `quality_score` could not catch distribution shift.

Only artifacts passing both gates reach the surprise trigger (`assimilation_and_counterfactual.md`
§1). This ordering is the whole point: **surprise must never fire on a bad measurement.**

---

## 3. Encoder governance

Frozen pretrained encoders are a versioned asset, not an implementation detail:

- Each encoder has an `EncoderCard`: training distribution summary, version, modality, output dim, the Mahalanobis reference statistics for the OOD gate, and a per-institution recalibration record.
- **Recalibration, not fine-tuning:** when an institution's inputs are systematically OOD (different scanner/platform), we recalibrate the *output* (affine/temperature) and the OOD reference, never the encoder weights — keeping the embedding space stable so the dynamics core's observation model `H` doesn't silently shift under it.
- Encoder version is part of `EmbeddingArtifact.version`; a change there is a biology-adjacent version event handled by `version_migration.md`.

---

## 4. Patient identity & record linkage (fixes A14)

The original design assumed `patient_id` is given. It is not — it is the output of an unsolved
upstream problem:

- **Cross-system linkage:** the same person appears in EHR, lab, imaging, sequencing, and wearable systems under different identifiers. An `IdentityResolution` layer maps source records to a canonical `patient_id` with a *match confidence*; low-confidence merges are flagged, never silently joined (a wrong merge corrupts two twins at once).
- **Biological identity drift:** identity is not static — pregnancy, transplant (now carrying donor tissue), major surgery, aging. These are represented as `IdentityEpoch` boundaries on the patient timeline; the dynamics core may reset/branch certain latent factors at an epoch boundary rather than assuming continuity (a transplant recipient's immune core is partly the donor's).
- Identity errors are a **safety issue**, not a data-quality nicety: they are surfaced to clinical governance and can block twin instantiation.

---

## 5. Artifact store

- Append-only, content-addressed store of `EmbeddingArtifact`s (`.npz` + `.json`), partitioned by patient and scale, indexed by timestamp.
- Provenance and version on every artifact make the store **replayable**: given a code/biology version, the dynamics core can recompute a patient's posterior from the artifact history (the basis for `version_migration.md` re-derivation).
- The store is the audit substrate for clinical governance — every clinical-grade output traces back to the exact artifacts and versions that produced it.

---

## 6. Where the data first comes from

Day-one for a *system* (not just a patient) there is no artifact history and no cohort. That
bootstrap problem — synthetic pretraining data, public cohorts, partner-site retrospective data, and
the cold-start path — is large enough to have its own doc: `cold_start_and_data_acquisition.md`.

---

## Open items inherited

- MNAR (OPEN_QUESTIONS #2 / **A9**): pattern-mixture observation model is the Phase-2 commitment; Phase-1 ships missingness-pattern-as-feature.
- Encoder shift (OPEN_QUESTIONS #3): OOD gate above is the proposed answer; reference-statistic collection per encoder is the remaining build.
