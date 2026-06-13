# Version Migration

**(new subsystem — fixes A8, supports A12)**

`ModelVersion` versions *code*. But this system has at least four independently-changing things, and
when the **biology** changes — the substrate equations, the latent basis, the knowledge graph, the
calibrated parameters — every existing patient's stored posterior may become *semantically invalid*.
Silently reusing it is a correctness-and-safety bug. This doc defines what a version is and how
posteriors migrate across one.

---

## 1. Four version axes

| Axis | Example change | Effect on stored posteriors |
|---|---|---|
| **Code** | refactor, solver bugfix | Usually none (same semantics) |
| **Parameters** | recalibrated flare hazard prior | Posterior numerically shifts; re-derivable |
| **Knowledge graph** | KEGG/Reactome update, edge added/removed | Coupling structure changes; some latent dims gain/lose meaning |
| **Substrate / basis** | new latent dimension, changed equation form, scale added | Posterior lives in a **different space** — not comparable dim-for-dim |

A single `version` string hides this. Each `EmbeddingArtifact` and `PatientState` carries a
**structured `BiologyVersion`** = (`code`, `params`, `kg`, `substrate`) so the migration policy can
key off *which* axis moved.

---

## 2. Migration policy per axis

```
on version change Δ:
  if Δ is code-only and semantics unchanged:
      → posteriors valid as-is (record provenance only)

  if Δ is parameters:
      → REPLAY from artifact store: re-run assimilation with new params
        (data_infrastructure.md §5 makes this possible; the replay driver is
         scarcity.stream.ReplayManager — REUSE_MAP.md §8, not new). Cheap, exact, preferred.

  if Δ is knowledge-graph:
      → re-map changed couplings; latent dims whose anchored meaning changed are
        RE-PRIORED and re-derived by replay; flag dims that lost their anchor.

  if Δ is substrate/basis (new dims, changed equations):
      → posteriors are NOT dim-comparable. Two options:
         (a) REPLAY from artifacts under the new substrate (gold; requires artifact history)
         (b) PROJECT old posterior into new basis via a defined migration map, with
             INFLATED uncertainty to reflect the projection's lossiness
        Never silently copy old numbers into new dimensions.
```

**Replay is the backbone.** Because the artifact store is append-only and provenance-complete
(`data_infrastructure.md` §5), the canonical migration is "re-derive the posterior from scratch under
the new biology." Projection is the fallback for when full replay is too expensive or artifacts are
incomplete, and it must *cost uncertainty* — a migrated posterior is less certain than a replayed
one, and that shows up downstream (companion assistant, governance).

---

## 3. Patient graph patches (ties to A12)

`PatientGraphPatch`es (`dynamics_core.md` §6) — patient-specific overrides of the population
knowledge graph — are versioned independently and travel with the patient. A population-KG update
must **not** clobber a patient's patch (the patient still has the fusion gene after KEGG updates).
Migration re-applies patches on top of the new population graph and flags any patch that conflicts
with the update for human review.

---

## 4. Validity tracking & governance interaction

- Every `PatientState` records the `BiologyVersion` it was derived under. A twin running on a stale biology version is **flagged**, not used for decision-grade output, until migrated.
- A biology-version change is a **governance event** (`clinical_governance.md`): it can invalidate a validation claim, because the validated model is now a different model. Claims are re-asserted against the new version (rung-2 evidence may need refreshing) before clinical outputs resume.
- Migrations are auditable: "this posterior was migrated from v_x to v_y by replay/projection on date d" is part of the permanent record.

---

## 5. Backward compatibility of the contract

The `EmbeddingArtifact` schema itself can evolve. Schema changes are additive-where-possible and
versioned; the `ArtifactReader` in the dynamics core handles known prior schema versions so that old
artifacts remain replayable (which is the whole premise of §2). Breaking the artifact contract breaks
migration, so the contract is the most change-controlled object in the system.

---

## 6. Why this can't be deferred

The cold-start and calibration story (`cold_start_and_data_acquisition.md`,
`parameter_calibration.md`) *guarantees* frequent parameter and substrate changes early in the
project — every new cohort recalibrates, every modelling lesson reshapes the substrate. Without
migration, every such change either silently corrupts existing twins or forces throwing them away.
Migration is what lets the biology improve *without* invalidating the patients already on the system.
