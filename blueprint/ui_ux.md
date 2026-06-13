# UI / UX

The blueprint had no interface layer. For a decision-grade twin with patient, clinician, and operator
audiences this is a real gap (ledger **A18**). This doc defines the surfaces and the interaction
principles — the most important of which falls straight out of `organizational_identity.md`: **the UI's
central job is to render the form/magnitude distinction honestly.** A UI that shows a prior-driven
hazard as a confident number undoes the entire scarcity-aware design behind it.

---

## 1. Three surfaces, three audiences

| Surface | Audience | Purpose | Gated by |
|---|---|---|---|
| **Patient app** | patient / caregiver | trends, education, companion chat, adherence, crisis path | `companion_assistant.md` (patient scope), lowest SaMD class |
| **Clinician console** | treating clinician | posteriors, hazards, treatment rehearsal, audit trace | `companion_assistant.md` (clinician scope), higher SaMD class |
| **Operator / research console** | model operators, researchers | calibration, validation ledger, version migration, governance gates, cohort/federation health | research tier; not patient-facing |

These mirror the tier separation in `companion_assistant.md` and `clinical_governance.md` — they are
*different device classes* and therefore genuinely different products sharing a backend, not one app
with role flags bolted on.

---

## 2. The cardinal principle: show form confidently, show magnitude honestly

Every quantitative element in the UI is tagged, visibly, as **form/direction** (recoverable,
per-patient) or **magnitude** (cohort-borrowed, uncertain at low N) — per `organizational_identity.md`
§3. Concrete rules:

- **Direction/structure** ("inflammation drives fatigue in you", "this regimen lowers flare risk") renders as a confident, plain statement or a solid graph edge.
- **Magnitude** ("flare risk ≈ 18%/yr", "effect size −1.2") *never* renders as a bare number. It renders as an interval/fan with a **provenance chip**: `data-driven` (solid) vs `prior-driven` / `cohort-borrowed` (hatched, muted). A prior-driven magnitude at cold start is shown as a wide band labelled "estimated from people like you, not yet from you."
- **No free-floating clinical numbers.** Mirrors the companion's hallucination-containment rule (`companion_assistant.md` §2.3): if there's no grounding object, there's no number on screen.

This single principle is what keeps the interface faithful to the theory. It is testable
(`testing_and_validation.md`): a UI snapshot test asserts that no `prior-driven` magnitude is ever
rendered without its band and chip.

---

## 3. The signature view: the patient's organizational identity

The recovered typed dependency graph is a *first-class visual*, not a debug artefact — it is, per the
theory, the most recoverable and most honest thing the twin knows about a patient:

- **Biological wiring view:** the patient's typed graph across scales/heads — nodes = biological factors, edges = typed/directional relations (causal, competitive, mediating, …), colour = relation type, solidity = calibration confidence (`Score = z·π`). This is the patient's organizational identity made visible.
- **Drift view:** the same graph over time, showing which structure persists and which rewrites (`organizational drift` vs `identity change` from the theory's §2.4). A clinician seeing the wiring *stay stable while magnitudes wander* is seeing the core thesis directly.
- **Recoverability overlay:** edges are visually demoted by hierarchy tier (univariate solid → pairwise → three-way ghosted/"insufficient data"), so a viewer never mistakes an unrecovered three-way interaction for an established one (`organizational_identity.md` §5).

---

## 4. Uncertainty & risk visualization patterns

- **Forecasts as fans, never lines** — the SDE posterior is a distribution; rendering a mean path violates `dynamics_core.md` §4. Fan charts with explicit competing-risk shading.
- **Competing risks as a stacked-area / sankey** over the horizon — P(remission) vs P(progression) vs P(death) vs P(still-dynamic), never a single trajectory.
- **Treatment rehearsal as a ranked, directional comparison** — regimens ordered by predicted outcome *direction*, with magnitude bands and the resistance/flare-hazard *direction of change*. The UI must make "we're confident A beats B in direction; we're unsure by how much" legible. This is the §6-directional-simulation pattern as a clinical control.

---

## 5. Crisis & escalation UX (patient app)

From `companion_assistant.md` §3 — these are UX requirements, not just backend:

- The crisis path **overrides** the normal UI: on detection, the app surfaces emergency resources and care-team contact prominently and immediately; it does not bury them in a chat thread.
- Fail-safe rendering: if the crisis classifier is uncertain, the escalation UI shows anyway.
- The patient app **never autonomously renders alarming prognostic magnitudes** (a rising death hazard is a clinician-mediated conversation, not a number that pops up on a phone). Twin-driven alerts route to the clinician console; the patient app shows qualitative status + "contact your care team."

---

## 6. Active-sensing UX (the back-channel made visible)

`assimilation_and_counterfactual.md` §4's `MeasurementRequest` surfaces here as a *suggestion*, never
an order:

- Clinician console: "The twin's flare-risk estimate is most uncertain; a CRP + anti-dsDNA would reduce that uncertainty most." Ranked by expected information gain, with cost/availability. The clinician decides.
- This is one of the most genuinely useful screens — it turns the scarcity paradox into an action ("here's the cheapest way to buy the magnitude you're missing").

---

## 7. Explainability & audit trace UI (governance requirement)

`clinical_governance.md` §6 requires every clinical output be traceable. The console exposes:

- **"Why did the twin say that?"** — one click from any output to the exact `EmbeddingArtifact`s, `ParameterRecord`s, code + `BiologyVersion`, and cohort sources that produced it.
- **Version/migration banner** — a twin running on a stale `BiologyVersion` shows a visible "pending migration — decision-grade output disabled" state (`version_migration.md` §4), not a silent stale number.
- **Known-limitations surfacing** — the MNAR caveat, cold-start prior-dominance, and low-confidence interaction terms are disclosed in-context, not buried in a settings page.

---

## 8. Operator / research console

- Calibration dashboard: per-parameter `units/source/range`, posterior vs prior, contributing cohort sources (`parameter_calibration.md`).
- Validation ledger: per-claim evidence status (analytical / retrospective / prospective) — which outputs are cleared for the clinical tier (`clinical_governance.md` §3).
- Federation & privacy health: `N_eff` per head, k-anonymity status of pending parameter emissions, per-patient privacy budget burn-down (`clinical_governance.md` §5).
- Governance gates: live state of the enforced switches (cold-start disable, below-k suppression, stale-version block).

---

## 9. Cross-cutting

- **Health literacy & tone (patient):** plain language, no unprompted alarm, reading-level constraints; the companion's not-a-doctor boundary shapes copy, not just logic.
- **Accessibility:** WCAG; the form/magnitude distinction must survive colour-blindness (use solidity/hatching/labels, not colour alone — the provenance chip is text + texture, not just hue).
- **RBAC in the UI** mirrors the tier split; a patient never sees a clinician-grade magnitude screen.
- **Reuse:** the operator/research console may take `scarcity.dashboard.create_app` (ASGI skeleton) as its base, and reads live state straight off `scarcity.runtime.Telemetry`/`DriftMonitor` and `buffer.PrivacyAccountant`. The patient/clinician surfaces are net-new frontends (`REUSE_MAP.md` §10).

---

## 10. Scope & phasing

- **Phase 1:** clinician console read-only (posteriors, organizational-identity view, audit trace) + patient app companion chat with crisis path. No treatment rehearsal in patient app, ever.
- **Phase 2:** treatment rehearsal (directional) on clinician console; active-sensing suggestions.
- **Phase 3:** operator console for federation/version-migration at scale.
- Out of scope for now: any UI element that lets a user *act* on the twin without a clinician in the loop (the not-a-doctor / human-in-the-loop boundary is a UI invariant, not a feature toggle).

> Implementation note: the companion chat surface is an LLM application — consult `claude-api`
> guidance and default to the latest Claude models; the safety filters of `companion_assistant.md` §4
> sit between the model and the screen.
