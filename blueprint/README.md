# biotwin Blueprint

This folder is the **design layer** that sits above `docs/ARCHITECTURE.md`. `docs/` describes
*what exists and how it wires to scarcity*. The blueprint describes *what we are committing to
build, why, and where the design is still load-bearing on unproven assumptions.*

Read order:

0. [`organizational_identity.md`](organizational_identity.md) — **the theory beneath the twin.** Read first; everything else is a consequence. Form/direction recover under scarcity; magnitudes do not — the scarcity paradox.
1. [`dynamics_core.md`](dynamics_core.md) — the latent state, the SDE (not just ODE), scale coupling, absorbing states. **Now a two-layer substrate** (see #1b).
1a. [`cellular_dynamics.md`](cellular_dynamics.md) — **the base substrate: build from the cells up.** Cell = fundamental unit (intracellular GRN + lifecycle); tissue/morphology emerge from cell populations. **(new foundational layer)**
1b. [`morphological_dynamics.md`](morphological_dynamics.md) — **the primary, recoverable substrate layer.** Coevolving spatial-graph (topology + geometry); kinetics ride on it. Re-grounded on cells (1a). **(new substrate layer)**
1c. [`whole_body.md`](whole_body.md) — **multi-scale, multi-physics whole-body twin.** Organs + musculoskeletal (muscles/joints/bones) as typed physics-bearing graphs; honest "right model per scale". **(new architecture layer)**
2. [`disease_heads.md`](disease_heads.md) — shared immune core + CNS / oncology / autoimmune heads, with biology.
3. [`assimilation_and_counterfactual.md`](assimilation_and_counterfactual.md) — surprise triggers, filters, treatment rehearsal, active sensing.
4. [`data_infrastructure.md`](data_infrastructure.md) — embedding service, artifact store, identity, QC-before-surprise.
5. [`cold_start_and_data_acquisition.md`](cold_start_and_data_acquisition.md) — where the bootstrap cohort comes from. **(new subsystem)**
6. [`parameter_calibration.md`](parameter_calibration.md) — literature-grounded numbers and the calibration pipeline. **(new subsystem)**
7. [`polypharmacy.md`](polypharmacy.md) — drug combinations, PK/PD, interactions. **(new subsystem)**
8. [`companion_assistant.md`](companion_assistant.md) — the safety-critical patient/clinician assistant. **(new subsystem)**
9. [`clinical_governance.md`](clinical_governance.md) — SaMD class, validation study design, IRB, liability. **(new subsystem)**
10. [`version_migration.md`](version_migration.md) — migrating patient posteriors when biology/code/KG changes. **(new subsystem)**
11. [`ui_ux.md`](ui_ux.md) — patient / clinician / operator surfaces; honest rendering of form vs magnitude. **(new subsystem)**
12. [`testing_and_validation.md`](testing_and_validation.md) — how we prove any of this is real.
13. [`tree.md`](tree.md) — the package layout these docs imply.

---

## Naive-assumption ledger

Every assumption below was either implicit in `docs/` or absent entirely. Each is now owned by a
blueprint doc. "Severity" is *risk to clinical validity if left as-is*.

| # | Naive assumption (as it stood) | Why it's wrong | Severity | Owned by |
|---|---|---|---|---|
| A1 | Biology is a deterministic latent **ODE**. | Clonal evolution, flare onset, and neural state transitions are intrinsically **stochastic** (branching / jump / regime-switching). A deterministic mean path cannot represent flare *risk* or resistance *emergence probability* — exactly the quantities a twin exists to predict. | High | dynamics_core |
| A2 | No death / cure / irreversible-failure states. | The state space is treated as fully recurrent. Real trajectories hit **absorbing states** (death, organ failure, durable remission). Without competing-risks survival structure, every forecast is implicitly "patient stays alive and dynamic forever." | High | dynamics_core |
| A3 | Operators are **single-agent**. | Real patients are on combinations; effect ≠ sum of parts (synergy, antagonism, CYP/transporter interactions, additive toxicity). | High | polypharmacy |
| A4 | Companion assistant is a one-line **patient-tier feature**. | It is a safety-critical subsystem: scope guardrails, not-a-doctor boundary, crisis escalation, hallucination containment over a decision-grade twin. | High | companion_assistant |
| A5 | Equations have structure but **no numbers**. | §5.4-style equations are unfalsifiable until every rate/coupling constant has a literature prior with units, a source, and a plausibility range. | High | parameter_calibration |
| A6 | Cohort priors exist; **bootstrap source unaddressed**. | At N=1 the twin needs cohort outcome data to calibrate flare/toxicity. Day-one it has only the prior. We never said where the first cohort comes from. | High | cold_start_and_data_acquisition |
| A7 | No **regulatory / clinical-governance** layer. | RBAC + DP ≠ market authorization. SaMD class, intended-use statement, clinical validation, IRB, and liability for a decision-grade output are what actually gate real patients. | High | clinical_governance |
| A8 | `ModelVersion` covers versioning. | It covers **code**. When substrate equations or the knowledge graph change, existing patient **posteriors** become semantically invalid and must be migrated, not silently reused. | High | version_migration |
| A9 | Missingness is **MAR** (OQ2). | Clinical missingness is informative (tests ordered *because* of suspected abnormality). MAR systematically under-estimates severity in data-sparse patients. | High | data_infrastructure / assimilation |
| A10 | `EmbeddingArtifact` is a **one-way** contract; the twin is a passive observer. | The most valuable output of a twin is *what to measure next*. With no back-channel, the twin can never request the test that would most reduce its uncertainty (active sensing / optimal experimental design). | Med | assimilation_and_counterfactual |
| A11 | "Surprise" fires on innovation magnitude. | A corrupted scan or encoder OOD produces *large* innovation and triggers a confident, wrong update. Surprise must sit **downstream of QC + OOD gating**, not upstream. | Med | data_infrastructure / assimilation |
| A12 | Knowledge layer is a **static, population-generic** hard prior. | KEGG/Reactome change; more importantly they describe the *average* human. A patient with a fusion gene or pathway knockout has *different topology*. A hard structural prior then fights the data. | Med | dynamics_core / version_migration |
| A13 | Intervention effects are **instantaneous** in latent time. | PK/PD introduces delays (absorption, distribution, onset-of-action, washout) of hours→weeks. Treating dose as an instantaneous state jump biases effect attribution. | Med | polypharmacy / dynamics_core |
| A14 | Patient **identity** is given and stable. | Record linkage across hospital/lab/wearable systems is unsolved upstream; identity also changes biologically (pregnancy, transplant, aging). | Med | data_infrastructure |
| A15 | Cohort federation shares **parameter deltas** freely. | Even with DP, a per-patient gradient on a rare-disease head can be re-identifying; k-anonymity of the contributing cohort must gate emission, not just the privacy accountant. | Med | clinical_governance / data_infrastructure |
| A16 | **Magnitudes** (hazards, effect sizes) are the per-patient estimand. | Organizational Identity Theory: under scarcity only **form/direction** recover per-patient; *free* per-patient magnitude estimation is the GNN failure. Split every object into locally-recovered form + meta-supplied magnitude. Magnitudes are NOT a gap — scarcity supplies them via `meta` (warm-start), `fmi` (private transport), `engine.forecasting` (heteroskedastic bands). | High | organizational_identity |
| A17 | Recovery and downstream **exploitation share no data budget**. | The **scarcity paradox**: deep magnitude-hungry consumers fail in proportion to their depth at low N. Consumers must be governed by how much magnitude they demand of per-patient data. | High | organizational_identity |
| A18 | No **UI / UX** layer at all. | A decision-grade twin needs patient/clinician/operator surfaces whose central job is rendering the form/magnitude split honestly (a prior-driven magnitude shown as a confident number undoes the whole design) plus crisis, active-sensing, and audit-trace UX. | Med | ui_ux |
| A19 | Biology modelled as **kinetic pathway simulation only**. | Kinetics = rates/concentrations on a *fixed* topology = a **magnitude** machine = the part that doesn't recover at N=1. The target diseases are **morphological** (connectome degradation, tumour/TME spatial architecture, tissue-damage networks). Morphology = *form* = the recoverable organizational identity, so it must be the primary substrate layer (coevolving spatial-graph), with kinetics riding on it. | High | morphological_dynamics |
| A20 | Substrate modelled at **abstract nodes**, not grounded in cells. | We build from the cells up: the fundamental unit is the **cell** (intracellular GRN + fate + lifecycle). Kinetics are *intracellular*; tissue/morphology **emerge** from cell populations (division adds nodes, death removes them) rather than being hand-set. This is what ties the model to single-cell data and makes structural change biologically literal. | High | cellular_dynamics |
| A21 | Twin scoped to **molecular/cellular only**. | A faithful whole-body twin must also span **organ physiology** and **musculoskeletal biomechanics** (muscles, joints, bones) — multi-physics, not one substrate. Most anatomy is a typed, physics-bearing graph (bones=nodes/joints=edges; vascular tree; connectome; organ compartments), so it extends the morphological substrate with different edge physics at the organ/system scales. "As accurate as possible" = right model per scale + cells-up only where it matters, validated subsystem by subsystem — not simulate-every-cell. | High | whole_body |

The pre-existing `docs/OPEN_QUESTIONS.md` items (identifiability at N=1, stiffness budget, shared-core
ambiguity, causal commitment, `kshiked/` missing, prior strength, trigger thresholds, burst/cooldown)
remain open and are **not** duplicated here — they are referenced from the relevant blueprint doc.

---

## Phasing

The blueprint is not a promise to build all of this in one pass. Suggested gate order:

- **Phase 0 (now):** dynamics_core SDE skeleton on a 2-scale toy; parameter_calibration registry seeded; QC-before-surprise.
- **Phase 1:** single-head (autoimmune flare) end-to-end with a real bootstrap cohort; companion assistant read-only; SaMD pre-submission.
- **Phase 2:** polypharmacy operators; mechanistic counterfactuals; active sensing; second head.
- **Phase 3:** federation across sites; version-migration tooling; prospective clinical validation.
