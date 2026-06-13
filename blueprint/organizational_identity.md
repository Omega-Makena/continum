# Organizational Identity — The Theory Beneath the Twin

This is the foundational doc. Every other blueprint doc is a consequence of it. It connects the
biotwin to the *Organizational Identity Theory for Dynamic Data* (the scarcity paper) and resolves
the tension that theory creates with the mechanistic modelling in `dynamics_core.md`.

> One-line thesis: **a patient is an organizational identity.** A cell persists through near-total
> turnover of its molecules; a patient persists through drift in every measurable magnitude. The twin
> exists to recover that persistent organization — not to estimate magnitudes a single patient's data
> cannot support.

---

## 1. What the theory says, in one paragraph

Dynamic systems preserve a *partially persistent organizational identity* — the typed arrangement of
dependencies, constraints, and interaction pathways — that is recoverable under drift and scarcity
even when local predictive magnitudes are unstable. Two things are empirically separable: the
**form/direction** of relationships (recoverable at low N) and their **magnitudes** (the
conditional-expectation coefficients; *not* recoverable at low N). The **scarcity paradox**: the
low-N regime where recovery is most valuable is exactly where any downstream consumer with
non-trivial parametric capacity fails most catastrophically, because recovery and magnitude-exploitation
share one data budget. There is also a **recoverability hierarchy**: univariate structure recovers
first, pairwise-directional second, three-way interactions last or never.

The paper itself names the molecular clinical digital twin for chronic pain as the programme that
tests whether this holds beyond macroeconomics (§9.3). **This twin is that test.**

---

## 2. The tension with the mechanistic blueprint, stated honestly

`dynamics_core.md` commits to a mechanistic SDE with drift `f`, diffusion `g`, and jump intensity
`λ`. It calls `λ` (flare/resistance hazard) "the object the twin exists to estimate." `λ` is a
**magnitude**. The theory predicts that magnitude is *not* recoverable from a single patient's scarce
data. Taken naively, the theory says the headline output of the dynamics core is the one thing N=1
cannot give.

This is not a contradiction to paper over. It is the central design constraint, and resolving it
correctly is what makes the twin honest.

---

## 3. The resolution: split every object into form and magnitude

Each modelling object decomposes into a recoverable part (form/direction) and a non-recoverable-at-N=1
part (magnitude). The twin recovers the first **per patient** and borrows the second from
**cohort / literature / federation**.

| Object (`dynamics_core.md`) | Form / direction — recover per-patient | Magnitude — borrow from cohort/prior |
|---|---|---|
| **Morphological network** (`morphological_dynamics.md`) | **topology** (which edges/regions exist), connectivity pattern, integrity ordering, morphometric metrics (degree, modularity, path length) | edge *weights* magnitude, fine geometry coordinates, growth/atrophy *rates* |
| Drift `f` (couplings) | *which* factors couple, *sign* of coupling, *which* pathways are active in this patient (incl. `PatientGraphPatch`) | rate constants, coupling strengths |
| Jump intensity `λ` (hazards) | *whether* a flare/resistance regime is on the table; *what raises vs lowers* it (direction) | the actual hazard value (events/patient-year) |
| Diffusion `g` | which channels are noisy | noise scale |
| Absorbing hazards | which competing risks exist for this patient | baseline rates |
| PK/PD (`polypharmacy.md`) | which agents act on which pathways, direction of effect | effect size, interaction coefficients |

**So the per-patient learning target is the typed dependency graph — the organizational identity —
not the coefficient vector.** Magnitudes are *not* estimated free at full dimension from one patient.
But — and this is where scarcity is more advanced than my first draft admitted — they are not merely
"pinned to a static cohort prior" either. They are supplied by a **meta-learned warm-start prior +
few-shot local adaptation**, reported with **heteroskedastic uncertainty that widens under scarcity**.
The machinery is §6. The `IdentifiabilityChecker` (`OPEN_QUESTIONS.md` #1) still does the bookkeeping:
tag each dimension `data-driven` (form, recovered locally) vs `prior-driven` (magnitude, warm-started
from the cohort), so the provenance is always legible downstream.

---

## 4. The scarcity paradox as a hard governance constraint

The paper's monotone failure — deeper magnitude-extraction → worse outcome (XGB-shallow ok → GNN
+96%) — is a law the twin must obey, not a result to admire. Consumers are governed by **how much
magnitude they demand of per-patient data**:

| Consumer | Magnitude demand | Per-patient status at N=1 |
|---|---|---|
| Residual-based anomaly detection (`assimilation_and_counterfactual.md`) | form only (does the child follow the parent?) | **trusted** — the paper's F1=0.800 analogue |
| Directional treatment rehearsal (sign of a regimen's effect) | direction only | **trusted** — the paper's 91% directional-coherence analogue |
| Type-aware shallow features | shallow | narrowly trusted |
| Mechanistic counterfactual, magnitudes estimated *free* from this patient | deep, naive | **forbidden at N=1** — the paper's GNN. This is the failure mode, not an option. |
| Mechanistic counterfactual, magnitudes from **meta-learned warm-start + adaptation** | deep, but borrows structure across domains | **permitted** — sidesteps the paradox by construction (§6). Reports heteroskedastic intervals. |

The sharpening the scarcity codebase forces on the original framing: the paradox does **not** say
"deep consumers are impossible." It says **a deep consumer that estimates magnitudes free from one
domain's data fails.** A deep consumer that draws its magnitudes from the cross-domain meta-prior and
adapts few-shot (the `meta/` + `fmi/` stack, §6) is exactly how scarcity beats the paradox. So the
governance rule is not "ban depth" — it is **"ban free per-patient magnitude estimation; require deep
consumers to source magnitudes from the meta-prior and to carry GARCH-style uncertainty."**

Concrete directive for `assimilation_and_counterfactual.md` §3: treatment rehearsal **always**
reports direction and ordering reliably (the paper's 91% directional template), and reports *size* as
a meta-warm-started, heteroskedastically-banded estimate whose interval widens automatically when the
patient is data-thin. A rehearsal that outputs a *free-estimated* confident effect size at N=1 is the
GNN failure wearing a clinical label; `clinical_governance.md`'s cold-start gate blocks that specific
thing — not magnitudes per se.

This also retires the overclaim in `dynamics_core.md`: the twin's per-patient headline is not "this
patient's flare hazard = X." It is "this patient's organization puts them in the flare-susceptible
regime, and these factors are pushing the hazard up" — direction and structure — with the *magnitude*
attributed to the cohort and labelled as such.

---

## 5. The recoverability hierarchy → an identifiability schedule for biology

The paper's hierarchy (univariate → pairwise → three-way) maps directly onto biological structure and
gives an *ordering of trust* as a patient accumulates data:

1. **Univariate / autoregressive** (a single biomarker's own dynamics, persistence, mean-reversion) — recovers first, trust earliest.
2. **Pairwise directional** (one factor driving another with strong marginal effect) — recovers second.
3. **Three-way interactions** (mediation, moderation, synergy) — recovers last or never at low N.

The biological sting: **drug–drug–patient interactions, epitope-spreading interactions, and
immune-core cross-talk are all three-way terms** — exactly the layer the theory says is unrecoverable
per-patient. This is the theoretical justification for `polypharmacy.md`'s "keep interaction priors
tight at zero unless a CohortSource lifts them" and for `disease_heads.md`'s shared-immune-core
cross-talk being a *cohort/federation* quantity, never a per-patient one. The `IdentifiabilityChecker`
should enforce this schedule explicitly: a three-way term is `prior-driven` until N clears a
type-specific threshold, full stop.

---

## 6. Both layers — recovery AND magnitude-supply — are already in the codebase

This is the section my first draft got wrong by omission. Scarcity does not just recover form; it has
a detailed, built answer to "where do magnitudes come from under scarcity." Two layers:

### 6a. The recovery layer (form/direction)

The paper's streaming multi-relational engine (15 typed relations) + the six-step calibration pipeline
(permutation p-values → per-pair best-type → BH-FDR → block-bootstrap stability → `Score = z·π` dual
threshold) **is** the per-patient organizational-recovery layer. Notes:

- `scarcity.engine.OnlineDiscoveryEngine` recovers the patient's typed dependency graph (the §3 form).
- Calibration (41% → 0% null FPR; first-GT rank 123 → 4) is **mandatory** before any recovered edge is trusted — the formal backing for `assimilation_and_counterfactual.md` §1's QC→OOD→surprise gating. An uncalibrated edge must never drive an assimilation.

### 6b. The magnitude-supply layer (the part I under-leveraged)

Three concrete scarcity subsystems answer the magnitude question — far more than "borrow a band":

1. **Heteroskedastic uncertainty — `scarcity.engine.forecasting` (Online Bayesian VARX + GARCH(1,1)).** It does not refuse magnitudes; it emits them with *state-dependent* intervals that blow up under chaos/scarcity ("bounded by immense uncertainty bands"). This is the honest-magnitude rendering of `ui_ux.md` §2, mechanized: a thin-data magnitude comes out *with* a wide, automatically-computed band, not as a bare number.
2. **Meta-learned warm-start — `scarcity.meta`.** Magnitudes for a data-poor patient are not a static literature guess; they are a *learned cross-domain prior* adapted few-shot. `AdaptationEngine`: encode patient context → retrieve top-k similar episodes from `EpisodicMemory` → similarity-weighted blend of their parameter deltas → adapt; cold-start falls back to the `OnlineReptileOptimizer` prior. `CrossDomainMetaLearner` is explicit *learning-to-learn*: the prior sharpens as episodes accumulate (blended by memory saturation 0→1). **This is the recoverability hierarchy advancing in code** — magnitudes get more identifiable as the cohort grows, exactly as §5 predicts.
3. **Private prior transport — `scarcity.fmi` (Federation–Meta Interface).** Ships `MetaPriorUpdate` (`prior`, `confidence`, `cohorts`) and `WarmStartProfile` across the federation at the knowledge level, **no raw data**, DRG-aware. "Borrow magnitudes from the cohort without sharing patient data" is a built, privacy-aware subsystem — directly serving `clinical_governance.md` §5's k-anonymity posture.

So the full per-patient statement is: **recover form locally (engine + calibration); supply magnitude
as a meta-learned warm-start prior (meta) adapted few-shot and transported privately (fmi), reported
with heteroskedastic uncertainty (forecasting).** Every piece exists in `scarcity/` today. The biotwin
work is to map biological factors onto these interfaces, not to build the magnitude machine — which is
why `docs/REUSE_MAP.md` must be upgraded from "meta = interface reference only" to "meta + fmi +
forecasting = the magnitude-supply layer, reused substantively." See `parameter_calibration.md`.

---

## 7. Directives this doc issues to the rest of the blueprint

- `dynamics_core.md`: demote `λ` from "the per-patient estimand" to "a cohort-supplied magnitude whose *direction of change* is the per-patient signal." The SDE **topology and sign structure** are the organizational identity; the **parameters** are magnitudes. Add this to §2.
- `assimilation_and_counterfactual.md`: treatment rehearsal is directional-first; magnitudes are cohort-borrowed bands. Calibration pipeline gates every recovered edge.
- `parameter_calibration.md`: reframed as **the magnitude-supply layer**. Per-patient data calibrates *form*; the registry + cohort calibrate *magnitude*. The two have different data budgets — this is the paper's central separation, now a named pipeline boundary.
- `polypharmacy.md` / `disease_heads.md`: interaction and cross-talk terms are three-way → prior-pinned until federation lifts them. Theory-justified, not just pragmatic.
- `clinical_governance.md`: the cold-start decision-grade disable is now a *theorem-backed* gate, not a cautious default — magnitudes genuinely aren't there at N=1.
- `companion_assistant.md`: "uncertainty honesty" gets teeth — the assistant may state form/direction confidently ("your inflammation tends to drive your fatigue") and must label every magnitude as cohort-derived and uncertain ("how *much*, we estimate from people like you, not from you yet").

---

## 8. New assumptions for the ledger

- **A16 — Magnitudes were treated as the per-patient estimand.** The original framing (and my own `dynamics_core.md`) made hazards/effect-sizes the headline per-patient output. The theory shows magnitudes are not recoverable at N=1; only form/direction are. Fix: split every object (§3); govern consumers by magnitude-depth (§4). **Severity: High.**
- **A17 — Recovery and exploitation were assumed to share no budget.** The design implicitly let deep consumers feed on recovered structure for free. The scarcity paradox says they compete for one data budget. Fix: consumer-depth governance + the identifiability schedule (§5). **Severity: High.**

---

## 9. What would falsify the twin's version of the theory

Mirroring the paper's §9.5, the twin's organizational-identity claim is falsified if, on real patient
data: tasks consuming only form/direction (anomaly detection, directional rehearsal) fail under
scarcity while magnitude-hungry tasks succeed (asymmetry reverses); or all tasks fail equally
regardless of consumption type (recovery does no work); or recovered patient organization is shown to
be a procedure artefact (shuffled-patient data yields equivalent downstream lift). The validation
ladder in `clinical_governance.md` §3 and the tests in `testing_and_validation.md` are how we look for
these failure modes before a patient does.
