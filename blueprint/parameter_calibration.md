# Parameter Calibration

**(new subsystem — fixes A5)**

The equations in `dynamics_core.md` and the disease heads have *structure* but no *numbers*. Until
every rate, coupling, sensitivity, hazard baseline, and noise scale has a value with units, a source,
and a plausibility range, the model is unfalsifiable — §5.4-style equations are decorative. This doc
defines the parameter registry and the calibration pipeline that fills it.

---

## 1. The parameter registry

Every parameter is a first-class, versioned record — not a literal buried in code:

```
ParameterRecord:
  id                # e.g. "autoimmune.flare.baseline_hazard"
  symbol            # θ as it appears in the equations
  units             # REQUIRED — a number without units is a bug (e.g. events/patient-year)
  scale / head      # where it lives
  prior             # distribution + hyperparams (the literature-grounded prior)
  source[]          # citations / dataset ids backing the prior (CohortSource refs)
  plausible_range   # hard bounds; calibration that escapes these is flagged, not accepted
  identifiability   # at what N this becomes data-identifiable (default: pinned to prior at N=1)
  posterior         # current calibrated value + uncertainty, with contributing CohortSources
  version           # which biology/calibration version produced the current posterior
```

A parameter with empty `units` or empty `source` **cannot be promoted past Phase 0**. This is the
mechanical enforcement of "no meaningless equations."

---

## 2. Where the numbers come from

Priors are grounded, in descending preference:

1. **Direct literature values** — published rates (drug half-lives, doubling times, flare incidence, atrophy rates). Carry the citation and the population it was measured in.
2. **Meta-analytic / registry values** — pooled incidence and hazard baselines from disease registries.
3. **Mechanistic bounds** — physical/biological limits (a fraction is in [0,1]; a doubling time can't be sub-cellular-cycle).
4. **Elicited weak priors** — where literature is silent, a deliberately wide weakly-informative prior with `plausible_range` bounds and a `source = "elicited"` flag, so it's visibly the weakest tier.

The `precision_scale = 0.1` and trigger thresholds (`OPEN_QUESTIONS.md` #8, #9) move from "arbitrary
guess in a config" to `ParameterRecord`s with sources and ranges — they get calibrated like
everything else instead of being magic constants.

---

## 3. Calibration pipeline

```
priors (literature)
   │
   ▼
[unit + range validation]  — reject malformed records
   │
   ▼
[cohort calibration]       — hierarchical Bayes (NumPyro/Blackjax) updates posteriors against
   │                          CohortSources (cold_start_and_data_acquisition.md §2)
   ▼
[identifiability check]    — flag params still prior-driven at current N; keep them pinned
   │
   ▼
[plausibility audit]       — any posterior outside plausible_range is quarantined for review,
   │                          never silently used (a "calibrated" 400-year half-life is a bug)
   ▼
[promotion]                — versioned snapshot; ties into version_migration.md
```

The cohort calibration reuses the same hierarchical-Bayes path as `CohortModelOptimizer`
(`docs/REUSE_MAP.md`) — calibration is not a separate machine, it's the cohort model fit on
historical data.

---

## 3b. This is the magnitude-supply layer — and most of it already exists in scarcity

Per `organizational_identity.md` §6b, calibration is not just "fit priors once." It is the standing
**magnitude-supply layer**, and the heavy machinery is already built in `scarcity/`:

- **Warm-start, not static prior — `scarcity.meta`.** A new/data-poor patient's magnitudes come from `AdaptationEngine` (episodic retrieval of similar patients + similarity-weighted delta blend, Reptile fallback on miss) and `CrossDomainMetaLearner` (cross-domain prior that *sharpens as the cohort grows*). The `ParameterRecord.posterior` for a thin-data patient is a meta-prior projection, tagged `prior-driven`, that improves with N — the recoverability hierarchy in motion.
- **Heteroskedastic intervals — `scarcity.engine.forecasting` (VARX+GARCH).** Every magnitude carries a state-dependent uncertainty band that widens under scarcity. `ParameterRecord` stores the interval, not a point; the band is what `ui_ux.md` §2 renders and what governance reads.
- **Private transport — `scarcity.fmi`.** `MetaPriorUpdate` / `WarmStartProfile` move magnitude priors across sites at the knowledge level (no raw data), under the same k-anonymity gate as `clinical_governance.md` §5.

**Action: upgrade `docs/REUSE_MAP.md`.** It currently lists `scarcity.meta` as "interface reference
only." That undersells it: `meta` + `fmi` + `engine.forecasting` are the magnitude-supply layer and
are reused *substantively*. The biotwin job is to map biological parameters onto these interfaces and
register units/source/range — not to build the warm-start/uncertainty machinery from scratch.

---

## 4. Sensitivity & sloppiness

Biological models are notoriously **sloppy** — many parameters are unidentifiable and a few stiff
combinations dominate predictions. Before trusting any output:

- Run global sensitivity analysis to find which parameters actually move the decision-relevant outputs (flare hazard, resistance probability).
- Spend calibration effort and data-acquisition budget on the *stiff* parameters; leave the *sloppy* ones at prior. This directly informs the active-sensing value-of-information ranking (`assimilation_and_counterfactual.md` §4).
- Report which parameters a given clinical output is sensitive to — part of the uncertainty story the companion assistant must convey.

---

## 5. What this unblocks

Nothing in §5.4 (or any equation doc) is allowed to claim a quantitative prediction until its
parameters are in the registry with non-empty `units` and `source`. Phase 0's exit criterion is: the
2-scale toy model's parameters are all registered, unit-checked, and have at least tier-1/2 priors.
This is the gate between "interesting architecture" and "a model that can be wrong in a measurable
way" — which is the only kind worth validating.
