# Cold Start & Data Acquisition

**(new subsystem — fixes A6)**

The twin needs cohort outcome data to calibrate the quantities it exists to predict (flare hazard,
toxicity, resistance emergence). On day one for a *new patient* it has only the prior; on day one
for the *whole system* it has no cohort at all. The original design specified the cold-start
*regime* (`N=1`, knowledge-layer prior) but never said where the bootstrap cohort comes from. This
doc owns that.

---

## 1. Two distinct cold starts

| | New-patient cold start | New-system cold start |
|---|---|---|
| What's missing | This patient's history | Any cohort to learn population params |
| What exists | Cohort posterior + knowledge prior | Only the knowledge layer |
| Bridge | Partial pooling from cohort (`small_n`/`full_cohort`) | The data-acquisition program below |

The system cold start is the hard, unglamorous one. Until it's solved, `full_cohort` is unreachable
and every twin is running on the knowledge prior alone.

---

## 2. Data-acquisition ladder (how the bootstrap cohort is built)

In rough order of increasing value and increasing acquisition cost:

1. **Knowledge layer (have it):** KEGG/Reactome/PPI/GRN/ontologies. Gives *structure*, no *outcomes*. Calibrates couplings, not hazards.
2. **Public cohorts & atlases:** TCGA/ICGC (oncology), UK Biobank, ADNI/PPMI (CNS), GEO/Single-Cell atlases, immunology consortia. Retrospective, often single-modality, distribution-shifted from deployment population — but they give real *outcome* signal to anchor hazard priors. Each is registered with an `EncoderCard`-style provenance and a known-shift caveat.
3. **Mechanistic / synthetic simulation:** use the calibrated SDE itself to generate synthetic trajectories across plausible parameter ranges, for pretraining the filter/read-out and for stress-testing identifiability *before* any patient. The generation + scenario + ground-truth-benchmark *framework* is `scarcity.synthetic` (`SyntheticPipeline`, `ScenarioManager`, `PolicyEventInjector`, `benchmark_generator`) — biotwin supplies the biological content model, not the harness (`REUSE_MAP.md` §9). This is the only source available at true zero and is explicitly labelled as **not** evidence of clinical validity.
4. **Partner-site retrospective extraction:** de-identified multimodal records from clinical partners under data-use agreement. This is the first source with *aligned multimodality per patient* — the regime the twin is actually designed for.
5. **Prospective enrollment (research tier):** IRB-approved prospective cohort (see `clinical_governance.md`). The gold standard for calibration and the only source that supports prospective validation. This is where **active sensing** (`assimilation_and_counterfactual.md` §4) pays off — the twin tells the study which measurements to prioritise.

Each rung has a `CohortSource` record: population, modalities, outcome definitions, shift relative to
deployment, consent/governance basis, and which parameters it is licensed to calibrate.

---

## 3. Calibration provenance (ties to parameter_calibration.md)

A parameter's prior may be set by the knowledge layer; its *posterior* must be traceable to which
cohort source(s) updated it. The `parameter_calibration.md` registry records, per parameter, the
contributing `CohortSource`s. This makes "what is this hazard estimate actually based on?" an
answerable question — essential for governance and for the companion assistant's uncertainty
disclosures.

---

## 4. Cold-start safety posture

While running on prior-dominated estimates the twin must **declare it**:

- The `IdentifiabilityChecker` (`OPEN_QUESTIONS.md` #1) tags each output dimension as `data-driven` vs `prior-driven`. A prior-driven flare hazard is the prior wearing a patient's name — the companion assistant and any clinical output must label it as such and widen its interval.
- Decision-grade outputs are **disabled** in the `cold_start` regime by clinical-governance policy; the twin is observe-and-calibrate only until enough identifiable patient signal exists. This is the concrete answer to OPEN_QUESTIONS #1's "illusion of learning" risk.

---

## 5. The bootstrap dependency, stated plainly

`full_cohort` calibration → requires partner/prospective cohorts → require governance + IRB
(`clinical_governance.md`) → which require a validated-enough model to justify enrollment → which
requires calibration. This is a **chicken-and-egg loop**, and the way out is the ladder in §2:
public + synthetic + retrospective data carry the model far enough to justify the first prospective
study, which then unlocks the rest. Pretending the cohort just exists is the single most load-bearing
naive assumption in the original design; this doc exists so we don't.
