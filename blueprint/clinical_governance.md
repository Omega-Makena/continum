# Clinical & Regulatory Governance

**(new subsystem — fixes A7, supports A15)**

`docs/` gives us RBAC and differential privacy. Those are necessary and nowhere near sufficient. What
actually gates "real patients" is regulatory classification, an intended-use statement, a clinical
validation study, IRB oversight for research, and a clear line of liability for a decision-grade
output. None of that was in the design. This doc owns it. (This is design intent, not legal advice;
regulatory strategy must be confirmed with qualified regulatory/legal counsel.)

---

## 1. Intended-use statement (the document everything hangs on)

Before classification, before validation, we must write down — precisely — *what the twin is for and
who uses it*. The intended-use statement fixes: the medical purpose, the target population, the user
(clinician vs patient), the clinical decision it informs, and explicitly **what it does not do**. The
whole architecture's "decision *support*, never decision" stance (`assimilation`, `polypharmacy`,
`companion_assistant`) exists partly to keep the intended use on the right side of the device-class
line.

---

## 2. SaMD classification

The twin is **Software as a Medical Device**. Classification depends on (a) the seriousness of the
condition and (b) the significance of the information to the clinical decision (IMDRF framework;
FDA/EU-MDR analogues):

| Use | Likely posture |
|---|---|
| Patient companion (education, trends, no clinical claim) | Lowest class / possibly non-device wellness — *if* boundaries in `companion_assistant.md` §2 hold |
| Clinician decision support (hazards, treatment rehearsal) over serious conditions | Higher class — "drive/inform clinical management of a serious condition" is squarely SaMD |
| Any output that *directs* therapy | Highest class — the design deliberately stays out of here |

The classification is **per intended-use**, so the patient and clinician assistants are likely
*different device classes* — another reason they are separated in `companion_assistant.md`. We
pursue a **pre-submission / pre-market consultation** early (it's free with FDA and de-risks
everything downstream).

---

## 3. Clinical validation study design

A decision-grade output requires evidence it is *valid*, not just that it runs. The validation ladder:

1. **Analytical validation:** does the twin compute what it claims, correctly? (calibration of hazards, coverage of uncertainty intervals, reproducibility from artifact replay).
2. **Retrospective clinical validation:** on held-out historical cohorts (`cold_start_and_data_acquisition.md`), do predicted hazards/responses match observed outcomes? Pre-registered endpoints, calibration + discrimination metrics, subgroup fairness analysis.
3. **Prospective clinical validation:** the real bar — predictions made *before* outcomes, evaluated against them, ideally in a study that measures whether twin-informed decisions improve patient outcomes. This is the gold standard and the only thing that justifies broad clinical use.

Validation is **per claim**: "estimates flare hazard" and "ranks regimens by resistance risk" are
separate claims needing separate evidence. No claim ships clinically without its rung-2 evidence
minimum.

---

## 4. IRB / research-tier oversight

The research tier (prospective enrollment, active sensing, model development on identifiable data) is
**human-subjects research** and requires:

- IRB/ethics approval, informed consent specific to twin participation, and a data-use/governance agreement per site.
- A clear separation between the **research tier** (can enroll, can experiment, IRB-governed) and the **clinical tier** (deployed, validated, market-authorized). A patient is in one or the other, never silently both.
- Consent must cover the federation of de-identified parameter signal (next section).

---

## 5. Privacy beyond DP (supports A15)

The federation reuse (`docs/REUSE_MAP.md` §5–6) gives most of this already: `scarcity.federation`
provides gossip-layer local DP, `secure_aggregation` (Bonawitz-style with ephemeral key pairs),
central DP, `buffer.PrivacyAccountant` ((ε,δ) accounting), `ReplayGuard`, and per-client
participation caps; `scarcity.fmi` transports priors at the knowledge level (no raw data). For a
rare-disease head, even a DP-noised parameter delta can be re-identifying because the *contributing
cohort is tiny*. The biotwin-new gates on top:

- **k-anonymity of contributors:** a `CohortParamDelta`/`MetaPriorUpdate` is only emitted if ≥ k patients contributed; below k, suppress (don't just noise). This gates emission ahead of scarcity's `PrivacyAccountant`, not instead of it.
- **Per-patient privacy budget** is tracked and *spent down* via `buffer.PrivacyAccountant`; a patient whose budget is exhausted stops contributing. `PatientLevelPrivacyRecord` is the biotwin audit log over it.
- Re-identification risk assessment is part of governance sign-off, not an afterthought of the math.

---

## 6. Liability & accountability for a decision-grade output

The hard question the original design ducked: when a clinician acts on a twin output and it's wrong,
where does responsibility sit?

- **Human-in-the-loop is mandatory** for any clinical-tier output. The twin informs; a licensed clinician decides and is accountable. The companion assistant's not-a-doctor boundary is the technical enforcement of this.
- **Auditability:** every clinical-grade output is traceable to the exact artifacts, parameters, code version, and biology version that produced it (`data_infrastructure.md` §5, `version_migration.md`). "Why did the twin say that?" must always be answerable after the fact.
- **Failure reporting:** a post-market surveillance / adverse-event pathway exists from day one of clinical use — twin errors that reach a patient are logged, reviewed, and feed back into validation.
- **Known-limitations disclosure:** the MNAR caveat (`A9`), cold-start prior-dominance (`A6`), and low-confidence interaction terms (`polypharmacy.md`) are disclosed to clinical users, not hidden.

---

## 7. Governance gates as code

These are not just a binder — they are enforced switches:

- `cold_start` regime → decision-grade outputs **disabled** (`cold_start_and_data_acquisition.md` §4).
- Claim without rung-2 validation evidence → that output is **not exposed** in the clinical tier.
- Research vs clinical tier → enforced at the data and output layer, not by convention.
- Below-k cohort → parameter emission **suppressed**.

Governance is the layer that turns "interesting model" into "thing allowed near a patient," and it is
a precondition for the data-acquisition program, not a paperwork step bolted on at the end.
