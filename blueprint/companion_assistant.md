# Companion Assistant

**(new subsystem — fixes A4)**

The companion AI assistant was specced as a one-line patient-tier feature. It is in fact a
**safety-critical subsystem**: it is the natural-language surface over a decision-grade biological
twin, talking to patients and clinicians about hazards, prognoses, and treatment trade-offs. Getting
it wrong is a patient-safety event, not a UX blemish. This doc gives it the weight it needs.

---

## 1. Two distinct assistants, one engine

The patient-facing and clinician-facing assistants share an engine but have **different scopes,
boundaries, and escalation rules**. Conflating them is the core mistake.

| | Patient companion | Clinician companion |
|---|---|---|
| Audience | The patient / caregiver | Treating clinician |
| Tone | Plain language, supportive, never alarming without escalation path | Technical, quantitative |
| Can show | Trends, adherence, general education, *qualitative* status | Full posteriors, hazards, treatment-rehearsal distributions, sensitivity |
| Cannot do | Diagnose, prescribe, dose, interpret results as instructions, contradict the care team | Auto-decide; it is decision *support*, audit-logged |
| Crisis path | Detect + escalate (below) | Flag, but clinician is the decision-maker |

---

## 2. The four safety boundaries

These are hard requirements enforced in code, not prompt-only suggestions:

1. **Not-a-doctor boundary.** The patient assistant never diagnoses, prescribes, doses, or tells a patient to start/stop/change treatment. Requests to do so are deflected to the care team. This boundary is checked on *output*, independent of how the model was prompted.
2. **Scope guardrails.** The assistant answers only about *this patient's twin and general education*. Out-of-scope (other people, unrelated medical advice, jailbreak attempts) is refused. It must not invent twin outputs the dynamics core didn't produce.
3. **Hallucination containment.** Every quantitative claim is **grounded** in an actual twin output object (a posterior, a hazard, a rehearsal result) with its uncertainty and its `data-driven` vs `prior-driven` provenance (`cold_start_and_data_acquisition.md` §4). If there is no grounding object, the assistant says so rather than generating a plausible number. No free-floating clinical numbers.
4. **Uncertainty honesty.** Prior-driven and wide-interval estimates are presented *as* uncertain. The assistant never launders a cold-start prior into a confident statement. Over-confidence about a sick patient's prognosis is the highest-severity failure.

---

## 3. Crisis detection & escalation

The patient assistant runs a **crisis classifier** on every interaction, independent of the main
response path:

- Detects: acute deterioration described in conversation, medication-overdose / dangerous-misuse signals, and **self-harm / suicidality** (the autoimmune and chronic-CNS populations carry elevated risk).
- On detection: switch to a **crisis protocol** — surface emergency resources/hotlines, urge immediate contact with care team or emergency services, and (per consent + governance config) notify the care team. It does not attempt to counsel the crisis itself.
- This path **overrides** normal scope guardrails (a crisis is always in scope) and is fail-safe: if the classifier is uncertain, it escalates.

Twin-driven escalation also flows here: if the dynamics core's competing-risk hazard
(`dynamics_core.md` §4) crosses a clinician-set threshold, the *clinician* companion raises an alert.
The patient companion does **not** autonomously deliver alarming prognostic news — that is the care
team's role.

---

## 4. Grounding architecture

```
user message
   │
   ▼
[scope + safety pre-filter] ──► refuse/deflect/escalate if needed
   │
   ▼
[retrieve grounding objects] ── only this patient's twin outputs + approved education corpus
   │
   ▼
[LLM compose] ── constrained to cite grounding objects; uncertainty + provenance mandatory
   │
   ▼
[output safety post-filter] ── not-a-doctor check, hallucinated-number check, crisis check
   │
   ▼
response (+ full audit log)
```

Both pre- and post-filters are required; an LLM that was prompted correctly can still emit an unsafe
output, so the post-filter is the backstop. Every interaction is audit-logged for governance.

> Implementation note: this is an LLM application. Per repo policy, consult `claude-api` guidance
> when building the compose/tool layer and default to the latest Claude models; the safety filters
> are deterministic code around the model, not the model alone.

---

## 5. What it is not

Not a triage system, not a diagnostic device, not a replacement for the care team, and not a
general-purpose chatbot. Its SaMD posture and the regulatory line between "education/companion" and
"clinical decision support" are owned by `clinical_governance.md` — the boundary in §2.1 is partly
*what keeps the patient assistant out of a higher device class*.
