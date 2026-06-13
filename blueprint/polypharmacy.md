# Polypharmacy

**(new subsystem — fixes A3, A13)**

The original operators are single-agent: an intervention is one drug applied as an instantaneous
effect. Real patients — especially the autoimmune and oncology populations this twin targets — are on
**combinations**, and the combined effect is not the sum of the parts. This doc defines how
interventions enter the dynamics as multi-agent, time-resolved inputs.

---

## 1. Intervention = regimen, not agent

The exogenous input `u(t)` in `dynamics_core.md` is built from a **regimen**: a set of agents, each
with a dose schedule, not a single instantaneous jump.

```
Regimen = { (agent, dose, schedule, route), ... }
   │
   ▼  per agent
PK model: dose schedule ──► plasma/effect-site concentration C_agent(t)   # absorption, distribution, washout
   │
   ▼  combine
PD model: C_agents(t) ──► effect on latent drift/hazard f, λ              # with interactions
   │
   ▼
u(t)  entering the SDE
```

This single change fixes two assumptions at once:

- **A13 (instantaneous effect):** PK gives effects a *time course* — onset, peak, washout — instead of a delta at dose time. Attribution of a latent change to a drug now respects pharmacokinetics. Half-lives, absorption rates etc. are `ParameterRecord`s (`parameter_calibration.md`).
- **A3 (single-agent):** PD combines concurrent agents with explicit interaction structure (below).

---

## 2. Interaction structure

Combined effect is modelled at two levels:

- **Pharmacokinetic interactions:** one agent changes another's concentration — CYP450 induction/inhibition, transporter competition, protein-binding displacement. Represented as modifiers on the PK parameters of the affected agent, seeded from `DrugBank`/known-interaction tables in the knowledge layer.
- **Pharmacodynamic interactions:** agents acting on overlapping pathways combine non-additively — **synergy** (combination oncology regimens designed to suppress resistance), **antagonism**, or **additive toxicity** (two nephrotoxic agents). Modelled as interaction terms on the PD response surface, not a linear sum. Default to additive with an interaction prior of zero where no evidence exists; let cohort data lift specific interaction terms off zero.

The clinically essential cases this enables:

- **Resistance suppression (oncology):** combination therapy exists precisely because single agents select for resistant clones. A single-agent operator *cannot represent why you'd ever combine drugs.* With PD synergy on the clone-selection term, treatment rehearsal can compare mono vs combination on resistant-clone-emergence probability (`disease_heads.md` OncologyHead).
- **Additive toxicity:** combined toxicity drives the toxicity-discontinuation competing risk (`dynamics_core.md` §4) higher than either agent alone — central to dosing trade-offs.
- **Immune-related interactions:** an oncology agent raising autoimmune flare hazard through the shared immune core (`disease_heads.md`).

---

## 3. Adherence & real-world dosing

Prescribed ≠ taken. The schedule is an *intended* `u(t)`; actual exposure is uncertain:

- Adherence is a latent/observed factor (from refill data, wearables, self-report) modulating the realised dose. Non-adherence is a common, informative driver of apparent "flares" and "non-response" — ignoring it makes the twin blame biology for a missed dose.
- Treatment rehearsal reports outcomes under both *perfect-adherence* and *realistic-adherence* scenarios.

---

## 4. Scope guardrails (links to governance)

The twin can *rehearse* regimens and *rank* them by predicted outcome distributions. It does **not**
prescribe, dose, or substitute for a clinician's judgment. Interaction predictions are decision
support and are subject to `clinical_governance.md`. The companion assistant must never present a
rehearsed regimen as a recommendation to take.

---

## 5. Calibration & data needs

Interaction terms are among the *least* identifiable parameters (combinatorially many, sparse data).
Default posture: keep interaction priors tight at zero unless a `CohortSource` specifically supports a
term; flag any data-lifted interaction as low-confidence. This is a major driver of the
data-acquisition program (`cold_start_and_data_acquisition.md`) — combination-outcome data is scarce
and valuable.
