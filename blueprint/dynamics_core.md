# Dynamics Core

The dynamics core is the slow process (Process 2 in `docs/ARCHITECTURE.md`): given a stream of
`EmbeddingArtifact`s, maintain a continuous-time posterior over a **multi-scale latent biological
state** and roll it forward under hypothetical interventions.

This document supersedes the implicit "deterministic latent ODE" framing with the model we actually
intend to build, and fixes assumptions **A1, A2, A12, A13**.

> **Two-layer substrate (A19).** Kinetics alone is a magnitude machine and the wrong primary object.
> The substrate is **two coupled layers**: (1) a **morphological spatial-graph** whose topology and
> geometry evolve — the primary, *recoverable* layer (`morphological_dynamics.md`); and (2) the
> **kinetic SDE below**, which now runs **per node** on that graph, not as a global well-mixed vector.
> Read `morphological_dynamics.md` alongside §1–§3 here; the state `x(t)` below is the per-node
> kinetic state, and the network it lives on is itself a dynamical variable.

> **Reuse posture.** The SDE substrate (JAX/Diffrax) is genuinely biotwin-new — scarcity has no
> continuous-time biological solver. But the *uncertainty* on any magnitude the core reports is
> `scarcity.engine.forecasting` (VARX+GARCH heteroskedastic bands; `REUSE_MAP.md` §3b), the
> relationship store with CI/stability/regime tags is `scarcity.engine.store.HypergraphStore`, and
> magnitudes (rate constants, hazards) are supplied by the meta stack, not estimated here per-patient
> (`organizational_identity.md` §6b). The drift/diffusion *forms* and the absorbing-state layer are new.

---

## 1. State variable

For patient `p`, the latent state at time `t` is a stack of per-scale vectors:

```
x(t) = [ x_sub(t), x_cell(t), x_tissue(t), x_organ(t), x_system(t), x_organism(t) ]
```

Each `x_scale ∈ R^{d_scale}`. Latent dimensions are **not** free coordinates: a subset of each
scale's basis is *anchored* to knowledge-layer factors (named pathways/cell-types/regions) so that
the state is partially interpretable and the structural prior has something to act on. The remainder
are free "residual" dimensions that absorb patient-specific structure the knowledge graph doesn't
encode (this is the escape hatch for **A12** — see §6).

Alongside the mean we carry uncertainty: the filter maintains either a covariance `P(t)`
(EKF/UKF) or an ensemble (`EnKF`). Uncertainty is first-class output, never an afterthought.

---

## 2. Dynamics: SDE, not ODE (fixes A1)

The substrate is a **stochastic** differential equation with a deterministic drift `f`, a diffusion
`g`, and — critically — a **jump** term for discrete biological events:

```
dx = f(x, θ, u(t)) dt        # drift: mechanistic vector field, knowledge-constrained
   + g(x, θ) dW              # diffusion: continuous biological noise (expression, metabolic)
   + J(x, θ) dN(λ(x,θ))      # jumps: discrete events (clone emergence, flare onset, seizure)
```

- `θ` — patient + cohort parameters (rates, couplings, sensitivities). See `parameter_calibration.md`.
- `u(t)` — exogenous inputs: interventions (drugs, dose schedule), environment, behaviour. See `polypharmacy.md` for how `u` enters as PK/PD, not as an instantaneous jump (fixes **A13**).
- `dW` — Wiener process; `g` is typically low-rank (a handful of independent biological noise channels per scale), not full-rank, for tractability.
- `dN(λ)` — counting process whose intensity `λ(x,θ)` is itself a function of latent state. **This is the object the twin exists to estimate**: flare *hazard*, resistance-emergence *rate*, relapse *probability*. A deterministic ODE has none of this.

Why this matters concretely: "will this patient flare in the next 90 days" is `P(N_flare > 0 in
[t, t+90d])`, an integral over `λ`. You cannot get it from a mean trajectory.

**Solver implication.** Diffrax handles SDEs (`diffrax.diffeqsolve` with an SDE term + Brownian
path) and we can split the jump process via thinning. The stiff-solver concern from
`OPEN_QUESTIONS.md` #4 is now *worse* (SDE + jumps), which strengthens the case for the
**scale-separation approximation** below rather than full 6-scale stiff SDE integration.

---

## 3. Scale coupling

Adjacent scales couple through `ScaleCouplingOperator`:

```
f_scale_k = f_local(x_k, θ_k)
          + Up(x_{k-1})      # bottom-up aggregation (faster scale → constrains slower)
          + Down(x_{k+1})    # top-down modulation (slower scale → biases faster)
```

`Up` is an aggregation (pooling of fast-scale state into a slow-scale forcing); `Down` is a
modulation (slow-scale context gates fast-scale rates, e.g. systemic inflammation raising local
excitability). Both are low-rank and knowledge-seeded where an edge exists in `BioHypergraphStore`.

### Scale separation (compute survival strategy)

Integrating ms-neural and year-degeneration in one stiff solve is the §4 risk. We commit to a
**quasi-steady-state (QSS) approximation** as the default:

- Fast scales (`subcellular`, `cellular`) are assumed to reach their conditional stationary
  distribution quickly relative to the slow scales. We solve them as a *fixed point* given the slow
  state, not by full integration: `x_fast* = argzero f_fast(x_fast | x_slow)`.
- Only `tissue`→`organism` are integrated as a genuine slow SDE.
- A `StiffnessGuard` monitors the timescale-separation ratio; if a fast scale stops being
  fast-relative-to-slow (e.g. an acute event collapses the gap), it promotes that scale to full
  integration and flags the trajectory. This is registered with the DRG so it can also be forced
  under VRAM pressure.

This is an **approximation with a failure mode** (it's wrong precisely during fast transients like a
seizure or cytokine storm), so the guard's job is to detect when it's invalid, not to pretend it
always holds.

---

## 4. Absorbing states & competing risks (fixes A2)

The latent SDE lives on a manifold of *living, dynamic* states. We add an explicit
**absorbing-state layer**:

```
states: { ALIVE_DYNAMIC } ∪ A
A = { DEATH, ORGAN_FAILURE(organ), DURABLE_REMISSION, LOST_TO_FOLLOWUP }
```

- Each absorbing state has a **cause-specific hazard** `h_a(x, θ)` driven by latent state (e.g. `DEATH` hazard rises with organ-scale decompensation; `DURABLE_REMISSION` hazard rises with sustained low autoreactivity).
- Transitions are competing risks: the first hazard to fire wins. This is the survival-analysis
  backbone the original design lacked.
- `LOST_TO_FOLLOWUP` is modelled explicitly because it is **informatively** related to state
  (links to **A9** MNAR — patients disappear for reasons correlated with how they're doing).
- Forecasts are therefore always conditional: "trajectory *given still in ALIVE_DYNAMIC*" plus the
  competing-risk probabilities of each absorbing event over the horizon. The companion assistant and
  any clinical output must surface both, never the conditional trajectory alone.

`DURABLE_REMISSION` is "absorbing" only as a modelling convenience; relapse is a low-rate jump back
to `ALIVE_DYNAMIC`, so it's really a sticky state. Calibrate the re-entry rate explicitly rather
than assuming cure.

---

## 5. Observation model

`EmbeddingArtifact` is the observation. The observation model maps latent → expected embedding:

```
y_obs(t) = H_modality(x(t), scale) + noise(uncertainty, OOD_inflation)
```

- `H_modality` is a per-modality, per-scale read-out (linear or shallow), fit offline.
- `noise` uses the artifact's own `uncertainty`, **inflated** when the OOD detector flags encoder distribution shift (OPEN_QUESTIONS #3 / **A11**). The filter must never trust an OOD embedding at face value.
- Missingness is handled by an **informative** (pattern-mixture) observation model, not by dropping the term (**A9**). At minimum the missingness pattern is itself an input to `H`.

---

## 6. Patient-specific topology (fixes A12)

The knowledge layer is a *population* graph. For a given patient it may be structurally wrong
(fusion gene rewires a pathway; a knockout deletes an edge). The design handles this in two ways:

1. **Soft, not hard, structural prior.** Knowledge edges set the *prior mean and precision* of coupling parameters, not hard zeros. Precision is per-edge (`KnowledgePriorConfig.precision_scale`, OPEN_QUESTIONS #8) so the data can overrule a wrong edge if the evidence is strong enough.
2. **Patient graph patches.** Where a molecular finding contradicts the population graph (e.g. a known oncogenic fusion in this patient), a `PatientGraphPatch` overrides specific edges before the prior is built. Patches are versioned and travel with the patient (see `version_migration.md`).

---

## 7. What the dynamics core explicitly does NOT do

- It does not train online (data assimilation only — `docs/ARCHITECTURE.md` precision point).
- It does not import `embedding_service`.
- It does not produce a clinical recommendation. It produces a posterior + counterfactual rollouts; turning those into anything a human acts on is gated by `clinical_governance.md` and surfaced through `companion_assistant.md`.

---

## Open items inherited

- Identifiability at N=1 (OPEN_QUESTIONS #1) — now harder with SDE diffusion params; the `IdentifiabilityChecker` must treat `g` and `λ` parameters as *unidentifiable at N=1* by default and pin them to cohort priors until N grows.
- Stiffness profiling (OPEN_QUESTIONS #4) — the QSS strategy in §3 is the proposed answer; still needs the 2-scale profiling spike before committing to 6 scales.
