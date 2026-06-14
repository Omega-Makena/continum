# Whole-Body Twin — Multi-Scale, Multi-Physics

**(new architecture layer — fixes A21)**

The goal is a twin "as accurate as possible" across the whole body: molecules →
cells → tissues → organs → musculoskeletal system → organism. The substrate so far
(reaction networks, cells, emergent tissue graphs) covers the bottom. Organs,
muscles, and joints are not an afterthought — but they are also **not** "simulate
every cell." This doc states honestly what a faithful whole-body twin is and how it
extends what we've built.

---

## 1. The honest framing of "as accurate as possible"

A human is ~37 trillion cells. You cannot simulate a whole body cell-by-cell at
molecular resolution, and accuracy does **not** require it. Accuracy means:

1. **The right model at each scale** — cells-up agent simulation where micro-structure drives outcome (tumour microenvironment, inflamed synovium, immune niche); validated organ/system *physiological* models (ODE/PDE/lumped-parameter) elsewhere.
2. **Resolution where it matters** — adaptively refine to cellular detail only in the region/organ under question; coarse-grain the rest.
3. **Validated subsystem by subsystem** — whole-body accuracy is bounded by the *weakest validated subsystem* (`clinical_governance.md`). We never claim more than each component's evidence supports.

This is the *Virtual Physiological Human* grand challenge. It is built incrementally,
each organ/system added and validated, composing upward — not in one pass.

---

## 2. The unifying insight: most anatomy is a typed, physics-bearing graph

The morphological substrate (`morphological_dynamics.md`) generalises directly:

| Subsystem | Nodes | Edges | Edge physics |
|---|---|---|---|
| Musculoskeletal | bones (rigid bodies) | joints | mechanical constraints + contact; muscles = actuators across edges |
| Vascular | vessel segments / compartments | connections | fluid flow (hemodynamics) |
| Connectome (CNS) | brain regions | tracts | signal conduction |
| Organ systems | compartments | couplings | mass/heat transport (lumped-parameter) |
| Tissue | cells | contacts | reaction-diffusion (built) |

So organs and "muscles and joints" are **morphological networks with different edge
physics**, at the organ/system scales the `BiologicalScale` hierarchy already
defines. We extend the spatial-graph with *typed, physics-bearing edges*; we do not
invent a separate architecture per organ.

---

## 3. Multi-physics by scale

| Scale | Physics | Status |
|---|---|---|
| subcellular | reaction networks (SDE) | built (`dynamics_core/sde`) |
| cellular | agent-based + GRN, division/death/differentiation, signalling | built (`cell/`) |
| tissue | emergent contact graph; reaction-diffusion; continuum mechanics | partial (`tissue/`) |
| organ | organ-specific physiology — cardiac (EP + mechanics), hemodynamics, respiratory (gas exchange), renal (filtration), hepatic/metabolic, endocrine, GI, neural | **new** |
| **musculoskeletal** | multibody rigid-body dynamics (Newton–Euler / Lagrangian); joints (constraints + contact); **Hill-type muscle actuators**; tendons; motor control | **new** |
| organism | whole-body integration | **new** |

The musculoskeletal layer is genuinely new *physics* (biomechanics — bones, joints,
muscles), distinct from reaction-diffusion. It maps onto the graph substrate as
multibody dynamics on a skeletal graph, JAX-differentiable like the rest.

---

## 4. Whole-body integration (how subsystems couple)

A body is not independent organs; the coupling *is* the physiology:
- **Circulation** couples organs by mass transport (drugs, oxygen, hormones, metabolites) — a flow graph linking organ compartments. This is also how `polypharmacy.md` PK reaches tissues.
- **Nervous + endocrine** systems couple control and signalling — motor commands drive muscles; hormones modulate organ and cell behaviour (ties to the shared immune core and the cell GRN).
- **Mechanical** coupling — muscle force → joint torque → bone motion → posture/gait (wearables/motion-capture observables).

These are typed edges between subsystem graphs — a graph of graphs.

---

## 5. Organizational identity at the whole-body scale

The theory (`organizational_identity.md`) holds all the way up:
- **Recoverable form** per patient: which organs and their gross structure, MSK topology and joint ranges, vascular tree, innervation, connectome — the *anatomical structure*, read from imaging (CT/MRI/echo), motion capture, and wearables.
- **Cohort/literature magnitude**: tissue stiffness, conductances, ejection fraction, muscle force, joint stiffness — calibrated via `parameter_calibration.md` + meta warm-start, with a few patient-specific scalars.

So a per-patient whole-body twin = recovered anatomical/physiological *structure* +
calibrated magnitudes + low-dimensional patient scalars. Not free-fit per patient.

---

## 6. Data ties (modality → subsystem)

- **Musculoskeletal**: motion capture, IMU/wearables (gait, ROM), MRI (muscle/bone geometry), force plates.
- **Organs**: echocardiography + ECG (cardiac), CT/MRI (geometry), spirometry (respiratory), labs (renal/hepatic/endocrine), PET (metabolism).
- These slot into `data_infrastructure.md`'s scale→modality map; the encoders produce `EmbeddingArtifact`s tagged at the organ/system scales.

---

## 7. Reuse

- `BiologicalScale` hierarchy already names organ / system / organism.
- The morphological substrate + `HypergraphStore` (typed edges, hyperedges) hold the anatomical graphs.
- `OnlineDiscoveryEngine` recovers structural couplings (e.g., organ–organ, joint kinematic chains) from time series.
- The jitted-`lax.scan` integration pattern carries over to multibody dynamics.

---

## 8. Phasing (subsystem by subsystem)

Suggested order, each a validated increment:

1. **Musculoskeletal toy** — one joint (revolute) + two bone segments + a Hill-type muscle actuator, multibody dynamics in a jitted scan. The "muscles and joints are possible" proof, analogous to the cell toy. **(proposed next)**
2. **One organ** — cardiac (chamber + lumped hemodynamics) or a single-compartment kidney/liver, ODE/lumped-parameter.
3. **Circulatory coupling** — flow graph linking organ compartments; PK transport.
4. **A kinematic chain** — multi-joint limb + agonist/antagonist muscles + simple motor control.
5. **Whole-body integration** — couple MSK + circulation + key organs; adaptive cellular refinement in the region of interest.

Each step adds a typed-edge physics to the same substrate and is validated under
`clinical_governance.md` before any clinical claim.

---

## 9. What we are NOT claiming

Not a from-scratch molecular simulation of a whole human; not real-time
whole-body cellular resolution; not clinical accuracy beyond each subsystem's
validation evidence. The twin is a *composition of validated multi-scale models*
whose per-patient identity is recovered structure + calibrated magnitudes — and it
is honest, at every output, about which parts are data-driven vs prior-driven.
