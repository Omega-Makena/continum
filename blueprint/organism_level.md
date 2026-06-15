# Organism Level — and the Completed Hierarchy

The top of the biological hierarchy (Cells → Tissues → Organs → Systems →
**Organism**). The organ systems are coupled through global circulating state into one
body that responds as a whole, and the organism state maps to the twin's
`PatientState` contract — connecting the entire simulation substrate to the
dynamics-core / recovery / twin layers.

---

## Whole-body integration (`organism/body.py`)

The representative integration is an **exercise response** coupling three systems
through shared global state:
- **metabolic** — peripheral glucose uptake rises with activity (glucose falls);
- **cardiovascular** — heart rate / cardiac output rises with metabolic demand;
- **respiratory** — blood oxygen delivered ∝ cardiac output, consumed ∝ activity.

Verified: exercise lowers glucose and raises heart rate (coupled whole-body response);
heart rate recovers afterward; rest is a stable regulated state. New systems
(immune, thermoregulatory) couple in the same way through the global state.

## Bridge to the twin (`to_patient_state`)

The organism state maps onto `core/contracts/PatientState` at the organism scale —
the seam where this mechanistic substrate meets the recovery / dynamics-core layers
(`organizational_identity.md`): the substrate *generates* trajectories; the twin
layers *recover organizational identity* from observations of them.

---

## The hierarchy is COMPLETE

| Level | Package | Built to |
|---|---|---|
| Cells | `cell/` | configurable GRN, metabolism, cell cycle, state machine, signalling, mechanics |
| Tissues | `tissue/` | RD microenvironment, vasculature, morphogen patterning, ECM/anoikis, homeostasis, architecture |
| Organs | `organ/` | framework + endocrine, contractile, musculoskeletal exemplars |
| Organ Systems | `organ_system/` | metabolic (glucose-insulin) + neuromuscular control |
| Organism | `organism/` | whole-body exercise integration + PatientState bridge |

Each level was built to a comprehensive bar, tested, and committed, bottom-up. The
mechanistic substrate of the twin is now in place across all scales.

**Next: disease modelling** — the disease heads (`disease_heads.md`: CNS, oncology,
autoimmune) instantiated on this substrate. Each disease is a perturbation of the
mechanisms now built (e.g. diabetes = loss of the insulin feedback in
`organ_system/metabolic.py`; a tumour = dysregulated cell-cycle/death in `cell/`
within a tissue; neurodegeneration = connectivity loss at the organ scale), and the
twin layers recover the patient-specific organizational identity from data.
