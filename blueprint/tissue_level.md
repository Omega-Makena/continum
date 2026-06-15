# Tissue Level

The second level of the biological hierarchy (Cells → **Tissues** → Organs →
Systems → Organism). A tissue is a cell population organised by a continuum
**microenvironment** and architectural constraints. Built to the full comprehensive
bar, on top of the completed cellular level, all in jitted scans.

---

## 1. Microenvironment — reaction-diffusion fields (`tissue/fields.py`)

Diffusible signals live on a spatial grid and evolve by reaction-diffusion
(diffusion + production − decay, no-flux boundaries), coupled to the cell agents:
cells **sample** the field at their position and **deposit** into it (secretion,
consumption). This hybrid discrete-cell / continuum-field coupling is the backbone.

## 2. Vasculature & perfusion (`tissue/tissue.py`)

Oxygen/nutrient is supplied by a **vessel network** (source field) and consumed by
cells. Diffusion-limited delivery produces realistic gradients — dense tissue far
from vessels goes **hypoxic** and necrotic (the tumour-core phenotype). Replaces the
cellular layer's uniform-supply proxy.

## 3. Morphogen patterning (French flag)

An **organizer** secretes a morphogen that forms a gradient; cells read the local
concentration through a receptor into their GRN, so **fate becomes position-
dependent** — the canonical French-flag patterning. Verified: cells near the
organizer adopt a different fate than cells far from it.

## 4. Extracellular matrix + anoikis

Cells **secrete and degrade ECM** (a non-diffusible field). Local ECM below a
threshold drives **anoikis** (detachment-induced apoptosis) through `cell_step`'s
`death_signal`. ECM is the mechanical/adhesive substrate of the tissue.

## 5. Cell-type hierarchy & homeostasis

A stem→differentiated hierarchy via fate-gated cycling: fates ≥ `postmitotic_fate`
are **post-mitotic** (stop cycling/dividing) and **turn over** at `turnover_rate`.
Combined with the morphogen niche (maintaining a proliferative stem fate near the
organizer and differentiation away from it), this gives tissue **homeostasis** —
continuous renewal with bounded population. Verified: post-mitotic differentiated
cells turn over without proliferating.

## 6. Architecture & apical-basal polarity (`tissue/polarity.py`)

A **basement membrane** anchors cells into a **polarised monolayer** (a spring to a
resting height through `cell_step`'s `extra_force`); each cell's apical-basal axis is
the membrane normal. Verified: scattered cells flatten into a sheet at the resting
height. The basis for epithelial organisation.

## 7. Emergent tissue graph + metrics (`tissue/bridge.py`)

The tissue's morphological network **emerges** from cell positions/contacts (not
hand-set): `contact_graph`, `cells_to_morphstate`, and `tissue_metrics`
(edges, connected components, fate assortativity). This is the recoverable *form*
the morphology/recovery layers consume (`morphological_dynamics.md`).

---

## Reuse & coupling

- `cell_step` (shared with the cellular level) is driven by the tissue with
  `nutrient` (oxygen), `extra_signal` (morphogen), `death_signal` (anoikis), and
  `extra_force` (basement membrane) — clean separation of cell biology and tissue
  context.
- The emergent contact graph persists in `BioHypergraphStore` and is recoverable via
  `scarcity.engine.OnlineDiscoveryEngine` (`recovery/`).

## Status — tissue level COMPLETE

All seven components built and tested (`biotwin/tissue/`). This area is **done**.
Next level up the hierarchy: **Organs** (including joints — biomechanics returns
here).
