# Organ Level

The third level of the hierarchy (Cells → Tissues → **Organs** → Systems →
Organism). Organs are heterogeneous — different organs need different physics — so
"done" here means a **framework** every organ shares plus a complete **exemplar of
each major physics type**. New organ types slot into the framework.

---

## 1. The organ framework (`organ/organ.py`)

An organ is a **vascularized functional unit** built on the tissue substrate, with a
**systemic interface**:
- **afferent** — a blood-borne input drives the cells;
- **efferent** — a function (a secreted product / measurable output) is the organ's
  output to the body.

This *afferent → cellular response → efferent function* loop is the abstraction every
organ shares. It reuses the tissue substrate (`cell_step` for cell biology, the field
machinery for vascular oxygen perfusion).

## 2. Exemplar — secretory / endocrine organ (`organ/organ.py`)

A blood signal up-regulates a secretion gene; the organ's output is total secretion
(e.g. glucose → β-cell → insulin). Verified: a **dose-response** (more blood signal →
more secretion), survival when perfused. This is the canonical input→output organ.

## 3. Exemplar — contractile organ (`organ/contractile.py`)

Heart-like biomechanics: a chamber wall of nodes contracts under periodic
**activation** (excitation-contraction coupling), so the enclosed volume oscillates —
the organ **pumps**. Read-outs: stroke volume, ejection fraction. Verified: it pumps
(EF > 0), no active tension → static, contractility sets ejection fraction.

## 4. Exemplar — musculoskeletal organ / joint (`organ/joint.py`, `organ/muscle.py`)

A joint is an organ. A bone segment rotates about a revolute joint under gravity,
damping, and the opposing torques of **agonist/antagonist Hill-type muscles**
(force-length, force-velocity, activation dynamics), integrated by RK4 multibody
dynamics. Verified: flexor flexes / extensor extends; agonist-antagonist balance sets
the position; passive joint settles to the gravity equilibrium. This is the
biomechanics counterpart of the contractile organ — and where "muscles and joints"
properly live.

---

## Coverage of the physics types

| Physics | Exemplar | Read-out |
|---|---|---|
| secretory / metabolic (reaction + transport) | endocrine organ | secreted function |
| contractile (active tension + elasticity) | contractile chamber | ejection fraction |
| multibody biomechanics (rigid bodies + actuators) | joint + muscles | joint angle / motor control |

Other organs (kidney filtration, hepatic metabolism, neural connectome) are new
instances of these same physics classes on the same framework.

## Status — organ level (framework + representative set) COMPLETE

Framework + one complete exemplar of each physics type, all tested (`biotwin/organ/`).
Next level up the hierarchy: **Organ Systems** (organs coupled by circulation, nerves,
endocrine signalling — the integration `whole_body.md` §4 describes).
