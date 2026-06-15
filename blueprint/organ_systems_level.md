# Organ Systems Level

The fourth level (Cells → Tissues → Organs → **Organ Systems** → Organism). A system
is several organs **regulated as a whole** through a coupling medium and feedback.
Like organs, systems span a few coupling types; "done" = the framework pattern plus a
representative of each.

The framework pattern: **organs are fluxes into shared compartments, closed by
feedback.** New systems follow it.

---

## 1. Endocrine / metabolic coupling — glucose-insulin (`organ_system/metabolic.py`)

Organs (liver, periphery, pancreas, gut) exchange through shared circulating pools
(blood glucose, insulin) with negative feedback: glucose → pancreatic insulin →
peripheral uptake ↑ and hepatic output ↓ → glucose. The loop **regulates blood
glucose to a set-point**. Verified: convergence to set-point, meal response cleared
by insulin, and — losing the feedback (β-sensitivity → 0) → **sustained
hyperglycaemia** (the diabetes substrate, for disease modelling later).

## 2. Neural / sensorimotor coupling — neuromuscular control (`organ_system/neuromuscular.py`)

The nervous system couples to the musculoskeletal organ: a reflex/proprioceptive
controller reads joint angle + velocity and sets agonist/antagonist muscle
excitations to drive the joint to a **target angle** — closed-loop motor control,
reusing the `JointOrgan`. Verified: the joint reaches toward commanded targets;
higher target → higher angle.

---

## Coupling types

| Coupling | System | Regulated quantity |
|---|---|---|
| humoral / endocrine | glucose-insulin metabolic | blood glucose |
| neural / sensorimotor | neuromuscular control | joint position |
| (mechanical / hydraulic — same pattern) | cardiovascular circulation | perfusion pressure/flow |

Cardiovascular circulation (heart → vessels → organs) is the same organs-as-fluxes
pattern with the contractile organ driving flow; it slots in identically.

## Status — organ-systems level (framework + representative coupling types) COMPLETE

Framework + endocrine and neural exemplars, tested (`biotwin/organ_system/`). Next and
final level: **Organism** — whole-body integration coupling the systems
(`whole_body.md` §4). After that the substrate hierarchy is complete and disease
modelling begins.
