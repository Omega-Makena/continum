"""biotwin calibration — the magnitude-supply layer.

Per blueprint/organizational_identity.md §6b and parameter_calibration.md: per-patient
data recovers *form*; *magnitudes* are supplied here as literature/cohort priors,
meta-learned warm-starts (scarcity.meta), and heteroskedastic forecasts
(scarcity.engine.forecasting). The registry is the bookkeeping that makes every
magnitude traceable to units, a source, and a plausibility range.
"""
