"""Tests for the parameter registry — the magnitude-supply bookkeeping.

Gates verified: units/source mandatory for promotion; prior mean must be plausible
(catches unit errors); calibrated posteriors quarantined if implausible;
data-driven vs prior-driven tracked by n_eff; lossless JSON round-trip.
"""

import pytest

from biotwin.calibration.registry import (
    ParameterRecord,
    ParameterRegistry,
    PriorSpec,
    SourceTier,
)


def _flare_hazard(**kw) -> ParameterRecord:
    base = dict(
        id="autoimmune.flare.baseline_hazard",
        symbol="lambda_0",
        units="events/patient-year",
        plausible_range=(0.0, 10.0),
        prior=PriorSpec("lognormal", {"mu": -0.7, "sigma": 0.5}),  # mean ~0.56
        sources=["doi:10.1000/lupus-registry-2021"],
        source_tier=SourceTier.META_ANALYTIC,
        head="autoimmune",
        identifiable_at_n=200,
    )
    base.update(kw)
    return ParameterRecord(**base)


# --------------------------------------------------------------------------- #
# record validation
# --------------------------------------------------------------------------- #
def test_record_rejects_inverted_range():
    with pytest.raises(ValueError):
        _flare_hazard(plausible_range=(10.0, 0.0))


def test_record_rejects_prior_mean_outside_range():
    # lognormal mean exp(5) ~ 148, way outside [0, 10] -> caught as units error
    with pytest.raises(ValueError, match="outside"):
        _flare_hazard(prior=PriorSpec("lognormal", {"mu": 5.0, "sigma": 0.1}))


def test_priorspec_rejects_unknown_kind_and_missing_params():
    with pytest.raises(ValueError):
        PriorSpec("cauchy", {"x": 1})
    with pytest.raises(ValueError):
        PriorSpec("normal", {"mean": 0.0})  # missing std


def test_priorspec_means():
    assert PriorSpec("normal", {"mean": 2.0, "std": 1.0}).mean == 2.0
    assert PriorSpec("uniform", {"low": 0.0, "high": 4.0}).mean == 2.0
    assert PriorSpec("beta", {"alpha": 2.0, "beta": 2.0}).mean == 0.5


# --------------------------------------------------------------------------- #
# promotion gate
# --------------------------------------------------------------------------- #
def test_promotion_requires_units_and_source():
    ok = _flare_hazard()
    assert ok.promotable()

    no_units = _flare_hazard(units="   ")
    assert not no_units.promotable()
    assert "missing units" in no_units.promotion_blockers()

    no_src = _flare_hazard(sources=[])
    assert not no_src.promotable()
    assert "missing source" in no_src.promotion_blockers()


def test_registry_assert_promotable():
    reg = ParameterRegistry()
    reg.register(_flare_hazard())
    reg.assert_promotable()  # passes

    reg.register(_flare_hazard(id="bad.param", sources=[]))
    with pytest.raises(ValueError, match="non-promotable"):
        reg.assert_promotable()
    assert "bad.param" in reg.promotion_report()


# --------------------------------------------------------------------------- #
# calibration write path + plausibility audit
# --------------------------------------------------------------------------- #
def test_set_posterior_quarantines_implausible():
    reg = ParameterRegistry()
    reg.register(_flare_hazard())
    with pytest.raises(ValueError, match="outside plausible"):
        reg.set_posterior("autoimmune.flare.baseline_hazard", value=400.0, std=1.0)
    # override path for human-reviewed exceptions
    rec = reg.set_posterior(
        "autoimmune.flare.baseline_hazard", value=400.0, std=1.0,
        allow_implausible=True,
    )
    assert rec.posterior.value == 400.0
    assert reg.plausibility_violations()[0].parameter_id == "autoimmune.flare.baseline_hazard"


def test_data_driven_threshold():
    reg = ParameterRegistry()
    reg.register(_flare_hazard(identifiable_at_n=200))
    pid = "autoimmune.flare.baseline_hazard"

    # below threshold -> prior-driven (warm-started)
    reg.set_posterior(pid, value=0.6, std=0.2, n_eff=50)
    assert reg.get(pid).is_data_driven() is False
    assert reg.data_driven_ids() == []

    # above threshold -> data-driven
    reg.set_posterior(pid, value=0.6, std=0.1, n_eff=250)
    assert reg.get(pid).is_data_driven() is True
    assert pid in reg.data_driven_ids()


def test_current_value_falls_back_to_prior():
    rec = _flare_hazard()
    assert rec.current_value() == pytest.approx(rec.prior.mean)


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def test_registry_roundtrip(tmp_path):
    reg = ParameterRegistry()
    reg.register(_flare_hazard())
    reg.set_posterior("autoimmune.flare.baseline_hazard", value=0.7, std=0.15,
                      contributing_sources=["cohort:lupus-eu"], n_eff=300,
                      params_version="2026.06")
    path = reg.save(tmp_path / "params.json")

    reloaded = ParameterRegistry.load(path)
    assert len(reloaded) == 1
    rec = reloaded.get("autoimmune.flare.baseline_hazard")
    assert rec.units == "events/patient-year"
    assert rec.posterior.value == pytest.approx(0.7)
    assert rec.posterior.n_eff == 300
    assert rec.params_version == "2026.06"
    assert rec.is_data_driven()


def test_registry_no_duplicate_without_overwrite():
    reg = ParameterRegistry()
    reg.register(_flare_hazard())
    with pytest.raises(KeyError):
        reg.register(_flare_hazard())
    reg.register(_flare_hazard(units="1/year"), overwrite=True)
    assert reg.get("autoimmune.flare.baseline_hazard").units == "1/year"
