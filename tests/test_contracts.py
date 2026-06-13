"""Tests for biotwin.core.contracts — the inter-process interfaces.

These are correctness gates, not smoke tests: artifact round-trip must be lossless
and tamper-evident, version-axis logic must drive migration correctly, and
PatientState updates must preserve the data-driven provenance.
"""

import numpy as np
import pytest

from biotwin.core.contracts import (
    AbsorbingState,
    BiologicalScale,
    BiologyVersion,
    EmbeddingArtifact,
    LatentUpdate,
    PatientState,
    PriorSource,
    ScaleState,
    StructuredPrior,
    SurpriseSignal,
    SurpriseType,
    VersionAxis,
)
from biotwin.core.contracts.optimizer import OptimizerCompatible


# --------------------------------------------------------------------------- #
# scales
# --------------------------------------------------------------------------- #
def test_scale_ordering_and_adjacency():
    ordered = BiologicalScale.ordered()
    assert ordered[0] is BiologicalScale.SUBCELLULAR
    assert ordered[-1] is BiologicalScale.ORGANISM
    assert BiologicalScale.CELLULAR.is_adjacent(BiologicalScale.SUBCELLULAR)
    assert not BiologicalScale.SUBCELLULAR.is_adjacent(BiologicalScale.ORGAN)


def test_scale_timescales_monotone_fast_to_slow():
    secs = [s.characteristic_seconds for s in BiologicalScale.ordered()]
    assert secs == sorted(secs)  # strictly increasing fast -> slow


def test_scale_is_str_enum():
    assert BiologicalScale.ORGAN == "organ"


# --------------------------------------------------------------------------- #
# version
# --------------------------------------------------------------------------- #
def test_version_changed_axes_and_replay():
    a = BiologyVersion(code="1", params="1", kg="1", substrate="1")
    code_only = BiologyVersion(code="2", params="1", kg="1", substrate="1")
    param_bump = BiologyVersion(code="1", params="2", kg="1", substrate="1")

    assert a.changed_axes(a) == frozenset()
    assert a.changed_axes(code_only) == {VersionAxis.CODE}
    assert not a.requires_replay(code_only)        # code-only -> no replay
    assert a.requires_replay(param_bump)           # param change -> replay
    assert a.is_dim_compatible(param_bump)         # substrate same -> comparable


def test_version_substrate_change_breaks_dim_compat():
    a = BiologyVersion(substrate="1")
    b = BiologyVersion(substrate="2")
    assert not a.is_dim_compatible(b)
    assert a.requires_replay(b)


# --------------------------------------------------------------------------- #
# embedding artifact
# --------------------------------------------------------------------------- #
def _artifact(**kw) -> EmbeddingArtifact:
    base = dict(
        patient_id="p1",
        modality_id="scRNA",
        biological_scale=BiologicalScale.CELLULAR,
        embedding=np.arange(8, dtype=np.float32),
        uncertainty=np.ones(8, dtype=np.float32) * 0.1,
        missingness_mask=np.ones(8, dtype=bool),
        timestamp=1000.0,
        scale_tag="scRNA:T-cell",
        quality_score=0.9,
        version=BiologyVersion(),
    )
    base.update(kw)
    return EmbeddingArtifact(**base)


def test_artifact_validation_shape_mismatch():
    with pytest.raises(ValueError):
        _artifact(uncertainty=np.ones(3))


def test_artifact_validation_quality_bounds():
    with pytest.raises(ValueError):
        _artifact(quality_score=1.5)


def test_artifact_validation_negative_uncertainty():
    with pytest.raises(ValueError):
        _artifact(uncertainty=-np.ones(8))


def test_artifact_derived_fields():
    art = _artifact(missingness_mask=np.array([1, 1, 0, 0, 1, 1, 1, 1], dtype=bool))
    assert art.dim == 8
    assert art.present_fraction == pytest.approx(6 / 8)
    assert not art.is_ood
    assert _artifact(provenance={"ood": True}).is_ood


def test_artifact_roundtrip_lossless(tmp_path):
    art = _artifact(provenance={"ood": True, "encoder": "v3"})
    json_path = art.save(tmp_path)
    loaded = EmbeddingArtifact.load(json_path)
    np.testing.assert_array_equal(loaded.embedding, art.embedding)
    np.testing.assert_array_equal(loaded.uncertainty, art.uncertainty)
    np.testing.assert_array_equal(loaded.missingness_mask, art.missingness_mask)
    assert loaded.content_hash() == art.content_hash()
    assert loaded.is_ood
    assert loaded.version == art.version


def test_artifact_tamper_detection(tmp_path):
    art = _artifact()
    json_path = art.save(tmp_path)
    # corrupt the arrays on disk
    np.savez_compressed(
        json_path.with_suffix(".npz"),
        embedding=np.zeros(8, dtype=np.float32),
        uncertainty=np.ones(8, dtype=np.float32) * 0.1,
        missingness_mask=np.ones(8, dtype=bool),
    )
    with pytest.raises(ValueError, match="content hash mismatch"):
        EmbeddingArtifact.load(json_path)


# --------------------------------------------------------------------------- #
# priors
# --------------------------------------------------------------------------- #
def test_prior_defaults_structural_by_source():
    kp = StructuredPrior(["a", "b"], [0.0, 1.0], [1.0, 1.0], PriorSource.KNOWLEDGE)
    cp = StructuredPrior(["a", "b"], [0.0, 1.0], [1.0, 1.0], PriorSource.COHORT)
    assert kp.is_structural.all()           # knowledge -> form
    assert not cp.is_structural.any()        # cohort -> magnitude


def test_prior_variance_handles_zero_precision():
    p = StructuredPrior(["a", "b"], [0.0, 0.0], [0.0, 2.0], PriorSource.ELICITED,
                        precision_scale=0.5)
    var = p.variance
    assert np.isinf(var[0])                  # flat prior
    assert var[1] == pytest.approx(1.0 / (2.0 * 0.5))


# --------------------------------------------------------------------------- #
# signals + patient state
# --------------------------------------------------------------------------- #
def test_surprise_signal_normalises_enums():
    s = SurpriseSignal("p1", "cellular", "innovation", 4.0, 3.0, True, 10.0)
    assert s.scale is BiologicalScale.CELLULAR
    assert s.surprise_type is SurpriseType.INNOVATION
    assert s.fired


def test_patient_state_apply_update_preserves_provenance():
    scale = BiologicalScale.CELLULAR
    state = PatientState(
        patient_id="p1",
        scales={scale: ScaleState(np.zeros(4), np.ones(4), ["w", "x", "y", "z"])},
        version=BiologyVersion(),
        timestamp=0.0,
    )
    assert state.data_driven_fraction() == 0.0  # cold start: all prior-driven

    upd = LatentUpdate(
        patient_id="p1",
        scale=scale,
        delta_mean=np.array([1.0, 0.0, 0.0, 0.0]),
        new_cov_diag=np.array([0.5, 1.0, 1.0, 1.0]),
        data_driven_mask=np.array([True, False, False, False]),
        timestamp=5.0,
    )
    new = state.apply_update(upd)

    # functional update: original untouched
    assert state.scales[scale].mean[0] == 0.0
    assert new.scales[scale].mean[0] == 1.0
    assert new.timestamp == 5.0
    assert new.data_driven_fraction() == pytest.approx(1 / 4)


def test_patient_state_rejects_wrong_patient_update():
    scale = BiologicalScale.ORGAN
    state = PatientState(
        patient_id="p1",
        scales={scale: ScaleState(np.zeros(2), np.ones(2), ["a", "b"])},
        version=BiologyVersion(),
        timestamp=0.0,
    )
    bad = LatentUpdate("OTHER", scale, np.zeros(2), np.ones(2),
                       np.zeros(2, bool), 1.0)
    with pytest.raises(ValueError):
        state.apply_update(bad)


def test_absorbing_state_terminality():
    assert AbsorbingState.DEATH.is_terminal
    assert not AbsorbingState.DURABLE_REMISSION.is_terminal
    assert not AbsorbingState.ALIVE_DYNAMIC.is_terminal


# --------------------------------------------------------------------------- #
# optimizer protocol
# --------------------------------------------------------------------------- #
def test_optimizer_protocol_structural_check():
    class Dummy:
        def apply(self, updates):  # noqa: D401
            ...

        def rollback(self):
            ...

        def emit_prior(self):
            ...

    assert isinstance(Dummy(), OptimizerCompatible)

    class NotEnough:
        def apply(self, updates):
            ...

    assert not isinstance(NotEnough(), OptimizerCompatible)
