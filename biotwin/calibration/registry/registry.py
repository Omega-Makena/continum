"""ParameterRegistry — the store of all model parameters.

Enforces the Phase-0 gate (units + source) and the plausibility audit, and
persists to JSON. This is the single source of truth for magnitudes; equation
code reads `current_value` / `current_uncertainty` from here, never literals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .parameter_record import ParameterRecord, PosteriorEstimate


@dataclass
class PlausibilityViolation:
    parameter_id: str
    value: float
    plausible_range: tuple[float, float]


class ParameterRegistry:
    """In-memory registry with JSON persistence and audit gates."""

    def __init__(self) -> None:
        self._records: dict[str, ParameterRecord] = {}

    # ---- CRUD -------------------------------------------------------------
    def register(self, record: ParameterRecord, *, overwrite: bool = False) -> None:
        if record.id in self._records and not overwrite:
            raise KeyError(f"parameter {record.id!r} already registered")
        self._records[record.id] = record

    def get(self, parameter_id: str) -> ParameterRecord:
        return self._records[parameter_id]

    def __contains__(self, parameter_id: object) -> bool:
        return parameter_id in self._records

    def __len__(self) -> int:
        return len(self._records)

    def ids(self) -> list[str]:
        return sorted(self._records)

    def by_scale(self, scale: str) -> list[ParameterRecord]:
        return [r for r in self._records.values() if r.scale == scale]

    def by_head(self, head: str) -> list[ParameterRecord]:
        return [r for r in self._records.values() if r.head == head]

    # ---- calibration write path ------------------------------------------
    def set_posterior(
        self,
        parameter_id: str,
        value: float,
        std: float,
        *,
        contributing_sources: list[str] | None = None,
        n_eff: int = 0,
        params_version: str | None = None,
        allow_implausible: bool = False,
    ) -> ParameterRecord:
        """Write a calibrated posterior. Runs the plausibility audit: a value
        outside `plausible_range` raises unless `allow_implausible` (which only a
        human-reviewed override should pass). A 'calibrated' 400-year half-life is
        a bug, not a result (parameter_calibration.md §3)."""
        rec = self._records[parameter_id]
        lo, hi = rec.plausible_range
        if not (lo <= value <= hi) and not allow_implausible:
            raise ValueError(
                f"{parameter_id}: calibrated value {value:.4g} outside plausible "
                f"range [{lo}, {hi}] — quarantined for review"
            )
        rec.posterior = PosteriorEstimate(
            value=float(value),
            std=float(std),
            contributing_sources=list(contributing_sources or []),
            n_eff=int(n_eff),
        )
        if params_version is not None:
            rec.params_version = params_version
        return rec

    # ---- audits -----------------------------------------------------------
    def promotion_report(self) -> dict[str, list[str]]:
        """parameter_id -> blockers. Empty dict == all parameters promotable."""
        return {
            r.id: r.promotion_blockers()
            for r in self._records.values()
            if not r.promotable()
        }

    def assert_promotable(self) -> None:
        """Phase-0 exit gate: raise if any parameter lacks units/source."""
        report = self.promotion_report()
        if report:
            lines = "; ".join(f"{k}: {', '.join(v)}" for k, v in report.items())
            raise ValueError(f"non-promotable parameters: {lines}")

    def plausibility_violations(self) -> list[PlausibilityViolation]:
        return [
            PlausibilityViolation(r.id, r.posterior.value, r.plausible_range)
            for r in self._records.values()
            if not r.is_plausible()
        ]

    def data_driven_ids(self) -> list[str]:
        """Parameters whose posterior has cleared its identifiability-N threshold
        (the rest are prior-driven/warm-started — A16)."""
        return sorted(r.id for r in self._records.values() if r.is_data_driven())

    # ---- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"records": [r.as_dict() for r in self._records.values()]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ParameterRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        reg = cls()
        for rd in data.get("records", []):
            reg.register(ParameterRecord.from_dict(rd))
        return reg
