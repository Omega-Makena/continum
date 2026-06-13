"""ParameterRecord — one calibrated model parameter with full provenance.

The hard rule (parameter_calibration.md §1, §5): a parameter with empty `units` or
empty `sources` CANNOT be promoted past Phase 0. A number without units is a bug;
a number without a source is unfalsifiable. The posterior must stay inside
`plausible_range` or it is quarantined, never silently used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SourceTier(str, Enum):
    """Descending evidential strength (parameter_calibration.md §2)."""

    LITERATURE = "literature"      # published value with citation
    META_ANALYTIC = "meta"         # registry / pooled estimate
    MECHANISTIC = "mechanistic"    # physical/biological bound
    ELICITED = "elicited"          # weak hand-set prior — weakest, visibly flagged


@dataclass
class PriorSpec:
    """A scalar prior distribution. `kind` picks the family; `params` holds its
    hyper-parameters. Kept deliberately small — calibration fitting lives in the
    pipeline, not here."""

    kind: str                      # "normal" | "lognormal" | "beta" | "uniform"
    params: dict[str, float]

    _REQUIRED = {
        "normal": ("mean", "std"),
        "lognormal": ("mu", "sigma"),
        "beta": ("alpha", "beta"),
        "uniform": ("low", "high"),
    }

    def __post_init__(self) -> None:
        if self.kind not in self._REQUIRED:
            raise ValueError(f"unknown prior kind {self.kind!r}")
        missing = [k for k in self._REQUIRED[self.kind] if k not in self.params]
        if missing:
            raise ValueError(f"{self.kind} prior missing params {missing}")
        if self.kind == "normal" and self.params["std"] < 0:
            raise ValueError("normal std must be >= 0")
        if self.kind == "uniform" and self.params["low"] >= self.params["high"]:
            raise ValueError("uniform low must be < high")

    @property
    def mean(self) -> float:
        p = self.params
        if self.kind == "normal":
            return p["mean"]
        if self.kind == "lognormal":
            return math.exp(p["mu"] + p["sigma"] ** 2 / 2)
        if self.kind == "beta":
            return p["alpha"] / (p["alpha"] + p["beta"])
        return (p["low"] + p["high"]) / 2  # uniform


@dataclass
class PosteriorEstimate:
    """Current calibrated value + uncertainty, with the cohort sources that
    produced it. `n_eff` drives the identifiability decision (data- vs prior-driven)."""

    value: float
    std: float
    contributing_sources: list[str] = field(default_factory=list)
    n_eff: int = 0

    def __post_init__(self) -> None:
        if self.std < 0:
            raise ValueError("posterior std must be >= 0")


@dataclass
class ParameterRecord:
    """A single model parameter. `units` and at least one `source` are mandatory
    for promotion; `plausible_range` hard-bounds any calibrated posterior."""

    id: str                                    # "autoimmune.flare.baseline_hazard"
    symbol: str                                # θ as it appears in the equations
    units: str                                 # REQUIRED — e.g. "events/patient-year"
    plausible_range: tuple[float, float]
    prior: PriorSpec
    sources: list[str] = field(default_factory=list)   # REQUIRED for promotion
    source_tier: SourceTier = SourceTier.ELICITED
    scale: str | None = None                   # BiologicalScale value, optional
    head: str | None = None                    # disease head, optional
    identifiable_at_n: int = 10_000            # N at which data can identify it;
    #                                            default huge == prior-pinned (3-way terms)
    posterior: PosteriorEstimate | None = None
    params_version: str = "0.0.0"              # which calibration produced posterior
    notes: str = ""

    def __post_init__(self) -> None:
        lo, hi = self.plausible_range
        if lo >= hi:
            raise ValueError(f"{self.id}: plausible_range low {lo} >= high {hi}")
        self.plausible_range = (float(lo), float(hi))
        if not isinstance(self.source_tier, SourceTier):
            self.source_tier = SourceTier(self.source_tier)
        # prior mean should itself be plausible — catches unit/scale blunders early
        if not (lo <= self.prior.mean <= hi):
            raise ValueError(
                f"{self.id}: prior mean {self.prior.mean:.4g} outside "
                f"plausible_range [{lo}, {hi}] — likely a units error"
            )

    # ---- promotion / audit ------------------------------------------------
    @property
    def has_units(self) -> bool:
        return bool(self.units and self.units.strip())

    @property
    def has_source(self) -> bool:
        return len(self.sources) > 0

    def promotable(self) -> bool:
        """Phase-0 gate: real units + at least one source."""
        return self.has_units and self.has_source

    def promotion_blockers(self) -> list[str]:
        blockers = []
        if not self.has_units:
            blockers.append("missing units")
        if not self.has_source:
            blockers.append("missing source")
        return blockers

    def is_plausible(self) -> bool:
        """True if there is no posterior, or the posterior value is in range."""
        if self.posterior is None:
            return True
        lo, hi = self.plausible_range
        return lo <= self.posterior.value <= hi

    def is_data_driven(self) -> bool:
        """The posterior is data-driven (not prior-pinned) once enough effective
        observations exist for this parameter's identifiability tier (A16)."""
        return self.posterior is not None and self.posterior.n_eff >= self.identifiable_at_n

    def current_value(self) -> float:
        """Best point estimate: posterior if present, else prior mean."""
        return self.posterior.value if self.posterior is not None else self.prior.mean

    # ---- serialisation ----------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "symbol": self.symbol,
            "units": self.units,
            "plausible_range": list(self.plausible_range),
            "prior": {"kind": self.prior.kind, "params": self.prior.params},
            "sources": list(self.sources),
            "source_tier": self.source_tier.value,
            "scale": self.scale,
            "head": self.head,
            "identifiable_at_n": self.identifiable_at_n,
            "params_version": self.params_version,
            "notes": self.notes,
        }
        if self.posterior is not None:
            d["posterior"] = {
                "value": self.posterior.value,
                "std": self.posterior.std,
                "contributing_sources": list(self.posterior.contributing_sources),
                "n_eff": self.posterior.n_eff,
            }
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParameterRecord":
        post = None
        if d.get("posterior") is not None:
            p = d["posterior"]
            post = PosteriorEstimate(
                value=p["value"], std=p["std"],
                contributing_sources=list(p.get("contributing_sources", [])),
                n_eff=int(p.get("n_eff", 0)),
            )
        return cls(
            id=d["id"],
            symbol=d["symbol"],
            units=d["units"],
            plausible_range=tuple(d["plausible_range"]),
            prior=PriorSpec(kind=d["prior"]["kind"], params=dict(d["prior"]["params"])),
            sources=list(d.get("sources", [])),
            source_tier=SourceTier(d.get("source_tier", "elicited")),
            scale=d.get("scale"),
            head=d.get("head"),
            identifiable_at_n=int(d.get("identifiable_at_n", 10_000)),
            posterior=post,
            params_version=d.get("params_version", "0.0.0"),
            notes=d.get("notes", ""),
        )
