"""StructuredPrior — a Gaussian prior over a named parameter/latent vector.

This is the carrier for the form-vs-magnitude split (blueprint/organizational_identity.md
§3). The knowledge layer and the meta warm-start emit StructuredPriors; the filter
shrinks unidentified directions toward them (OPEN_QUESTIONS #1). `precision_scale`
is the OPEN_QUESTIONS #8 knob (default 0.1, calibrated later).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class PriorSource(str, Enum):
    KNOWLEDGE = "knowledge"          # KEGG/Reactome/PPI/GRN — structural (form)
    COHORT = "cohort"                # hierarchical-Bayes cohort fit (magnitude)
    META_WARM_START = "meta_warm"    # scarcity.meta cross-domain warm-start (magnitude)
    ELICITED = "elicited"            # weak hand-set prior (weakest tier)


@dataclass
class StructuredPrior:
    """Diagonal-Gaussian prior over named dimensions.

    `mean` and `precision` are per-dimension. `precision` is `precision_scale`
    times a base precision, so a single knob trades prior tightness against data
    (too tight suppresses patient signal; too loose overfits early observations).
    """

    names: list[str]
    mean: np.ndarray                 # shape (K,)
    precision: np.ndarray            # shape (K,), diagonal precision (>= 0)
    source: PriorSource
    precision_scale: float = 0.1
    # Per-dimension flag: True == this dimension encodes *form/structure* the
    # data can identify; False == *magnitude* to be warm-started, not free-fit.
    is_structural: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        k = self.mean.shape[0]
        if len(self.names) != k:
            raise ValueError(f"names ({len(self.names)}) != mean ({k})")
        self.precision = np.asarray(self.precision, dtype=np.float64).reshape(-1)
        if self.precision.shape[0] != k:
            raise ValueError(f"precision ({self.precision.shape[0]}) != mean ({k})")
        if np.any(self.precision < 0):
            raise ValueError("precision must be non-negative")
        if not isinstance(self.source, PriorSource):
            self.source = PriorSource(self.source)
        if self.is_structural is None:
            # Knowledge priors default to structural; magnitude sources default
            # to non-structural (warm-started, not free-fit).
            structural = self.source == PriorSource.KNOWLEDGE
            self.is_structural = np.full(k, structural, dtype=bool)
        else:
            self.is_structural = np.asarray(self.is_structural).reshape(-1).astype(bool)
            if self.is_structural.shape[0] != k:
                raise ValueError("is_structural length != mean")

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    @property
    def scaled_precision(self) -> np.ndarray:
        return self.precision * self.precision_scale

    @property
    def variance(self) -> np.ndarray:
        """Prior variance, guarding against divide-by-zero (zero precision ->
        improper/flat prior represented as +inf variance)."""
        sp = self.scaled_precision
        with np.errstate(divide="ignore"):
            return np.where(sp > 0, 1.0 / sp, np.inf)
