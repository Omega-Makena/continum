"""EmbeddingArtifact — the sole inter-process contract.

embedding_service (PyTorch, offline) writes these to disk; dynamics_core (JAX)
reads them. Nothing else crosses the boundary. Because migration-by-replay
(version_migration.md §2) depends on re-reading old artifacts, the on-disk format
is the most change-controlled object in the system: it is content-addressable,
versioned, and round-trips losslessly through (.npz arrays + .json sidecar).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .scales import BiologicalScale
from .version import BiologyVersion

_SCHEMA_VERSION = 1


@dataclass
class EmbeddingArtifact:
    """A single frozen-encoder embedding of one modality observation.

    Fields mirror docs/ARCHITECTURE.md. `uncertainty` and `missingness_mask` are
    per-dimension and must match `embedding`'s shape. `quality_score` ∈ [0, 1] is
    the QC scalar; encoder-OOD is recorded separately in `provenance["ood"]`
    because a single quality scalar cannot capture distribution shift
    (OPEN_QUESTIONS #3 / blueprint A11).
    """

    patient_id: str
    modality_id: str
    biological_scale: BiologicalScale
    embedding: np.ndarray              # shape (D,)
    uncertainty: np.ndarray            # shape (D,), per-dim std (>= 0)
    missingness_mask: np.ndarray       # shape (D,), bool; True == present
    timestamp: float                   # epoch seconds (observation time)
    scale_tag: str                     # free-form sub-scale label (e.g. "scRNA:T-cell")
    quality_score: float               # QC scalar in [0, 1]
    version: BiologyVersion
    provenance: dict[str, Any] = field(default_factory=dict)

    # ---- validation -------------------------------------------------------
    def __post_init__(self) -> None:
        self.embedding = np.asarray(self.embedding, dtype=np.float32).reshape(-1)
        d = self.embedding.shape[0]
        if d == 0:
            raise ValueError("embedding must be non-empty")

        self.uncertainty = np.asarray(self.uncertainty, dtype=np.float32).reshape(-1)
        if self.uncertainty.shape[0] != d:
            raise ValueError(
                f"uncertainty shape {self.uncertainty.shape} != embedding ({d},)"
            )
        if np.any(self.uncertainty < 0):
            raise ValueError("uncertainty must be non-negative")

        self.missingness_mask = np.asarray(self.missingness_mask).reshape(-1).astype(bool)
        if self.missingness_mask.shape[0] != d:
            raise ValueError(
                f"missingness_mask shape {self.missingness_mask.shape} != embedding ({d},)"
            )

        if not (0.0 <= float(self.quality_score) <= 1.0):
            raise ValueError(f"quality_score {self.quality_score} not in [0, 1]")
        self.quality_score = float(self.quality_score)
        self.timestamp = float(self.timestamp)

        if not isinstance(self.biological_scale, BiologicalScale):
            self.biological_scale = BiologicalScale(self.biological_scale)
        if not isinstance(self.version, BiologyVersion):
            self.version = BiologyVersion.from_mapping(self.version)

    # ---- derived ----------------------------------------------------------
    @property
    def dim(self) -> int:
        return self.embedding.shape[0]

    @property
    def is_ood(self) -> bool:
        """Encoder out-of-distribution flag set by the OOD gate (A11)."""
        return bool(self.provenance.get("ood", False))

    @property
    def present_fraction(self) -> float:
        """Fraction of dimensions observed; the missingness *pattern* itself is
        an informative feature under MNAR (blueprint A9)."""
        return float(self.missingness_mask.mean())

    def content_hash(self) -> str:
        """Stable hash over arrays + key metadata — the content address used by
        the artifact store and audit trail."""
        h = hashlib.sha256()
        h.update(self.embedding.tobytes())
        h.update(self.uncertainty.tobytes())
        h.update(self.missingness_mask.tobytes())
        h.update(self.patient_id.encode())
        h.update(self.modality_id.encode())
        h.update(repr(self.version.as_dict()).encode())
        h.update(str(self.timestamp).encode())
        return h.hexdigest()

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "patient_id": self.patient_id,
            "modality_id": self.modality_id,
            "biological_scale": self.biological_scale.value,
            "timestamp": self.timestamp,
            "scale_tag": self.scale_tag,
            "quality_score": self.quality_score,
            "version": self.version.as_dict(),
            "provenance": self.provenance,
            "dim": self.dim,
            "content_hash": self.content_hash(),
        }

    # ---- disk round-trip --------------------------------------------------
    def save(self, directory: str | Path, *, stem: str | None = None) -> Path:
        """Write `<stem>.npz` (arrays) + `<stem>.json` (metadata). Returns the
        json path. `stem` defaults to a content-addressed name."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = stem or f"{self.patient_id}_{self.modality_id}_{self.content_hash()[:12]}"
        np.savez_compressed(
            directory / f"{stem}.npz",
            embedding=self.embedding,
            uncertainty=self.uncertainty,
            missingness_mask=self.missingness_mask,
        )
        json_path = directory / f"{stem}.json"
        json_path.write_text(json.dumps(self.metadata(), indent=2), encoding="utf-8")
        return json_path

    @classmethod
    def load(cls, json_path: str | Path) -> "EmbeddingArtifact":
        json_path = Path(json_path)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        schema = meta.get("schema_version", 1)
        if schema > _SCHEMA_VERSION:
            raise ValueError(
                f"artifact schema {schema} newer than reader {_SCHEMA_VERSION}; "
                "upgrade biotwin (see version_migration.md §5)"
            )
        npz = np.load(json_path.with_suffix(".npz"))
        art = cls(
            patient_id=meta["patient_id"],
            modality_id=meta["modality_id"],
            biological_scale=BiologicalScale(meta["biological_scale"]),
            embedding=npz["embedding"],
            uncertainty=npz["uncertainty"],
            missingness_mask=npz["missingness_mask"],
            timestamp=meta["timestamp"],
            scale_tag=meta["scale_tag"],
            quality_score=meta["quality_score"],
            version=BiologyVersion.from_mapping(meta["version"]),
            provenance=meta.get("provenance", {}),
        )
        stored = meta.get("content_hash")
        if stored is not None and stored != art.content_hash():
            raise ValueError(
                f"content hash mismatch for {json_path}: artifact corrupted or tampered"
            )
        return art
