"""biotwin — multi-scale biological digital twin (CNS / oncology / autoimmune).

Two-process design (see docs/ARCHITECTURE.md):
  - embedding_service (PyTorch, offline) writes EmbeddingArtifact to disk.
  - dynamics_core (JAX + Diffrax) reads it and maintains the patient posterior.

The ONLY object crossing the process boundary is the EmbeddingArtifact. Nothing
in dynamics_core imports embedding_service, and biotwin imports scarcity but
never edits or forks it.
"""

__version__ = "0.1.0"
