"""biotwin organ — organs as vascularized functional units (built from tissue).

An organ has a systemic interface: an afferent blood input drives its cells and an
efferent function is its output to the body. The framework + a secretory/endocrine
exemplar live here; contractile organs and joints (musculoskeletal) extend it.
"""

from .organ import OrganModel, OrganParams, OrganState, OrganTrajectory

__all__ = ["OrganModel", "OrganParams", "OrganState", "OrganTrajectory"]
