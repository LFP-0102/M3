"""M3 enterprise reproduction platform.

M3 (Zhang et al. 2026): A State-Event Generative Foundation Model for Market
Microstructure Dynamics.  This package wraps the author's released
``vq_order_model`` package plus the validated reproduction pipeline
(previously ``repro/``) behind a pydantic-driven, CLI-first engineering
structure.  The core numerics are migrated byte-identical; this package only
adds configuration, orchestration, validation and logging infrastructure.
"""

from m3_platform._version import __version__

__all__ = ["__version__"]
