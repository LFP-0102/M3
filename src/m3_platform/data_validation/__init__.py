"""m3_platform.data_validation: read-only shard/manifest audits via a check registry.

The checks are the verbatim per-shard inspection logic of the legacy ``audit.py``,
re-expressed as individually registered units; ``snapshot`` rebuilds the exact
same report dict and ``service`` writes audit.json / audit.md.
"""
