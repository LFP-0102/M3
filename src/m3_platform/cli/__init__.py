"""m3-platform command-line entry points (m3-* console scripts).

Each stage command is config-driven: a pipeline config (.json/.yaml) supplies
the full stage settings and CLI flags override individual fields (non-None
values only).  ``m3-run`` drives the whole pipeline and mirrors the legacy
``repro/run_all.py`` stage order and guards.
"""
