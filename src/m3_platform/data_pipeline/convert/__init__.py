"""Source-format converters: raw vendor exports -> prepared M3 shards.

Each converter module registers itself with :func:`converter`; the registry is
populated lazily by importing all ``convert.*`` submodules on first use.
"""
