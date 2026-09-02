"""m3_platform.runtime_config: pydantic-validated pipeline configuration.

The default ``configs/small_repro.json`` is kept byte-identical to the old
``repro/configs/small_repro.json``; loaders accept both .json and .yaml.
"""

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.merger import build_config
from m3_platform.runtime_config.pipeline_config import M3Config

__all__ = ["BaseConfig", "M3Config", "build_config"]
