"""m3_platform.runtime_config: pydantic-validated pipeline configuration.

The default ``configs/small_repro.json`` is kept byte-identical to the old
``repro/configs/small_repro.json``; loaders accept both .json and .yaml.
"""

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.merger import build_config
from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.data_config import DataConfig, expand_env_path, expand_env_value
from m3_platform.runtime_config.distributed_config import DistributedConfig
from m3_platform.runtime_config.splits_config import SplitConfig, SplitsConfig
from m3_platform.runtime_config.preflight import PreflightReport

__all__ = ["BaseConfig", "M3Config", "build_config", "DataConfig", "DistributedConfig", "SplitConfig", "SplitsConfig", "PreflightReport", "expand_env_path", "expand_env_value"]
