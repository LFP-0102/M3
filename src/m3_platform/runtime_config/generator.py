"""Generate an annotated YAML config template (new capability, no behavior impact).

The template starts from the built-in defaults, so a fresh config is always
valid.  Field metadata (description / yaml_comment / examples) from the
pydantic classes is rendered as trailing comments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from m3_platform.runtime_config.pipeline_config import M3Config

_SECTION_ORDER = ("prepare", "tokenize", "train", "splits", "evaluate")


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "~"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value if value in ("am", "pm", "both", "reset", "raw", "constant", "cosine", "none", "bf16") else repr(value)
    return str(value)


def _yaml_list(value: List[Any]) -> str:
    if not value:
        return "[]"
    return "[" + ", ".join(_yaml_scalar(v) for v in value) + "]"


def generate_yaml(config: M3Config, path: Path) -> Path:
    lines: List[str] = [
        "# M3 配置文件模板(由 m3-gen-config 自动生成)",
        "# 修改后运行: m3-run --config <path> --stage prepare train evaluate audit report",
        "",
    ]
    top_meta = config.get_field_metadata("output_root")
    lines.append(f"output_root: {_yaml_scalar(config.output_root)}  # {top_meta.get('yaml_comment')}")
    lines.append("")
    for section_name in _SECTION_ORDER:
        section = getattr(config, section_name)
        lines.append(f"{section_name}:")
        if section is None:
            lines.append("  # (可选段; 不填则使用内置默认)")
            lines.append("")
            continue
        for field_name in section.model_fields:
            meta = section.get_field_metadata(field_name)
            value = getattr(section, field_name)
            comment = meta.get("yaml_comment") or meta.get("description") or ""
            if isinstance(value, list):
                rendered = _yaml_list(value)
            else:
                rendered = _yaml_scalar(value)
            lines.append(f"  {field_name}: {rendered}  # {comment}")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path
