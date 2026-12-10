"""Configuration of the Patch Reconstructor fields, read from configs/default.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .rasterize import RasterConfig, Schema
from .transforms import AugConfig


@dataclass
class DatasetConfig:
    channels: list[str]
    norm: str
    augment: AugConfig
    schema: Schema
    raster: RasterConfig

    @classmethod
    def from_yaml(cls, default_yaml: str | Path,
                  schema: Schema | None = None) -> "DatasetConfig":
        default_yaml = Path(default_yaml)
        with open(default_yaml) as f:
            d = yaml.safe_load(f)
        if schema is None:
            schema_path = (default_yaml.parent / d["schema_path"]).resolve()
            if not schema_path.exists():
                schema_path = Path(d["schema_path"])
            schema = Schema.load(schema_path)

        inp = d["input"]
        aug = AugConfig(**d.get("augment", {}))
        return cls(
            channels=list(inp.get("channels", [])),
            norm=inp.get("norm", "none"),
            augment=aug,
            schema=schema,
            raster=RasterConfig.from_yaml(default_yaml),
        )
