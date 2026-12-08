"""Config for the hand detector. Everything comes from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    max_image_dim: int = 1600
    log_level: str = "INFO"
    dataset_dir: str = "dataset"
    output_dir: str = "output"
    max_dataset_photos: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            max_image_dim=int(os.getenv("MAX_IMAGE_DIM", "1600")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            dataset_dir=os.getenv("DATASET_DIR", "dataset"),
            output_dir=os.getenv("OUTPUT_DIR", "output"),
            max_dataset_photos=int(os.getenv("MAX_DATASET_PHOTOS", "30")),
        )
