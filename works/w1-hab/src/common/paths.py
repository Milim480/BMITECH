"""Единые пути относительно корня `works/w1-hab/`."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Корень w1-hab: cwd или родитель `src/`."""
    cwd = Path.cwd().resolve()
    if (cwd / "data").is_dir() and (cwd / "notebooks").is_dir():
        return cwd
    for parent in [cwd, *cwd.parents]:
        if (parent / "data").is_dir() and (parent / "notebooks").is_dir():
            return parent
        if parent.name == "w1-hab":
            return parent
    return cwd


ROOT = project_root()
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

NHANES_RAW = RAW / "nhanes"
NHANES_PROCESSED = PROCESSED / "nhanes"
NHANES_FIGURES = NHANES_PROCESSED / "figures"

BRFSS_RAW = RAW
BRFSS_CODEBOOK_OUT = PROCESSED / "codebook"

AI4FOOD_RAW = RAW / "AI4FoodDB.zip"
AI4FOOD_INTERIM = INTERIM / "ai4food"

OUT = ROOT / "out"
REPORT = ROOT / "report"
REVIEW = ROOT / "review"
