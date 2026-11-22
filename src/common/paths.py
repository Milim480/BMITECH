"""
Единые пути к каталогам данных и артефактам проекта w1-hab.
"""
from pathlib import Path

# Корень подпроекта w1-hab
MODULE_DIR = Path(__file__).resolve().parent.parent.parent

# Каталоги данных
DATA_DIR = MODULE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# Каталоги результатов
NOTEBOOKS_DIR = MODULE_DIR / "notebooks"
OUT_DIR = MODULE_DIR / "out"
REPORT_DIR = MODULE_DIR / "report"
REVIEW_DIR = MODULE_DIR / "review"

# Источники данных
NHANES_RAW = RAW_DIR / "nhanes"
AI4FOOD_RAW = RAW_DIR / "ai4food"
BRFSS_RAW = RAW_DIR / "brfss"

NHANES_PROCESSED = PROCESSED_DIR / "nhanes"
AI4FOOD_PROCESSED = PROCESSED_DIR / "ai4food"
BRFSS_PROCESSED = PROCESSED_DIR / "brfss"
