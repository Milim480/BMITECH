"""
Функции чтения, сохранения и технической предобработки файлов.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from zipfile import ZipFile

TINY_THRESHOLD = 1e-70


def fix_sas_zeros(df: pd.DataFrame, threshold: float = TINY_THRESHOLD) -> pd.DataFrame:
    """
    Заменяет артефакт машинной точности SAS (числа порядка 5.4e-79) на точные 0.0.
    """
    df = df.copy()
    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].mask(df[num_cols].abs() < threshold, 0.0)
    return df


def read_sas_xpt(path: Path | str, fix_zeros: bool = True) -> pd.DataFrame:
    """
    Безопасное чтение файла формата SAS XPORT (.xpt).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    df = pd.read_sas(path, format="xport", encoding="latin1")
    if fix_zeros:
        df = fix_sas_zeros(df)
    return df


def save_csv(df: pd.DataFrame, path: Path | str, index: bool = False) -> None:
    """
    Сохранение DataFrame в CSV с созданием родительских директорий.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
