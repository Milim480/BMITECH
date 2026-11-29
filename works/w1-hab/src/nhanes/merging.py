"""Объединение таблиц NHANES по SEQN.

Правила (из разведочного анализа, ячейки 64–67):
- Ключ: SEQN (один участник — одна строка в каждом файле).
- Тип соединения: left join от P_DEMO к остальным файлам.
- Перед чтением числовых колонок: SAS-артефакт |x| < 1e-70 → 0.
- Кардинальность: до/после merge фиксируется отдельно (см. merge_cardinality).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.paths import NHANES_RAW

TABLE_NAMES = [
    "P_DEMO",
    "P_BMX",
    "P_BPXO",
    "P_SLQ",
    "P_DPQ",
    "P_PAQ",
    "P_DR1TOT",
]

SAS_TINY_THRESHOLD = 1e-70


def fix_sas_zero(df: pd.DataFrame, threshold: float = SAS_TINY_THRESHOLD) -> pd.DataFrame:
    """Заменяет SAS-артефакт ~5.4e-79 на 0 (только в памяти)."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].mask(out[num].abs() < threshold, 0)
    return out


def load_table(
    name: str,
    raw_dir: Path | None = None,
    *,
    fix_zero: bool = True,
) -> pd.DataFrame:
    """Читает один XPT из data/raw/nhanes."""
    raw_dir = Path(raw_dir) if raw_dir is not None else NHANES_RAW
    path = raw_dir / f"{name}.xpt"
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}")
    df = pd.read_sas(path, format="xport", encoding="latin1")
    if fix_zero:
        df = fix_sas_zero(df)
    return df


def merge_tables(
    tables: dict[str, pd.DataFrame] | None = None,
    *,
    raw_dir: Path | None = None,
    names: list[str] | None = None,
    how: str = "left",
) -> pd.DataFrame:
    """Left-join таблиц NHANES по SEQN. База — первый файл (P_DEMO)."""
    names = list(names or TABLE_NAMES)
    if tables is None:
        tables = {n: load_table(n, raw_dir=raw_dir) for n in names}
    missing = [n for n in names if n not in tables]
    if missing:
        raise KeyError(f"Нет таблиц: {missing}")

    base = names[0]
    out = tables[base].copy()
    if out["SEQN"].duplicated().any():
        raise ValueError(f"{base}: SEQN не уникален; left join может размножить строки")
    for name in names[1:]:
        if tables[name]["SEQN"].duplicated().any():
            raise ValueError(f"{name}: SEQN не уникален; merge остановлен")
        out = out.merge(tables[name], on="SEQN", how=how, validate="one_to_one")
    return out


def merge_cardinality(
    tables: dict[str, pd.DataFrame],
    *,
    base: str = "P_DEMO",
    how: str = "left",
) -> pd.DataFrame:
    """Сводка: строки/SEQN до и после последовательных join."""
    if base not in tables:
        raise KeyError(base)

    rows = []
    current = tables[base]
    rows.append(
        {
            "step": base,
            "how": "—",
            "rows_before": len(current),
            "rows_after": len(current),
            "seqn_unique": int(current["SEQN"].nunique()),
            "seqn_dup": int(current["SEQN"].duplicated().sum()),
            "rows_gained": 0,
        }
    )

    for name, other in tables.items():
        if name == base:
            continue
        before = len(current)
        current = current.merge(other, on="SEQN", how=how)
        rows.append(
            {
                "step": f"+ {name}",
                "how": how,
                "rows_before": before,
                "rows_after": len(current),
                "seqn_unique": int(current["SEQN"].nunique()),
                "seqn_dup": int(current["SEQN"].duplicated().sum()),
                "rows_gained": len(current) - before,
            }
        )
    return pd.DataFrame(rows)
