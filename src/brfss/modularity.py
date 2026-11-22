"""
Модуль анализа доступности и региональной модульности BRFSS 2024.
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np


def analyze_state_modularity(df: pd.DataFrame, target_vars: List[str]) -> pd.DataFrame:
    """
    Оценивает заполненность целевых переменных по штатам (_STATE).
    Позволяет выявить опциональные модули, которые опрашивались лишь в части штатов.
    """
    if "_STATE" not in df.columns:
        raise ValueError("В таблице отсутствует колонка _STATE")

    state_summary = []
    grouped = df.groupby("_STATE")

    for state, grp in grouped:
        row = {"state_id": state, "total_respondents": len(grp)}
        for var in target_vars:
            if var in grp.columns:
                valid_cnt = grp[var].notna().sum()
                row[f"{var}_valid_pct"] = round(valid_cnt / len(grp) * 100, 1)
            else:
                row[f"{var}_valid_pct"] = 0.0
        state_summary.append(row)

    return pd.DataFrame(state_summary)
