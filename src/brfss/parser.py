"""
Модуль парсинга справочника BRFSS 2024 (HTML Codebook Report) и извлечения метаданных.
"""
from pathlib import Path
from typing import Tuple, Dict, Any
import pandas as pd
import re
from bs4 import BeautifulSoup

from src.common.paths import BRFSS_PROCESSED


def parse_brfss_codebook_html(html_path: Path | str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Парсит HTML-отчёт Codebook BRFSS 2024 и возвращает два DataFrame:
    1. variables: список переменных и их атрибутов (SAS Name, Label, Section, Question).
    2. value_labels: категории ответов, коды, текстовые метки и частоты.
    """
    html_path = Path(html_path)
    if not html_path.exists():
        raise FileNotFoundError(f"Файл codebook {html_path} не найден.")

    html = html_path.read_text(encoding="utf-8", errors="replace")
    # Исправление артефактов декодирования (апострофы)
    html = re.sub(r"(?<=n)\ufffd(?=t\b)", "'", html)
    html = re.sub(r"(?<=[A-Za-z])\ufffd(?=(?:s|ve)\b)", "'", html)

    soup = BeautifulSoup(html, "html.parser")
    divs = soup.body.find_all("div", recursive=False)

    var_rows = []
    val_rows = []

    # Первый div - обложка, остальные по переменным
    for div_idx, div in enumerate(divs[1:], start=1):
        table = div.find("table", class_="table")
        if not table:
            continue
        rows = table.find_all("tr")
        if not rows:
            continue

        # Парсинг заголовка переменной
        header_text = rows[0].get_text(" ", strip=True)
        # Пример: Label: General Health Section Name: Healthy Days Question Number: 1 ... SAS Variable Name: GENHLTH
        var_match = re.search(r"SAS Variable Name:\s*([A-Za-z0-9_]+)", header_text)
        label_match = re.search(r"Label:\s*(.*?)(?:Section Name:|$)", header_text)
        sec_match = re.search(r"Section Name:\s*(.*?)(?:Section Number:|$)", header_text)
        q_match = re.search(r"Question Number:\s*(.*?)(?:Column:|$)", header_text)

        var_name = var_match.group(1).strip() if var_match else f"VAR_{div_idx}"
        label = label_match.group(1).strip() if label_match else ""
        section = sec_match.group(1).strip() if sec_match else ""
        question = q_match.group(1).strip() if q_match else ""

        var_rows.append({
            "variable": var_name,
            "label": label,
            "section": section,
            "question_num": question,
        })

        # Парсинг кодов значений
        for r in rows[1:]:
            cells = [td.get_text(" ", strip=True) for td in r.find_all(["td", "th"])]
            if len(cells) >= 3:
                val = cells[0]
                val_lab = cells[1]
                freq = cells[2].replace(",", "")
                pct = cells[3] if len(cells) > 3 else None
                val_rows.append({
                    "variable": var_name,
                    "value": val,
                    "value_label": val_lab,
                    "frequency": pd.to_numeric(freq, errors="coerce"),
                    "percent": pd.to_numeric(pct, errors="coerce"),
                })

    vars_df = pd.DataFrame(var_rows)
    vals_df = pd.DataFrame(val_rows)

    return vars_df, vals_df
