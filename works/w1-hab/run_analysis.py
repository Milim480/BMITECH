"""Run the checked notebook cells after validating the local data passport."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

WORK = Path(__file__).resolve().parents[1]
PRIMARY = ("P_DEMO.xpt", "P_BMX.xpt", "P_BPXO.xpt", "P_DR1TOT.xpt", "P_SLQ.xpt",
           "P_PAQ.xpt", "P_DPQ.xpt", "AI4FoodDB.zip")
BR_INPUTS = ("USCODE24_LLCP_082125.HTML", "BRFSS_2024_XPT.zip")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(work, raw):
    passport = work / "data/PASSPORT.md"
    if not passport.is_file():
        raise ValueError("Отсутствует data/PASSPORT.md. Расчёт остановлен.")
    body = passport.read_text(encoding="utf-8")
    required = ("## NHANES", "## BRFSS", "## AI4FoodDB", "SHA‑256", "SEQN",
                "Единицы", "Пропуски", "CC BY", "Документация CDC")
    for field in required:
        if field not in body:
            raise ValueError(f"Паспорт неполон: нет {field}. Расчёт остановлен.")

    manifest = json.loads((work / "data/input_sha256.json").read_text(encoding="utf-8"))
    for name in PRIMARY:
        if not (raw / name).is_file() or digest(raw / name) != manifest[name]:
            raise ValueError(f"Отсутствует или не совпадает SHA‑256: {name}")
    combined = raw / "BRFSS_2024_Codebook.zip"
    for name in BR_INPUTS:
        path = raw / name
        if path.is_file():
            sha = digest(path)
        elif combined.is_file():
            with ZipFile(combined) as archive, archive.open(name) as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            raise ValueError(f"Нет {name} или общего архива BRFSS_2024_Codebook.zip")
        if sha != manifest[name]:
            raise ValueError(f"Не совпадает SHA‑256: {name}")


def main():
    timer = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=WORK / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=WORK)
    args = parser.parse_args()
    raw, output = args.raw.resolve(), args.output_dir.resolve()
    try:
        preflight(WORK, raw)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    passport_seconds = perf_counter() - timer
    print("Паспорт и SHA‑256 проверены. Начинается расчёт.", flush=True)

    os.environ.update(HAB_DATA_DIR=str(raw), HAB_RUN_DIR=str(output), HAB_OFFLINE="1",
                      MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from IPython.utils.capture import capture_output

    notebook = json.loads((WORK / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    namespace = {"__name__": "__main__"}
    for i, cell in enumerate(cells, 1):
        print(f"Ячейка {i}/{len(cells)}", flush=True)
        with capture_output():
            exec(compile("".join(cell["source"]), f"notebook.ipynb cell {i}", "exec"), namespace)
    print(json.dumps({"analysis_elapsed_seconds": round(perf_counter() - timer, 3),
                      "preflight_seconds": round(passport_seconds, 3),
                      "code_cells": len(cells), "llm_tokens": 0}), flush=True)


if __name__ == "__main__":
    main()
