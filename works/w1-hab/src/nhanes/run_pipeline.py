"""Один воспроизводимый вход: raw NHANES → cleaning → ML артефакты."""

from __future__ import annotations

import json

from src.common.paths import NHANES_PROCESSED, OUT as PROJECT_OUT
from src.nhanes.cleaning import apply_cleaning, build_analytic, build_passport, quality_checks
from src.nhanes.merging import TABLE_NAMES, merge_cardinality, merge_tables
from src.nhanes.modeling import ModelConfig, fit_obesity_model


OUT = PROJECT_OUT / "legacy_obesity"


def main() -> None:
    tables = {}
    # merge_tables loads the same names when tables is omitted; read explicitly
    # only to preserve the cardinality log before the merge.
    from src.nhanes.merging import load_table

    tables = {name: load_table(name) for name in TABLE_NAMES}
    merged = merge_tables(tables)
    cleaned, cleaning_log = apply_cleaning(merged)
    analytic = build_analytic(cleaned)

    NHANES_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    analytic.to_csv(NHANES_PROCESSED / "nhanes_analytic.csv", index=False)
    build_passport(cleaned).to_csv(NHANES_PROCESSED / "passport_nhanes.csv", index=False)
    quality_checks(cleaned).to_csv(NHANES_PROCESSED / "quality_checks.csv", index=False)
    merge_cardinality(tables).to_csv(OUT / "nhanes_merging_log.csv", index=False)

    main_metrics, factors = fit_obesity_model(analytic, ModelConfig(random_state=42))
    stable_metrics, stable_factors = fit_obesity_model(analytic, ModelConfig(random_state=31415))
    main_metrics["stability_seed"] = 31415
    main_metrics["stability_roc_auc_test"] = stable_metrics["roc_auc_test"]
    main_metrics["cleaning_log"] = cleaning_log
    with (OUT / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(main_metrics, fh, ensure_ascii=False, indent=2)
    factors.to_csv(OUT / "factors.csv", index=False)
    stable_factors.to_csv(OUT / "factors_seed_31415.csv", index=False)
    print("Готово. Проверьте out/legacy_obesity/metrics.json и out/legacy_obesity/factors.csv перед интерпретацией.")


if __name__ == "__main__":
    main()
