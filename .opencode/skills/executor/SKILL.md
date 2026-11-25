---
name: w1-hab-executor
description: Execute or extend the W1-HAB habits-and-health analysis reproducibly. Use for code, notebook, data-passport, or artifact changes inside works/w1-hab.
---

# W1-HAB executor

Work only inside `works/w1-hab/` unless the user explicitly changes scope.
Before changing analysis logic, read `spec.md`, `data/PASSPORT.md`, and
`review/PROJECT_STATUS.md`.

## Invariants

- NHANES component files may be joined only by `SEQN`; AI4FoodDB only by its
  native participant/visit key. Never row-merge NHANES, BRFSS and AI4FoodDB.
- Preserve raw inputs. Do not commit `data/raw/`, `data/interim/`, large
  `data/processed/`, virtual environments, notebook checkpoints or Python
  cache.
- Put deterministic reusable logic in `src/`; notebooks explain decisions and
  display results. If a transformation or check will be repeated, create or
  extend a small Python tool instead of duplicating notebook cells.
- Before modelling, update the passport for each new variable: source, unit,
  special codes, valid range and handling rule.

## Model changes

Predeclare target, leakage exclusions, split, baseline, metric, uncertainty
and sensitivity run in `spec.md`. Generate `out/metrics.json` and
`out/factors.csv` from the same run; never hand-edit their numeric claims.
Treat results as associations, not causal effects.

## Commands

From `works/w1-hab/`:

```bash
bash data/fetch.sh
python -m src.nhanes.run_pipeline
python tools/verify_artifacts.py .
```

If an execution depends on absent raw data or an unresolved methodological
choice, stop at the documented boundary and add a concise question under
`review/` rather than inventing a result.
