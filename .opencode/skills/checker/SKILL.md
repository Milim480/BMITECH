---
name: w1-hab-checker
description: Review W1-HAB analysis changes for reproducibility, data-source safety, and agreement between code, metrics, and report claims. Use for review rather than implementation.
---

# W1-HAB checker

Default to read-only inspection. Review `works/w1-hab/data/PASSPORT.md`,
`spec.md`, the relevant `src/` module, and generated `out/` artifacts together.

## Required checks

1. The source, cycle, observation unit and native key are documented.
2. No cross-source row-wise merge is attempted between NHANES, BRFSS and
   AI4FoodDB.
3. Special/missing codes and impossible values have an explicit rule; the rule
   does not silently turn "unknown" into a real observation.
4. Raw/interim/large processed data and caches are not Git-tracked.
5. The target is not leaked into predictors; train/test, baseline, test metric,
   confidence interval method and sensitivity seed are documented.
6. `metrics.json`, `factors.csv`, figures and report use one pipeline run and
   do not make causal claims from observational data.

Run the project-local checker when artifacts exist:

```bash
cd works/w1-hab
python tools/verify_artifacts.py .
```

Report findings with path, concrete evidence, severity, and the smallest
necessary correction. Put unresolved statistical decisions in
`review/CONSULTATION_QUESTIONS.md`.
