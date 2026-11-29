"""Generate one set of aggregate artifacts from validated raw files."""
from importlib.metadata import version
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from filelock import FileLock
from threadpoolctl import threadpool_limits

from src import ai4food, associations, brfss, figures, segments
from src.comparison import compare
from src.inputs import MANIFEST, ROOT, digest, prepare
from src.nhanes import outcomes
from src.nhanes.cohort import SEED, prepare_cohort


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def calculate(folder, paths):
    frame, inventory, flow, composition, qc = prepare_cohort(paths)
    main = frame[frame.main_range]
    br_map, br = brfss.analyze(paths)
    ai_pass, ai = ai4food.analyze(paths, SEED)
    matrix, counts, corr = associations.correlations(main)
    metrics, factors, features, sensitivity = outcomes.analyze(frame)
    clusters, loadings, profiles, scores, labels = segments.analyze(main)
    tables = {
        "component_inventory": inventory, "selection_flow": flow, "selection_composition": composition,
        "descriptives": associations.describe(main), "brfss_availability": br_map, "brfss_associations": br,
        "ai4food_passport": ai_pass, "ai4food_spearman": ai, "correlations": corr,
        "correlation_matrix": matrix.rename_axis("variable").reset_index(),
        "correlation_counts": counts.rename_axis("variable").reset_index(),
        "hypotheses": associations.hypotheses(main), "factors": factors,
        "nhanes_factors_by_outcome": features, "model_sensitivity": sensitivity,
        "pca_loadings": loadings.rename_axis("feature").reset_index(), "cluster_profiles": profiles,
        "source_comparison": compare(factors, br, ai),
    }
    for name, table in tables.items():
        table.to_csv(folder / (name+".csv"), index=False, float_format="%.10g")
    write_json(folder / "clustering_metrics.json", clusters)
    write_json(folder / "quality_checks.json", qc)
    figures.render(folder / "figures", main, matrix, counts, corr, factors, clusters, loadings, profiles, scores, labels)
    primary = metrics["sleep_trouble"]
    combined = dict(task="HAB-01", artifact_version="3.0", target="sleep_trouble", **primary,
                    data_sha256=MANIFEST, spec_sha256=digest(ROOT/"spec.md"), outcomes=metrics,
                    primary_population="NHANES 2017–March 2020, selected complete respondents aged 20+",
                    design="Unweighted sample associations; participant bootstrap conditional on fitted model",
                    n_permutations=outcomes.N_PERM, n_bootstrap=outcomes.N_BOOT, permutations_per_bootstrap=6,
                    correlation_bootstrap=400, ai4food_bootstrap=ai4food.N_BOOT_SPEARMAN,
                    secondary_seed=31415, python=platform.python_version(),
                    software={name: version(name) for name in ["numpy","pandas","scipy","scikit-learn","matplotlib",
                                                              "statsmodels","pyreadstat","threadpoolctl","lxml","py7zr"]})
    write_json(folder / "metrics.json", combined)
    write_json(folder / "artifact_sha256.json", {p.relative_to(folder).as_posix(): digest(p)
                                               for p in sorted(folder.rglob("*")) if p.is_file()})


def run(raw=None, output=None, offline=False):
    paths = prepare(raw, offline)
    output = Path(output or ROOT / "out").resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Stage complete calculations before replacing outputs; the manifest is the last publication.
    with TemporaryDirectory(dir=output.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp)
        calculate(stage, paths)
        manifest = stage/"artifact_sha256.json"
        with FileLock(output.parent / ("." + output.name + ".lock")):
            for path in sorted(stage.rglob("*")):
                if path.is_file() and path != manifest:
                    dest = output / path.relative_to(stage)
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    path.replace(dest)
            manifest.replace(output/manifest.name)
    return output
