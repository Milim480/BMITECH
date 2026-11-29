"""Verify integrated outputs, their numerical contracts and their provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
from lxml import html

BLOCKS = {"diet", "activity", "stress", "sleep"}
BINARY = {"sleep_trouble", "obesity", "raised_bp", "pulse80"}
CONTINUOUS = {"bmi", "dbp", "sbp", "pulse"}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(project, out=None, report=None, notebook=None):
    project = Path(project).resolve()
    out = Path(out or project/"out")
    report = Path(report or project/"report/report.html")
    notebook = Path(notebook or project/"notebook.ipynb")
    manifest = json.loads((out/"artifact_sha256.json").read_text())
    for name, fingerprint in manifest.items():
        check(sha(out/name) == fingerprint, f"SHA-256: {name}")
    m = json.loads((out/"metrics.json").read_text())
    check(m["data_sha256"] == json.loads((project/"data/input_sha256.json").read_text()), "input SHA")
    check(sha(project/"spec.md") == m["spec_sha256"], "protocol SHA")
    read = lambda name: pd.read_csv(out/(name+".csv"))
    factors = read("factors")
    check(set(m["outcomes"]) == BINARY | CONTINUOUS and len(factors) == 32, "outcome/block coverage")
    check((factors.ci_low <= factors.ci_high).all() and np.isfinite(factors.importance).all(), "intervals")
    for outcome, row in m["outcomes"].items():
        g = factors[factors.outcome.eq(outcome)].sort_values("importance", ascending=False)
        check(len(g) == 4 and set(g.block) == BLOCKS, outcome+" blocks")
        check((g.n == row["n"]).all() and (g.n_test == row["n_test"]).all(), outcome+" sample")
        check(row["n_train"] + row["n_test"] == row["n"], outcome+" split")
        key = row["metric"]
        vals = row["cv_"+key+"_folds"]
        check(len(vals) == 5 and np.isclose(np.mean(vals), row["cv_"+key+"_mean"])
              and np.isclose(np.std(vals, ddof=1), row["cv_"+key+"_std"]), outcome+" CV")
        check(row["leader_contrast"]["first"] == g.block.iloc[0] and np.isclose(
              row["leader_contrast"]["gap"], g.importance.iloc[0]-g.importance.iloc[1]), outcome+" leader")
        if outcome in BINARY:
            check(key == "auc" and row["baseline_auc"] == .5 and 0 <= row["model_auc"] <= 1, outcome+" AUC")
        else:
            check(key == "rmse" and row["model_rmse"] >= row["model_mae"] >= 0, outcome+" RMSE")
    for key, val in m["outcomes"][m["target"]].items():
        check(m[key] == val, "primary metric: "+key)
    corr = read("correlations")
    matrix = read("correlation_matrix").set_index("variable")
    counts = read("correlation_counts").set_index("variable")
    check(matrix.index.tolist() == matrix.columns.tolist() and np.allclose(matrix, matrix.T), "matrix symmetry")
    check(len(corr) == 65 and corr[["outcome","feature"]].duplicated().sum() == 0, "pair coverage")
    for r in corr.itertuples():
        check(np.isclose(matrix.loc[r.feature, r.outcome], r.rho) and counts.loc[r.feature, r.outcome] == r.n,
              f"correlation pair {r.feature} / {r.outcome}")
    check((corr.q_bh.between(0,1) & corr.ci_low.le(corr.ci_high)).all(), "correlation CI/FDR")
    for _, g in corr.groupby("outcome"):
        check(np.array_equal(g.rank_abs, g.abs_rho.rank(ascending=False, method="min")), "rank")
    h = read("hypotheses")
    check(set(h.hypothesis) == {"H1","H2","H3","H4"} and h.p_holm.ge(h.p-1e-14).all(), "hypotheses")
    c = json.loads((out/"clustering_metrics.json").read_text())
    check([r["k"] for r in c["candidates"]] == list(range(2,7)) and
          c["selected_k"] == max(c["candidates"], key=lambda r:r["silhouette"])["k"], "cluster selection")
    check(set(c["features"]).isdisjoint(BINARY | CONTINUOUS) and np.isclose(sum(c["pca_explained"]),1), "cluster inputs/PCA")
    prof = read("cluster_profiles").query("cluster != 'all'").groupby("cluster").cluster_size.first()
    check(len(prof) == c["selected_k"] and prof.sum() == c["n"], "cluster sizes")
    compare = read("source_comparison")
    check(len(compare) == 12 and not compare.duplicated(["source","block"]).any(), "source comparison")
    check(len(read("ai4food_spearman")) == 30 and len(read("brfss_associations")) == 11, "secondary sources")
    book = json.loads(notebook.read_text())
    code = [c for c in book["cells"] if c["cell_type"] == "code"]
    check([c.get("execution_count") for c in code] == list(range(1,len(code)+1)), "notebook execution order")
    check(all(len("".join(c["source"]).splitlines()) <= (120 if c["cell_type"] == "code" else 60)
              for c in book["cells"]), "notebook cell length")
    check(not any(o.get("output_type") == "error" for cell in code for o in cell["outputs"]), "notebook error")
    source = "\n".join("".join(c["source"]) for c in book["cells"])
    anchors = re.findall(r'<a id="([^"]+)"></a>', source)
    check(len(set(anchors)) == 12 and all(f"](#{key})" in source for key in anchors), "notebook navigation")
    doc = html.parse(str(report))
    published = doc.xpath('//*[@data-metric="model_auc"]/text()')
    check(len(published)==1 and published[0] == f"{m['model_auc']:.3f}".replace(".",","), "HTML AUC")
    for url in doc.xpath("//@href | //@src"):
        if not url.startswith(("#","http:","https:","data:")):
            check((report.parent/url).is_file(), "broken report link: "+url)
    check("Традиционный способ" in doc.getroot().text_content(), "HTML traditional approach")
    repo = subprocess.run(["git","-C",str(project),"rev-parse","--show-toplevel"],capture_output=True,text=True)
    if repo.returncode == 0:
        tracked = subprocess.check_output(["git","-C",str(project),"ls-files","--","data/raw","data/interim",
                                           "data/processed",".hab-cache",".venv"],text=True)
        check(not tracked.strip(), "raw or cache tracked in Git")
    return {"aggregate_files_verified": len(manifest), "input_hashes": len(m["data_sha256"]),
            "outcomes": len(m["outcomes"]), "blocks_by_outcome": len(factors), "correlation_pairs": len(corr),
            "clusters": c["selected_k"], "executed_code_cells": len(code), "status": "ok"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--notebook", type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
