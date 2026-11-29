"""Compare the published cells in both audience views and the executed notebook to frozen tables."""
import csv
import json
import math

from lxml import html

from scripts.build_report import BLOCK_NAMES, NAMES, ci, number


def tables(document):
    for table in document.xpath("//table"):
        rows = [[cell.text_content().strip() for cell in row.xpath("./td|./th")] for row in table.xpath(".//tr")]
        if rows:
            yield rows[0], rows[1:]


def verify_views(project, report):
    out = project/"out"
    metrics = json.loads((out/"metrics.json").read_text())
    page = html.parse(str(report))
    rendered = {headers[0]: rows for headers, rows in tables(page)}
    def read_rows(file):
        with (out/file).open(newline="") as stream:
            return list(csv.DictReader(stream))
    for key, values in metrics["outcomes"].items():
        metric = values["metric"]
        row = [NAMES[key][0], str(values["n_test"]), metric.upper(), *(
               number(values[k]) for k in ("baseline_"+metric,"control_"+metric,"model_"+metric,"cv_"+metric+"_mean"))]
        if row not in rendered.get("Исход", []):
            raise ValueError("HTML model values: "+key)
    factors = read_rows("factors.csv")
    main = [r for r in factors if r["outcome"] == metrics["target"]]
    overview = page.xpath('//*[@id="defense"]//img[starts-with(@src,"data:image/png")]')
    if overview:
        by_outcome = {row[0]: row[2:] for row in rendered.get("Показатель здоровья", [])}
        block_order = ["diet", "sleep", "stress", "activity"]
        if len(by_outcome) != len(metrics["outcomes"]):
            raise ValueError("Missing outcomes in defense overview")
        for r in factors:
            value = number(r["importance"]) + " " + ci(r["ci_low"], r["ci_high"])
            if by_outcome[NAMES[r["outcome"]][0]][block_order.index(r["block"])] != value:
                raise ValueError("Incorrect defense interval: " + r["outcome"] + "/" + r["block"])
    for r in main:
        row=[BLOCK_NAMES[r["block"]],number(r["importance"]),ci(r["ci_low"],r["ci_high"]),r["direction"]]
        if row not in rendered.get("Блок", []):
            raise ValueError("HTML block values: "+r["block"])
    for r in read_rows("source_comparison.csv"):
        if r["block"]=="stress" and [r["source"],r["variables"],r["comparison_outcome"],r["method"],
                number(r["estimate"]),ci(r["ci_low"],r["ci_high"]),r["unit"],r["n"]] not in rendered.get("Источник", []):
            raise ValueError("HTML source comparison: "+r["source"])
    hero = " ".join(page.xpath('//*[@id="defense"]')[0].text_content().split())
    leader = max(main, key=lambda row:float(row["importance"]))
    for value in (str(metrics["n_test"]), number(metrics["model_auc"]), number(leader["importance"]),
                  ci(leader["ci_low"],leader["ci_high"]),"BRFSS","AI4FoodDB"):
        if value not in hero:
            raise ValueError("Missing short-view evidence: "+value)
    book = json.loads((project/"notebook.ipynb").read_text())
    found = set()
    for cell in book["cells"]:
        for output in cell.get("outputs", []):
            markup = "".join(output.get("data", {}).get("text/html", []))
            if not markup:
                continue
            for headers, rows in tables(html.fromstring(markup)):
                if "model_auc" not in headers or "model_rmse" not in headers:
                    continue
                for row in rows:
                    values = dict(zip(headers,row))
                    target = row[0]
                    truth = metrics["outcomes"][target]
                    score = "model_"+truth["metric"]
                    if int(values["n"])!=truth["n"] or int(values["n_test"])!=truth["n_test"] or not math.isclose(
                            float(values[score]), truth[score], rel_tol=0, abs_tol=0.000001):
                        raise ValueError("Notebook result: "+target)
                    found.add(target)
    if found != set(metrics["outcomes"]):
        raise ValueError("Missing notebook result rows")
    return {"html_outcomes":len(found),"notebook_outcomes":len(found),"html_primary_blocks":len(main),
            "html_source_comparisons":len(rendered["Источник"])}
