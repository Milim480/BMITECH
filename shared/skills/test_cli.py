"""Independent two-visit synthetic study. Run with python -m unittest shared.skills.test_cli."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

from .__main__ import research
from .dataset import digest

ROOT = Path(__file__).resolve().parents[2]


class ResearchCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.csv, self.plan = self.dir/"machines.csv", self.dir/"plan.json"
        rng = np.random.default_rng(42)
        sensor = rng.normal(size=120)
        self.data = pd.DataFrame({"machine": [f"{i//2:03}" for i in range(120)], "visit":[1,2]*60,
                                  "vibration": sensor, "heat": rng.normal(size=120),
                                  "wear": 2*sensor + rng.normal(scale=.2, size=120), "fault": (sensor>0).astype(int)})
        self.data.to_csv(self.csv,index=False)
        self.config = {"source":"synthetic machines","observation":"machine visit","key":["machine","visit"],
                       "features":["vibration","heat"],"target":"wear","task":"regression","group":"machine",
                       "columns":{"heat":{"range":[-5,5],"missing_codes":[99],"unit":"°C"}},
                       "hypotheses":[{"feature":"vibration","direction":"positive"}]}
        self.set_plan()

    def set_plan(self):
        self.plan.write_text(json.dumps(self.config))

    def cli(self, *args, good=True):
        res = subprocess.run([sys.executable, "-m","shared.skills", *map(str,args)], cwd=ROOT,
                             capture_output=True,text=True,env={**os.environ,"MPLBACKEND":"Agg"})
        self.assertEqual(res.returncode == 0, good, res.stderr)
        return res.stdout

    def test_grouped_bundle_and_publications(self):
        self.data.loc[:2,"heat"] = [np.nan,99,15]
        self.data.to_csv(self.csv,index=False)
        bundle = self.dir/"bundle.json"
        self.cli("bundle",self.csv,"--plan",self.plan,"-o",bundle)
        result = json.loads(bundle.read_text())
        self.assertEqual(result["passport"]["sha256"],digest(self.csv))
        self.assertEqual(result["quality"]["columns"]["heat"],{"blank":1,"coded_missing":1,"invalid":1,"usable":117})
        m = result["model"]
        self.assertEqual(m["n"],117)
        self.assertEqual(m["group_overlap"],0)
        self.assertLess(m["model"], m["baseline"])
        self.assertEqual(m["block_ci95"],{})
        self.assertEqual(result["hypotheses"][0]["decision"],"insufficient_evidence")
        self.assertEqual(sum(row["n"] for row in result["cluster"]["profiles"]),117)
        self.assertAlmostEqual(sum(result["cluster"]["pca_explained"]),1)
        self.assertEqual(set(result["cluster"]["pca_loadings"]),set(self.config["features"]))
        self.assertTrue(result["ideas"][0]["evidence"])
        for op, suffix in [("figure","png"),("notebook","ipynb"),("html","html")]:
            target=self.dir/("result."+suffix)
            self.cli(op,bundle,"-o",target)
            if op=="figure":
                self.assertTrue(target.read_bytes().startswith(b"\x89PNG"))
            elif op=="notebook":
                book=nbformat.read(target,as_version=4)
                nbformat.validate(book)
                self.assertTrue(all(c.execution_count and c.outputs for c in book.cells if c.cell_type=="code"))
            else:
                self.assertIn(result["passport"]["sha256"],target.read_text())
                self.assertIn(f"{m['model']:.3f}",target.read_text())

    def test_binary_intervals_hypotheses_and_determinism(self):
        self.config.pop("group")
        # Independent synthetic units for this protocol.
        self.config.update(key=["serial"],target="fault",task="binary",blocks={"sensors":["vibration","heat"]})
        self.data["serial"] = range(120)
        self.data["machine"] = self.data["serial"]
        self.data.to_csv(self.csv,index=False)
        self.set_plan()
        result=research("bundle",self.csv,self.plan)
        model=result["model"]
        self.assertEqual(model["baseline"],.5)
        self.assertGreater(model["model"],.95)
        self.assertGreater(model["block_ci95"]["sensors"][0],0)
        self.assertEqual(model,research("model",self.csv,self.plan))
        self.assertEqual(result["hypotheses"][0]["decision"],"criterion_met")
        self.config["hypotheses"][0]["direction"]="negative"
        self.set_plan()
        self.assertEqual(research("hypotheses",self.csv,self.plan)[0]["decision"],"direction_not_met")

    def test_intake_search_and_guardrails(self):
        catalog=self.dir/"catalog.csv"
        catalog.write_text("name,description,url,license,observation\nsensor,cold machines,https://example.org,CC0,visit\n")
        self.assertEqual(json.loads(self.cli("search",catalog,"COLD machines"))[0]["name"],"sensor")
        self.assertEqual(json.loads(self.cli("profile",self.csv))["rows"],120)
        self.assertEqual(json.loads(self.cli("passport",self.csv,"--plan",self.plan))["key"],["machine","visit"])
        original=digest(self.csv)
        self.cli("profile",self.csv,"-o",self.csv,good=False)
        self.assertEqual(digest(self.csv),original)
        pd.concat([self.data,self.data.iloc[:1]]).to_csv(self.csv,index=False)
        self.assertEqual(research("quality",self.csv,self.plan)["repeated_key_rows"],2)
        with self.assertRaisesRegex(ValueError,"keys"):
            research("model",self.csv,self.plan)
        self.config["features"].append("wear")
        self.set_plan()
        with self.assertRaisesRegex(ValueError,"separated"):
            research("bundle",self.csv,self.plan)


class ReviewEvidence(unittest.TestCase):
    def test_referenced_answer_survives_restart_without_a_second_human_reply(self):
        from unittest.mock import patch
        from .hab import clarify

        def follow_up(label, role, request):
            self.assertEqual(request["conversation"][0]["researcher_answer"], "Compare machine wear.")
            return {"question": "Which measurement?"}

        with tempfile.TemporaryDirectory() as tmp:
            args = (follow_up, {"task":"synthetic machine study"}, "What matters?", True, Path(tmp))
            with patch("builtins.input", return_value="/covered 1"):
                turns, wait = clarify(*args, first_answer="Compare machine wear.")
            with patch("builtins.input", side_effect=AssertionError("unexpected second prompt")):
                self.assertEqual(clarify(*args), (turns, wait))
        self.assertIsNone(wait)
        self.assertEqual(turns[1], {"question":"Which measurement?", "researcher_answer":None,
                                    "operator_reference_to_turn":1})

    def test_numbered_citation_resolves_the_excerpt_selected_by_the_checker(self):
        from .hab import indexed_sources, resolve_review

        packet = {"sources": {"quality.csv": ["unit,count", "visit,12"],
                              "report.html": ["Рассмотрено 12 визитов."]}}
        evidence = indexed_sources(packet)
        chosen = next(key for key, row in evidence.items() if row["file"] == "report.html")
        judgement = {"criterion": "единица наблюдения", "status": "partial",
                     "citation": int(chosen), "missing": "Число участников отсутствует"}
        review = resolve_review({"checks": [judgement]}, packet)
        self.assertEqual(review["checks"][0], {"criterion": judgement["criterion"], "status": "partial",
                         "missing": judgement["missing"], "file": "report.html", "quote": "Рассмотрено 12 визитов."})
        with self.assertRaisesRegex(ValueError, "citation"):
            resolve_review({"checks": [{**judgement, "citation": 99}]}, packet)

    def test_rubric_requires_literal_evidence_and_a_gap_for_partial(self):
        from .hab import RUBRIC, validate

        rubric = json.loads(RUBRIC.read_text())
        packet = {"sources": {"document.md": ["Число измерений доступно в таблице."]}}
        review = {"task": "HAB-01", "rubric": rubric["rubric"], "reviewer": "checker", "blockers": [],
                  "checks": [{"criterion": criterion, "status": "partial", "missing": "Отсутствует кодбук",
                              "file": "document.md", "quote": "Число измерений"} for group in rubric["groups"].values()
                             for criterion in group]}
        validate(review, packet)
        first = review["checks"][0]
        first["quote"] = "Цитата другого документа"
        with self.assertRaisesRegex(ValueError, "Unverified quote"):
            validate(review, packet)
        first.update(quote="Число измерений", status="ok")
        with self.assertRaisesRegex(ValueError, "explanation"):
            validate(review, packet)
        first.update(missing="", status="excellent")
        with self.assertRaisesRegex(ValueError, "row"):
            validate(review, packet)
        review["checks"].pop()
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate(review, packet)
