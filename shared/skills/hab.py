"""Release and independently review the frozen HAB aggregate bundle."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from lxml import html

from . import analysis  # installs the same HAB src import root as the analytical CLI
from .__main__ import write
from .dataset import digest
from scripts.build_report import WORK, render
from tools.verify_artifacts import verify

ROOT = WORK.parents[1]
SKILLS = ROOT/".opencode/skills"
CONFIG = ROOT/".opencode/opencode.json"
RUBRIC = ROOT/"shared/rubric/practice-v1.json"
REPORT = WORK/"report/report.html"
ARCHIVE = WORK/"review/skills-run"
PREFIX = "works/w1-hab/"
ROUTES = {"data-passport", "data-quality", "statistical-analysis", "predictive-modeling",
          "research-ideas", "analytical-report", "analysis-visualization", "cluster-analysis"}


def dump(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def save(path, obj):
    write(path, dump(obj).encode())


def release():
    with tempfile.NamedTemporaryFile(dir=REPORT.parent, suffix=".html", delete=False) as temp:
        candidate = Path(temp.name)
    try:
        render(WORK/"out", candidate)
        checked = verify(WORK, report=candidate)
        os.chmod(candidate, 0o644)
        os.replace(candidate, REPORT)
        return checked
    finally:
        candidate.unlink(missing_ok=True)


def excerpts():
    files = {}
    def add(name, lines):
        files[name] = [" ".join(x.split()) for x in lines if x.strip()]
    def read(name):
        return (WORK/name).read_text().splitlines()
    add(PREFIX+"spec.md", read("spec.md"))
    passport = read("data/PASSPORT.md")
    add(PREFIX+"data/PASSPORT.md", [x for x in passport if x.startswith("##") or
        any(k in x for k in ("P_DPQ]", "P_PAQ]", "P_SLQ]", "Лицензи", "SEQN"))][:18])
    for name, count in (("metrics.json", 24), ("quality_checks.json", 14), ("factors.csv", 5),
                        ("selection_flow.csv", 15), ("correlations.csv", 3), ("hypotheses.csv", 3)):
        add(PREFIX+"out/"+name, read("out/"+name)[:count])
    add(PREFIX+"out/source_comparison.csv", [x for x in read("out/source_comparison.csv")
                                             if ",stress," in x or x.startswith("source,")])
    return files


def parse_reply(raw):
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(raw)


def ask(binary, model, role, prompt, directory):
    # A separate OpenCode project and session per call. Only the supplied packet reaches the model.
    config = {"model": model, "share": "disabled", "permission": {"*": "deny"},
              "agent": {role: {"mode": "primary", "prompt": (SKILLS/role/"SKILL.md").read_text(),
                               "permission": {"*": "deny"}, "steps": 1}}}
    (directory/"opencode.json").write_text(dump(config))
    start = time.monotonic()
    instant = datetime.now(timezone.utc).isoformat()
    result = subprocess.run([binary, "run", "--pure", "--dir", str(directory), "--agent", role,
                             "--model", model, "--format", "json"],
                            input=prompt, capture_output=True, text=True, cwd=directory, timeout=150)
    events = []
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            events.append(json.loads(line))
    finish = [e["part"] for e in events if e["type"] == "step_finish"]
    reply = "\n".join(e["part"]["text"] for e in events if e["type"] == "text")
    record = {"role": role, "model": model, "started_utc": instant,
              "seconds": round(time.monotonic()-start, 3), "session": next((e.get("sessionID") for e in events), None),
              "steps": [{"tokens": f.get("tokens"), "cost": f.get("cost"), "reason": f.get("reason")} for f in finish],
              "input_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if result.returncode or not reply or any(e["type"] == "error" for e in events):
        raise RuntimeError(f"OpenCode did not complete {role} (exit {result.returncode}, finished steps {len(finish)})")
    return reply, record


def validate(review, packet):
    rubric = json.loads(RUBRIC.read_text())
    criteria = [c for group in rubric["groups"].values() for c in group]
    if (set(review) != {"task","rubric","reviewer","checks","blockers"} or review["task"] != "HAB-01"
            or review["rubric"] != rubric["rubric"] or review["reviewer"] != "checker"
            or not isinstance(review["blockers"], list) or not all(isinstance(x, str) for x in review["blockers"])):
        raise ValueError("Invalid checker envelope")
    checks = review["checks"]
    if sorted(row["criterion"] for row in checks) != sorted(criteria):
        raise ValueError("Expected each rubric criterion exactly once")
    for r in checks:
        if set(r) != {"criterion","status","file","quote","missing"} or r["status"] not in rubric["statuses"]:
            raise ValueError("Invalid checker row")
        quote = " ".join(r["quote"].split())
        if len(quote) < 5 or not any(quote in text for text in packet["sources"].get(r["file"], [])):
            raise ValueError("Unverified quote for "+r["criterion"])
        if bool(r["missing"].strip()) != (r["status"] != "ok"):
            raise ValueError("Invalid explanation for "+r["criterion"])


def run(binary, user_answer=None):
    model = json.loads(CONFIG.read_text())["model"]
    binary = shutil.which(binary)
    if not binary:
        raise ValueError("OpenCode executable not found")
    checked = verify(WORK)
    sources = excerpts()
    results, usage, prompts = {}, [], {}
    timer = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hab-opencode-") as tmp:
        def call(label, role, request):
            directory = Path(tmp)/label
            directory.mkdir()
            prompt = dump(request)
            raw, stats = ask(binary, model, role, prompt, directory)
            prompts[label] = prompt
            results[label] = raw
            usage.append(stats)
            return parse_reply(raw)

        briefing = {"task": "HAB-01", "request": "Выпусти отчёт из проверенных агрегатов исследования. "
                    "Помоги исследователю объяснить выбор измерения. Затем передай отчёт независимому checker.",
                    "source": "Задача оператора по поручению исследователя", "available_skills": sorted(ROUTES),
                    "context": [line for line in sources[PREFIX+"spec.md"] if "SLQ050" in line][:2]}
        selection = call("selection", "executor", {**briefing, "reply": "Only JSON with skills (list of skill names) "
                         "for passport, QC, interpretation and HTML, and question (one Socratic question in Russian)."})
        chosen = selection["skills"]
        if not isinstance(chosen, list) or not {"data-passport","data-quality","analytical-report"} <= set(chosen) <= ROUTES:
            raise ValueError("Incomplete or unknown executor routing")
        if not isinstance(selection["question"], str) or not selection["question"].strip():
            raise ValueError("Missing Socratic question")
        print("Вопрос executor: "+selection["question"], flush=True)
        decision = {"question": selection["question"], "researcher_answer": user_answer,
                    "basis": "Протокол исследования, согласованный до выпуска отчёта"}
        instructions = {k:(SKILLS/k/"SKILL.md").read_text() for k in chosen}
        decision_result = call("release", "executor", {"selected_skills":instructions, "dialogue":decision,
            "verified":checked, "sources":sources, "reply":"Only JSON with action=render_verified_report, "
            "passport_check, quality_check and interpretation (in Russian, concrete values and source limitations). "
            "If no human answer, keep the question open and use the recorded protocol."})
        if decision_result.get("action") != "render_verified_report" or not all(
                isinstance(decision_result.get(k), str) and decision_result[k].strip()
                for k in ("passport_check","quality_check","interpretation")):
            raise ValueError("No verified release action")
        checked = release()

        sources[PREFIX+"report/report.html"] = [" ".join(node.text_content().split()) for node in
            html.parse(str(REPORT)).xpath("//section/p | //section/h1 | //section/h3 | //*[@class='kpis']/p | //tr")]
        for name in ("executor","checker"):
            key=f".opencode/skills/{name}/SKILL.md"
            sources[key] = (ROOT/key).read_text().splitlines()[5:]
        sources[".opencode/opencode.json"] = [x.strip() for x in CONFIG.read_text().splitlines()]
        trace = {"selected_skills":chosen, "dialogue":decision, "executor":decision_result,
                 "python_verification":checked, "report_sha256":digest(REPORT),
                 "manifest_sha256":digest(WORK/"out/artifact_sha256.json"), "executor_calls":usage.copy()}
        sources[PREFIX+"review/skills-run/executor.json"] = [" ".join(s.split()) for s in dump(trace).splitlines()]
        packet = {"task":"HAB-01","report_sha256":digest(REPORT),"manifest_sha256":trace["manifest_sha256"],
                  "sources":sources}
        request = {"evidence":packet,"rubric":json.loads(RUBRIC.read_text()),
                   "reply":"Return ONLY the JSON object. reviewer exactly checker. Use all 14 criterion strings "
                   "verbatim. Every quote must be a literal substring of ONE supplied source line, file its "
                   "exact key. Use a short distinctive substring, exclude adjacent JSON punctuation if possible. "
                   "Only ok/partial/missing. Each non-ok needs a specific gap in missing. For ok missing is ''. "
                   "Assess independently; automated checks, dialogue with a person and a teacher decision differ."}
        review = call("checker","checker",request)
        validate(review, packet)
        measurements = {"model":model,"client":"OpenCode "+subprocess.check_output([binary,"--version"], text=True).strip(),
                        "invocations":len(usage),"completed_model_steps":sum(len(c["steps"]) for c in usage),
                        "elapsed_seconds":round(time.monotonic()-timer,3),"human_manual_seconds":None,"calls":usage,
                        "report_sha256":digest(REPORT), "scope":"Выпуск и проверка на готовых агрегатах"}
        for name, data in (("executor",trace),("evidence",packet),("replies",results),
                           ("prompts",prompts),("measurements",measurements)):
            save(ARCHIVE/(name+".json"),data)
        save(WORK/"report.json", review)
        return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify","release","llm","check-review"])
    parser.add_argument("--opencode", default="opencode")
    parser.add_argument("--answer-file", type=Path, help="Researcher's actual answer to the recorded methodological question")
    args = parser.parse_args()
    if args.action == "llm":
        result = run(args.opencode, args.answer_file.read_text().strip() if args.answer_file else None)
    elif args.action == "check-review":
        packet = json.loads((ARCHIVE/"evidence.json").read_text())
        if packet["report_sha256"] != digest(REPORT) or packet["manifest_sha256"] != digest(WORK/"out/artifact_sha256.json"):
            raise ValueError("Stale review")
        review = parse_reply(json.loads((ARCHIVE/"replies.json").read_text())["checker"])
        if review != json.loads((WORK/"report.json").read_text()):
            raise ValueError("Stored review differs from model reply")
        validate(review, packet)
        result = {"status":"ok","checks":len(review["checks"]),**verify(WORK)}
    else:
        result = release() if args.action == "release" else verify(WORK)
    print(dump(result))


if __name__ == "__main__":
    main()
