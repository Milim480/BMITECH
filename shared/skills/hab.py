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
from .consistency import verify_views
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


def release(executor_calls=None):
    with tempfile.NamedTemporaryFile(dir=REPORT.parent, suffix=".html", delete=False) as temp:
        candidate = Path(temp.name)
    try:
        render(WORK/"out", candidate, executor_calls)
        checked = verify(WORK, report=candidate)
        checked.update(verify_views(WORK, candidate))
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
    config = {"model": model, "share": "disabled", "small_model":model, "permission": {"*": "deny"},
              "agent": {role: {"mode": "primary", "prompt": (SKILLS/role/"SKILL.md").read_text(),
                               "permission": {"*": "deny"}, "temperature": 0.1, "steps": 2}}}
    if model.startswith("local/"):
        config["provider"] = {"local":{"npm":"@ai-sdk/openai-compatible",
                              "name":"Local llama.cpp","options":{"baseURL":"http://127.0.0.1:18643/v1"},
                              "models":{"Qwen3-4B":{"name":"Qwen3-4B","limit":{"context":24576,"output":6000}}}}}
    (directory/"opencode.json").write_text(dump(config))
    start = time.monotonic()
    instant = datetime.now(timezone.utc).isoformat()
    env = os.environ.copy()
    if model.startswith("local/"):
        env.pop("BMITECH_API_KEY", None)
        env.pop("OPENCODE_API_KEY", None)
    local_key = ROOT/".env"
    if model.startswith(("opencode/","opencode-go/")) and not env.get("OPENCODE_API_KEY"):
        value = env.get("BMITECH_API_KEY")
        if not value and local_key.is_file():
            value = next((line.partition("=")[2].strip().strip("'\"") for line in local_key.read_text().splitlines()
                          if line.startswith("BMITECH_API_KEY=")), None)
        if value:
            env["OPENCODE_API_KEY"] = value
    result = subprocess.run([binary, "run", "--pure", "--dir", str(directory), "--agent", role,
                             "--model", model, "--title","HAB-01 "+role, "--format", "json"],
                            input=prompt, capture_output=True, text=True, cwd=directory, env=env, timeout=600 if model.startswith("local/") else 75)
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



def verify_citations(review):
    documents = {}
    for row in review["checks"]:
        key = row["file"]
        if key not in documents:
            path = (ROOT/key).resolve()
            path.relative_to(ROOT)
            if path.suffix == ".html":
                content = " ".join(html.parse(str(path)).getroot().itertext())
            else:
                content = path.read_text()
            documents[key] = " ".join(content.split())
        if " ".join(row["quote"].split()) not in documents[key]:
            raise ValueError("Citation absent in source file: "+key)


def run(binary, interactive=False, model=None, checkpoint=None):
    model = model or json.loads(CONFIG.read_text())["model"]
    binary = shutil.which(binary)
    if not binary:
        raise ValueError("OpenCode executable not found")
    checked = verify(WORK)
    sources = excerpts()
    results, usage, prompts, reused = {}, [], {}, []
    timer = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hab-opencode-") as tmp:
        def call(label, role, request):
            directory = Path(tmp)/label
            directory.mkdir()
            prompt = dump(request)
            cache = checkpoint/(label+".json") if checkpoint else None
            signature = hashlib.sha256((model+(SKILLS/role/"SKILL.md").read_text()+prompt).encode()).hexdigest()
            previous = json.loads(cache.read_text()) if cache and cache.exists() else {}
            if previous.get("signature") == signature:
                raw, stats = previous["reply"], previous["stats"]
                reused.append(label)
            else:
                raw, stats = ask(binary, model, role, prompt, directory)
                if cache:
                    save(cache, {"signature":signature,"reply":raw,"stats":stats})
            prompts[label] = prompt
            results[label] = raw
            usage.append(stats)
            return parse_reply(raw)

        briefing = {"task": "HAB-01", "request": "Выпусти отчёт из проверенных агрегатов исследования. "
                    "Помоги исследователю объяснить выбор измерения. Затем передай отчёт независимому checker.",
                    "source": "Задача оператора по поручению исследователя", "available_skills": sorted(ROUTES),
                    "context": [line for line in sources[PREFIX+"spec.md"] if "SLQ050" in line][:2]}
        selection = call("selection", "executor", {**briefing, "reply": "Only JSON with skills (list of skill names) "
                         "for passport, QC, interpretation and HTML, and question (one Socratic question in Russian "
                         "about what the eight DPQ items measure and how this limits interpretation of stress). "
                         "Format: {\"skills\":[\"skill-name\",\"skill-name\"],\"question\":\"…?\"}."})
        chosen = selection["skills"]
        if not isinstance(chosen, list) or not {"data-passport","data-quality","analytical-report"} <= set(chosen) <= ROUTES:
            raise ValueError("Incomplete or unknown executor routing")
        if not isinstance(selection["question"], str) or not selection["question"].strip():
            raise ValueError("Missing Socratic question")
        print("Вопрос executor: "+selection["question"], flush=True)
        wait_start = time.monotonic()
        user_answer = input("Ответ исследователя (Enter — оставить открытым): ").strip() or None if interactive else None
        wait_seconds = round(time.monotonic()-wait_start, 3) if interactive else 0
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
        checked = release(usage.copy())

        sources[PREFIX+"report/report.html"] = [" ".join(" ".join(node.itertext()).split()) for node in
            html.parse(str(REPORT)).xpath("//section/p | //section/h1 | //section/h3 | //*[@class='kpis']/p | //tr")]
        for name in ("executor","checker"):
            key=f".opencode/skills/{name}/SKILL.md"
            sources[key] = (ROOT/key).read_text().splitlines()[5:]
        sources[".opencode/opencode.json"] = [x.strip() for x in CONFIG.read_text().splitlines()
                                              if x.strip().startswith(('"default_agent"', '"share"', '"mode"', '"prompt"'))]
        trace = {"selected_skills":chosen, "dialogue":decision, "executor":decision_result,
                 "python_verification":checked, "report_sha256":digest(REPORT),
                 "manifest_sha256":digest(WORK/"out/artifact_sha256.json"), "executor_calls":usage.copy()}
        sources[PREFIX+"review/skills-run/executor.json"] = [" ".join(s.split()) for s in dump(trace).splitlines()]
        packet = {"task":"HAB-01","report_sha256":digest(REPORT),"manifest_sha256":trace["manifest_sha256"],
                  "sources":sources}
        trace_path = PREFIX+"review/skills-run/executor.json"
        packet["source_sha256"] = {key: (hashlib.sha256(dump(trace).encode()).hexdigest() if key == trace_path
                                          else digest(ROOT/key)) for key in sources}
        for path in (WORK/"notebook.ipynb", RUBRIC, *(SKILLS/name/"SKILL.md" for name in chosen)):
            packet["source_sha256"][str(path.relative_to(ROOT))] = digest(path)
        rubric = json.loads(RUBRIC.read_text())
        template = {"task":"HAB-01","rubric":rubric["rubric"],"reviewer":"checker","blockers":[],
                    "checks":[{"criterion":c,"status":"","file":"","quote":"","missing":""}
                              for group in rubric["groups"].values() for c in group]}
        request = {"evidence":packet,"rubric":rubric,"response_template":template,
                   "reply":"Return ONLY the JSON object. reviewer exactly checker. Use all 14 criterion strings "
                   "verbatim. Every quote must be a literal substring of ONE supplied source line, file its "
                   "exact key. Use a short distinctive substring, exclude adjacent JSON punctuation if possible. "
                   "Only ok/partial/missing. Each non-ok needs a specific gap in missing. For ok missing is ''. "
                   "Assess independently; automated checks, dialogue with a person and a teacher decision differ."}
        review = call("checker","checker",request)
        try:
            validate(review, packet)
        except (ValueError, KeyError, TypeError) as error:
            review = call("checker_revision", "checker", {**request, "previous_response":review,
                          "validation_error":str(error), "instruction":"Correct the cited error and return the full JSON."})
            validate(review, packet)
        measurements = {"model":model,"client":"OpenCode "+subprocess.check_output([binary,"--version"], text=True).strip(),
                        "invocations":len(usage),"reused_checkpoints":reused,"completed_model_steps":sum(len(c["steps"]) for c in usage),
                        "elapsed_seconds":round(time.monotonic()-timer,3),"interactive_wait_seconds":wait_seconds,
                        "model_call_seconds":round(sum(c["seconds"] for c in usage),3),"human_manual_seconds":None,"calls":usage,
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
    parser.add_argument("--model", choices=["opencode/deepseek-v4.1-flash-free", "opencode-go/deepseek-v4.1-flash", "opencode/mimo-v2.6-flash-free", "local/Qwen3-4B"], help="Explicit OpenCode route for this limited run")
    parser.add_argument("--checkpoint", type=Path, help="Reuse completed calls only for identical model, instructions and inputs")
    parser.add_argument("--interactive", action="store_true", help="Pause for the researcher to answer the actual executor question")
    args = parser.parse_args()
    if args.action == "llm":
        result = run(args.opencode, args.interactive, args.model, args.checkpoint)
    elif args.action == "check-review":
        packet = json.loads((ARCHIVE/"evidence.json").read_text())
        if packet["report_sha256"] != digest(REPORT) or packet["manifest_sha256"] != digest(WORK/"out/artifact_sha256.json"):
            raise ValueError("Stale review")
        for key, fingerprint in packet["source_sha256"].items():
            if digest(ROOT/key) != fingerprint:
                raise ValueError("Review input changed: "+key)
        replies = json.loads((ARCHIVE/"replies.json").read_text())
        review = parse_reply(replies.get("checker_revision", replies["checker"]))
        measurements = json.loads((ARCHIVE/"measurements.json").read_text())
        prompts = json.loads((ARCHIVE/"prompts.json").read_text())
        if [hashlib.sha256(p.encode()).hexdigest() for p in prompts.values()] != [
                c["input_sha256"] for c in measurements["calls"]]:
            raise ValueError("Prompt digest mismatch")
        if review != json.loads((WORK/"report.json").read_text()):
            raise ValueError("Stored review differs from model reply")
        validate(review, packet)
        verify_citations(review)
        result = {"status":"ok","checks":len(review["checks"]),**verify(WORK),**verify_views(WORK,REPORT)}
    else:
        result = release() if args.action == "release" else verify(WORK)
    print(dump(result))


if __name__ == "__main__":
    main()
