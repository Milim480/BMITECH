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


def render_checked(candidate, executor_calls=None, focus=None, scripted_seconds=None):
    render(WORK/"out", candidate, executor_calls, focus, scripted_seconds)
    checked = verify(WORK, report=candidate)
    checked.update(verify_views(WORK, candidate))
    return checked


def release(executor_calls=None, focus=None):
    with tempfile.NamedTemporaryFile(dir=REPORT.parent, suffix=".html", delete=False) as temp:
        candidate = Path(temp.name)
    try:
        checked = render_checked(candidate, executor_calls, focus)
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
    for name, count in (("metrics.json", 24), ("quality_checks.json", 14), ("factors.csv", 33), ("descriptives.csv", 3),
                        ("selection_flow.csv", 15), ("correlations.csv", 3), ("hypotheses.csv", 3)):
        add(PREFIX+"out/"+name, read("out/"+name)[:count])
    add(PREFIX+"out/source_comparison.csv", [x for x in read("out/source_comparison.csv")
                                             if ",stress," in x or x.startswith("source,")])
    add(PREFIX+"out/artifact_sha256.json", [x for x in read("out/artifact_sha256.json") if "figures/" in x])
    return files


def parse_reply(raw):
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(raw)


def ask(binary, model, role, prompt, directory, native_skill=None):
    """Run one role in directory and return its text and measured OpenCode receipt.

    Writes a project config and optionally installs native_skill there. Tool
    completions and step_finish usage are distinct evidence: a selected skill
    name in the reply does not prove that OpenCode loaded it. RuntimeError
    signals an unsuccessful call; subprocess timeouts propagate to the caller.
    """
    config = {"model": model, "share": "disabled", "small_model":model, "permission": {"*": "deny"},
              "agent": {role: {"mode": "primary", "prompt": (SKILLS/role/"SKILL.md").read_text(),
                               "permission": {"*": "deny"}, "temperature": 0.1, "steps": 2}}}
    if model.startswith("local/"):
        config["enabled_providers"] = ["local"]
        config["provider"] = {"local":{"npm":"@ai-sdk/openai-compatible",
                              "name":"Local llama.cpp","options":{"baseURL":"http://127.0.0.1:18643/v1"},
                              "models":{"Qwen3-4B":{"name":"Qwen3-4B","limit":{"context":24576,"output":6000}}}}}
    if native_skill:
        skill_dir = directory/".opencode/skills"/native_skill
        skill_dir.mkdir(parents=True)
        shutil.copyfile(SKILLS/native_skill/"SKILL.md", skill_dir/"SKILL.md")
        config["agent"][role]["permission"]["skill"] = {"*": "deny", native_skill: "allow"}
        config["agent"][role]["steps"] = 2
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
    reply = next((e["part"]["text"] for e in reversed(events) if e["type"] == "text"), "")
    loaded = [e["part"]["state"]["input"].get("name") for e in events if e["type"] == "tool_use"
              and e["part"].get("tool") == "skill" and e["part"]["state"]["status"] == "completed"]
    record = {"role": role, "model": model, "started_utc": instant,
              "seconds": round(time.monotonic()-start, 3), "session": next((e.get("sessionID") for e in events), None),
              "steps": [{"tokens": f.get("tokens"), "cost": f.get("cost"), "reason": f.get("reason")} for f in finish],
              "native_skill_loads": loaded, "input_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if result.returncode or (not reply and native_skill not in loaded) or any(e["type"] == "error" for e in events):
        raise RuntimeError(f"OpenCode did not complete {role} (exit {result.returncode}, finished steps {len(finish)})")
    record["reply_sha256"] = hashlib.sha256(reply.encode()).hexdigest()
    return reply, record


def validate(review, packet):
    """Require one status per rubric criterion and literal evidence in the supplied packet.

    Raises ValueError for inconsistent checks or missing evidence. Verification
    against the actual staged files is performed separately by verify_citations.
    """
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


def indexed_sources(packet):
    # Number only citable excerpts. The checker chooses its own evidence and judgements.
    numbered = {}
    for path, lines in packet["sources"].items():
        for line in lines:
            if len(line.strip()) >= 5:
                numbered[str(len(numbered) + 1)] = {"file": path, "quote": line}
    return numbered


def review_material(packet):
    """Route literal excerpts to rubric topics so the local checker fits its context."""
    sources = indexed_sources(packet)
    def select(*references):
        rows = {}
        for suffix, phrase in references:
            for key, row in sources.items():
                if row["file"].endswith(suffix) and phrase in row["quote"]:
                    rows[key] = row
                    break
        return rows

    report = "report/report.html"
    trace = "skills-run/executor.json"
    spec = "spec.md"
    config = "opencode.json"
    return {
        "паспорт и очистка": select(("data/PASSPORT.md","SEQN"), ("selection_flow.csv","complete_predictors,"),
                                   ("quality_checks.json","energy_outside_primary")),
        "статистики и графики": select(("descriptives.csv","group,variable"), ("descriptives.csv","all,energy"),
                                     ("artifact_sha256.json","figures/distributions.png")),
        "четыре блока и исходы": select((report,"Показатель здоровья Мера"), (spec,"Питание представлено"),
                                      (report,"ИМТ рост RMSE"), (report,"Пульс рост RMSE")),
        "самостоятельный анализ трёх источников": select(*( ("source_comparison.csv", s) for s in
                                                         ("NHANES + FPED,stress","BRFSS 2024,stress","AI4FoodDB,stress"))),
        "baseline, seed и fit на train": select((report,"Стандартизация внутри Pipeline"),(spec,"20% test"),
                                               ("metrics.json",'"baseline_auc"')),
        "важность, направление и устойчивость": select((report,"Mixed означает"), (report,"Для сообщения врачу"),
                                                     (report,"Пульс Активность"), ("factors.csv","sleep_trouble,stress")),
        "ограничения и причинность": select((report,"Поперечный дизайн"), (report,"страты и PSU"), (spec,"Шаги")),
        "две подачи и согласованность чисел": select((report,"ROC AUC на тесте"),(report," AUC 0,500"),
                                                  ("metrics.json",'"model_auc"'),(trace,'"notebook_outcomes"')),
        "сопоставление источников в обеих подачах": select((report,"В BRFSS дни"),(report,"В BRFSS анализируются"),
                                                       (report,"AI4FoodDB stress")),
        "традиционный способ, время и токены": select((report,"Ручное время"),(report,"Сборка HTML с выбранным"),
                                                 (report,"Число сессий executor"),(report,"Завершённых загрузок")),
        "структура и конфигурация": select((config,"default_agent"),(config,"executor/SKILL.md"),(config,"checker/SKILL.md")),
        "executor": select((trace,'"action"'),(trace,'"focus"'),(report,"Завершённых загрузок"),(report,"Свободная интерпретация")),
        "checker": select(("checker/SKILL.md","Для каждого"),("checker/SKILL.md","Сверь единицы"),(config,"checker/SKILL.md")),
        "решения после консультации": select((trace,'"researcher_answer": "'),(trace,'"operator_reference_to_turn"'),
                                          (trace,'"focus"'),(report,"Как меняется ведущий блок"),(spec,"консультации")),
    }


def check_routing(review, material):
    for row in review["checks"]:
        if {"file": row["file"], "quote": row["quote"]} not in material[row["criterion"]].values():
            raise ValueError("Choose a citation from the material for: " + row["criterion"])


def resolve_review(reply, packet):
    if not any("citation" in row for row in reply["checks"]):
        return reply
    evidence = indexed_sources(packet)
    checks = []
    for row in reply["checks"]:
        if set(row) != {"criterion", "status", "citation", "missing"} or str(row["citation"]) not in evidence:
            raise ValueError("Unknown citation or invalid checker fields")
        checks.append({"criterion": row["criterion"], "status": row["status"],
                       **evidence[str(row["citation"])], "missing": row["missing"]})
    return {**reply, "checks": checks}


def verify_citations(review, pending=None):
    documents = {}
    for row in review["checks"]:
        key = row["file"]
        if key not in documents:
            path = (ROOT/key).resolve()
            path.relative_to(ROOT)
            path = (pending or {}).get(key, path)
            if path.suffix == ".html":
                content = " ".join(html.parse(str(path)).getroot().itertext())
            else:
                content = path.read_text()
            documents[key] = " ".join(content.split())
        if " ".join(row["quote"].split()) not in documents[key]:
            raise ValueError("Citation absent in source file: "+key)


def clarify(call, briefing, question, interactive, checkpoint=None, first_answer=None):
    turns = []
    wait_seconds = 0
    while question:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Invalid executor question")
        print("Вопрос executor: "+question, flush=True)
        turn = {"question": question, "researcher_answer": None}
        turns.append(turn)
        if not interactive and not (len(turns) == 1 and first_answer):
            break
        key = hashlib.sha256(dump([briefing, turns]).encode()).hexdigest()
        path = checkpoint/("answer-"+key+".json") if checkpoint else None
        if len(turns) == 1 and first_answer is not None:
            answer = {"text": first_answer, "seconds": None}
            if path:
                save(path, answer)
        elif path and path.is_file():
            answer = json.loads(path.read_text())
        else:
            start = time.monotonic()
            hint = " или /covered N — ссылка оператора на предыдущий ответ" if len(turns) > 1 else ""
            value = input(f"Ответ исследователя (Enter — оставить открытым{hint}): ").strip()
            if len(turns) > 1 and value.startswith("/covered "):
                earlier = int(value.removeprefix("/covered "))
                if not 1 <= earlier < len(turns) or not turns[earlier-1]["researcher_answer"]:
                    raise ValueError("Expected the number of an earlier researcher answer")
                answer = {"answered_in_turn": earlier, "seconds": None}
            else:
                answer = {"text": value, "seconds": round(time.monotonic()-start, 3)}
            if value and path:
                save(path, answer)
        wait_seconds = None if wait_seconds is None or answer["seconds"] is None else wait_seconds + answer["seconds"]
        if "answered_in_turn" in answer:
            turn["operator_reference_to_turn"] = answer["answered_in_turn"]
            break
        if not answer["text"]:
            break
        turn["researcher_answer"] = answer["text"]
        response = call(f"clarify_{len(turns)}", "executor", {
            "context": briefing, "conversation": turns,
            "reply": 'Верни только JSON {"question": null}, если можно подготовить отчёт. '
                     'При существенной неоднозначности верни в question один короткий новый вопрос '
                     'о последнем ответе. Учитывай все предыдущие ответы. Решения о методах принимаешь ты.'})
        question = response["question"]
        if question is not None and (not isinstance(question, str) or not question.strip()
                or question in [t["question"] for t in turns]):
            raise ValueError("Expected a new clarification or null")
    return turns, round(wait_seconds, 3) if wait_seconds is not None else None


def run(binary, interactive=False, model=None, checkpoint=None, first_answer=None):
    """Run executor dialogue and independent checker, then publish the verified release.

    A matching optional checkpoint supplies the original reply and usage. The
    checker receives excerpts tied to the staged HTML and manifest hashes.
    On success, writes the HTML, review JSON and run records and returns measurements.
    """
    model = model or json.loads(CONFIG.read_text())["model"]
    binary = shutil.which(binary)
    if not binary:
        raise ValueError("OpenCode executable not found")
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
                raw, stats = ask(binary, model, role, prompt, directory,
                                 native_skill="analytical-report" if label == "release" else None)
                if cache:
                    save(cache, {"signature":signature,"reply":raw,"stats":stats})
            prompts[label] = prompt
            results[label] = raw
            usage.append(stats)
            if label == "release" and not raw and "analytical-report" in stats.get("native_skill_loads", []):
                return None
            return parse_reply(raw)

        briefing = {"task": "HAB-01",
                    "research_question": "Насколько сильно питание, сон, стресс и физическая активность связаны "
                    "с показателями здоровья и какой из факторов демонстрирует наиболее выраженную связь?",
                    "sources": "NHANES с FPED; отдельно BRFSS и AI4FoodDB",
                    "deliverable": "HTML для защиты учебной практики и инженерной проверки по готовым агрегатам.",
                    "context": [line for line in sources[PREFIX+"spec.md"] if "SLQ050" in line],
                    "available_skills": sorted(ROUTES)}
        selection = call("selection", "executor", {**briefing,
            "reply": 'Верни только JSON {"skills":["..."],"question":"...?"}. Выбери Skills для паспорта, '
                     'контроля качества, интерпретации и выпуска HTML. Уточни у человека одним коротким '
                     'вопросом, какой результат или сравнение из доступных ему важно показать на защите. '
                     'Цель, источники и формат уже известны. Формулируй вопрос о предпочтении простым русским языком.'})
        chosen = selection["skills"]
        if not isinstance(chosen, list) or not {"data-passport","data-quality","analytical-report"} <= set(chosen) <= ROUTES:
            raise ValueError("Incomplete or unknown executor routing")
        if not isinstance(selection["question"], str) or not selection["question"].strip():
            raise ValueError("Missing Socratic question")
        dialogue, wait_seconds = clarify(call, briefing, selection["question"], interactive, checkpoint, first_answer)
        instructions = {k:(SKILLS/k/"SKILL.md").read_text() for k in chosen}
        outcomes = list(json.loads((WORK/"out/metrics.json").read_text())["outcomes"])
        release_request = {"selected_skills":instructions, "dialogue":dialogue,
            "focus_options": ["outcomes", "sources", "limitations", *outcomes],
            "manifest_sha256":digest(WORK/"out/artifact_sha256.json"), "sources":sources,
            "reply":"First load analytical-report using the OpenCode skill tool. Then return only JSON "
            "with action=render_verified_report, "
            "focus (one exact option matching the researcher's priority for the short view), "
            "passport_check, quality_check and interpretation (each a plain Russian string, concrete values "
            "from factors.csv, positive importance means loss of prediction quality after permutation). "
            "Use outcomes for a comparison across health indicators. This includes all blocks, intervals and seed sensitivity. "
            "If no human answer, keep the question open and use the recorded protocol."}
        decision_result = call("release", "executor", release_request)
        if decision_result is None:
            decision_result = call("release_decision", "executor", {
                **release_request, "opencode_skill_receipt": {"session":usage[-1]["session"],
                "completed":usage[-1]["native_skill_loads"]}, "reply":
                "The analytical-report skill was loaded successfully. Return only a JSON object with "
                "action=\"render_verified_report\", focus (one exact option; outcomes means comparing multiple outcomes), "
                "passport_check, quality_check, interpretation. Each field is a plain string. Interpret the actual "
                "four-block results across indicators in Russian. The researcher's preferences are in the first answer."})
        if decision_result.get("action") != "render_verified_report" or not all(
                isinstance(decision_result.get(k), str) and decision_result[k].strip()
                for k in ("passport_check","quality_check","interpretation")):
            raise ValueError("No verified release action")
        focus = decision_result["focus"]
        # Keep the published HTML and its evidence intact until the independent review succeeds.
        with tempfile.NamedTemporaryFile(dir=REPORT.parent, suffix=".html") as candidate:
            candidate_path = Path(candidate.name)
            clock_path = checkpoint/"render-timing.json" if checkpoint else None
            timer_inputs = [focus, digest(WORK/"out/artifact_sha256.json"), digest(WORK/"notebook.ipynb"),
                            digest(WORK/"scripts/build_report.py"), digest(WORK/"tools/verify_artifacts.py"),
                            digest(ROOT/"shared/skills/consistency.py")]
            timing = json.loads(clock_path.read_text()) if clock_path and clock_path.is_file() else {}
            if timing.get("inputs") == timer_inputs:
                scripted_seconds = timing["seconds"]
            else:
                start = time.monotonic()
                render_checked(candidate_path, [], focus)
                scripted_seconds = round(time.monotonic() - start, 3)
                if clock_path:
                    save(clock_path, {"inputs": timer_inputs, "seconds": scripted_seconds})
            checked = render_checked(candidate_path, usage.copy(), focus, scripted_seconds)
            report_bytes = candidate_path.read_bytes()
        staged_html = Path(tmp)/"report.html"
        staged_html.write_bytes(report_bytes)
        report_hash = digest(staged_html)

        sources[PREFIX+"report/report.html"] = [" ".join(" ".join(node.itertext()).split()) for node in
            html.parse(str(staged_html)).xpath("//section/p | //section/h1 | //section/h2 | //section/h3 | //*[@class='kpis']/p | //tr")]
        for name in ("executor","checker"):
            key=f".opencode/skills/{name}/SKILL.md"
            sources[key] = (ROOT/key).read_text().splitlines()[5:]
        sources[".opencode/opencode.json"] = [x.strip() for x in CONFIG.read_text().splitlines()
                                              if x.strip().startswith(('"default_agent"', '"share"', '"mode"', '"prompt"'))]
        trace = {"selected_skills":chosen, "dialogue":dialogue, "executor":decision_result,
                 "python_verification":checked, "report_sha256":report_hash, "scripted_seconds":scripted_seconds,
                 "manifest_sha256":digest(WORK/"out/artifact_sha256.json"), "executor_calls":usage.copy()}
        sources[PREFIX+"review/skills-run/executor.json"] = [line.strip() for line in dump(trace).splitlines()
            if line.lstrip().startswith(('"question"', '"researcher_answer"', '"operator_reference_to_turn"', '"action"', '"focus"',
                                         '"passport_check"', '"quality_check"', '"interpretation"',
                                         '"aggregate_files_verified"', '"html_outcomes"', '"notebook_outcomes"',
                                         '"html_source_comparisons"', '"report_sha256"', '"session"'))]
        packet = {"task":"HAB-01","report_sha256":report_hash,"manifest_sha256":trace["manifest_sha256"],
                  "sources":sources}
        trace_path = PREFIX+"review/skills-run/executor.json"
        staged_trace = Path(tmp)/"executor.json"
        save(staged_trace, trace)
        pending = {trace_path: staged_trace, PREFIX+"report/report.html": staged_html}
        packet["source_sha256"] = {key: digest(pending.get(key, ROOT/key)) for key in sources}
        for path in (WORK/"notebook.ipynb", RUBRIC, *(SKILLS/name/"SKILL.md" for name in chosen)):
            packet["source_sha256"][str(path.relative_to(ROOT))] = digest(path)
        rubric = json.loads(RUBRIC.read_text())
        template = {"task":"HAB-01","rubric":rubric["rubric"],"reviewer":"checker","blockers":[],
                    "checks":[{"criterion":c,"status":"","citation":0,"missing":""}
                              for group in rubric["groups"].values() for c in group]}
        material = review_material(packet)
        request = {"report_sha256":report_hash, "evidence_by_criterion":material,"rubric":rubric,"response_template":template,
                   "reply":"Return ONLY the JSON object. reviewer exactly checker. Use all 14 criterion strings "
                   "verbatim. For each criterion choose an actual ID from its own group of excerpts as citation. "
                   "Only ok/partial/missing. Each non-ok needs a specific gap in Russian in missing. For ok missing is ''. "
                   "Assess independently; automated checks, dialogue with a person and a teacher decision differ."}
        reply = call("checker","checker",request)
        try:
            review = resolve_review(reply, packet)
            validate(review, packet)
            check_routing(review, material)
            verify_citations(review, pending)
        except (ValueError, KeyError, TypeError) as error:
            revision = call("checker_revision", "checker", {**request, "previous_response":reply,
                            "validation_error":str(error), "instruction":"Correct the cited error and return the full JSON."})
            review = resolve_review(revision, packet)
            validate(review, packet)
            check_routing(review, material)
            verify_citations(review, pending)
        # Session time includes restored calls. Wall time spans this invocation
        # only; missing provider totals must stay unknown in the combined usage.
        totals = [(step.get("tokens") or {}).get("total") for c in usage for step in c["steps"]]
        measurements = {"model":model,"client":"OpenCode "+subprocess.check_output([binary,"--version"], text=True).strip(),
                        "invocations":len(usage),"reused_checkpoints":reused,"completed_model_steps":sum(len(c["steps"]) for c in usage),
                        "elapsed_seconds":round(time.monotonic()-timer,3),"interactive_wait_seconds":wait_seconds,
                        "elapsed_scope":"Текущее продолжение CLI. Сумма длительностей сессий включает восстановленные вызовы.",
                        "model_call_seconds":round(sum(c["seconds"] for c in usage),3),"human_manual_seconds":None,"calls":usage,
                        "scripted_render_and_verify":{"seconds":scripted_seconds,"llm_tokens":0},
                        "client_total_tokens":sum(totals) if totals and all(isinstance(t, int) for t in totals) else None,
                        "report_sha256":report_hash, "scope":"Выпуск и проверка на готовых агрегатах"}
        for name, data in (("executor",trace),("evidence",packet),("replies",results),
                           ("prompts",prompts),("measurements",measurements)):
            save(ARCHIVE/(name+".json"),data)
        save(WORK/"report.json", review)
        write(REPORT, report_bytes)
        REPORT.chmod(0o644)
        return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify","release","llm","check-review"])
    parser.add_argument("--opencode", default="opencode")
    parser.add_argument("--model", choices=["opencode/deepseek-v4.1-flash-free", "opencode-go/deepseek-v4.1-flash", "opencode/mimo-v2.6-flash-free", "local/Qwen3-4B"], help="Explicit OpenCode route for this limited run")
    parser.add_argument("--checkpoint", type=Path, help="Reuse completed calls only for identical model, instructions and inputs")
    parser.add_argument("--answer-file", type=Path, help="Actual first researcher reply received outside the terminal (UTF-8)")
    parser.add_argument("--interactive", action="store_true", help="Pause for the researcher to answer the actual executor question")
    args = parser.parse_args()
    if args.action == "llm":
        answer = args.answer_file.read_text().strip() if args.answer_file else None
        result = run(args.opencode, args.interactive, args.model, args.checkpoint, answer)
    elif args.action == "check-review":
        packet = json.loads((ARCHIVE/"evidence.json").read_text())
        if packet["report_sha256"] != digest(REPORT) or packet["manifest_sha256"] != digest(WORK/"out/artifact_sha256.json"):
            raise ValueError("Stale review")
        for key, fingerprint in packet["source_sha256"].items():
            if digest(ROOT/key) != fingerprint:
                raise ValueError("Review input changed: "+key)
        replies = json.loads((ARCHIVE/"replies.json").read_text())
        review = resolve_review(parse_reply(replies.get("checker_revision", replies["checker"])), packet)
        measurements = json.loads((ARCHIVE/"measurements.json").read_text())
        prompts = json.loads((ARCHIVE/"prompts.json").read_text())
        if [hashlib.sha256(p.encode()).hexdigest() for p in prompts.values()] != [
                c["input_sha256"] for c in measurements["calls"]]:
            raise ValueError("Prompt digest mismatch")
        for label, call in zip(prompts, measurements["calls"], strict=True):
            if "reply_sha256" in call and hashlib.sha256(replies[label].encode()).hexdigest() != call["reply_sha256"]:
                raise ValueError("Model reply digest mismatch: " + label)
        checker_prompt = json.loads(prompts["checker"])
        if "evidence_by_criterion" in checker_prompt:
            material = review_material(packet)
            if material != checker_prompt["evidence_by_criterion"] or packet["report_sha256"] != checker_prompt["report_sha256"]:
                raise ValueError("Checker material differs from reviewed sources")
            check_routing(review, material)
            calls = measurements["calls"]
            if (calls[-1]["role"] != "checker" or len({c["session"] for c in calls}) != len(calls)
                    or measurements["report_sha256"] != packet["report_sha256"]):
                raise ValueError("Independent checker session or report hash mismatch")
            token_counts = [(s.get("tokens") or {}).get("total") for c in calls for s in c["steps"]]
            total = sum(token_counts) if token_counts and all(isinstance(n,int) for n in token_counts) else None
            if (measurements["invocations"] != len(calls) or measurements["completed_model_steps"] != len(token_counts)
                    or measurements["client_total_tokens"] != total
                    or measurements["model_call_seconds"] != round(sum(c["seconds"] for c in calls), 3)):
                raise ValueError("Usage totals differ from OpenCode session records")
        elif "evidence" in checker_prompt:
            supplied = json.loads(prompts["checker"])["evidence"]
            if supplied != packet and supplied != indexed_sources(packet):
                raise ValueError("Checker prompt differs from archived evidence")
        executor = json.loads((ARCHIVE/"executor.json").read_text())
        request = json.loads(prompts["release"])
        if parse_reply(replies["selection"])["skills"] != executor["selected_skills"]:
            raise ValueError("Skill selection differs from executor reply")
        if executor["executor_calls"] != [c for c in measurements["calls"] if c["role"] == "executor"]:
            raise ValueError("Executor calls differ from measured sessions")
        decision_reply = replies.get("release_decision", replies["release"])
        if request["dialogue"] != executor["dialogue"] or parse_reply(decision_reply) != executor["executor"]:
            raise ValueError("Executor trace differs from prompts or model decision")
        if set(request["selected_skills"]) != set(executor["selected_skills"]):
            raise ValueError("Executor skill selection mismatch")
        for skill, instruction in request["selected_skills"].items():
            if skill not in ROUTES or instruction != (SKILLS/skill/"SKILL.md").read_text():
                raise ValueError("Changed executor skill instruction: " + skill)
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
