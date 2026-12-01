"""Acceptance tests against the frozen baseline and an independent suite."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from app.llm import RemoteModel, load_model
from app.service import Tutor
from app.storage import Store
from experiments.final_evaluation import Ledger, fresh, run_dialogue, run_review
from experiments.final_followup import FollowupModel, read, write_record
from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS
from experiments.proxyapi_walkthrough import MODEL, OUTPUT_LIMIT, URL
from experiments.run import call
from tests.http_client import Client

ROOT = Path("coursework_materials/test_results")
OUT = ROOT / "acceptance"
LIMIT = Decimal("15")
PLAN_HASH = "6bd2bba4770dfee239d0a0e2df38c4a20d32879ad45a90e46064e5d2c190544e"


def independent(model, tutor, client, case):
    p = fresh(client, 1, case["title"])
    stage = case.get("stage", 0)
    state = tutor.store.find(p["id"])
    scope = case.get("seed", {})
    state["steps"][0]["draft"] = scope
    for step in state["steps"][:stage]:
        step["status"] = "accepted"
    if stage:
        state["steps"][stage]["draft"] = case.get("draft", {})
    if field := case.get("question"):
        prompts = {"audience":"Кто будет пользоваться помощником?", "output":"Что должно быть в ответе?",
                   "strategy":"Нужна ли отдельная база знаний?"}
        state["steps"][stage]["mentor_question"] = {"field":field,"prompt":prompts[field],"choices":[],"kind":"text"}
    if theme := case.get("history"):
        for i in range(18):
            quote = ("Ранний вариант: достаточно общего подсчёта по складу." if theme == "inventory"
                     else "Ранний вариант: достаточно ответить одной строкой про печать.")
            if i >= 13:
                quote = ("Уточнение: на складе важны разные зоны, цель не меняется." if theme == "inventory"
                         else "Уточнение: часть штампов стёрта, цель описывать их остаётся прежней.")
            state["messages"].extend([
                {"role":"user","stage":stage,"text":f"{i+1}. {quote}"},
                {"role":"tutor","stage":stage,"text":"Учитываю это как обсуждение формата."},
            ])
    tutor.store.update(state)
    before = tutor.view(state)
    p = call(client, before, "guide", stage=stage, message=case["message"])
    step = p["steps"][stage]
    rule = case["check"]
    feedback = p["messages"][-1]
    saved = step["draft"]
    old = before["steps"][stage]["draft"]
    next_field = (p["questions"][stage] or {}).get("field")
    valid = p["current"] == stage and (
        (rule == "unchanged" and saved == old)
        or (rule == "local" and saved == old and not model.calls and not step.get("proposal"))
        or (rule == "proposal" and saved == old and any(
            x["field"] == case["field"] for x in (step.get("proposal") or {}).get("changes",[])))
        or (rule == "strategy" and saved.get("strategy") == "Не нужна")
        or (rule == "fields" and all(saved.get(k) for k in case["fields"])
            and (not case.get("next") or next_field == case["next"]))
    )
    return {"id":case["id"],"expected":case["criterion"],"input":case["message"],"before":before,
            "actual":feedback,"draft_after":saved,"proposal":step.get("proposal"),"next_question":p["questions"][stage],
            "current":p["current"],"requests":model.calls,"origin":"api" if model.calls else "local",
            "status":"blocked" if feedback.get("error") else "audit" if valid else "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--suite", choices=["matrix","browser","matrix-recovery"], default="matrix")
    args = parser.parse_args()
    config = load_model()
    if not isinstance(config, RemoteModel) or (config.url, config.label, config.temperature, config.timeout) != (URL, MODEL, 0.3, 60):
        parser.error("Конфигурация ProxyAPI отличается от исходной.")
    plan_path = OUT / "independent_plan.json"
    if sha256(plan_path.read_bytes()).hexdigest() != PLAN_HASH:
        parser.error("Независимый план изменился.")
    orig = ROOT / "final"
    protocol = read(orig / "preregistered.json")
    reviews = [*CASES,*EXTRA_REVIEWS]
    if (json.loads(json.dumps(reviews)) != protocol["reviews"]
        or json.loads(json.dumps(DIALOGUE)) != protocol["dialogue"] or OUTPUT_LIMIT != protocol["max_tokens"]):
        parser.error("Изменились старые критерии или настройки.")
    selected = [(r[0],run_review,r) for r in reviews] + [(r[0],run_dialogue,r) for r in DIALOGUE]
    selected = [(key,runner,row) for key,runner,row in selected if read(orig / f"{key}.json")["origin"]=="api"]
    controls = read(plan_path)
    assert len(selected) == 41 and len(controls) == 18
    previous = Decimal(read(ROOT/"hardening"/"api_totals.json")["cumulative_reserved_rub"])
    fd = (OUT / ".acceptance.lock").open("a")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(OUT / "requests.json", previous, LIMIT)
        stopped = Event()
        source_paths = sorted(p for p in Path("app").rglob("*") if p.is_file() and p.suffix in {".js",".py",".css",".html"})
        plan = {"protocol_sha256":sha256((orig/"preregistered.json").read_bytes()).hexdigest(),
                "independent_sha256":PLAN_HASH,"original":[x[0] for x in selected],
                "independent":[x["id"] for x in controls],"model":config.describe(),"max_tokens":OUTPUT_LIMIT,
                "prior_reserved_rub":str(previous),"limit_rub":str(LIMIT),
                "app_sha256":{str(p):sha256(p.read_bytes()).hexdigest() for p in source_paths}}
        if (OUT/"plan.json").exists() and read(OUT/"plan.json") != plan:
            parser.error("Сборка или зарегистрированный план изменились.")
        write_record(OUT/"plan.json", plan)
        if args.suite == "browser":
            from experiments.acceptance_browser import run_browser
            run_browser(config, ledger, stopped, OUT)
        else:
            jobs = selected + [(x["id"],None,x) for x in controls]
            folder = OUT / args.suite
            folder.mkdir(exist_ok=True)
            if args.suite == "matrix-recovery":
                # One observed transport failure may be re-tested; keep failed attempts and their reservations.
                source = OUT / "matrix"
                jobs = [job for job in jobs if read(source/f"{job[0]}.json")["status"]=="blocked"]
                transport_cases = {r["test"] for r in ledger.rows if r.get("phase")}
                if not transport_cases:
                    parser.error("Повтор выделен для подтверждённого сбоя транспорта.")
            def invoke(job):
                key, runner, row = job
                dest = folder/f"{key}.json"
                if dest.exists():
                    return
                model = FollowupModel(config, ledger, key if args.suite=="matrix" else key+"_transport_recovery", stopped)
                with TemporaryDirectory() as tmp:
                    tutor = Tutor(Store(Path(tmp)/"test.sqlite3"),model)
                    client = Client(tutor,timeout=200)
                    result = runner(model,tutor,client,row) if runner else independent(model,tutor,client,row)
                write_record(dest,result)
                print(key,result["status"],model.calls,flush=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(invoke,jobs))
        print("Накопительная оценка:",sum((Decimal(r["reserve_rub"]) for r in ledger.rows),previous),flush=True)
    finally:
        fd.close()


if __name__=="__main__":
    main()
