"""Run a fixed set of paid checkpoints after the offline reliability suite."""

import argparse
from decimal import Decimal
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.llm import ModelError, RemoteModel, load_model
from app.service import Tutor
from app.storage import Store
from experiments.final_evaluation import EvaluationModel, Ledger, run_dialogue, run_review
from experiments.final_followup import read, write_record
from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS
from experiments.proxyapi_walkthrough import MODEL, OUTPUT_LIMIT, URL
from experiments.run import call
from tests.http_client import Client

ROOT = Path("coursework_materials/test_results")
OUT = ROOT / "hardening"
KNOWN = ("C16", "C26", "D02", "D07", "D08", "D15")
INDEPENDENT = {
    "H05": {
        "name": "Настольная ролевая игра",
        "message": "Хочу помощника для ведущего настольной ролевой игры. Он читает сеттинг и уровень игроков. Результат: план игровых сцен.",
        "evidence": {"purpose": "настольн", "inputs": "сеттинг", "output": "план игровых сцен"},
    },
    "H06": {
        "name": "Анализ электронных таблиц",
        "message": "Хочу помощника для анализа таблиц. Он получает CSV с продажами и возвратами. Результат: сводка и оговорки по данным.",
        "evidence": {"purpose": "анализ", "inputs": "CSV", "output": "сводка"},
    },
}


class AuditedModel(EvaluationModel):
    def __init__(self, config, ledger, case):
        super().__init__(config, ledger, case)
        self.trace = []

    def send(self, system, user, *, structured=False):
        if self.calls >= 4:
            raise ModelError("Достигнут предел вызовов для случая.")
        return super().send(system, user, structured=structured)

    def analyze(self, *args):
        result = super().analyze(*args)
        self.trace.append({"operation": "analysis", "response": result})
        return result

    def recover_revision(self, *args):
        result = super().recover_revision(*args)
        self.trace.append({"operation": "recover_revision", "response": result})
        return result


def independent(client, spec):
    project = client.post("/api/projects", {"name": spec["name"], "adaptive": True})
    project = call(client, project, "diagnostic", answers={"usage": "Иногда", "created": "Нет",
                   "rules": "Примерно понимаю"}, practice="Исправляй ошибки и объясняй правила.")
    project = call(client, project, "guide", stage=0, message=spec["message"])
    draft, reply = project["steps"][0]["draft"], project["messages"][-1]
    matches = {key: value.casefold() in draft.get(key, "").casefold() for key, value in spec["evidence"].items()}
    passed = all(matches.values()) and (project["questions"][0] or {}).get("field") == "audience" and project["current"] == 0
    return {"draft": draft, "checks": matches, "question": project["questions"][0], "actual": reply,
            "status": "blocked" if reply.get("error") else "audit" if passed else "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--refine", action="store_true", help="Repeat four dialogue checkpoints after repair.")
    phase.add_argument("--recheck-format", action="store_true", help="Retest the specific checkpoint blocked by a bad response.")
    args = parser.parse_args()
    config = load_model()
    if not isinstance(config, RemoteModel) or (config.url, config.label, config.temperature, config.timeout) != (URL, MODEL, 0.3, 60):
        parser.error("Конфигурация ProxyAPI отличается от исходной.")
    old = ROOT / "final" / "followup"
    previous = Decimal(read(old / "metrics.json")["after"]["cumulative_with_reserves_rub"])
    known = ("D08",) if args.recheck_format else ("D07", "D08") if args.refine else KNOWN
    independent_cases = {} if args.recheck_format else INDEPENDENT
    directory = OUT / ("live_format" if args.recheck_format else "live_refine" if args.refine else "live")
    predecessors = ["live", "live_refine"] if args.recheck_format else ["live"] if args.refine else []
    for folder in predecessors:
        previous += sum(Decimal(row["reserve_rub"]) for row in read(OUT / folder / "requests.json"))
    rows = {r[0]:(run_review, r) for r in (*CASES, *EXTRA_REVIEWS)}
    rows.update({r[0]:(run_dialogue, r) for r in DIALOGUE})
    plan = {"known": {case:rows[case][1] for case in known}, "independent": independent_cases,
            "independent_criterion": "Цель, вход и результат относятся к проекту, следующий вопрос об аудитории, перехода нет. Оценивается также ответ.",
            "previous_reserved_rub": str(previous), "total_limit_rub": "10", "model": config.describe(),
            "max_tokens": OUTPUT_LIMIT, "max_calls_per_case": 4,
            "working_estimate_rub": "0.06" if args.recheck_format else "0.20" if args.refine else "0.35",
            "limit_remaining_before_run_rub": str(Decimal(10)-previous)}
    directory.mkdir(exist_ok=True)
    with (directory / "plan.json").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        existing = lock.read()
        if existing and json.loads(existing) != json.loads(json.dumps(plan)):
            parser.error("Протокол отличается от ранее сохранённого.")
        if not existing:
            json.dump(plan, lock, ensure_ascii=False, indent=2)
            lock.write("\n")
            lock.flush()
        ledger = Ledger(directory / "requests.json", previous)
        for case in (*known, *independent_cases):
            result_path = directory / f"{case}.json"
            if result_path.exists():
                continue
            if any(row["test"] == case for row in ledger.rows):
                parser.error("Есть незавершённый вызов. Резерв сохранён, повтор остановлен.")
            model = AuditedModel(config, ledger, case)
            with TemporaryDirectory() as tmp:
                tutor = Tutor(Store(Path(tmp) / "check.sqlite3"), model)
                client = Client(tutor, timeout=260)
                if case in KNOWN:
                    run, row = rows[case]
                    result = run(model, tutor, client, row)
                else:
                    result = independent(client, INDEPENDENT[case])
            result.update(id=case, trace=model.trace, requests=model.calls)
            write_record(result_path, result)
            print(case, result["status"], model.calls, flush=True)
            if result["status"] == "blocked" and ledger.rows and ledger.rows[-1].get("phase"):
                print("Соединение прервано. Оставшиеся запросы не отправлены.", flush=True)
                break
        exposure = sum((Decimal(row["reserve_rub"]) for row in ledger.rows), previous)
        print(f"Всего с резервами: {exposure} ₽", flush=True)


if __name__ == "__main__":
    main()
