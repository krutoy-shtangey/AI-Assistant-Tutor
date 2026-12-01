"""Repeat the original 41 API cases once, with a separate cumulative cost ledger."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from app.llm import ModelError, RemoteModel, load_model
from app.service import Tutor
from app.storage import Store
from experiments.final_evaluation import EvaluationModel, Ledger, run_dialogue, run_review
from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS, ROOT
from experiments.proxyapi_walkthrough import MODEL, OUTPUT_LIMIT, URL
from experiments.run import save_json
from tests.http_client import Client


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_record(path, value):
    pending = path.with_suffix(".tmp")
    save_json(pending, value)
    pending.replace(path)


class FollowupModel(EvaluationModel):
    def __init__(self, config, ledger, case, stopped):
        super().__init__(config, ledger, case)
        self.stopped = stopped

    def send(self, system, user, *, structured=False):
        if self.stopped.is_set():
            raise ModelError("Вызовы остановлены после ответа API о доступе или лимите запросов.")
        if self.calls >= 3:
            raise ModelError("Достигнут предел вызовов для одного случая.")
        try:
            return super().send(system, user, structured=structured)
        except ModelError as error:
            if str(error).startswith(("API отклонил доступ", "Лимит запросов к модели")):
                self.stopped.set()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    root = Path(ROOT)
    out = root / "followup"
    config = load_model()
    if not isinstance(config, RemoteModel) or (config.url, config.label, config.temperature, config.timeout) != (URL, MODEL, 0.3, 60):
        parser.error("Конфигурация ProxyAPI отличается от исходного эксперимента.")
    protocol = read(root / "preregistered.json")
    reviews = [*CASES, *EXTRA_REVIEWS]
    if (json.loads(json.dumps(reviews)) != protocol["reviews"]
            or json.loads(json.dumps(DIALOGUE)) != protocol["dialogue"]
            or OUTPUT_LIMIT != protocol["max_tokens"]):
        parser.error("Условия испытаний изменились.")
    cases = [(run_review, row) for row in reviews] + [(run_dialogue, row) for row in DIALOGUE]
    cases = [(run, row) for run, row in cases if read(root / f"{row[0]}.json")["origin"] == "api"]
    if len(cases) != 41:
        parser.error("Исходная выборка должна содержать 41 случай с API.")
    prior_run = read(root.parent / "proxyapi_youtube.json")["latest"]["overall"]
    prior = Decimal(prior_run["cost_with_all_reservations_rub"])
    prior += sum(Decimal(row["reserve_rub"]) for row in read(root / "requests.json"))
    prior = max(prior, Decimal("6.39"))
    for previous in ("followup_connect", "followup_1", "followup_timeout"):
        journal = root / previous / "requests.json"
        if journal.exists():
            prior += sum(Decimal(row["reserve_rub"]) for row in read(journal))
    out.mkdir(exist_ok=True)
    # Lock the directory itself so parallel invocations cannot open independent ledgers.
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Повторный прогон уже запущен.")
        ledger = Ledger(out / "requests.json", prior)
        stopped = Event()
        plan = {"cases": [row[0] for _, row in cases], "configuration": config.describe(),
                "max_tokens": OUTPUT_LIMIT, "prior_reserved_rub": str(prior), "budget_rub": "10",
                "max_calls_per_case": 3}
        if (out / "plan.json").exists() and read(out / "plan.json") != plan:
            parser.error("Конфигурация сохранённого повторного прогона отличается.")
        write_record(out / "plan.json", plan)

        def invoke(item):
            run, row = item
            case = row[0]
            dest = out / f"{case}.json"
            if dest.exists():
                return
            if any(record["test"] == case for record in ledger.rows):
                # If a process stopped before writing a result, keep its reservation.
                write_record(dest, {"id": case, "status": "blocked",
                                    "error": "Прерванный вызов учтён в журнале без повтора."})
                return
            model = FollowupModel(config, ledger, case, stopped)
            with TemporaryDirectory() as tmp:
                tutor = Tutor(Store(Path(tmp) / "project.sqlite3"), model)
                try:
                    record = run(model, tutor, Client(tutor, timeout=260), row)
                except (AssertionError, ModelError, OSError):
                    record = {"id": case, "status": "blocked", "requests": model.calls,
                              "error": "Не завершена обработка контрольного случая."}
            write_record(dest, record)
            print(case, record["status"], f"({model.calls} API)", flush=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(invoke, cases))
        exposure = prior + sum(Decimal(row["reserve_rub"]) for row in ledger.rows)
        print(f"Запросы: {len(ledger.rows)}. Накопительная оценка с резервами: {exposure} ₽", flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
