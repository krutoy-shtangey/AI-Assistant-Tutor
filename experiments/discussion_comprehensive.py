"""Cumulative-budget evaluation of existing and independent YandexGPT scenarios."""
import argparse
from contextlib import contextmanager
from decimal import Decimal
import fcntl
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit

from app.llm import RemoteModel, load_model
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from experiments.discussion_live import AUTHORIZED_YANDEX_LIMIT, BudgetModel, OUT, RATE, cumulative_yandex_cost, read, write_record
from experiments.final_evaluation import Ledger
from experiments.run import call
from tests.http_client import Client

DATA = OUT / "comprehensive"
PHASES = {
    "pilot": ("N01", "N03", "N06", "I01"),
    "remaining": ("N02", "N04", "N05", "N07", "N08"),
    "independent": ("I02", "I03", "I04", "I05", "I06", "I07"),
    "targeted": ("N04", "I05", "I06", "I07", "I02", "I03", "I04"),
}
def total(rows):
    return sum((Decimal(row["reserve_rub"]) for row in rows), Decimal(0))


@contextmanager
def trial(phase):
    cfg = load_model()
    if not isinstance(cfg, RemoteModel) or urlsplit(cfg.url).hostname != "ai.api.cloud.yandex.net":
        raise SystemExit("Требуется настроенный официальный YandexGPT API.")
    DATA.mkdir(exist_ok=True)
    with (DATA / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = DATA / phase
        path.mkdir()
        previous = cumulative_yandex_cost()
        limit = min(AUTHORIZED_YANDEX_LIMIT, previous + Decimal("15")) if phase == "pilot" else AUTHORIZED_YANDEX_LIMIT
        ledger = Ledger(path / "requests.json", previous, limit)
        model = BudgetModel(cfg, ledger)
        write_record(path / "run.json", {
            "phase":phase, "estimate_before_rub":str(previous), "limit_rub":str(limit),
            "model":"yandexgpt/latest", "temperature":model.temperature, "rate":str(RATE),
            "inputs_sha256": {p.name:sha256(p.read_bytes()).hexdigest()
                              for p in (OUT / "scenarios.json", DATA / "independent.json", DATA / "plan.md")},
            "app_sha256": {str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path("app").rglob("*"))
                           if p.suffix in {".js", ".css", ".py", ".html"}},
        })
        try:
            yield path, model
        finally:
            spent = total(ledger.rows)
            write_record(path / "cost.json", {"added_rub":str(spent), "with_reserves":str(previous + spent),
                "requests":len(ledger.rows), "limit_rub":str(limit), "tokenizer_calls":model.measured_tokenizer,
                "preflight":model.preflight})
            print(phase, "с резервами", previous + spent, flush=True)


def fresh(client, case):
    p = client.post("/api/projects", {"name":case["title"], "discussion":True})
    answers, practice = DIAGNOSTIC_ANSWERS, PRACTICE
    if case.get("level") == "novice":
        answers, practice = {"usage":"Никогда","created":"Нет","rules":"Нет"}, "Не знаю"
    elif case.get("level") == "advanced":
        answers = {"usage":"Регулярно","created":"Да, уже есть опыт","rules":"Да, знаю"}
    return call(client,p,"diagnostic",answers=answers,practice=practice)


def guides(phase, order):
    cases = {case["id"]:case for source in (OUT / "scenarios.json", DATA / "independent.json") for case in read(source)}
    with trial(phase) as (path, model), TemporaryDirectory() as tmp:
        tutor = Tutor(Store(Path(tmp) / "trial.sqlite3"),model)
        client = Client(tutor,timeout=140)
        for key in order:
            case = cases[key]
            first = 1
            if phase == "targeted" and key == "N04":
                # Retry only the failing turn against its exact previously observed state.
                snapshot = read(DATA / "remaining" / "N04-3.json")["before"]
                project = {k:v for k,v in snapshot.items() if k not in
                           {"current", "completed", "questions", "ready_for_review"}}
                project["operations"] = []
                tutor.store.insert(project)
                project = tutor.view(project)
                first = 3
            else:
                project = fresh(client,case)
            for i, message in enumerate(case["messages"][first-1:], first):
                model.test_label = f"{key}.{i}"
                model.max_tokens = 850 if len(message) > 230 else 260 if phase == "targeted" else 420
                model.responses = []
                begin, started = len(model.ledger.rows), perf_counter()
                before_measure = len(model.preflight)
                before, project = project, call(client,project,"guide",stage=0,message=message)
                reply = project["messages"][-1]
                write_record(path / f"{key}-{i}.json", {"scenario":key,"input":message,"before":before,
                    "after":project,"reply":reply,"questions":project["questions"],
                    "generation_requests":len(model.ledger.rows)-begin,
                    "seconds":round(perf_counter()-started,3),"model_responses":tutor.redact(model.responses)})
                print(key, i, reply.get("notice","ok"), flush=True)
                if len(model.preflight)-before_measure > len(model.ledger.rows)-begin:
                    return
                if reply.get("error"):
                    notice = reply.get("notice","").casefold()
                    if any(term in notice for term in ("бюджет", "токенизатор", "доступ", "лимит")):
                        return
                    break
            export = f"/api/projects/{project['id']}/export"
            write_record(path / f"{key}-export.json", client.get(export+"/json"))
            (path / f"{key}-export.md").write_text(client.get(export+"/md"))


def replay_browser_a():
    class RecordedModel(RemoteModel):
        def __init__(self):
            super().__init__("local-replay", "https://example.test", "Записанный YandexGPT", 0, 1)

        def send(self, system, user, *, structured=False):
            record = next(self.responses)
            assert record["structured"] == structured
            return record["text"]

    path = DATA / "offline"
    path.mkdir()
    model = RecordedModel()
    with TemporaryDirectory() as tmp:
        client = Client(Tutor(Store(Path(tmp) / "replay.sqlite3"),model))
        captured = DATA / "chrome"
        project = fresh(client,{"title":"Уход за улитками в учебном кабинете"})
        for item in sorted(captured.glob("A-??-*.json")):
            data = read(item)
            action = data["action"]
            if not ("say" in action or action.get("review")):
                continue
            model.responses = iter(data["model_responses"])
            if "say" in action:
                project = call(client,project,"guide",stage=project["current"],message=action["say"])
            else:
                project = call(client,project,"review",stage=project["current"])
            write_record(path / item.name, project)
        export = client.get(f"/api/projects/{project['id']}/export/json")
        write_record(path/"A-export.json", export)
        assert export["sections"][1]["fields"] == {
            "Коды и проверяемые функции":[{"code":"R1","text":"Пусть по записи предлагает один безопасный шаг ухода и коротко объясняет зачем"}],
            "Запрещённые действия и ограничения":"Лекарства и дозировки не советовать",
        }
        assert export["status"] == "Черновик"
        print("Записанные ответы, A: переданный заранее запрет сохранился в черновом экспорте.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*PHASES, "replay"))
    args = parser.parse_args()
    if args.phase == "replay":
        replay_browser_a()
    else:
        guides(args.phase, PHASES[args.phase])


if __name__ == "__main__":
    main()
