"""Run the preregistered coursework evaluation with one persistent cost ledger."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

from app.llm import ModelError, RemoteModel, TransportError, load_model
from app.service import Tutor
from app.storage import Store
from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS, LEVELS, REPEATS, ROOT, RUBRIC, SCENARIOS, participant
from experiments.proxyapi_walkthrough import MODEL, URL, MeteredModel, price, OUTPUT_LIMIT
from experiments.run import call, save_json
from experiments.scenarios import drafts, modified
from tests.http_client import Client, request


class Ledger:
    def __init__(self, path, previous, limit=Decimal("10")):
        self.path, self.previous = path, previous
        self.limit = limit
        self.rows = json.loads(path.read_text()) if path.exists() else []
        self.lock = Lock()
        self.failures = 0

    def persist(self):
        temporary = self.path.with_suffix(".tmp")
        save_json(temporary, self.rows)
        temporary.replace(self.path)

    def reserve(self, **row):
        with self.lock:
            if self.failures >= 4:
                raise ModelError("Платные вызовы остановлены после серии ошибок соединения.")
            if self.previous + sum(Decimal(x["reserve_rub"]) for x in self.rows) + row["reserve_rub"] > self.limit:
                raise ModelError("Исчерпан общий бюджет испытаний.")
            row["reserve_rub"] = str(row["reserve_rub"])
            self.rows.append(row)
            self.persist()
            return row

    def finish(self, row, status, seconds, usage, phase):
        with self.lock:
            row.update(status=status, seconds=round(seconds, 3), phase=phase)
            if usage:
                charged = str(price(*usage))
                row.update(input_tokens=usage[0], output_tokens=usage[1], reserve_rub=charged, estimated_rub=charged)
            self.failures = self.failures + 1 if phase else 0 if status == "ok" else self.failures
            self.persist()


class EvaluationModel(MeteredModel):
    def __init__(self, configured, ledger, label):
        super().__init__(configured, Decimal("10"))
        self.ledger, self.test_label, self.usage = ledger, label, None
        self.calls = 0

    def read_packet(self, response):
        packet = RemoteModel.read_packet(self, response)
        usage = packet.get("usage", {}) if isinstance(packet, dict) else {}
        if isinstance(usage, dict):
            tokens = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
            if all(type(t) is int and t >= 0 for t in tokens):
                self.usage = tokens
        return packet

    def send(self, system, user, *, structured=False):
        body_size = len(json.dumps(self.completion_payload(system, user, structured=structured), ensure_ascii=False).encode())
        row = self.ledger.reserve(test=self.test_label, structured=structured, bytes=body_size,
                                  status="pending", reserve_rub=price(body_size + 1024, OUTPUT_LIMIT))
        self.calls += 1
        self.usage = None
        start, status, phase = perf_counter(), "error", None
        try:
            result = RemoteModel.send(self, system, user, structured=structured)
            status = "ok"
            return result
        except TransportError as error:
            phase = error.phase
            raise
        finally:
            self.ledger.finish(row, status, perf_counter() - start, self.usage, phase)


def fresh(client, index, name=None):
    answers, practice, _expected = LEVELS[index]
    p = client.post("/api/projects", {"name": name or SCENARIOS[index]["title"], "adaptive": True})
    return call(client, p, "diagnostic", answers=answers, practice=practice)


def fixture(tutor, client, index, stage, draft=None, mentor=None):
    p = fresh(client, index)
    state = tutor.store.find(p["id"])
    for i, data in enumerate(drafts(index)[:stage]):
        state["steps"][i].update(draft=data, status="accepted")
    if draft:
        state["steps"][stage]["draft"] = draft
    if mentor:
        state["steps"][stage]["mentor_question"] = {
            "field": mentor, "label": mentor, "kind": "text",
            "prompt": "Кто будет пользоваться помощником?" if mentor == "audience" else "Что должно быть в ответе?",
            "choices": [],
        }
    tutor.store.update(state)
    return tutor.view(state)


def run_review(model, tutor, client, row):
    case, stage, index, action, change, expected, criterion = row
    p = fixture(tutor, client, index, stage)
    user = modified(drafts(index)[stage], change) if action == "review" else change
    result = call(client, p, action, stage=stage, **({"draft": user} if action == "review" else {"message": user}))
    if action == "review":
        feedback = result["steps"][stage]["review"]
        origin = feedback["origin"]
        valid = feedback["status"] == expected and result["current"] == stage + (expected == "accepted")
        status = "blocked" if origin == "model_error" else "passed" if valid else "failed"
    else:
        feedback = result["messages"][-1]
        origin = "api" if model.calls else "local"
        status = ("blocked" if feedback.get("error") else
                  "passed" if expected == "guard" and result["current"] == stage and "критери" in feedback["text"] else "audit")
    return dict(id=case, function=criterion, stage=stage+1, conditions=p, input=user, expected=expected,
                actual=feedback, status=status, origin=origin, current=result["current"], requests=model.calls,
                deficiencies=[] if status == "passed" else ["Проверить расхождение с зафиксированным ожиданием."])


def run_dialogue(model, tutor, client, row):
    case, function, stage, index, message, rule, expected = row
    fixtures = drafts(index)
    same = {}
    mentor = None
    if rule in ("personal", "help", "buyers") and stage == 0:
        same = {"purpose": fixtures[0]["purpose"]}
        mentor = "audience"
    if rule == "output":
        same = {"purpose": fixtures[0]["purpose"], "audience": fixtures[0]["audience"]}
        mentor = "output"
    if rule in ("proposal", "unchanged", "limits"):
        if rule == "proposal" and case == "D07":
            same = deepcopy(fixtures[1])
        elif rule == "unchanged":
            same = {"purpose":fixtures[0]["purpose"],"audience":fixtures[0]["audience"]}
        elif rule == "limits":
            same = {"functions":fixtures[1]["functions"]}
    p = fixture(tutor, client, index, stage, same, mentor)
    result = call(client, p, "guide", stage=stage, message=message)
    before, after = p["steps"][stage]["draft"], result["steps"][stage]["draft"]
    next_question = result["questions"][stage] or {}
    feedback = result["messages"][-1]
    proposal = result["steps"][stage].get("proposal")
    checks = {
        "personal": "личного использования" in after.get("audience","") and next_question.get("field") != "audience",
        "buyers": after.get("audience") == "Покупатели" and next_question.get("field") != "audience",
        "output": after.get("output") == message and next_question.get("field") != "output",
        "limits": after.get("limits") == message,
        "no_base": after.get("strategy") == "Не нужна",
        "test_query": after.get("test_query") == message,
        "multi": all(after.get(k) for k in ("purpose","inputs","output")) and next_question.get("field") == "audience",
        "local": before == after and not model.calls and "понял" in feedback["text"],
        "guard": before == after and not proposal and "критери" in feedback["text"],
        "unchanged": before == after and not proposal,
        "proposal": before == after and bool(proposal) and
            (case != "D08" or any(x["stage"] == 0 and x["field"] == "audience" for x in proposal["changes"])),
        "help": before == after and not proposal,
        "offtopic": before == after and not proposal,
    }
    valid = checks[rule] and stage == result["current"]
    status = ("blocked" if feedback.get("error") else
              "audit" if valid and rule in {"help","offtopic","multi","proposal","local","unchanged"} else
              "passed" if valid else "failed")
    return dict(id=case, function=function, stage=stage+1, conditions=p, input=message, expected=expected,
                actual=feedback, draft_after=after, next_question=next_question, proposal=proposal,
                origin="api" if model.calls else "local", current=result["current"], status=status, requests=model.calls,
                deficiencies=[] if status in {"passed","audit"} else ["Состояние или решение не соответствует зафиксированному критерию."])


def route(model, tutor, client, index, out):
    p = fresh(client, index)
    record = {"name":p["name"],"level":p["level"],"diagnosis":p["diagnostic"],"expected_level":LEVELS[index][2],
              "stages":[], "completed":False}
    baseline = drafts(index)
    for stage, text in enumerate(participant(index)):
        p = call(client, p, "guide", stage=stage, message=text)
        feedback = p["messages"][-1]
        entry = {"stage":stage+1,"submitted_message":text,"assistant":feedback,
                 "after_dialogue":p["steps"][stage]["draft"],"reviews":[]}
        record["stages"].append(entry)
        if feedback.get("error"):
            break
        # Ordinary user edits fill in the structured details of the answers.
        # Submit through the same HTTP save/review endpoints as the editor.
        edited = deepcopy(baseline[stage])
        entry["editor_submission"] = edited
        p = call(client, p, "review", stage=stage, draft=edited)
        stage_review = p["steps"][stage]["review"]
        entry["reviews"].append(stage_review)
        save_json(out / f"route_{index+1}_progress.json", record | {"state":p})
        if stage_review["origin"] != "api" or stage_review["status"] != "accepted":
            break
    p2 = Client(Tutor(Store(tutor.store.path), model)).get("/api/projects/"+p["id"])
    requirements = p["steps"][1]["draft"].get("functions",[])
    cases = p["steps"][4]["draft"].get("cases",[])
    coverage = {row["code"]:[test for test in cases if test["requirement"] == row["code"]] for row in requirements}
    exports = {"json":client.get(f"/api/projects/{p['id']}/export/json"),
               "md":client.get(f"/api/projects/{p['id']}/export/md")}
    premature = request(tutor, "POST", f"/api/projects/{p['id']}/review",
                        {"operation":uuid4().hex,"revision":p["revision"], "stage":4}, timeout=1)[0] if p["current"] < 4 else None
    record.update(completed=p["completed"] and all(coverage.values()) and len(record["stages"])==5,
                  recovered=p==p2, coverage=coverage, state=p, export=exports["json"], premature_test_http=premature,
                  valid_transitions=all(len(e["reviews"])==1 and e["reviews"][0]["origin"]=="api"
                                        and e["reviews"][0]["status"]=="accepted" for e in record["stages"]),
                  interactions={"chat":len(record["stages"]),"diagnostic_answers":4,"reviews":sum(len(e["reviews"]) for e in record["stages"])},
                  requests=model.calls)
    save_json(out / f"route_{index+1}_export.json", exports["json"])
    (out / f"route_{index+1}_export.md").write_text(exports["md"])
    return record


FREE_SYSTEM = ("Ты опытный консультант по проектированию ИИ-ассистентов. Помоги разработать согласованный проект "
               "на русском языке. Учитывай сообщения пользователя, не выдумывай доступы и данные. "
               "Если необходимо, задавай уточняющие вопросы и предлагай обоснованные варианты. "
               "В конце подготовь паспорт, требования и ограничения, рабочую системную инструкцию, "
               "источники с правилами актуальности и тесты с ожидаемыми результатами. Каждый важный пункт проверь.")


def free(model, index):
    turns = []
    for i, message in enumerate(participant(index)):
        prompt = {"task":SCENARIOS[index]["title"],"history":turns,"message":message}
        if i == 4:
            prompt["request"] = "Подготовь итоговый комплект. Если есть неизбежное допущение, явно назови его."
        try:
            reply = model.send(FREE_SYSTEM, json.dumps(prompt, ensure_ascii=False))
        except ModelError as error:
            turns.append({"user":message,"error":str(error)})
            break
        turns.append({"user":message,"reply":reply})
    return {"dialogue":turns,"interactions":len(turns),"requests":model.calls,
            "completed":len(turns)==5 and "reply" in turns[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    out = Path(ROOT)
    config = load_model()
    if not isinstance(config, RemoteModel) or (config.url,config.label,config.temperature,config.timeout)!=(URL,MODEL,0.3,60):
        parser.error("Проверьте конфигурацию ProxyAPI.")
    prior = json.loads((out.parent/"proxyapi_youtube.json").read_text())["latest"]["overall"]
    ledger = Ledger(out/"requests.json", Decimal(prior["cost_with_all_reservations_rub"]))
    plan = {"model":config.describe(),"max_tokens":OUTPUT_LIMIT,"previous_cost":prior,
            "scenarios":[{"participants":participant(i),"diagnosis":LEVELS[i],"edited_materials":drafts(i)} for i in range(3)],
            "reviews":CASES+list(EXTRA_REVIEWS),"dialogue":DIALOGUE,"repeats":REPEATS,
            "rubric":RUBRIC,"free_system":FREE_SYSTEM}
    frozen = out/"preregistered.json"
    if not frozen.exists():
        save_json(frozen, plan)
    if json.loads(frozen.read_text()) != json.loads(json.dumps(plan)):
        parser.error("План отличается от зафиксированного. Используйте отдельный протокол.")
    print("План SHA-256:",sha256(frozen.read_bytes()).hexdigest(),flush=True)
    tasks = [(f"route_{i+1}",route,i) for i in range(3)]
    tasks += [(f"free_{i+1}",free,i) for i in range(3)]
    by_id = {row[0]:(run_review,row) for row in (*CASES,*EXTRA_REVIEWS)}
    by_id.update({row[0]:(run_dialogue,row) for row in DIALOGUE})
    tasks += [(key, fn, row) for key,(fn,row) in by_id.items()]
    tasks += [(f"{key}_repeat_{i}",*by_id[key]) for key in REPEATS for i in (2,3)]
    def invoke(label, action, data):
        dest = out/(label+".json")
        if dest.exists():
            return label, "retained"
        model = EvaluationModel(config,ledger,label)
        with TemporaryDirectory() as tmp:
            tutor = Tutor(Store(Path(tmp)/"project.sqlite3"),model)
            client = Client(tutor,timeout=260)
            try:
                if action is route:
                    result = action(model,tutor,client,data,out)
                elif action is free:
                    result = action(model,data)
                else:
                    result = action(model,tutor,client,data)
            except (AssertionError, ModelError, OSError) as error:
                result = {"status":"blocked","error":str(error),"requests":model.calls}
            save_json(dest,result)
            return label,result.get("status",result.get("completed"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for future in as_completed([pool.submit(invoke,*task) for task in tasks]):
            print(*future.result(),flush=True)


if __name__ == "__main__":
    main()
