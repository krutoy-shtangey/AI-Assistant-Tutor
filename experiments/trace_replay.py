"""Replay the latest archived route verbatim, then inspect divergent turns on their saved inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from app.learning.traceability import obligations
from app.llm import ModelError, RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.discussion_architecture_replay import stored_state
from experiments.discussion_live import write_record
from tests.http_client import Client


ROOT = Path("coursework_materials/test_results/dialogue_revision/live_acceptance")
SEGMENTS = ("", "-continued", "-route", "-after-review-fix", "-completion", "-final")


class Archive(RemoteModel):
    def __init__(self):
        super().__init__("offline-only", "https://example.invalid", "Запись YandexGPT", 0, 1)

    def load(self, entry):
        self.packets = entry.get("model_packets", [])[:]
        self.sent = []

    def open_completion(self, *args, **kwargs):
        raise AssertionError("Archive playback has no network transport")

    def send(self, system, user, *, structured=False):
        data = json.loads(user)
        operation = family(data, structured)
        self.sent.append(operation)
        if not self.packets:
            raise ModelError("В архиве отсутствует ответ на этот вызов.")
        packet = self.packets[0]
        historical = packet["request"]
        expected = family(json.loads(historical["messages"][-1]["content"]), bool(historical.get("response_format")))
        if expected != operation:
            raise ModelError("Сохранённый ответ относится к другой операции.")
        self.packets.pop(0)
        if "answer" not in packet:
            raise ModelError("В архиве зафиксирована ошибка модели.")
        return packet["answer"]


def family(data, structured):
    if "criteria" in data and ("draft" in data or "evidence" in data):
        return "review"
    if "request" in data:
        return "help-options" if structured else "help"
    return "mentor" if "saved_now" in data else "extraction"


def read(path):
    return json.loads(path.read_text())


def event(client, state, entry):
    command = entry["input"]
    stage = min(entry["before"]["current"], 4)
    payload = {"operation":uuid4().hex,"revision":state["revision"],"stage":stage}
    endpoint = command
    if command.startswith("say "):
        endpoint = "guide"
        payload["message"] = command[4:]
    elif command in {"confirm","dismiss"}:
        if not state["steps"][stage].get("proposal"):
            return state, "Связанное предложение после исправления отсутствует."
        payload["proposal"] = state["steps"][stage]["proposal"]["id"]
    elif command in {"next","status","export"}:
        return state, None
    if stage > state["current"]:
        return state, "Дальнейший этап на этой версии ещё закрыт."
    return client.post(f"/api/projects/{state['id']}/{endpoint}",payload), None


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    model = Archive()
    events = [(path,read(path)) for suffix in SEGMENTS
              for path in sorted((ROOT / ("full-route-yandex-v2"+suffix)).glob("*-turn.json"))]
    rows = []
    with TemporaryDirectory() as path:
        store = Store(Path(path)/"route.sqlite3")
        client = Client(Tutor(store,model))
        state = client.post("/api/projects",{"name":events[0][1]["before"]["name"],"discussion":True})
        state = client.post(f"/api/projects/{state['id']}/diagnostic",{
            "revision":state["revision"],"operation":uuid4().hex,"answers":{"usage":"Иногда","created":"Нет","rules":"Нет"},
            "practice":"Не знаю"})
        for number,(source,entry) in enumerate(events):
            model.load(entry)
            before = state
            state, blocked = event(client,state,entry)
            row = {"source":str(source),"input":entry["input"],"current":state["current"],"blocked":blocked,
                   "archive_packets":len(entry.get("model_packets",[])),"unused_packets":len(model.packets),"calls":model.sent,
                   "changed_stages":[i+1 for i,(a,b) in enumerate(zip(before["steps"],state["steps"])) if a["draft"]!=b["draft"]]}
            if entry["input"].startswith("say ") and not blocked:
                row["reply"] = state["messages"][-1]
            if entry["input"] == "review" and not blocked:
                row["review"] = state["steps"][entry["before"]["current"]]["review"]
            archived_stage = min(entry["before"]["current"],4)
            if blocked and archived_stage > state["current"]:
                audit_store = Store(Path(path)/f"audit-{number}.sqlite3")
                audit_store.insert(stored_state(entry["before"]))
                audit = Client(Tutor(audit_store,model))
                snap = audit.get(f"/api/projects/{entry['before']['id']}")
                examined, reason = event(audit,snap,entry)
                row["separate_snapshot"] = {"blocked":reason,"current":examined["current"],"draft":examined["steps"][archived_stage]["draft"],
                                            "review":examined["steps"][archived_stage]["review"],"calls":model.sent[:],
                                            "unused_packets":len(model.packets)}
            rows.append(row)
        export = client.get(f"/api/projects/{state['id']}/export/json")
        markdown = client.get(f"/api/projects/{state['id']}/export/md")
        archived_final = stored_state(events[-1][1]["after"])
        older_store = Store(Path(path)/"previous-completion.sqlite3")
        older_store.insert(archived_final)
        older_client = Client(Tutor(older_store,model))
        old = older_client.get(f"/api/projects/{archived_final['id']}")
        old_export = older_client.get(f"/api/projects/{archived_final['id']}/export/json")
        old_markdown = older_client.get(f"/api/projects/{archived_final['id']}/export/md")
    write_record(output/"route.json",{"turns":rows,"current":state["current"],"registry":state.get("decisions",[]),
                                     "export":export,"old_completed_project":{"current":old["current"],"export":old_export},
                                     "requirements":{stage:list(obligations(state,stage).values()) for stage in (2,3,4)}})
    (output/"draft.md").write_text(markdown,encoding="utf-8")
    (output/"previous-project-as-draft.md").write_text(old_markdown,encoding="utf-8")
    print(f"{len(events)} событий, текущий этап {state['current']+1}, {export['status']}; архивный итог — {old_export['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
