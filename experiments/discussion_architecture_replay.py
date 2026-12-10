"""Replay captured YandexGPT packets using a model adapter with no transport."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.learning.discussion import DECISION_SECTIONS
from app.llm import ModelError, RemoteModel
from app.service import Tutor
from app.storage import Store
from app.validation import review_result
from experiments.discussion_comprehensive import fresh
from experiments.discussion_live import OUT, read, write_record
from experiments.run import call
from tests.http_client import Client


ORIGINAL = OUT / "comprehensive"
TARGET = OUT / "architecture"


class RecordedModel(RemoteModel):
    def __init__(self):
        super().__init__("local-replay", "https://example.test", "Записанный YandexGPT", 0, 1)

    def load(self, entry):
        self.records = deepcopy(entry.get("model_responses") or [])
        self.adaptations = []
        if not self.records and isinstance(entry.get("model_response"), str):
            raw = entry["model_response"]
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            self.records = [{"structured":isinstance(body,dict), "text":raw}]
        if self.records and self.records[0]["structured"]:
            try:
                body = json.loads(self.records[0]["text"])
            except ValueError:
                return
            if not isinstance(body, dict):
                return
            if isinstance(body.get("decisions"), dict):
                converted = [{**claim, "section":section, "field":field}
                             for section,fields in body.pop("decisions").items() if isinstance(fields,dict)
                             for field,items in fields.items() if isinstance(items,list)
                             for claim in items if isinstance(claim,dict)]
                body["changes"] = converted
                self.adaptations.append("grouped to flat")
            for change in body.get("changes", []):
                if isinstance(change, dict) and "section" not in change:
                    stage = change.get("stage")
                    if type(stage) is int and 0 <= stage < len(DECISION_SECTIONS):
                        change["section"] = DECISION_SECTIONS[stage]
                        self.adaptations.append("numeric stage to section")
            if len(self.records) == 1 and body.get("kind") and isinstance(body.get("reply"),str):
                second = {key:body.pop(key) for key in ("reply", "question") if key in body}
                self.records.append({"structured":True, "text":json.dumps(second,ensure_ascii=False)})
                self.adaptations.append("legacy combined packet")
            self.records[0]["text"] = json.dumps(body,ensure_ascii=False)

    def open_completion(self, *args, **kwargs):
        raise AssertionError("Offline replay cannot open a connection")

    def send(self, system, user, *, structured=False):
        if not self.records or self.records[0]["structured"] != structured:
            raise ModelError("В старом журнале нет пакета для этой ветви.")
        return self.records.pop(0)["text"]


def stored_state(view):
    state = {key:deepcopy(value) for key,value in view.items()
             if key not in {"current","completed","questions","ready_for_review","review_guidance"}}
    state["operations"] = []
    return state


def replay_corpus(target):
    case_rows = []
    for path in sorted(OUT.rglob("*.json")):
        relative = path.relative_to(OUT)
        if relative.parts[0] == "architecture" or path.parent.name in {"chrome_replay","chrome_context_replay","offline"}:
            continue
        data = read(path)
        if isinstance(data,dict) and data.get("before") and data.get("after"):
            message = data.get("input") or (data.get("action") or {}).get("say")
            if message:
                case_rows.append((relative,data,message))
    summary = []
    with TemporaryDirectory() as tmp:
        for i,(relative,data,message) in enumerate(case_rows):
            model = RecordedModel()
            model.load(data)
            before = data["before"]
            if not model.records:
                summary.append({"source":str(relative),"status":"raw_packets_missing"})
                continue
            store = Store(Path(tmp) / f"{i}.sqlite3")
            store.insert(stored_state(before))
            client = Client(Tutor(store,model))
            after = call(client,before,"guide",stage=before["current"],message=message)
            summary.append({"source":str(relative),"status":"adapted" if model.adaptations else "exact_packets",
                "remaining_packets":len(model.records), "adaptations":model.adaptations,
                "error":after["messages"][-1].get("notice"),
                "question":after["questions"][before["current"]],
                "changed_sections":[stage for stage,step in enumerate(after["steps"])
                                    if step["draft"] != before["steps"][stage]["draft"]]})
    write_record(target/"corpus.json",summary)


def replay_original(target):
    cases = read(OUT/"scenarios.json")
    model = RecordedModel()
    with TemporaryDirectory() as tmp:
        client = Client(Tutor(Store(Path(tmp)/"original.sqlite3"),model))
        for case in cases:
            project = fresh(client,case)
            for i,text in enumerate(case["messages"],1):
                name = f"{case['id']}-{i}.json"
                source = next(ORIGINAL/folder/name for folder in ("pilot","remaining")
                              if (ORIGINAL/folder/name).exists())
                original = read(source)
                model.load(original)
                project = call(client,project,"guide",stage=0,message=text)
                write_record(target/name,{"source":str(source.relative_to(OUT)), "expected":case["expect"],
                    "input":text,"after":project,"before_fixes":original["after"],"unused_packets":len(model.records)})


def replay_chrome(target):
    from playwright.sync_api import expect, sync_playwright
    from experiments.browser_check import server
    from experiments.discussion_context_browser import new_project

    class BrowserModel(RecordedModel):
        def review(self, project, index):
            if self.records:
                return super().review(project,index)
            assert index == 1
            draft = project["steps"][index]["draft"]
            assert all(draft.get(field) for field in ("missing","offtopic","reasoning"))
            return review_result("accepted","Локальный проверяющий увидел три решения.",
                                 checked=["meaning","reasoning"],passed=["meaning","reasoning"],next_action="Продолжить.")

    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        model = BrowserModel()
        with server(Path(tmp)/"chrome.sqlite3",model) as base:
            browser = pw.chromium.launch(channel="chrome")
            for key, title in (("A","Уход за улитками в учебном кабинете"), ("B","Подготовка радиосвязи любительской регаты")):
                page = browser.new_page(viewport={"width":1440,"height":920}, accept_downloads=True)
                pid = new_project(page,base,title)
                for path in sorted((ORIGINAL/"chrome").glob(f"{key}-??-*.json")):
                    data = read(path)
                    model.load(data)
                    action = data["action"]
                    if "say" in action:
                        with page.expect_response(lambda r:r.url.endswith("/guide-stream")):
                            box = page.get_by_role("textbox",name="Ваш ответ или вопрос")
                            box.fill(action["say"])
                            box.press("Enter")
                        expect(page.get_by_role("button",name="Отправить",exact=True)).to_be_enabled()
                    elif action.get("review"):
                        with page.expect_response(lambda r:r.url.endswith("/review")):
                            page.get_by_role("button",name="Проверить мой ответ").click()
                        next_stage = page.get_by_role("button",name="Следующий этап",exact=True)
                        next_stage.click()
                    state = page.request.get(f"{base}/api/projects/{pid}").json()
                    write_record(target/path.name, state)
                export = page.request.get(f"{base}/api/projects/{pid}/export/json").json()
                write_record(target/f"{key}-export.json",export)
                page.screenshot(path=target/f"{key}.png")
                page.close()
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("api","chrome"))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    out = args.out or TARGET / args.mode
    out.mkdir(parents=True)
    write_record(out/"manifest.json",{"mode":args.mode, "paid_requests":0,
                 "app":{str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path("app").rglob("*"))
                        if p.suffix in {".js", ".css", ".py", ".html"}}})
    if args.mode == "api":
        replay_original(out)
        replay_corpus(out)
    else:
        replay_chrome(out)


if __name__ == "__main__":
    main()
