"""Measure request envelopes by replaying the YandexGPT archive locally."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.service import Tutor
from app.storage import Store
from experiments.discussion_architecture_replay import RecordedModel, stored_state
from experiments.discussion_live import OUT, read, write_record
from experiments.run import call
from tests.http_client import Client


class EnvelopeRecorder(RecordedModel):
    def __init__(self):
        super().__init__()
        self.url = "https://ai.api.cloud.yandex.net/v1/chat/completions"
        self.envelopes = []

    def send(self, system, user, *, structured=False):
        payload = self.completion_payload(system, user, structured=structured)
        try:
            data = json.loads(user)
        except ValueError:
            data = {}
        operation = ("review" if "criterion_ids" in data else "help" if "request" in data
                     else "teaching" if "saved_now" in data else "extract")
        self.envelopes.append({
            "operation":operation, "system_chars":len(system), "user_chars":len(user),
            "payload_bytes":len(json.dumps(payload,ensure_ascii=False).encode()),
            "roles":[item["role"] for item in payload["messages"]],
            "fields":sorted(data), "structured":structured,
        })
        return super().send(system,user,structured=structured)


def archives():
    for path in sorted(OUT.rglob("*.json")):
        relative = path.relative_to(OUT)
        if (relative.parts[0] in {"architecture","yandex_adaptation"} or
                path.parent.name in {"chrome_replay","chrome_context_replay","offline"}):
            continue
        row = read(path)
        if not isinstance(row, dict) or not isinstance(row.get("before"), dict) or not row.get("after"):
            continue
        if not isinstance(row["before"].get("current"), int) or row["before"]["current"] >= 5:
            continue
        action = row.get("action") or {}
        raw = row.get("input") or action.get("say")
        if "live_acceptance" in relative.parts:
            if raw == "review":
                yield relative,row,"review",None
            elif isinstance(raw,str) and raw.startswith("say "):
                yield relative,row,"guide",raw[4:]
        elif isinstance(raw,str) and raw:
            yield relative,row,"guide",raw
        elif action.get("review"):
            yield relative,row,"review",None


def audit():
    rows = []
    with TemporaryDirectory() as tmp:
        for index,(relative,record,operation,message) in enumerate(archives()):
            model = EnvelopeRecorder()
            model.load(record)
            row = {"source":str(relative),"stage":record["before"]["current"]+1,"operation":operation,
                   "packets":len(model.records),"adaptations":model.adaptations}
            rows.append(row)
            if not model.records:
                continue
            before = record["before"]
            store = Store(Path(tmp)/f"{index}.sqlite3")
            store.insert(stored_state(before))
            client = Client(Tutor(store,model))
            after = call(client,before,operation,stage=before["current"],
                         **({"message":message} if operation == "guide" else {}))
            row.update(envelopes=model.envelopes, unused_packets=len(model.records),
                       changes=[n+1 for n,step in enumerate(after["steps"])
                                if step["draft"] != before["steps"][n]["draft"]])
            if operation == "guide":
                row["notice"] = after["messages"][-1].get("notice")
            else:
                review = after["steps"][before["current"]]["review"] or {}
                row["review_origin"] = review.get("origin")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows = audit()
    write_record(args.out,rows)
    print(len(rows),Counter(item["operation"] for row in rows for item in row.get("envelopes",[])))
