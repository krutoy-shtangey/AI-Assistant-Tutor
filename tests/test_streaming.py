"""Проверка передачи SSE, резервного ответа и завершения потока."""

from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from urllib.error import HTTPError
from uuid import uuid4
import unittest
from unittest.mock import patch

from app.llm import DemoModel, ModelError, RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.run import fresh
from tests.http_client import Client, request

def event(data):
    return ("data: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode()

def completion(text):
    return json.dumps({"choices": [{"message": {"content": text}}]}, ensure_ascii=False).encode()

def delta(text):
    return event({"choices": [{"delta": {"content": text}}]})

class ProviderReply(BytesIO):
    def __init__(self, content_type, body):
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type

def decode(body):
    matches = []
    for record in body.decode().strip().split("\n\n"):
        event_line, data = record.split("\n", 1)
        matches.append((event_line.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return matches

class StreamingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name) / "stream.sqlite")
        self.model = RemoteModel("fixture-key", "https://example.test/v1", "test-model", 0, 1)
        self.tutor = Tutor(self.store, self.model)
        self.project = fresh(Client(self.tutor), 1)
        self.path = f"/api/projects/{self.project['id']}"
        self.payload = {"operation": uuid4().hex, "revision": self.project["revision"], "stage": 0,
                        "message": "Консультант по каталогу"}
        self.analysis = {"kind": "answer", "changes": [
            {"stage": 0, "field": "purpose", "value": self.payload["message"]},
        ]}

    def analyze(self, result=None):
        return ProviderReply("application/json", completion(json.dumps(result or self.analysis)))

    def stream_request(self, tutor=None):
        status, headers, body = request(tutor or self.tutor, "POST", self.path + "/guide-stream", self.payload)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["Content-Type"])
        return decode(body)

    def test_model_stream_uses_real_delta_protocol_and_autosaves_on_finish(self):
        reply = ProviderReply("text/event-stream", b":keepalive\n\n" + delta("## Начало\n") +
                              delta("И ещё ") + delta("текст.") + b"data: [DONE]\n\n")
        with patch.object(self.model.opener, "open", side_effect=[self.analyze(), reply]) as opener:
            events = self.stream_request()
        kinds = [name for name, _ in events]
        self.assertEqual(kinds[0], "started")
        self.assertTrue(all(name == "delta" for name in kinds[1:-1]))
        self.assertGreater(len(kinds), 3)
        self.assertEqual(kinds[-1], "done")
        sent = [json.loads(call.args[0].data) for call in opener.call_args_list]
        self.assertNotIn("stream", sent[0])
        self.assertTrue(sent[1]["stream"])
        final = events[-1][1]
        self.assertEqual(final["messages"][-1]["text"], "## Начало\nИ ещё текст.")
        self.assertEqual(final["steps"][0]["draft"]["purpose"], self.payload["message"])
        self.assertEqual(final["questions"][0]["field"], "audience")

    def test_demo_autosaves_silently_and_buffers_requested_explanations(self):
        tutor = Tutor(self.store, DemoModel())
        events = self.stream_request(tutor)
        self.assertEqual([kind for kind, _ in events], ["started", "done"])
        project = events[-1][1]
        self.assertEqual(project["steps"][0]["draft"]["purpose"], self.payload["message"])
        self.assertEqual(project["messages"][-1]["text"], "")
        self.assertEqual(project["messages"][-1]["prompt"], project["questions"][0]["prompt"])

        self.payload.update(operation="show-example", revision=project["revision"], intent="example")
        events = self.stream_request(tutor)
        self.assertEqual([kind for kind, _ in events], ["started", "buffered", "done"])

    def test_unsupported_provider_stream_retries_once_without_streaming(self):
        disabled = HTTPError(self.model.url, 400, "unsupported", {}, BytesIO(b'{"message":"stream unsupported"}'))
        ready = ProviderReply("application/json", completion("Готовый ответ."))
        with patch.object(self.model.opener, "open", side_effect=[self.analyze(), disabled, ready]) as opener:
            events = self.stream_request()
        self.assertEqual([kind for kind, _ in events], ["started", "buffered", "done"])
        self.assertEqual(events[1][1]["text"], "Готовый ответ.")
        self.assertNotIn("stream", json.loads(opener.call_args_list[-1].args[0].data))

    def test_provider_returning_json_to_stream_request_is_not_charged_twice(self):
        ready = ProviderReply("application/json", completion("Готовый ответ в JSON."))
        with patch.object(self.model.opener, "open", side_effect=[self.analyze(), ready]) as opener:
            events = self.stream_request()
        self.assertEqual([kind for kind, _ in events], ["started", "buffered", "done"])
        self.assertEqual(events[1][1]["text"], "Готовый ответ в JSON.")
        self.assertEqual(opener.call_count, 2)

    def test_interrupted_api_preserves_partial_text_but_no_structured_changes(self):
        partial = ProviderReply("text/event-stream", delta("Уже начал. ") + event({"error": {"type": "provider"}}))
        with patch.object(self.model.opener, "open", side_effect=[self.analyze(), partial]) as opener:
            events = self.stream_request()
        self.assertEqual(opener.call_count, 2)
        self.assertEqual([kind for kind, _ in events], ["started", "delta", "done"])
        final = events[-1][1]
        self.assertEqual(final["messages"][-1]["text"], "Уже начал.")
        self.assertTrue(final["messages"][-1]["error"])
        self.assertEqual(final["messages"][-1]["retry"], final["messages"][-2]["turn"])
        self.assertEqual(final["steps"][0]["draft"], {})

    def test_retry_reuses_extraction_and_replaces_failed_reply(self):
        partial = ProviderReply("text/event-stream", delta("Начало. ") + event({"error": {}}))
        finished = ProviderReply("text/event-stream", delta("Теперь готово. ") + b"data: [DONE]\n\n")
        with patch.object(self.model.opener, "open", side_effect=[self.analyze(), partial, finished]) as opener:
            failed = self.stream_request()[-1][1]
            self.assertNotIn("_guide_retry", failed)
            self.payload = {"operation": uuid4().hex, "revision": failed["revision"], "stage": 0,
                            "retry": failed["messages"][-1]["retry"]}
            events = self.stream_request()
        self.assertEqual(opener.call_count, 3)
        self.assertTrue(events[0][1]["retry"])
        project = events[-1][1]
        self.assertEqual([m["role"] for m in project["messages"] if m.get("turn")], ["user", "tutor"])
        self.assertEqual(project["steps"][0]["draft"]["purpose"], "Консультант по каталогу")
        self.assertNotIn("_guide_retry", self.store.find(project["id"]))

    def test_source_markers_and_configured_key_never_reach_stream(self):
        self.payload["intent"] = "simple"
        reply = ProviderReply("text/event-stream", delta("Материал [[") + delta("rag]] [[0]] ") +
                              delta("fixture-") + delta("key.") + b"data: [DONE]\n\n")
        with patch.object(self.model.opener, "open", side_effect=[self.analyze({"kind": "explain", "changes": []}), reply]):
            events = self.stream_request()
        raw = json.dumps(events, ensure_ascii=False)
        self.assertNotIn("[[rag]]", raw)
        self.assertNotIn("[[0]]", raw)
        self.assertNotIn("fixture-key", raw)

    def test_stop_ends_upstream_iteration_and_keeps_message_for_retry(self):
        arrived = Event()
        closed = Event()
        def produce(_system, _prompt, cancelled):
            try:
                yield "Начало ответа. "
                arrived.set()
                gate.wait(3)
                if not cancelled():
                    yield "Это не должно появиться."
            finally:
                closed.set()
        gate = Event()
        with patch.object(self.model, "analyze", return_value=self.analysis), patch.object(self.model, "stream", side_effect=produce):
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(self.stream_request)
                try:
                    self.assertTrue(arrived.wait(2))
                    stop = Client(self.tutor).post(self.path + "/guide-stop", {"operation": self.payload["operation"]})
                    self.assertTrue(stop["stopped"])
                finally:
                    gate.set()
                events = result.result(timeout=3)
        self.assertTrue(closed.is_set())
        final = events[-1][1]
        self.assertTrue(final["messages"][-1]["stopped"])
        self.assertEqual(final["messages"][-1]["text"], "Начало ответа.")
        self.assertEqual(final["steps"][0]["draft"], {})

    def test_validation_errors_before_sse_are_returned_as_json(self):
        result, headers, _ = request(self.tutor, "POST", self.path + "/guide-stream",
                                     {**self.payload, "stage": 4})
        self.assertEqual(result, 409)
        self.assertIn("application/json", headers["Content-Type"])

if __name__ == "__main__":
    unittest.main()
