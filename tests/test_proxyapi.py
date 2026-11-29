import io
import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from app.llm import InvalidModelResponse, ModelError, RemoteModel, TransportError, context
from experiments.proxyapi_walkthrough import MODEL, URL, MeteredModel, price


class ProxyApiTests(unittest.TestCase):
    def setUp(self):
        self.model = RemoteModel("fixture-secret", URL, MODEL, 0.3, 60)

    def test_json_mode_applies_only_to_structured_proxy_requests(self):
        with patch.object(self.model.opener, "open", return_value=io.BytesIO(json.dumps({
            "choices": [{"message": {"content": '{"kind":"answer","changes":[]}'}}],
        }).encode())) as call:
            self.model.send("system", "user", structured=True)
        request = call.call_args.args[0]
        self.assertEqual(json.loads(request.data)["response_format"], {"type": "json_object"})
        self.assertNotIn("response_format", self.model.completion_payload("system", "user", stream=True))
        other = RemoteModel("fixture-secret", "https://example.test", MODEL, 0.3, 60)
        self.assertNotIn("response_format", other.completion_payload("system", "user", structured=True))

    def test_generated_commentary_cannot_become_project_evidence(self):
        project = {"adaptive": True, "level": "Базовый", "idea": "", "steps": [{"draft": {}}],
                   "messages": [{"role": "tutor", "stage": 0, "text": "Канал о кулинарии.",
                                 "prompt": "Кто будет пользоваться аналитикой?", "question_field": "audience"},
                                {"role": "user", "stage": 0, "text": "Я"}]}
        recent = context(project, 0)["recent"]
        self.assertEqual(recent[0]["prompt"], "Кто будет пользоваться аналитикой?")
        self.assertNotIn("text", recent[0])
        self.assertEqual(recent[1]["text"], "Я")

    def test_truncated_json_is_rejected_even_when_parseable(self):
        with patch.object(self.model.opener, "open", return_value=io.BytesIO(
            b'{"choices":[{"finish_reason":"length","message":{"content":"{}"}}]}'
        )):
            with self.assertRaises(InvalidModelResponse):
                self.model.send("system", "user", structured=True)

    def test_only_confirmed_connection_timeout_is_retried(self):
        with patch("app.llm.sleep") as sleep, patch.object(
            self.model.opener, "open", side_effect=TransportError("connect", True)
        ) as opener:
            with self.assertRaises(TransportError) as caught:
                self.model.send("system", "user")
            self.assertEqual(caught.exception.phase, "connect")
            self.assertEqual(opener.call_count, 2)
            sleep.assert_called_once_with(0.5)

        with patch.object(self.model.opener, "open", side_effect=TimeoutError()) as opener:
            with self.assertRaises(TransportError) as caught:
                self.model.send("system", "user")
            self.assertEqual(caught.exception.phase, "headers")
            opener.assert_called_once()

    def test_read_timeout_never_resends_post(self):
        with patch.object(self.model.opener, "open", return_value=io.BytesIO()) as opener:
            with patch.object(self.model, "read_packet", side_effect=TimeoutError()):
                with self.assertRaises(TransportError) as caught:
                    self.model.send("system", "user")
            self.assertEqual(caught.exception.phase, "body")
            opener.assert_called_once()

    def test_live_budget_stops_before_opening_next_request(self):
        model = MeteredModel(self.model, Decimal("0.07"))
        with patch.object(model.opener, "open", side_effect=TimeoutError()) as open_request:
            for _ in range(2):
                with self.assertRaises(ModelError):
                    model.send("system", "user")
        self.assertEqual(open_request.call_count, 1)
        self.assertGreater(model.exposure(), 0)
        self.assertEqual(model.report()["requests_with_usage"], 0)

    def test_live_budget_uses_reported_usage(self):
        model = MeteredModel(self.model, Decimal("0.07"))
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}],'
                              b'"usage":{"prompt_tokens":100,"completion_tokens":40}}')
        with patch.object(model.opener, "open", return_value=response):
            model.send("system", "user")
        self.assertEqual(model.exposure(), price(100, 40))
        self.assertEqual(model.report()["output_tokens"], 40)
