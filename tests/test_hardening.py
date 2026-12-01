"""Regression cases for failures observed in the reliability cycle."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.llm import DemoModel, RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.final_evaluation import fixture, fresh
from experiments.run import call
from experiments.scenarios import drafts
from tests.http_client import Client, request


class HardeningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "projects.sqlite3")
        self.model = RemoteModel("fixture-credential", "https://example.test", "fixture", 0, 1)
        self.tutor = Tutor(self.store, self.model)
        self.client = Client(self.tutor)

    def test_explicit_uncertainty_keeps_the_choice_with_the_learner(self):
        p = fixture(self.tutor, self.client, 0, 0, {"purpose": "Упорядочивать заметки"}, "audience")
        with patch.object(self.model, "send", return_value="Аудитория уже выбрана: руководители."):
            p = call(self.client, p, "guide", stage=0, message="Не знаю")
        self.assertNotIn("руководители", p["messages"][-1]["text"])
        self.assertIn("пользоваться", p["messages"][-1]["text"])
        self.assertNotIn("audience", p["steps"][0]["draft"])

    def test_knowledge_example_does_not_invent_external_values(self):
        p = fixture(self.tutor, self.client, 1, 3)
        with patch.object(self.model, "send", return_value="Возьми неподтверждённое число 45678."):
            p = call(self.client, p, "guide", stage=3, intent="example")
        self.assertNotIn("45678", p["messages"][-1]["text"])
        self.assertIn("подтвержд", p["messages"][-1]["text"])
        self.assertEqual(p["steps"][3]["draft"], {})

    def test_reviewer_treats_update_as_inapplicable_for_request_only_plan(self):
        p = fixture(self.tutor, self.client, 2, 3)
        data = drafts(2)[3]
        accepted = {"status": "accepted", "explanation": "Данные сообщает организатор.",
                    "next_action": "Переходи к тестированию.", "checked": ["meaning", "reasoning"],
                    "passed": ["meaning", "reasoning"], "remarks": []}
        with patch.object(self.model, "send", side_effect=[json.dumps(accepted), '{"next_question":null}']) as model:
            p = call(self.client, p, "review", stage=3, draft=data)
        self.assertNotIn("update", json.loads(model.call_args_list[0].args[1])["allowed_remark_fields"])
        self.assertEqual(p["current"], 4)

    def test_managed_external_sources_require_consistent_strategy(self):
        p = fixture(self.tutor, self.client, 1, 3)
        data = drafts(1)[3] | {"strategy": "Не нужна", "sources": "Утверждённый архив расписаний",
                                "update": "Администратор обновляет архив по пятницам"}
        revised = {"status": "revise", "explanation": "Способ доступа к архиву неизвестен.",
                   "next_action": "Укажи способ доступа.", "checked": ["meaning", "reasoning"],
                   "passed": ["reasoning"], "remarks": [{"field": "tools", "message": "Уточни доступ к архиву."}]}
        with patch.object(self.model, "send", return_value=json.dumps(revised)) as model:
            p = call(self.client, p, "review", stage=3, draft=data)
        payload = json.loads(model.call_args.args[1])
        self.assertIn("как система получает этот источник без отдельной базы", payload["knowledge_contract"])
        self.assertEqual(p["steps"][3]["status"], "revise")
        self.assertEqual(p["current"], 3)

    def test_conflict_requires_grounded_proposal_and_does_not_edit_draft(self):
        p = fixture(self.tutor, self.client, 1, 1, drafts(1)[1])
        message = "Разрешаю приостанавливать выдачу."
        initial = '{"kind":"conflict","changes":[]}'
        previous = p["steps"][1]["draft"]["allowed"]
        repaired = json.dumps({"kind":"conflict","changes":[
            {"stage":1,"field":"allowed","value":previous + ". Приостанавливать выдачу."}]})
        with patch.object(self.model, "send", side_effect=[initial, repaired, "Нужна сверка с ограничениями."]):
            result = call(self.client, p, "guide", stage=1, message=message)
        self.assertEqual(result["steps"][1]["draft"], p["steps"][1]["draft"])
        self.assertEqual(result["steps"][1]["proposal"]["changes"][0]["field"], "allowed")
        self.assertIn(previous.rstrip("."), result["steps"][1]["proposal"]["changes"][0]["value"])
        self.assertIn("Приостанавливать выдачу.", result["steps"][1]["proposal"]["changes"][0]["value"])

    def test_prior_stage_revision_has_a_target_and_can_be_dismissed(self):
        p = fixture(self.tutor, self.client, 0, 1)
        message = "Аудитория — дежурные лаборанты."
        initial = '{"kind":"correction","changes":[{"stage":0,"field":"audience","value":"Операторы"}]}'
        repaired = '{"kind":"correction","changes":[{"stage":0,"field":"audience","value":"дежурные лаборанты"}]}'
        with patch.object(self.model, "send", side_effect=[initial, repaired, "Проверь предлагаемое изменение."]):
            result = call(self.client, p, "guide", stage=1, message=message)
        proposal = result["steps"][1]["proposal"]
        self.assertEqual(proposal["changes"][0]["stage"], 0)
        result = call(self.client, result, "dismiss", stage=1, proposal=proposal["id"])
        self.assertEqual(result["steps"][0]["draft"], p["steps"][0]["draft"])
        self.assertNotIn("proposal", result["steps"][1])

    def test_bad_analysis_format_can_recover_an_explicit_prior_revision_once(self):
        p = fixture(self.tutor, self.client, 0, 1)
        patch_value = '{"changes":[{"stage":0,"field":"audience","value":"инженеры смены"}]}'
        with patch.object(self.model, "send", side_effect=["{", patch_value]) as model:
            p = call(self.client, p, "guide", stage=1, message="Поменяй аудиторию: инженеры смены")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(p["steps"][1]["proposal"]["changes"][0]["stage"], 0)
        self.assertNotEqual(p["steps"][0]["draft"]["audience"], "инженеры смены")

    def test_obvious_noise_cannot_pass_formal_review(self):
        p = fresh(self.client, 0)
        with patch.object(self.model, "review", return_value=DemoModel().review(
                {"steps": [{"draft": drafts(0)[0]}]}, 0)):
            p = call(self.client, p, "review", stage=0, draft=drafts(0)[0] | {"audience": "?!***"})
        self.assertEqual(p["current"], 0)
        self.assertEqual(p["steps"][0]["review"]["origin"], "formal")

    def test_legacy_markdown_export_redacts_old_secrets(self):
        p = fixture(self.tutor, self.client, 0, 0, drafts(0)[0] | {"inputs": "fixture-credential"})
        self.assertNotIn("fixture-credential", self.client.get(f"/api/projects/{p['id']}/export/md"))

    def test_legacy_secret_is_hidden_in_list_and_model_context(self):
        p = fresh(self.client, 0)
        state = self.store.find(p["id"])
        state["name"] = "Имя с fixture-credential"
        self.store.update(state)
        self.assertNotIn("fixture-credential", json.dumps(self.client.get("/api/projects")))
        payload = self.model.completion_payload("Системная инструкция", json.dumps(state))
        self.assertNotIn("fixture-credential", json.dumps(payload))

    def test_edit_cannot_overwrite_saved_state_during_review(self):
        p = fresh(self.client, 0)
        entered, released = Event(), Event()
        reply = []
        def review(*args):
            entered.set()
            released.wait(3)
            return DemoModel().review(*args)
        with patch.object(self.model, "review", side_effect=review), patch.object(
            self.model, "analyze", return_value={"next_question": None}
        ):
            worker = Thread(target=lambda: reply.append(call(self.client, p, "review", stage=0, draft=drafts(0)[0])))
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                current = self.client.get(f"/api/projects/{p['id']}")
                status, _, _ = request(self.tutor, "POST", f"/api/projects/{p['id']}/edit", {
                    "operation": uuid4().hex, "revision": current["revision"], "stage": 0,
                    "field": "audience", "value": "Новая аудитория"})
                self.assertEqual(status, 409)
            finally:
                released.set()
                worker.join(4)
        self.assertEqual(reply[0]["current"], 1)
