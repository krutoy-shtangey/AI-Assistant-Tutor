"""Диалог, сохранение черновиков и серверная проверка маршрута."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.llm import DemoModel, ModelError, RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.run import call, fresh, walkthrough
from experiments.scenarios import drafts
from tests.http_client import Client, request

class GuidanceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name) / "guide.sqlite3"
        self.store = Store(self.db)
        self.model = DemoModel()
        self.tutor = Tutor(self.store, self.model)
        self.client = Client(self.tutor)

    def guide(self, project, message, stage=0):
        return call(self.client, project, "guide", stage=stage, message=message)

    def test_autosave_short_answer_and_restore_without_confirming_fields(self):
        project = self.guide(fresh(self.client, 1), "Хочу создать помощника для интернет-магазина")
        self.assertEqual(project["steps"][0]["draft"]["purpose"], "помощника для интернет-магазина")
        self.assertEqual(project["questions"][0]["field"], "audience")
        self.assertEqual(project["messages"][-1]["question_field"], "audience")
        project = self.guide(project, "Покупатели")
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Покупатели")
        self.assertEqual(project["steps"][0]["status"], "draft")
        self.assertNotIn("proposal", project["steps"][0])
        reopened = Client(Tutor(Store(self.db), self.model))
        restored = reopened.get("/api/projects/" + project["id"])
        self.assertEqual(restored, project)
        self.assertEqual(restored["questions"][0]["field"], "problem")
        self.assertEqual(restored["current"], 0)

    def test_only_conflicting_update_needs_confirmation(self):
        project = self.guide(fresh(self.client, 1), "Аудитория: Покупатели")
        project = self.guide(project, "Аудитория: Сотрудники магазина")
        proposal = project["steps"][0]["proposal"]
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Покупатели")
        self.assertEqual(proposal["changes"][0]["value"], "Сотрудники магазина")
        project = call(self.client, project, "dismiss", stage=0, proposal=proposal["id"])
        self.assertNotIn("proposal", project["steps"][0])
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Покупатели")
        project = self.guide(project, "Аудитория: Сотрудники магазина")
        confirmed = project["steps"][0]["proposal"]["id"]
        project = call(self.client, project, "confirm", stage=0, proposal=confirmed, value="Выдуманное значение")
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Сотрудники магазина")

    def test_multiple_answers_advance_to_first_unanswered_question(self):
        project = self.guide(fresh(self.client, 1),
                             "Цель: Отвечать на вопросы о товарах; Аудитория: Покупатели; Название: Помощник магазина")
        draft = project["steps"][0]["draft"]
        self.assertEqual(draft["purpose"], "Отвечать на вопросы о товарах")
        self.assertEqual(draft["audience"], "Покупатели")
        self.assertEqual(draft["name"], "Помощник магазина")
        self.assertEqual(project["questions"][0]["field"], "problem")

    def test_invalid_text_and_a_question_do_not_overwrite_field(self):
        project = self.guide(fresh(self.client, 1), "Цель: Продавать товары; Аудитория: Покупатели; Проблема: Не знают цену; Запрос: Какая цена?")
        self.assertEqual(project["questions"][0]["field"], "inputs")
        started = project["steps"][0]["draft"]
        with patch.object(self.model, "analyze", wraps=self.model.analyze) as analyzer:
            project = self.guide(project, "вщашповшап")
        analyzer.assert_not_called()
        self.assertIn("Не совсем понял ответ", project["messages"][-1]["text"])
        self.assertIn("Какие сведения", project["messages"][-1]["text"])
        project = self.guide(project, "А что такое входные данные?")
        self.assertIn("ассистент получает", project["messages"][-1]["text"])
        self.assertEqual(project["steps"][0]["draft"], started)
        self.assertEqual(project["questions"][0]["field"], "inputs")
        project = self.guide(project, "Артикул")
        self.assertEqual(project["steps"][0]["draft"]["inputs"], "Артикул")

    def test_help_is_short_and_sources_only_appear_if_used(self):
        project = fresh(self.client, 0)
        project = call(self.client, project, "guide", stage=0, intent="example")
        self.assertEqual(project["messages"][-2]["text"], "Покажи пример")
        self.assertIn("Например", project["messages"][-1]["text"])
        self.assertEqual(project["messages"][-1]["sources"], [])
        project = self.guide(project, "Что такое RAG?")
        self.assertIn("поиск по документам", project["messages"][-1]["sources"][0]["title"].lower())
        self.assertNotIn("[[rag]]", project["messages"][-1]["text"])
        self.assertEqual(project["steps"][0]["draft"], {})

    def test_api_classification_uses_context_and_cannot_invent_values(self):
        model = RemoteModel("fixture-key", "https://example.test/v1", "fixture", 0, 1)
        client = Client(Tutor(self.store, model))
        project = fresh(client, 1)
        text = "Консультант по каталогу. Покупатели."
        analysis = {"kind": "answer", "changes": [
            {"stage": 0, "field": "purpose", "value": "Консультант по каталогу"},
            {"stage": 0, "field": "audience", "value": "Покупатели"},
            {"stage": 0, "field": "inputs", "value": "Придуманная информация"},
            {"stage": 1, "field": "limits", "value": "Покупатели"},
        ]}
        with patch.object(model, "send", side_effect=[json.dumps(analysis), "Такой формат подходит для проекта."]) as send:
            project = call(client, project, "guide", stage=0, message=text)
        data = json.loads(send.call_args_list[0].args[1])
        self.assertEqual(data["current_question"]["field"], "purpose")
        self.assertEqual(data["message"], text)
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Покупатели")
        self.assertEqual(project["steps"][0]["draft"]["inputs"], "")
        self.assertEqual(project["steps"][1]["draft"], {})

    def test_api_off_topic_and_uncertain_messages_are_not_committed(self):
        model = RemoteModel("fixture-key", "https://example.test/v1", "fixture", 0, 1)
        client = Client(Tutor(self.store, model))
        project = fresh(client, 1)
        for kind in ("off_topic", "incomplete", "uncertain"):
            with self.subTest(kind=kind):
                text = "Покупатели"
                analysis = {"kind": kind, "changes": [{"stage": 0, "field": "audience", "value": text}]}
                with patch.object(model, "send", side_effect=[json.dumps(analysis), "Помоги уточнить задачу."]):
                    project = call(client, project, "guide", stage=0, message=text)
                self.assertEqual(project["steps"][0]["draft"], {})
                self.assertEqual("proposal" in project["steps"][0], kind == "uncertain")
                if kind == "off_topic":
                    self.assertIn("Вернёмся к проекту", project["messages"][-1]["text"])

    def test_correction_to_accepted_stage_invalidates_dependents_only_after_confirm(self):
        project, _ = walkthrough(self.client, 1)
        before = project["steps"][0]["draft"]["audience"]
        previous_versions = list(project["versions"])
        with patch.object(self.model, "analyze", return_value={"kind": "correction", "changes": [
            {"stage": 0, "field": "audience", "value": "Сотрудники магазина"},
        ]}):
            project = self.guide(project, "Теперь аудитория — Сотрудники магазина", stage=4)
        self.assertTrue(project["completed"])
        self.assertEqual(project["steps"][0]["draft"]["audience"], before)
        project = call(self.client, project, "confirm", stage=4, proposal=project["steps"][4]["proposal"]["id"])
        self.assertEqual(project["current"], 0)
        self.assertEqual(project["steps"][0]["draft"]["audience"], "Сотрудники магазина")
        self.assertEqual(project["steps"][2]["status"], "stale")
        self.assertEqual(project["versions"][0]["text"], previous_versions[0]["text"])
        self.assertFalse(project["versions"][0]["active"])

    def test_retry_preserves_user_turn_without_duplication(self):
        project = fresh(self.client, 1)
        with patch.object(self.model, "analyze", side_effect=ModelError("Модель недоступна.")):
            project = self.guide(project, "Консультант по доставке")
        error = project["messages"][-1]
        self.assertTrue(error["error"])
        self.assertEqual(project["messages"][-2]["text"], "Консультант по доставке")
        self.assertEqual(project["steps"][0]["draft"], {})
        project = call(self.client, project, "guide", stage=0, retry=error["retry"])
        self.assertEqual(sum(m["role"] == "user" for m in project["messages"]), 1)
        self.assertEqual(project["steps"][0]["draft"]["purpose"], "Консультант по доставке")
        status, _, _ = request(self.tutor, "POST", f"/api/projects/{project['id']}/guide",
                               {"operation": "repeat-turn", "revision": project["revision"],
                                "stage": 0, "retry": error["retry"]})
        self.assertEqual(status, 409)

    def test_whole_route_and_export_with_autosave(self):
        project = fresh(self.client, 2)
        for stage, fixture in enumerate(drafts(2)):
            while question := project["questions"][stage]:
                field = question["field"]
                if question["kind"] == "collection":
                    project = call(self.client, project, "edit", stage=stage, field=field, value=fixture[field])
                else:
                    project = self.guide(project, fixture[field], stage)
                    self.assertTrue(project["steps"][stage]["draft"].get(field), (stage, field))
                    self.assertNotIn("proposal", project["steps"][stage])
            self.assertEqual(project["current"], stage)
            project = call(self.client, project, "review", stage=stage)
            self.assertEqual(project["current"], stage + 1, project["steps"][stage]["review"])
        self.assertTrue(project["completed"])
        export = self.client.get(f"/api/projects/{project['id']}/export/json")
        self.assertTrue(export["system_instruction"])
        self.assertEqual(len(export["sections"]), 5)

    def test_direct_review_still_requires_all_fields(self):
        project = fresh(self.client, 0)
        project = call(self.client, project, "review", stage=0)
        self.assertEqual(project["current"], 0)
        self.assertEqual(project["steps"][0]["review"]["origin"], "formal")
        self.assertEqual(project["steps"][0]["status"], "insufficient")

if __name__ == "__main__":
    unittest.main()
