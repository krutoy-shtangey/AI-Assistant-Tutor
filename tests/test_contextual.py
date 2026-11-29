"""Проверки нейтральной диагностики и контракта планирования вопроса."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from app.learning.diagnostics import assess
from app.llm import RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from tests.http_client import Client


class ContextualTutorTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = RemoteModel("fixture-key", "https://example.test/v1", "fixture", 0, 1)
        self.client = Client(Tutor(Store(Path(folder.name) / "test.sqlite"), self.model))
        self.project = self.client.post("/api/projects", {"name": "YouTube", "adaptive": True})
        self.project = self.send("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)

    def send(self, action, **payload):
        return self.client.post(f"/api/projects/{self.project['id']}/{action}", {
            "revision": self.project["revision"], "operation": uuid4().hex, **payload,
        })

    def guide(self, message, plan):
        with patch.object(self.model, "send", side_effect=[json.dumps(plan, ensure_ascii=False), "Учту задачу."]) as send:
            self.project = self.send("guide", stage=0, message=message)
        return json.loads(send.call_args_list[0].args[1])

    def test_practice_limits_self_assessment_and_quiz_has_four_questions(self):
        confident = dict(usage="Регулярно", created="Да, уже есть опыт", rules="Да, знаю")
        self.assertEqual(assess(confident, "Не знаю"), (0, 0))
        self.assertEqual(assess(confident, "Не исправляй ошибки и не объясняй их."), (0, 0))
        self.assertEqual(assess(confident, PRACTICE), (2, 2))
        steps = self.client.get("/api/course")["diagnostic_steps"]
        self.assertEqual(len(steps), 4)
        self.assertNotIn("цен", " ".join(step["label"] for step in steps).casefold())

    def test_provider_chooses_topic_and_order_and_uses_contextual_short_answers(self):
        purpose = "анализировать просмотры и рекомендовать темы YouTube"
        inputs = {
            "field": "inputs", "prompt": "Какие данные канала анализировать?",
            "choices": ["Просмотры", "Удержание", "Тематика"],
        }
        self.guide(purpose, {"kind": "answer", "changes": [
            {"stage": 0, "field": "purpose", "value": purpose},
        ], "next_question": inputs})
        self.assertEqual(self.project["questions"][0]["field"], "inputs")
        context = self.guide("Всё вместе", {"kind": "answer", "changes": [
            {"stage": 0, "field": "inputs", "value": "Всё вместе"},
        ], "next_question": {"field": "audience", "prompt": "Кто будет смотреть отчёты канала?"}})
        self.assertEqual(context["level"], "Базовый")
        self.assertTrue(any(turn["text"] == purpose for turn in context["recent"]))
        self.assertEqual(self.project["steps"][0]["draft"]["inputs"], "Просмотры, Удержание, Тематика")
        self.guide("Я", {"kind": "incomplete", "changes": [],
                         "next_question": {"field": "audience", "prompt": "Кто будет смотреть отчёты канала?"}})
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], "Автор проекта (для личного использования)")
        self.assertEqual(self.project["questions"][0]["field"], "output")

    def test_planner_skips_decisions_extracted_from_earlier_turns(self):
        text = "Помощник для игры; в ответ три смешные идеи"
        self.guide(text, {"kind": "answer", "changes": [
            {"stage": 0, "field": "purpose", "value": "Помощник для игры"},
        ], "next_question": {"field": "audience", "prompt": "Кто будет играть с помощником?"}})
        self.guide("Друзья", {"kind": "answer", "changes": [
            {"stage": 0, "field": "audience", "value": "Друзья"},
            {"stage": 0, "field": "output", "value": "три смешные идеи"},
        ], "next_question": {"field": "output", "prompt": "Что должно быть в ответе?"}})
        self.assertIsNone(self.project["questions"][0])
        self.assertEqual(self.project["steps"][0]["draft"]["output"], "три смешные идеи")
        self.assertEqual(self.project["current"], 0)
