"""Регрессии короткого маршрута и совместимости сохранённых проектов."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from app.llm import DemoModel
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import SCENARIOS, walkthrough
from experiments.scenarios import diagnostic, drafts
from tests.http_client import Client


class AdaptiveRouteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / "adaptive.sqlite")
        self.client = Client(Tutor(self.store, DemoModel()))

    def send(self, project, endpoint, **payload):
        return self.client.post(f"/api/projects/{project['id']}/{endpoint}", {
            "revision": project["revision"], "operation": uuid4().hex, **payload,
        })

    def test_seven_projects_finish_without_technical_questions(self):
        for name, answers in SCENARIOS.items():
            with self.subTest(name=name):
                result = walkthrough(self.client, name, answers, modern=True)
                self.assertEqual(result["main_questions"], 12)
                self.assertEqual(len(result["export"]["sections"]), 5)
                self.assertTrue(result["export"]["system_instruction"])
                self.assertNotIn("идентификатор", " ".join(item["question"] for item in result["dialogue"]))

    def test_vague_answer_and_junk_do_not_fill_a_decision(self):
        p = self.client.post("/api/projects", {"name": "Английский", "adaptive": True})
        p = self.send(p, "diagnostic", **{**diagnostic(1), "idea": SCENARIOS["Английский"]["purpose"]})
        p = self.send(p, "guide", stage=0, message="я")
        self.assertEqual(p["steps"][0]["draft"]["audience"], "Автор проекта (для личного использования)")
        for answer in ("тяжело", "вщашповшап", "мне в ответ должен ответить чтото"):
            p = self.send(p, "guide", stage=0, message=answer)
            self.assertFalse(p["steps"][0]["draft"].get("output"))
            self.assertEqual(p["questions"][0]["field"], "output")

    def test_existing_project_opens_on_short_route_preserving_draft(self):
        p = self.client.post("/api/projects", {"name": "Старый проект"})
        p = self.send(p, "diagnostic", **diagnostic(1))
        p = self.send(p, "save", stage=0, draft={"purpose": "Помощник по каталогу", "audience": "Покупатели"})
        old_draft = p["steps"][0]["draft"]
        p = self.send(p, "adapt")
        restored = Client(Tutor(self.store, DemoModel())).get("/api/projects/" + p["id"])
        self.assertTrue(restored["adaptive"])
        self.assertEqual(restored["steps"][0]["draft"], old_draft)
        self.assertEqual(restored["questions"][0]["field"], "output")

    def test_explicitly_cleared_suggestion_stays_empty_when_checked(self):
        project = self.client.post("/api/projects", {"name": "Справочник", "adaptive": True})
        project = self.send(project, "diagnostic", **diagnostic(1))
        draft = drafts(0)[0]
        # A partial submission can still receive a suggested technical field.
        del draft["inputs"]
        project = self.send(project, "save", stage=0, draft=draft)
        self.assertTrue(project["steps"][0]["draft"]["inputs"])
        project = self.send(project, "edit", stage=0, field="inputs", value="")
        project = self.send(project, "review", stage=0)
        step = project["steps"][0]
        self.assertEqual(step["draft"]["inputs"], "")
        self.assertEqual(step["review"]["origin"], "formal")
        self.assertEqual(step["status"], "insufficient")
        self.assertEqual(project["current"], 0)
