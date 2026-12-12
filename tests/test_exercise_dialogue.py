"""Regression cases for authored learning examples and their adoption."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.learning.decisions import criterion_id, projected_draft
from app.learning.course import LEVELS
from app.learning.discussion import (
    discussion_guidance, discussion_plan, example_match, example_material, exercise_question,
    reasoning_prompt, reply_with_active_question,
)
from app.llm import RemoteModel, mentor_language
from app.service import Tutor
from app.storage import Store
from tests.http_client import Client


class ExerciseDialogueTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name) / "projects.sqlite")
        self.model = RemoteModel("fixture-key", "https://example.test", "replay", 0, 1)
        self.tutor = Tutor(self.store, self.model)
        self.client = Client(self.tutor)

    def start(self, index):
        project = self.tutor.create("Музейная консервация", adaptive=True, discussion=True)
        project["level"] = "basic"
        for step in project["steps"][:index]:
            step["status"] = "accepted"
        if index == 1:
            project["steps"][index]["draft"] = {
                "limits": "Не подписывать акты", "missing": "Просить недостающий акт",
                "offtopic": "Указать, что помощник работает с музейными актами",
                "format": "Один абзац", "data": "Скан акта",
            }
        self.store.update(project)
        return self.client.get(f"/api/projects/{project['id']}")

    def send(self, project, index, **payload):
        return self.client.post(f"/api/projects/{project['id']}/guide",
                                {**payload,"stage":index,"revision":project["revision"],"operation":uuid4().hex})

    def test_function_example_acceptance_survives_restart_and_requires_own_check(self):
        action = "сверить номера на актах реставрации"
        observation = "список несовпадений со ссылками на страницы"
        reply = f"Можно {action}. Хороший результат — {observation}."
        for answer in ("Да, подходит", "Давай так", "Используй этот пример", reply, observation,
                       "Я бы сверял номера в реставрационных актах. Нужен список несовпадений и ссылки на страницы.",
                       "Давай так, но только для актов за 2024 год"):
            with self.subTest(answer=answer):
                project = self.start(1)
                payload = {"reply":reply,"example":{"criterion":"observable_behavior","action":action,"observation":observation}}
                with patch.object(self.model,"send",return_value=json.dumps(payload,ensure_ascii=False)) as provider:
                    helped = self.send(project,1,intent="hint")
                self.assertEqual(json.loads(provider.call_args.args[1])["exercise_criterion"], "observable_behavior")
                self.assertNotIn("functions", helped["steps"][1]["draft"])
                reopened = Tutor(Store(self.store.path), self.model)
                self.client = Client(reopened)
                with patch.object(self.model,"discuss",return_value={"kind":"answer","changes":[]}),                      patch.object(self.model,"respond_to_discussion",side_effect=AssertionError("Unnecessary generation")):
                    result = self.send(helped,1,message=answer)
                step = result["steps"][1]
                row, = step["draft"]["functions"]
                self.assertIn(observation,row["text"])
                if "2024" in answer:
                    self.assertIn("только для актов за 2024 год",row["text"])
                self.assertEqual(step["draft"]["format"],"Один абзац")
                self.assertEqual(step["draft"]["data"],"Скан акта")
                self.assertFalse(step["draft"].get("reasoning"))
                self.assertIsNone(step.get("proposal"))
                self.assertFalse(result["ready_for_review"])
                self.assertEqual(result["questions"][1]["criterion"],"behavior_check")
                mentor = result["messages"][-1]
                self.assertEqual(mentor["prompt"], result["questions"][1]["prompt"])
                self.assertNotIn(mentor["prompt"], mentor["text"])
                self.assertEqual(step["evidence"]["functions"][0]["example"]["turn"],helped["messages"][-1]["turn"])
                self.assertEqual(projected_draft(self.store.find(project["id"]),1)["functions"],[row])
                with patch.object(self.model,"discuss",return_value={
                    "kind":"answer","changes":[{"stage":1,"field":"reasoning","source":"current",
                                                "quote":observation,"value":observation}]
                }), patch.object(self.model,"respond_to_discussion",return_value={"reply":""}):
                    repeated = self.send(result,1,message=observation)
                self.assertFalse(repeated["steps"][1]["draft"].get("reasoning"))
                self.assertFalse(repeated["ready_for_review"])
                self.assertNotEqual(repeated["questions"][1]["prompt"],result["questions"][1]["prompt"])
                self.assertNotIn(repeated["messages"][-1]["prompt"],repeated["messages"][-1]["text"])

    def test_examples_on_other_stages_save_only_the_offered_decision(self):
        variants = [
            (0,"purpose","Сопоставлять архивные шифры с описью", None),
            (2,"role","Ты помощник архивного реставратора", None),
            (3,"strategy","Отдельная база не нужна", None),
            (4,"cases","Найди акт Р-14 за май", {"requirement":"R1","kind":"Обычный","query":"Найди акт Р-14 за май",
              "conditions":"Приложена опись","expected":"Показывает страницу с актом","success":"Назван номер страницы"}),
        ]
        for index,field,quote,case in variants:
            with self.subTest(stage=index+1):
                project = self.start(index)
                project["steps"][index]["mentor_question"] = {
                    "field":field,"criterion":criterion_id(index,field),"prompt":"Как это будет работать в твоём проекте?",
                    "kind":"text","choices":[],"origin":"exercise",
                }
                stored = self.store.find(project["id"])
                stored["steps"][index]["mentor_question"] = project["steps"][index]["mentor_question"]
                self.store.update(stored)
                project = self.client.get(f"/api/projects/{project['id']}")
                reply = "\n".join(dict.fromkeys([quote,*case.values()])) if case else quote
                help_reply = {"reply":reply,"example":{"criterion":criterion_id(index,field),"quote":quote,"case":case}}
                with patch.object(self.model,"send",return_value=json.dumps(help_reply,ensure_ascii=False)):
                    project = self.send(project,index,intent="example")
                self.assertEqual(project["messages"][-1]["exercise_example"]["field"],field)
                with patch.object(self.model,"discuss",side_effect=AssertionError("A known choice needs no request")):
                    project = self.send(project,index,message="Используй этот пример")
                self.assertTrue(project["steps"][index]["draft"][field])
                self.assertFalse(project["steps"][index]["draft"].get("reasoning"))
                self.assertEqual(project["questions"][index]["field"],"reasoning")
                mentor = project["messages"][-1]
                self.assertEqual(mentor["prompt"],project["questions"][index]["prompt"])
                self.assertNotIn(mentor["prompt"],mentor["text"])
                self.assertEqual(project["current"],index)

    def test_commentary_preserves_quoted_examples_but_not_parallel_assignments(self):
        comment = "Проверка покажет, где помощник ошибается. Пример запроса: «Где акт?»"
        aliases = [
            "Назови, чего будет не хватать в другом результате.",
            "Сформулируй обращение и укажи, что выдаст неудачу.",
            "Придумай обращение и опиши ошибку, которую остановит правило.",
            "Объясни, когда источника хватит и почему он надёжен.",
            "Укажи, какое нарушение выявит этот сценарий.",
        ]
        for index,alias in enumerate(aliases):
            with self.subTest(stage=index+1):
                question = exercise_question(index,"reasoning","Как проверишь это решение?")
                reply = f"{comment} {alias} Чем это проверишь? {question['prompt']}"
                self.assertEqual(reply_with_active_question(reply),comment)

    def test_negation_or_mismatched_metadata_is_not_consent(self):
        reply = "Попроси помощника сверить номера на актах. Видимым признаком будет список несовпадений."
        example = example_material(1,"functions",reply)
        self.assertIsNotNone(example)
        self.assertIsNone(example_match("Не нужно сверять номера на актах.",example))
        self.assertIsNone(example_match("Нет, пусть только распечатает акт.",example))
        self.assertIsNone(example_match("Да, но вместо сверки отправляем акт.",example))
        self.assertIsNone(example_match("Ты про список несовпадений?",example))
        self.assertIsNone(example_material(3,"sources","Передавать выписку",{"criterion":"knowledge.sources","quote":"Подменённый текст"}))

    def test_reasoning_example_does_not_count_as_the_learners_explanation(self):
        project = self.start(1)
        draft = project["steps"][1]["draft"]
        draft["functions"] = [{"code":"R1","text":"Сверить похожие номера и показать место расхождения"}]
        text = "Да, подходит."
        example = {"turn":"example","field":"reasoning","parts":["Открой два акта"],"value":"Открой два акта"}
        answer = {"kind":"answer","changes":[{"stage":1,"field":"reasoning","source":"current","quote":text,"value":text}]}
        plan = discussion_plan(project,1,text,answer,"answer",None,example=example)
        self.assertEqual(plan["patches"],{})
        self.assertEqual(plan["adopted_example"],"example")

    def test_adopting_an_example_republishes_an_identical_active_question(self):
        project = self.start(1)
        stored = self.store.find(project["id"])
        stored["steps"][1]["draft"]["functions"] = [{"code":"R1","text":"Сверить акт с описью"}]
        question = exercise_question(1,"reasoning",reasoning_prompt(stored,1,after_example=True))
        stored["steps"][1]["mentor_question"] = question
        quote = "Совпадение номера на акте и номера в описи показывает, что запись найдена."
        sample = {"criterion":"behavior_check","quote":quote}
        self.store.update(stored)
        project = self.client.get(f"/api/projects/{project['id']}")
        with patch.object(self.model,"send",return_value=json.dumps({"reply":quote,"example":sample},ensure_ascii=False)):
            project = self.send(project,1,intent="example")
        self.assertEqual(project["questions"][1],question)
        with patch.object(self.model,"send",side_effect=AssertionError("Approval should be local")):
            result = self.send(project,1,message="Используем этот вариант")
        self.assertEqual(result["messages"][-1]["question"],question)
        self.assertNotIn(question["prompt"],result["messages"][-1]["text"])
        self.assertFalse(result["ready_for_review"])
        self.assertFalse(result["steps"][1]["draft"].get("reasoning"))

        # A project saved by the previous version held the active question only in the step.
        stored = self.store.find(result["id"])
        for key in ("question","question_field","prompt"):
            stored["messages"][-1].pop(key)
        self.store.update(stored)
        reopened = Client(Tutor(Store(self.store.path),self.model)).get(f"/api/projects/{result['id']}")
        self.assertEqual(reopened["messages"][-1]["question"],question)
        self.assertEqual(reopened["questions"][1],question)
        self.assertNotIn("prompt",self.store.find(result["id"])["messages"][-1])

    def test_requirements_exercise_combines_turns_and_separates_two_functions(self):
        project = self.start(1)
        stored = self.store.find(project["id"])
        stored["steps"][0]["draft"].update(
            purpose="Сверять музейные акты и готовить опись сканов", queries="Составь опись сканов",
        )
        stored["steps"][1]["draft"]["functions"] = [{"code":"R1","text":"Сверять музейные акты по номеру"}]
        stored["steps"][1]["mentor_question"] = exercise_question(1,"reasoning","Что ты напишешь помощнику?")
        self.store.update(stored)
        project = self.client.get(f"/api/projects/{project['id']}")
        with patch.object(self.model,"send",side_effect=AssertionError("Locally grounded turns")):
            project = self.send(project,1,message="Составь опись сканов")
            self.assertFalse(project["ready_for_review"])
            self.assertEqual(project["questions"][1]["part"],"expected")
            project = self.send(project,1,message="Хороший ответ — опись сканов с тремя номерами.")
            self.assertTrue(project["ready_for_review"])
            project = self.send(project,1,message="Плохой ответ — список без номеров.")
        stage = project["steps"][1]
        self.assertTrue(project["ready_for_review"])
        self.assertEqual(project["current"],1)
        self.assertEqual([row["code"] for row in stage["draft"]["functions"]],["R1","R2"])
        self.assertIn("с тремя номерами",stage["draft"]["reasoning"])
        self.assertIn("без номеров",stage["draft"]["reasoning"])
        self.assertEqual(len({entry["turn"] for entry in stage["evidence"]["reasoning"]}),3)

    def test_local_reasoning_and_remote_style_depend_on_diagnostic_level(self):
        base = self.start(0)
        for index in range(5):
            with self.subTest(stage=index+1):
                basic = discussion_guidance(dict(base,level=LEVELS[0]),index,[{"field":"reasoning"}])
                experienced = discussion_guidance(dict(base,level=LEVELS[-1]),index,[{"field":"reasoning"}])
                self.assertEqual(basic.count("?"),1)
                self.assertNotEqual(basic,experienced)
        self.assertIn("Новый термин сразу объясни",mentor_language(LEVELS[0]))
        self.assertIn("Не повторяй знакомые основы",mentor_language(LEVELS[-1]))
        self.assertIn("объясни почему и как",mentor_language(LEVELS[0],detail=True))
