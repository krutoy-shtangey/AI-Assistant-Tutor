import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.learning.decisions import active_decisions
from app.llm import RemoteModel
from app.service import Tutor
from app.storage import Store
from app.validation import review_result
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from experiments.run import call
from tests.http_client import Client


class SemanticDecisionsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = RemoteModel("fixture-key", "https://example.test", "mock", 0.2, 1)
        self.tutor = Tutor(Store(Path(tmp.name)/"test.sqlite3"),self.model)
        self.client = Client(self.tutor)
        created = self.client.post("/api/projects",{"name":"Наблюдения за ночным небом","discussion":True})
        self.project = call(self.client,created,"diagnostic",answers=DIAGNOSTIC_ANSWERS,practice=PRACTICE)
        state = self.tutor.get(created["id"])
        state["steps"][0]["status"] = "accepted"
        self.tutor.save(state)
        self.project = self.tutor.view(state)

    def guide(self, text, *, changes=(), decisions=(), kind="answer", question=None):
        payload = {"kind":kind,"changes":list(changes),"decisions":list(decisions)}
        reply = {"reply":"Обсудим, как проверить поведение.","question":question}
        with patch.object(self.model,"send",side_effect=[json.dumps(payload),json.dumps(reply)]):
            self.project = call(self.client,self.project,"guide",stage=1,message=text)

    def test_explicit_policies_project_identically_from_unrelated_fields_or_no_field(self):
        statement = "Если не указано время, ассистент запросит его. На посторонние темы не отвечает."
        for section, field in (("requirements","limits"), ("knowledge","rules"), ("instruction","behavior"), (None,None)):
            with self.subTest(section=section):
                claim = {"quote":statement,"source":"current","value":statement}
                if section is None:
                    self.guide(statement,decisions=[{"quote":statement,"source":"current","meaning":statement}])
                else:
                    self.guide(statement,changes=[dict(claim,section=section,field=field)])
                draft = self.project["steps"][1]["draft"]
                self.assertEqual(draft["missing"],"Если не указано время, ассистент запросит его")
                self.assertEqual(draft["offtopic"],"На посторонние темы не отвечает")
                self.assertFalse(draft["limits"])
                self.assertFalse(self.project["steps"][3]["draft"])

    def test_model_maps_one_grounded_exercise_to_multiple_criteria_and_does_not_repeat(self):
        statement = "Для проверки: без координат помощник должен запросить их."
        self.guide(statement,question={"criterion":"missing_information_policy",
                                       "prompt":"Что сделает помощник, если не будет координат?"})
        self.assertIsNone(self.project["questions"][1])
        decision = next(item for item in self.project["decisions"] if item["destination"] == "reasoning")
        self.assertEqual(decision["criteria"],["behavior_check","missing_information_policy"])
        self.assertEqual(decision["source"][0]["quote"],statement)
        self.assertTrue(decision["source"][0]["turn"])
        # Erase the generated field value to simulate an obsolete projection.
        state = self.tutor.get(self.project["id"])
        state["steps"][1]["draft"].pop("reasoning")
        self.tutor.save(state)
        after = self.client.get(f"/api/projects/{self.project['id']}")
        self.assertEqual(after["steps"][1]["draft"]["reasoning"],statement)
        markdown = self.client.get(f"/api/projects/{self.project['id']}/export/md")
        self.assertIn(statement,markdown)

    def test_missing_policy_conflict_and_unclassified_evidence_cannot_advance(self):
        statement = ("Если не указано время, помощник запросит его. "
                     "Если не указано время, помощник выдаст ответ, не уточняя его.")
        self.guide(statement,decisions=[{"source":"current","quote":"не указано время",
                                        "meaning":"Применить условие","criteria":["unknown"]}])
        self.assertIn("missing",self.project["steps"][1]["decision_conflicts"])
        self.assertFalse(self.project["ready_for_review"])
        with patch.object(self.model,"review") as semantic_check:
            self.project = call(self.client,self.project,"review",stage=1)
        semantic_check.assert_not_called()
        self.assertEqual(self.project["steps"][1]["review"]["origin"],"formal")
        with self.assertRaisesRegex(AssertionError, "409"):
            call(self.client,self.project,"review",stage=2)
        self.guide("О сроках договоримся отдельно.",decisions=[{"source":"current",
            "quote":"О сроках договоримся отдельно.","meaning":"Сроки ещё не согласованы."}])
        stored = self.tutor.get(self.project["id"])
        candidates = [item for item in active_decisions(stored) if item["status"] == "unclassified"]
        self.assertTrue(candidates)
        self.assertFalse(any(item["current"] for item in candidates))

    def test_originally_misfiled_approved_turn_reaches_content_review(self):
        state = self.tutor.get(self.project["id"])
        previous = ("Если нет координат, запрашивает их. На посторонние вопросы не отвечает. "
                    "Для проверки: без координат должен запросить их.")
        state["messages"].append({"role":"user","stage":1,"turn":"known-turn","text":previous,
                                  "decision_evidence":True})
        stage = state["steps"][1]
        stage["draft"] = {"functions":[{"code":"R1","text":"Предлагает точку наблюдения"}],
                          "limits":"Не меняет координаты"}
        stage["evidence"] = {"limits":{"quote":"На посторонние вопросы не отвечает.","turn":"known-turn"}}
        self.tutor.save(state)
        self.project = self.tutor.view(state)
        accepted = review_result("accepted","Учебный пример содержит условия и проверку.",
                                 checked=["meaning","reasoning"],passed=["meaning","reasoning"],
                                 next_action="Продолжить.")
        with patch.object(self.model,"review",return_value=accepted) as verify:
            self.project = call(self.client,self.project,"review",stage=1)
        verify.assert_called_once()
        self.assertEqual(self.project["current"],2)
        self.assertIn("запрашивает",self.project["steps"][1]["draft"]["missing"])
