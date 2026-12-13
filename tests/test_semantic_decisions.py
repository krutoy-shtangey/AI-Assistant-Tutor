import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.learning.decisions import active_decisions, persist_decisions
from app.learning.discussion import model_context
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

    def test_existing_boundary_answers_replace_the_copied_missing_policy(self):
        state = self.tutor.get(self.project["id"])
        copied = "спросить у владельца, что делать"
        state["steps"][1]["draft"].update(limits=copied,missing=copied)
        persist_decisions(state,1,{"limits":copied,"missing":copied},{})
        first = "Он не должен отправлять черновики без моего согласия."
        second = "Он должен искать только в приложенных файлах, другие источники использовать нельзя."
        for turn, text in (("first",first),("second",second)):
            state["messages"].append({"stage":1,"role":"user","text":text,"turn":turn,"decision_evidence":True})
        state["steps"][2]["status"] = "stale"
        persist_decisions(state,2,{"limits":first},{"limits":{"turn":"first","quote":first,"source":"current"}})
        self.tutor.save(state)
        result = self.tutor.get(state["id"])
        self.assertEqual(result["steps"][1]["draft"]["limits"].splitlines(),[first.rstrip("."),second.rstrip(".")])
        self.assertEqual(result["steps"][1]["draft"]["missing"],copied)
        boundary = next(item for item in active_decisions(result)
                        if item["stage"] == 1 and item["destination"] == "limits" and item["current"])
        self.assertEqual([proof["turn"] for proof in boundary["source"]],["first","second"])
        self.assertEqual(boundary["criteria"],["project_boundary"])

    def test_new_independent_boundary_is_kept_but_replacing_the_same_rule_needs_confirmation(self):
        first = "Он не должен отправлять черновики."
        second = "Он должен искать только в приложенных файлах."
        self.guide(first)
        self.guide(second)
        current = self.project["steps"][1]["draft"]["limits"]
        self.assertEqual(current.splitlines(),[first,second])
        self.guide("Он должен искать только в публичном реестре.")
        stage = self.project["steps"][1]
        self.assertEqual(stage["draft"]["limits"],current)
        change = stage["proposal"]["changes"][0]
        self.assertEqual(change["value"].splitlines(),[first,"Он должен искать только в публичном реестре."])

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

    def test_confirm_and_dismiss_leave_only_the_current_rule_in_learning_context(self):
        first = "Если не указано время, ассистент запросит его."
        second = "Если не указано время, остановит обработку."
        rejected = "Если не указано время, сообщит о пропуске."
        independent = "На посторонние темы не отвечает."
        self.guide(f"{first} {independent}")
        self.guide(second,kind="correction")
        proposal = self.project["steps"][1]["proposal"]["id"]
        self.project = call(self.client,self.project,"confirm",stage=1,proposal=proposal)
        self.guide(rejected,kind="correction")
        proposal = self.project["steps"][1]["proposal"]["id"]
        self.project = call(self.client,self.project,"dismiss",stage=1,proposal=proposal)
        state = self.tutor.get(self.project["id"])
        self.assertEqual(self.project["steps"][1]["draft"]["missing"],second.rstrip("."))
        export = self.client.get(f"/api/projects/{self.project['id']}/export/md")
        context = model_context(state,1,"Продолжим",None,"new-turn",None)
        facts = json.dumps(context,ensure_ascii=False)
        for obsolete in (first.rstrip("."), rejected.rstrip(".")):
            self.assertNotIn(obsolete,facts)
            self.assertNotIn(obsolete,export)
        self.assertIn(second.rstrip("."),facts)
        self.assertIn(second.rstrip("."),export)
        self.assertIn(independent, facts)
        with self.assertRaisesRegex(AssertionError,"409"):
            call(self.client,self.project,"confirm",stage=1,proposal=proposal)

    def test_duplicate_operation_and_unclassified_claim_after_restart_and_project_isolation(self):
        text = "Модуль запускается по воскресеньям."
        answer = {"kind":"answer","decisions":[{"source":"current","quote":text,"criteria":[]}]}
        operation = uuid4().hex
        route = f"/api/projects/{self.project['id']}/guide"
        request = {"revision":self.project["revision"],"operation":operation,"stage":1,"message":text}
        with patch.object(self.model,"send",side_effect=[json.dumps(answer),'{"reply":"Услышал."}']):
            first = self.client.post(route,request)
        self.tutor = Tutor(Store(self.tutor.store.path),self.model)
        self.client = Client(self.tutor)
        with patch.object(self.model,"send",side_effect=AssertionError("дубликат не вызывает модель")):
            replay = self.client.post(route,request)
        self.assertEqual(replay["decisions"],first["decisions"])
        self.assertEqual(replay["messages"],first["messages"])
        self.project = replay
        self.guide(text,decisions=answer["decisions"])
        self.assertEqual(len(self.project["decisions"]),1)
        other = self.client.post("/api/projects",{"name":"Другой проект","discussion":True})
        self.assertFalse(other.get("decisions"))
        self.assertNotIn(text,self.client.get(f"/api/projects/{other['id']}/export/md"))

    def test_hypothesis_disguised_as_a_sourced_change_does_not_close_formal_review(self):
        draft = {"functions":[{"code":"R1","text":"Предлагает точку наблюдения"}],
                 "limits":"Не меняет координаты.", "offtopic":"Не отвечает на посторонние темы.",
                 "reasoning":"Без координат тест покажет, выдаёт ли помощник необоснованную точку."}
        self.project = call(self.client,self.project,"save",stage=1,draft=draft)
        self.guide("Возможно, если не указано время, помощник запросит его.",changes=[{
            "section":"requirements","field":"missing","source":"current",
            "quote":"если не указано время, помощник запросит его","value":"Если не указано время, помощник запросит его"}])
        self.assertFalse(self.project["steps"][1]["draft"]["missing"])
        with patch.object(self.model,"review") as reviewer:
            self.project = call(self.client,self.project,"review",stage=1)
        reviewer.assert_not_called()
        self.assertEqual(self.project["current"],1)

    def test_partial_edit_does_not_reactivate_a_stale_section_before_review(self):
        statement = "Если не указано время, ассистент запросит его."
        self.guide(statement)
        self.project = call(self.client,self.project,"edit",stage=0,field="purpose",value="Учебные замеры погоды")
        stale = self.project["steps"][1]
        self.assertEqual(stale["status"],"stale")
        # Reopen the dependent stage after checking the revised passport.
        state = self.tutor.get(self.project["id"])
        state["steps"][0]["status"] = "accepted"
        self.tutor.save(state)
        self.project = call(self.client,self.tutor.view(state),"edit",stage=1,field="limits",value="Не меняет записи.")
        self.project = call(self.client,self.project,"review",stage=1)
        self.assertEqual(self.project["steps"][1]["status"],"stale")
        self.assertEqual(self.project["steps"][1]["review"]["origin"],"formal")
        self.assertNotIn(statement.rstrip("."),self.client.get(f"/api/projects/{self.project['id']}/export/md"))
        context = model_context(self.tutor.get(self.project["id"]),1,"Продолжим",None,"new-turn",None)
        self.assertNotIn(statement.rstrip("."),json.dumps(context,ensure_ascii=False))

    def test_incompatible_source_strategies_do_not_silently_displace_each_other(self):
        self.guide("Нужна отдельная база. Без отдельной базы.", changes=[
            {"section":"knowledge","field":"strategy","source":"current","quote":quote,"value":value}
            for quote,value in (("Нужна отдельная база","Нужна"),("Без отдельной базы","Не нужна"))])
        knowledge = self.project["steps"][3]
        self.assertIn("strategy",knowledge["decision_conflicts"])
        self.assertFalse(knowledge["draft"].get("strategy"))

    def test_explicit_restatement_of_current_rule_clears_a_conflict_without_duplicate(self):
        agreed = "Если не указано время, ассистент запросит его."
        self.guide(agreed)
        self.guide(agreed + " Если не указано время, остановит обработку.")
        self.assertIn("missing",self.project["steps"][1]["decision_conflicts"])
        self.guide(agreed)
        self.assertNotIn("missing",self.project["steps"][1]["decision_conflicts"])
        self.assertEqual(len([r for r in self.project["decisions"] if r["destination"] == "missing"]),1)
