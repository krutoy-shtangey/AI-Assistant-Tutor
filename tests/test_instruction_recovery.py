"""Regression cases for decisions, restoration and handoff, with network disabled."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from app.learning.discussion import discussion_plan, example_match, exercise_question, lesson_action
from app.learning.instruction import application
from app.learning.traceability import first_gap
from app.service import Tutor
from app.storage import Store
from experiments.trace_replay import Archive, ROOT, read, stored_state, event
from tests.http_client import Client


RULE = "он должен использовать только комиксы от marvel и DC, другие комиксы нельзя ему брать для видео"
PERMISSION = "можно использовать любые комиксы от marvel и dc."
LENGTH = "главная задача, чтобы пересказ сюжета комикса вмещался в 40-60 секунд и захватывал внимание зрителя с первой секунды"
EXAMPLE = ("Например, если я попросил придумать сценарий для нового видео ассистент не должен предложить сюжет "
           "из комикса Image Comics или любого другого издательства. Он должен сразу понимать, какие комиксы "
           "можно использовать, и не тратить время на поиск неподходящих материалов")


class InstructionRecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name) / "projects.sqlite")
        self.model = Archive()
        self.model.load({})
        self.tutor = Tutor(self.store,self.model)
        self.client = Client(self.tutor)

    def start(self):
        project = self.tutor.create("Ролики",adaptive=True,discussion=True)
        project["level"] = "basic"
        passport, req = project["steps"][:2]
        passport.update(status="accepted", draft={
            "purpose":"Помогать с короткими видео", "audience":"Для себя",
            "inputs":"Доступные комиксы", "output":"Текст для озвучивания",
            "queries":"Придумай сценарий для нового видео",
        })
        req.update(status="accepted",draft={
            "functions":[{"code":"R1","text":"Предложить сюжет и написать сценарий"}],
            "limits":RULE, "data":"Комиксы из каталога", "format":"Краткий пересказ",
            "missing":"Сказать, что сведений нет", "offtopic":"Объяснить, с чем помогаешь",
        })
        self.url = "/api/projects/"+project["id"]
        return project

    def send(self,state,text):
        stream = self.client.post(self.url+"/guide-stream",{
            "message":text, "revision":state["revision"], "operation":uuid4().hex, "stage":state["current"]})
        self.assertIn("event: done",stream)
        return Client(Tutor(Store(self.store.path),self.model)).get(self.url)

    def test_incomplete_legacy_instruction_on_reopen_and_save(self):
        project = self.start()
        question = exercise_question(2,"reasoning","Какую ошибку поможет избежать правило?")
        project["messages"] = [
            {"stage":2,"role":"user","text":PERMISSION+" "+LENGTH,"turn":"a","adopted_example":"wrong",
             "decision_evidence":True,"decision_intent":"answer"},
            {"stage":2,"role":"user","text":EXAMPLE,"turn":"b","answer_question":question,
             "decision_evidence":True,"decision_intent":"answer"},
        ]
        project["steps"][2].update(status="stale",draft={"limits":EXAMPLE,"reasoning":""},
                                   evidence={"limits":{"turn":"b","quote":EXAMPLE}},
                                   mentor_question=question,resume_question=question)
        self.store.update(project)
        state = self.client.get(self.url)
        self.assertEqual(self.store.find(project["id"])["steps"][2]["status"],"stale")
        self.assertEqual(state["next_action"],{"kind":"review"})
        self.assertIsNone(state["questions"][2])
        draft = state["steps"][2]["draft"]
        self.assertEqual(draft["reasoning"],EXAMPLE)
        self.assertEqual(draft["limits"],RULE)
        self.assertIn("R1",draft["behavior"])
        self.assertIn("Текст для озвучивания", draft["format"])
        self.assertIn(LENGTH,draft["format"])
        self.assertEqual(state["refinements"]["format"],LENGTH)
        saved = self.send(state,"Да")
        self.assertEqual(saved["steps"][2]["draft"],draft)
        self.assertEqual(saved["current"],2)
        self.assertEqual(self.model.sent,[])
        self.assertIsNone(first_gap(self.tutor.get(project["id"]),2))
        for section in self.client.get(self.url+"/export/json")["sections"][1:3]:
            self.assertIn(LENGTH,str(section))
        self.assertIn(LENGTH,self.client.get(self.url+"/export/md"))
        self.assertFalse(saved["versions"])

    def test_disagreeing_labels_cannot_erase_the_new_clause(self):
        project = self.tutor.prepare_project(self.start())
        question = lesson_action(project,2)["question"]
        msg = PERMISSION+" "+LENGTH
        offered = {"field":"role","parts":["Он не должен спрашивать тебя про комиксы и должен использовать только Marvel и DC."]}
        self.assertIsNone(example_match(msg,offered))
        for field in ("format","limits","role","reasoning"):
            with self.subTest(field=field):
                change = dict(stage=2,field=field,source="current",quote=PERMISSION,value=PERMISSION)
                plan = discussion_plan(project,2,msg,{"kind":"answer","changes":[change]},"new",None,question)
                self.assertEqual(list(plan["patches"][2]),["format"])
                self.assertIn(LENGTH,plan["patches"][2]["format"])
                self.assertFalse(plan["proposal"])

    def test_worked_answer_is_not_a_replacement_limit(self):
        project = self.tutor.prepare_project(self.start())
        self.store.update(project)
        state = self.client.get(self.url)
        self.assertFalse(state["ready_for_review"])
        result = self.send(state,EXAMPLE)
        self.assertEqual(result["next_action"],{"kind":"review"})
        self.assertEqual(result["steps"][2]["draft"]["limits"],RULE)
        self.assertEqual(result["steps"][2]["draft"]["reasoning"],EXAMPLE)
        self.assertFalse(self.model.sent)

    def test_consent_has_attribution_and_does_not_pass_the_review(self):
        project = self.tutor.prepare_project(self.start())
        sample = {"field":"reasoning","criterion":"instruction.reasoning","parts":[EXAMPLE],"value":EXAMPLE}
        project["messages"].append({"stage":2,"role":"tutor","text":EXAMPLE,"turn":"offer","exercise_example":sample})
        self.store.update(project)
        state = self.client.get(self.url)
        self.assertEqual(state["next_action"]["example"],EXAMPLE)
        result = self.send(state,"Используй этот пример")
        self.assertTrue(result["ready_for_review"])
        self.assertEqual(result["current"],2)
        stage = result["steps"][2]
        self.assertEqual(stage["draft"]["reasoning"],EXAMPLE)
        self.assertEqual(stage["evidence"]["reasoning"]["example"]["turn"],"offer")
        self.assertFalse(stage["review"])
        self.assertFalse(self.model.sent)

    def test_correction_and_hesitation_are_not_answers(self):
        for text in ("Если я не знаю, я не знаю", "Измени правило, если нет файла, ничего не отвечай",
                     "Если я прошу пример, он не отвечает?"):
            self.assertIsNone(application(text,{"field":"reasoning"}))

    def test_compound_gap_is_not_a_second_review_button(self):
        entry = read(ROOT/"deadline-new-plants-v9"/"01-turn.json")
        project = self.tutor.prepare_project(stored_state(entry["after"]))
        state = self.tutor.view(project)
        self.assertFalse(state["ready_for_review"])
        self.assertIn("период",state["next_action"]["question"]["prompt"])

    def test_recorded_guitar_route_without_duplicate_user_answer(self):
        # Skip the former second answer about a separate database. Use the
        # exact recorded packets, including a failed fifth-stage review.
        files = ("submission-guitar-resumed/01", "submission-guitar-resumed/03",
                 "submission-guitar-sources/01", "submission-guitar-sources/03",
                 "submission-guitar-sources/04", "handoff-guitar/01")
        entries = [read(ROOT/(name+"-turn.json")) for name in files]
        self.store.insert(stored_state(entries[0]["before"]))
        url = "/api/projects/"+entries[0]["before"]["id"]
        for n,(entry,expected) in enumerate(zip(entries,[3,3,4,4,4,5])):
            state = self.client.get(url)
            self.model.load(entry)
            if entry["input"]=="review":
                self.assertTrue(state["ready_for_review"])
            state,stop = event(self.client,state,entry)
            self.assertIsNone(stop)
            self.assertFalse(self.model.packets)
            self.assertEqual(state["current"],expected)
            if n==1:
                self.assertEqual(state["steps"][3]["draft"]["strategy"],"Не нужна")
            if n==4:
                self.assertEqual(state["steps"][4]["review"]["origin"],"model_error")
        self.assertTrue(self.client.get(url)["completed"])
        self.assertEqual(self.client.get(url+"/export/json")["status"],"Завершён")
