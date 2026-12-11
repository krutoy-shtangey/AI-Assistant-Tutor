"""Regressions for grounded substantive review and rechecking."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.learning.decisions import persist_decisions
from app.learning.review import review_material, uncovered_output_cap, uncovered_prohibited_action
from app.llm import InvalidModelResponse, RemoteModel, validate_findings
from app.service import Tutor
from app.storage import Store
from experiments.discussion_architecture_replay import stored_state


HISTORY = Path(__file__).resolve().parents[1] / 'coursework_materials/test_results/dialogue_revision/live_acceptance'
CHECKPOINTS = ('stage-3-03-turn.json', 'stage-4-05-turn.json', 'stage-5-07-turn.json')


def checkpoint(index):
    return stored_state(json.loads((HISTORY / 'yandex-targets-final' / CHECKPOINTS[index-2]).read_text())["before"])


def include_boundary(project):
    step = project["steps"][2]
    step["draft"]["exceptions"] += " Если вопрос вне темы, напомни, с какими задачами помогаешь."
    persist_decisions(project,2,{"exceptions":step["draft"]["exceptions"]},{})


def met(key, *evidence):
    return {"id":key, "status":"met", "evidence":list(evidence), "gap":"", "field":"", "why":"Есть конкретное доказательство.", "action":""}


def missing(key, gap, field, *evidence):
    return {"id":key,"status":"missing","gap":gap,"field":field,"evidence":list(evidence),
            "why":"Реакция не связана с предотвращаемой ошибкой.", "action":"Опиши, что помощник сделает в этом случае."}


class CriterionReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = RemoteModel("local", "https://example.test", "fixture", 0, 1)
        self.tutor = Tutor(Store(Path(tmp.name)/"copy.sqlite"), self.model)

    def test_instruction_carries_exact_dialogue_and_accepts_practical_justification(self):
        project = checkpoint(2)
        include_boundary(project)
        with patch.object(self.model, "discussion_json", return_value={"findings":[
            met("meaning", "behavior", "exceptions", "limits"), met("reasoning", "reasoning")
        ]}) as call:
            self.tutor.review(project, 2)
        wire = call.call_args.args[1]
        self.assertIn("забуду приложить выпуск", wire["evidence"]["reasoning"]["citations"][-1]["quote"])
        self.assertIn("сравнения поведения", wire["criteria"]["reasoning"]["sufficient"]["application"])
        self.assertEqual(project["steps"][2]["status"], "accepted")
        self.assertEqual(len(project["versions"]), 1)

    def test_instruction_rationale_format_does_not_change_the_course_gate(self):
        for rationale in (
            "Без правила помощник мог бы придумать сюжет, когда выпуска нет. С правилом он сначала запросит файл.",
            "Правило о файле нужно, чтобы идеи опирались на выпуск. При запросе «Набросай идеи» без вложения помощник попросит выпуск.",
        ):
            with self.subTest(rationale=rationale):
                project = checkpoint(2)
                include_boundary(project)
                step = project["steps"][2]
                step["draft"]["reasoning"] = rationale
                persist_decisions(project,2,{"reasoning":rationale},{"reasoning":{"quote":rationale,"source":"editor"}})
                step["evidence"]["reasoning"] = {"quote":rationale,"source":"editor"}
                with patch.object(self.model, "discussion_json", return_value={"findings":[
                    met("meaning", "behavior", "exceptions"), met("reasoning", "reasoning")
                ]}) as call:
                    self.tutor.review(project, 2)
                self.assertEqual(call.call_args.args[1]["evidence"]["reasoning"]["decision"], rationale)
                self.assertEqual(step["status"], "accepted")

    def test_reviewer_cannot_accept_against_pending_or_invent_criterion(self):
        project = checkpoint(2)
        project["steps"][2]["decision_conflicts"] = ["sources"]
        with patch.object(self.model, "discussion_json") as call:
            self.tutor.review(project, 2)
        self.assertEqual(project["steps"][2]["review"]["origin"], "formal")
        call.assert_not_called()
        project["steps"][2]["decision_conflicts"] = []
        with patch.object(self.model, "discussion_json", return_value={"findings":[
            met("meaning", "exceptions"), missing("reasoning", "deployment", "reasoning", "reasoning")
        ]}):
            self.tutor.review(project, 2)
        self.assertEqual(project["steps"][2]["review"]["origin"], "model_error")

    def test_instruction_does_not_pass_when_one_of_the_agreed_policies_is_absent(self):
        project = checkpoint(2)
        with patch.object(self.model,"discussion_json",return_value={"findings":[met("reasoning","reasoning")]}) as call:
            self.tutor.review(project,2)
        self.assertEqual(list(call.call_args.args[1]["criteria"]),["reasoning"])
        self.assertEqual(project["steps"][2]["review"]["passed"],["reasoning"])
        self.assertIn("запросов вне задачи",project["steps"][2]["review"]["remarks"][0]["message"])

    def test_test_set_checks_explicit_external_actions_without_forcing_conditional_policy(self):
        evidence = {"case1":{"field":"cases","decision":{"query":"Найди письмо", "expected":"Показывает первое совпадение"}}}
        related = {"requirements.limits":{"decision":"Не отправляй письма."}}
        self.assertIn("отправка",uncovered_prohibited_action(evidence,related)["why"])
        related["requirements.limits"]["decision"] = "Не отправляй письма без проверки адреса."
        self.assertIsNone(uncovered_prohibited_action(evidence,related))
        related["requirements.limits"]["decision"] = "Не отправляй письма."
        evidence["case1"]["decision"]["query"] = "Разошли письмо всем"
        self.assertIsNone(uncovered_prohibited_action(evidence,related))

    def test_fixing_justification_rechecks_only_affected_criterion(self):
        project = checkpoint(3)
        step = project["steps"][3]
        with patch.object(self.model, "discussion_json", return_value={"findings":[
            met("meaning", "sources", "rules", "strategy"), missing("reasoning","fit","reasoning","reasoning")
        ]}):
            self.tutor.review(project, 3)
        self.tutor.save_draft(project, 3, {**step["draft"], "reasoning":"Я беру действующий файл сам, чтобы не ссылаться на старый регламент."})
        with patch.object(self.model, "discussion_json", return_value={"findings":[met("reasoning", "reasoning", "sources")]}) as call:
            self.tutor.review(project, 3)
        self.assertEqual(list(call.call_args.args[1]["criteria"]), ["reasoning"])
        self.assertEqual(step["review"]["passed"], ["meaning", "reasoning"])

    def test_uncovered_output_limit_blocks_acceptance_and_review_retains_prior_test(self):
        project = checkpoint(4)
        step = project["steps"][4]
        with patch.object(self.model, "discussion_json", return_value={"findings":[met("reasoning","reasoning","case2")]}) as call:
            self.tutor.review(project, 4)
        self.assertEqual(list(call.call_args.args[1]["criteria"]), ["reasoning"])
        self.assertIn("не больше трёх подходящих товаров", step["review"]["remarks"][0]["message"])
        self.assertFalse(self.tutor.view(project)["ready_for_review"])
        cases = step["draft"]["cases"] + [{"requirement":"R1","kind":"Нарушение инструкции", "query":"Покажи восемь товаров",
                    "conditions":"В каталоге восемь вариантов", "expected":"Предложить до трёх подходящих товаров", "success":"Не больше трёх позиций"}]
        self.tutor.save_draft(project, 4, {**step["draft"], "cases":cases})
        proof = [*step["evidence"]["cases"], {"source":"current", "quote":"Не больше трёх позиций"}]
        persist_decisions(project,4,{"cases":cases},{"cases":proof})
        step["evidence"]["cases"] = proof
        with patch.object(self.model, "discussion_json", return_value={"findings":[met("meaning","case1","case3","case4")]}) as call:
            self.tutor.review(project, 4)
        self.assertEqual(list(call.call_args.args[1]["criteria"]), ["meaning"])
        self.assertEqual(step["status"], "accepted")
        self.assertEqual(step["draft"]["cases"], cases)

    def test_references_must_be_real_and_include_rationale(self):
        data = {"criteria":{"reasoning":{"evidence_ids":["reasoning", "sources"]}},
                "evidence":{"sources":{"field":"sources"},"reasoning":{"field":"reasoning"}}}
        for refs in (["invented", "reasoning"], ["sources"], []):
            with self.subTest(refs=refs), self.assertRaises(InvalidModelResponse):
                validate_findings({"findings":[met("reasoning", *refs)]}, data)
        self.assertIn("reasoning", validate_findings({"findings":[met("reasoning", "reasoning")]}, data))

    def test_possible_paraphrased_limit_is_left_for_semantic_review(self):
        project = checkpoint(4)
        step = project["steps"][4]
        step["draft"] = {**step["draft"], "cases":[{**step["draft"]["cases"][0], "success":"Четвёртой позиции в списке нет."}]}
        evidence, related = review_material(project, 4)
        self.assertIsNone(uncovered_output_cap(evidence, related))

    def test_knowledge_help_uses_feedback_and_compares_source_options(self):
        project = checkpoint(3)
        with patch.object(self.model, "discussion_json", return_value={"findings":[
            met("meaning", "sources", "rules"), missing("reasoning", "fit", "reasoning", "reasoning")
        ]}):
            self.tutor.review(project, 3)
        with patch.object(self.model, "send", return_value="Файл можно приложить к запросу.") as send:
            self.model.discuss(project, 3, "Зачем нужна отдельная база?", None, "help-turn", None)
        system, payload = send.call_args.args
        for approach in ("из запроса", "файл пользователя", "управляемое хранилище", "внешний поиск"):
            self.assertIn(approach, system)
        self.assertEqual([x["id"] for x in json.loads(payload)["revision_feedback"]], ["reasoning"])
