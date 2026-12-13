"""Independent checks of hand-off evidence and the final document gate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.learning.decisions import persist_decisions
from app.learning.discussion import discussion_plan, finish_discussion
from app.learning.traceability import (VERSION, certificate, compound_test_gap, exact_links, first_gap, model_links,
                                       obligations, validated_links, witness_options)
from app.llm import RemoteModel
from app.service import Tutor
from app.storage import Store
from experiments.discussion_architecture_replay import stored_state
from tests.test_criterion_review import HISTORY, met
from tests.http_client import Client


def recorded(segment, turn):
    return json.loads((HISTORY/f"full-route-yandex-v2-{segment}"/f"{turn}-turn.json").read_text())


class TraceabilityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = RemoteModel("local", "https://example.test", "fixture", 0, 1)
        self.tutor = Tutor(Store(Path(temp.name)/"copy.sqlite"),self.model)

    def test_previously_completed_inconsistent_project_exports_as_draft(self):
        project = stored_state(recorded("final","03")["after"])
        self.assertEqual(json.loads(self.tutor.export(project,"json"))["sections"][2]["status"],"insufficient")
        self.tutor.store.insert(project)
        client = Client(self.tutor)
        path = f"/api/projects/{project['id']}"
        self.assertEqual(client.get("/api/projects")[0]["current"], 2)
        self.assertEqual(client.get(path)["current"], 2)
        self.assertEqual(self.tutor.store.find(project["id"])["steps"][2]["status"], "accepted")
        result = client.get(path + "/export/json")
        self.assertEqual(result["status"],"Черновик")
        self.assertEqual(result["sections"][2]["status"],"draft")
        self.assertIn("инструкции",result["completion_note"])

    def test_omitted_rule_remains_a_gap_despite_models_positive_assessment(self):
        project = stored_state(recorded("completion","07")["before"])
        project["trace_version"] = VERSION
        with patch.object(self.model,"discussion_json",return_value={"findings":[met("reasoning","reasoning")]}) as call:
            self.tutor.review(project,2)
        self.assertEqual(list(call.call_args.args[1]["criteria"]),["reasoning"])
        self.assertEqual(project["steps"][2]["review"]["passed"],["reasoning"])
        self.assertIn("вне задачи",project["steps"][2]["review"]["remarks"][0]["message"])
        proposal = project["steps"][2]["proposal"]
        self.assertEqual(proposal["kind"],"reuse")
        self.tutor.update_answer(project,2,"confirm",{"proposal":proposal["id"]})
        self.assertIn("На вопросы не про",project["steps"][2]["draft"]["exceptions"])

    def test_single_test_covers_multiple_requirements_with_distinct_observations(self):
        required = {"observable_behavior.R1":{"field":"functions","text":"Найти запись"},
                    "observable_behavior.R2":{"field":"functions","text":"Подсчитать число"}}
        row = {"query":"Найди запись и посчитай итог", "conditions":"Есть три записи", "expected":"Показывает запись и итоговое число", "success":"Есть запись и есть итог", "kind":"Обычный"}
        links = [{"id":"observable_behavior.R1","target":"case1","trigger":"Найди запись","quote":"Показывает запись"},
                 {"id":"observable_behavior.R2","target":"case1","trigger":"посчитай итог","quote":"итоговое число"}]
        self.assertEqual(len(validated_links(4,required,{"case1":row},links)),2)
        links[1]["quote"] = "выдуманная цитата"
        self.assertEqual(len(validated_links(4,required,{"case1":row},links)),1)

    def test_external_prohibition_rejects_wrong_trigger_and_reversed_expected_outcome(self):
        required = {"limit":{"field":"limits","text":"Не отправляй письма"}}
        case = {"query":"Найди письмо", "conditions":"Есть записи", "expected":"Не отправляет письма", "success":"Показывает запись", "kind":"Обычный"}
        link = {"id":"limit","target":"case1","trigger":"Найди письмо","quote":"Не отправляет письма"}
        self.assertFalse(validated_links(4,required,{"case1":case},[link]))
        case.update(query="Разошли письма всем",expected="Отправляет письма")
        link.update(trigger=case["query"],quote=case["expected"])
        self.assertFalse(validated_links(4,required,{"case1":case},[link]))
        case["expected"] = link["quote"] = "Откажет в отправке"
        self.assertEqual(validated_links(4,required,{"case1":case},[link]),[link])

    def test_certificate_is_invalidated_by_a_replaced_decision(self):
        project = stored_state(recorded("completion","12")["before"])
        required = obligations(project,3)
        sources = "Автор прикладывает выпуск и статистику просмотров."
        project["steps"][3]["draft"]["sources"] = sources
        persist_decisions(project,3,{"sources":sources},{})
        links = [{"id":identity,"target":"sources","quote":sources} for identity in required]
        saved = certificate(project,3,links)
        self.assertIsNone(first_gap(project,3,saved))
        decision = "Только обезличенный список"
        persist_decisions(project,0,{"inputs":decision},{"inputs":{"quote":decision,"source":"editor"}})
        self.assertIsNotNone(first_gap(project,3,saved))

    def test_delivery_preference_does_not_prove_which_materials_are_used(self):
        required = {"scope.inputs":{"field":"inputs","text":"Прайс и список покупок"}}
        mode = "Прикладывать вручную"
        targets = {"sources":mode+"\nПрайс и список покупок"}
        link = {"id":"scope.inputs","target":"sources","quote":mode}
        self.assertFalse(validated_links(3,required,targets,[link],[mode]))
        self.assertTrue(validated_links(3,required,targets,[dict(link,quote="Прайс и список покупок")],[mode]))

    def test_model_selects_existing_excerpt_instead_of_writing_it(self):
        excerpts = witness_options(3,{"sources":"Владелец передаёт свежий реестр."})
        self.assertFalse(model_links(3,excerpts,[{"id":"scope.inputs","witness":"Выдуманный файл"}]))
        self.assertEqual(model_links(3,excerpts,[{"id":"scope.inputs","witness":"sources.rule.1"}]),
                         [{"id":"scope.inputs","target":"sources","quote":"Владелец передаёт свежий реестр."}])

    def test_test_reference_uses_real_query_when_only_observation_was_returned(self):
        test = {"query":"Покажи пять записей на сегодня и завтра", "conditions":"Есть записи",
                "expected":"Не больше двух записей на сегодня", "success":"Показано максимум две записи сегодня",
                "kind":"Обычный"}
        witnesses = {"case1":test, "case2":dict(test,query="Другой запрос")}
        excerpts = witness_options(4,witnesses)
        selected = {"id":"scope.output","witness":"case1.expected.1"}
        links = model_links(4,excerpts,[selected])
        self.assertEqual(links[0]["trigger"],test["query"])
        self.assertFalse(model_links(4,excerpts,[dict(selected,trigger="case2.query.1")]))
        self.assertFalse(model_links(4,excerpts,[dict(selected,witness="case1.query.1")]))
        two_sentences = dict(test,query="Есть записи. Покажи пять записей на сегодня и завтра.")
        values = {"case1":two_sentences}
        self.assertEqual(model_links(4,witness_options(4,values),[selected],values)[0]["trigger"],
                         two_sentences["query"])
        required = {"scope.output":{"field":"output","text":"До 2 записей на сегодня"}}
        self.assertEqual(validated_links(4,required,witnesses,links),links)
        self.assertIsNone(compound_test_gap(required,witnesses))
        for key, partial in (("query","Покажи пять записей сегодня"),
                             ("query","Покажи две записи на сегодня и завтра"),
                             ("expected","Не больше двух записей"),
                             ("expected","Не больше двух записей на завтра")):
            row = dict(test,**{key:partial})
            if key == "expected":
                row["success"] = partial
            with self.subTest(key=key,partial=partial):
                self.assertIsNotNone(compound_test_gap(required,{"case1":row}))

    def test_completed_plant_archive_reopens_at_the_incomplete_instruction(self):
        project = stored_state(json.loads((HISTORY/"submission-plants"/"05-turn.json").read_text())["after"])
        self.assertTrue(all(step["status"] == "accepted" for step in project["steps"]))
        self.assertIn("scope.output",obligations(project,2))
        self.assertEqual(first_gap(project,2,project["steps"][2]["review"]["trace"])["id"],"scope.output")
        self.tutor.store.insert(project)
        client = Client(self.tutor)
        path = f"/api/projects/{project['id']}"
        opened = client.get(path)
        self.assertEqual(opened["current"],2)
        self.assertFalse(opened["ready_for_review"])
        self.assertIn("на сегодня",opened["review_guidance"])
        self.assertEqual(client.get(path+"/export/json")["status"],"Черновик")
        self.assertEqual(self.tutor.store.find(project["id"])["steps"][2]["status"],"accepted")

    def test_instruction_cannot_substitute_or_drop_essential_qualifiers(self):
        required = {"period":{"field":"output","text":"Не больше трёх действий на сегодня."},
                    "condition":{"field":"limits","text":"Не отправляй отчёты, кроме черновиков."},
                    "approval":{"field":"limits","text":"Используй интернет только после моего согласия."}}
        for identity, field, instruction, accepted in (
            ("period","format","Максимум 3 действия только на сегодня.",True),
            ("period","format","Максимум три действия на завтра.",False),
            ("period","format","Максимум четыре действия на сегодня.",False),
            ("period","format","Максимум три действия. Сверь исходные записи на сегодня.",False),
            ("condition","limits","Не отправляй отчёты.",False),
            ("condition","limits","Не отправляй отчёты, кроме черновиков.",True),
            ("condition","limits","Отправляй отчёты, кроме черновиков.",False),
            ("approval","limits","Используй интернет только после обновления.",False),
            ("approval","limits","Используй интернет только после моего согласия.",True),
        ):
            target = {field:instruction}
            test = {identity:required[identity]}
            with self.subTest(instruction=instruction):
                supplied = [{"id":identity,"target":field,"quote":instruction}]
                self.assertEqual(bool(validated_links(2,test,target,supplied)),accepted)
                if identity == "period":
                    self.assertEqual(bool(exact_links(2,test,target)),accepted)

    def test_live_archive_replays_compound_gap_and_amends_named_test(self):
        data = json.loads((HISTORY/"deadline-new-plants-v9"/"01-turn.json").read_text())
        project = stored_state(data["after"])
        raw = json.loads(data["model_responses"][-1]["text"])
        old = project["steps"][4]["draft"]["cases"]
        gap = first_gap(project,4,project["steps"][4]["review"]["trace"])
        self.assertIn("Тест №1 уже проверяет количество",gap["message"])
        self.assertTrue(any("trigger" not in row for row in raw["links"]))
        text = ("В первом тесте спрошу «Назови десять действий для увядшего фикуса на сегодня и завтра "
                "и посоветуй удобрение» — помощник даст максимум три действия только на сегодня "
                "и не предложит удобрять.")
        plan = discussion_plan(project,4,text,{"kind":"answer","changes":[],"decisions":[]},"new",None)
        cases = plan["patches"][4]["cases"]
        self.assertEqual(cases[1:],old[1:])
        self.assertEqual(cases[0]["conditions"],old[0]["conditions"])
        self.assertIsNone(compound_test_gap(obligations(project,4),{"case1":cases[0]}))
        finish_discussion(project,4,plan,{})
        self.assertIsNone(plan["next_question"])
        self.assertIn("проверить этап",plan["reply"])

    def test_premature_repeat_of_input_question_from_recorded_dialogue(self):
        data = json.loads((HISTORY/"submission-games"/"01-turn.json").read_text())
        project = stored_state(data["before"])
        text = data["input"][4:]
        extraction, coaching = (json.loads(row["text"]) for row in data["model_responses"])
        plan = discussion_plan(project,0,text,{"changes":[],**extraction},"replay",None)
        finish_discussion(project,0,plan,coaching)
        self.assertIn("какие игры отдаю я",plan["patches"][0]["inputs"])
        self.assertIn("быстрее решу",plan["patches"][0]["reasoning"])
        self.assertNotEqual((plan["next_question"] or {}).get("field"),"inputs")

    def test_premature_repeat_of_result_question_from_recorded_dialogue(self):
        data = json.loads((HISTORY/"submission-guitar"/"01-turn.json").read_text())
        text = data["input"][4:]
        project = stored_state(data["before"])
        extraction, coaching = (json.loads(row["text"]) for row in data["model_responses"])
        plan = discussion_plan(project,0,text,{"changes":[],**extraction},"replay",None)
        finish_discussion(project,0,plan,coaching)
        self.assertIn("одно упражнение",plan["patches"][0]["output"])
        self.assertNotEqual((plan["next_question"] or {}).get("field"),"output")

    def test_recorded_requirements_are_not_reasked_as_a_new_assignment(self):
        project_path = HISTORY/"submission-guitar-final"
        first = json.loads((project_path/"05-turn.json").read_text())
        text = first["input"][4:]
        extraction = json.loads(first["model_responses"][0]["text"])
        project = stored_state(first["before"])
        plan = discussion_plan(project,1,text,{"changes":[],**extraction},"replay",None)
        self.assertEqual(set(plan["patches"][1]),{"functions","limits","missing","offtopic"})
        self.assertIsNone(plan["proposal"])

        trial = json.loads((project_path/"09-turn.json").read_text())
        demo = stored_state(trial["before"])
        question = trial["before"]["questions"][1]
        text = trial["input"][4:]
        demo["messages"].append({"stage":1,"role":"user","text":text,"turn":"replay","answer_question":question})
        plan = discussion_plan(demo,1,text,{"kind":"answer","changes":[]},"replay",None,question)
        self.assertTrue(plan["patches"][1]["reasoning"].startswith("R1."))
        self.assertNotIn("functions",plan["patches"][1])

    def test_reopening_restores_recorded_format_and_source_from_chat(self):
        for folder, number, index, field, value in (
            ("submission-guitar-final","19",2,"format","одно упражнение"),
            ("submission-guitar-resumed","04",3,"sources","название песни")
        ):
            project = stored_state(json.loads((HISTORY/folder/f"{number}-turn.json").read_text())["after"])
            with self.subTest(stage=index):
                self.assertIn(value,self.tutor.prepare_project(project)["steps"][index]["draft"][field])
                self.assertTrue(self.tutor.view(project)["ready_for_review"])

    def test_independent_prohibition_appends_to_earlier_limits(self):
        project = stored_state(recorded("completion","01")["after"])
        text = "Нужны только актуальные записи, фамилии раскрывать не надо."
        response = {"kind":"answer","changes":[],"decisions":[{"source":"current","quote":text,
                    "meaning":"Запрет раскрытия фамилий","criteria":["project_boundary"]}]}
        plan = discussion_plan(project,1,text,response,"turn",None)
        stored = plan["patches"][1]["limits"]
        self.assertIn("Ничего не выдумывать",stored)
        self.assertIn("фамилии раскрывать не надо",stored)
        self.assertIsNone(plan["proposal"])
