"""Independent checks of hand-off evidence and the final document gate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.learning.decisions import persist_decisions
from app.learning.discussion import discussion_plan
from app.learning.traceability import VERSION, certificate, first_gap, model_links, obligations, validated_links, witness_options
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
