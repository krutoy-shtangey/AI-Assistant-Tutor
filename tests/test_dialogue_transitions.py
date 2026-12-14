"""Cross-turn checks. Every model call is either archived or explicitly unavailable."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from app.learning.decisions import persist_decisions
from app.learning.discussion import add_choices, discussion_plan, exercise_question, lesson_action
from app.learning.drafts import apply_patch, prospective_project
from app.learning.instruction import measure_changes
from app.learning.traceability import exact_links
from app.service import Tutor, proposal_choice
from app.storage import Store
from experiments.trace_replay import Archive, ROOT, event, read, stored_state
from tests.http_client import Client


class DialogueTransitions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "copy.db")
        self.model = Archive()
        self.model.load({})
        self.tutor = Tutor(self.store,self.model)
        self.client = Client(self.tutor)

    def start(self):
        p = self.tutor.create("Короткие обзоры",adaptive=True,discussion=True)
        self.url = "/api/projects/"+p["id"]
        p["level"] = "basic"
        p["steps"][0].update(status="accepted",draft=dict(audience="Автор канала",purpose="Помочь написать обзор",
                              queries="Напиши обзор выпуска",inputs="Мои выпуски",output="Сценарий обзора"))
        p["steps"][1].update(status="accepted",draft=dict(
            functions=[{"code":"R1","text":"Предложить сценарий обзора"}],
            limits="Не придумывать факты",missing="Попросить выпуск",offtopic="Предложить вернуться к обзорам"))
        return self.tutor.prepare_project(p)

    def guide(self,text):
        before = self.client.get(self.url)
        response = self.client.post(self.url+"/guide-stream",dict(message=text,stage=before["current"],
                                revision=before["revision"],operation=uuid4().hex))
        self.assertIn("event: done", response)
        return Client(Tutor(Store(self.store.path),self.model)).get(self.url)

    def test_real_binary_menu_survives_stream_and_reload(self):
        for text, expected in (("2","Не нужна"), ("нет","Не нужна"), ("Второй вариант","Не нужна"),
                               ("1","Нужна"), ("Да","Нужна"), ("Первый вариант","Нужна"),
                               ("хочу получать при каждом запросе","Не нужна")):
            with self.subTest(text=text):
                p = self.start()
                p["steps"][2]["status"] = "accepted"
                q = add_choices(dict(field="strategy", criterion="knowledge.strategy", kind="text",
                                     label="Нужна ли отдельная база",
                                     prompt="Нужна ли отдельная база для хранения данных о комиксах Marvel и DC?"),
                                ["Да", "Нет"])
                p["messages"].append(dict(role="tutor", stage=3, text=q["prompt"], question=q))
                if text != "1":
                    p["steps"][3]["mentor_question"] = q
                self.store.update(p)
                state = self.guide(text)
                self.assertEqual(state["steps"][3]["draft"]["strategy"], expected)
                self.assertEqual(state["next_action"]["question"]["field"], "sources")
                self.assertFalse(state["ready_for_review"])
                self.assertFalse(self.model.sent)
                stored = self.store.find(p["id"])["steps"][3]
                self.assertEqual(stored["evidence"]["strategy"]["quote"], text)

    def test_last_unresolved_choice_recovered_once_and_never_overrides_a_decision(self):
        p = self.start()
        p["steps"][2]["status"] = "accepted"
        q = add_choices(exercise_question(3,"strategy","Нужна ли отдельная база?"), ["Нет","Да"])
        p["steps"][3]["mentor_question"] = q
        p["messages"].extend([
            dict(role="user",stage=3,turn="last",text="1",answer_question=q,decision_intent="uncertain"),
            dict(role="tutor",stage=3,turn="last",text="Какие из показанных вариантов ты имеешь в виду?")])
        self.tutor.prepare_project(p)
        self.assertEqual(p["steps"][3]["draft"]["strategy"], "Не нужна")
        count = len(p["messages"])
        self.tutor.prepare_project(p)
        self.assertEqual(len(p["messages"]), count)
        self.assertEqual(lesson_action(p,3)["question"]["field"], "sources")

    def test_partial_example_survives_reload_then_joins_the_actual_request(self):
        p = self.start()
        effect = "Помощник не придумает факты о выпуске и попросит материал."
        p["messages"].append(dict(role="tutor",stage=2,text=effect,turn="offer",exercise_example={
            "field":"reasoning","criterion":"instruction.reasoning","parts":[effect],"value":effect}))
        self.store.update(p)
        partial = self.guide("Да")
        self.assertFalse(partial["ready_for_review"])
        self.assertEqual(partial["next_action"]["question"]["field"],"reasoning")
        query = "Напиши обзор нового выпуска"
        state = self.guide(query)
        step = state["steps"][2]
        self.assertIn(query,step["draft"]["reasoning"])
        self.assertIn(effect,step["draft"]["reasoning"])
        self.assertEqual(step["evidence"]["reasoning"][0]["example"]["turn"],"offer")
        self.assertEqual(step["evidence"]["reasoning"][1]["quote"],query)
        self.assertTrue(state["ready_for_review"])
        self.assertEqual(state["current"],2)
        self.assertFalse(self.model.sent)

    def test_both_choices_apply_only_to_the_displayed_revision(self):
        for response,seconds in [("Да","30 секунд"),("Нет","40–60 секунд")]:
            with self.subTest(response=response):
                p = self.start()
                draft = dict(p["steps"][2]["draft"])
                draft["format"] += "\nНужно 40–60 секунд и внимание с первой секунды."
                draft["behavior"] += "\nСценарий для ролика длиной 40–60 секунд"
                apply_patch(p,2,{k:draft[k] for k in ("format","behavior")},{})
                text = "Измени длительность на 30 секунд."
                plan = discussion_plan(p,2,text,{"kind":"correction","changes":[]},"new",None)
                preview = prospective_project(p,2,plan)
                self.assertIsNone(p["steps"][2].get("proposal"))
                self.assertEqual(lesson_action(preview,2),{"kind":"confirm"})
                self.store.update(preview)
                state = self.guide(response)
                step = state["steps"][2]
                self.assertFalse(step.get("proposal"))
                self.assertIn("с первой секунды",step["draft"]["format"])
                for field in ("format","behavior"):
                    self.assertIn(seconds,step["draft"][field])
                self.assertEqual(state["messages"][-2]["turn"],state["messages"][-1]["turn"])
                self.assertEqual(state["current"],2)
                self.assertEqual(state["next_action"]["kind"],"ask")
                self.assertFalse(self.model.sent)
        for text in ("Да, но с поправкой","Нет?","Почему?", "Подтверждаю только первое"):
            self.assertIsNone(proposal_choice(text))
        self.assertFalse(measure_changes("Теперь 30 секунд",
                          {"format":"Максимум 60 секунд, вступление 5 секунд"},{}))

    def test_archived_first_two_stages_advance_without_repeating_the_guitar_exercise(self):
        directory = ROOT/"submission-guitar-final"
        entries = [read(directory/f"{num:02d}-turn.json") for num in (1,2,3,5,9,13)]
        p = stored_state(entries[0]["before"])
        self.store.insert(p)
        url = "/api/projects/"+p["id"]
        for entry in entries:
            state = self.client.get(url)
            self.model.load(entry)
            if entry["input"] == "review":
                self.assertTrue(state["ready_for_review"])
            state,stop = event(self.client,state,entry)
            self.assertIsNone(stop)
            self.assertFalse(state["messages"][-1].get("error"))
        self.assertEqual(state["current"],2)
        self.assertIn("В припеве",state["steps"][0]["draft"]["queries"])
        self.assertIn("Am",state["steps"][1]["draft"]["reasoning"])
        self.assertIn("ничего не додумывает",state["steps"][2]["draft"]["limits"])
        self.assertFalse(state["steps"][2].get("review"))

    def project_at_testing(self):
        p = self.start()
        p["steps"][2]["status"] = p["steps"][3]["status"] = "accepted"
        return p

    def test_test_case_is_collected_across_reloads_without_inventing_a_run(self):
        p = self.project_at_testing()
        self.store.update(p)
        query = "Придумай сценарий для нового видео"
        first = self.guide(query)
        row, = first["steps"][4]["draft"]["cases"]
        self.assertEqual((row["query"],row["expected"],row["success"]), (query,"",""))
        self.assertEqual(first["next_action"]["question"]["part"], "expected")
        for text in ("Придумай новое видео", "Покажи пример", query, "Нет"):
            again = self.guide(text)
            self.assertEqual(again["steps"][4]["draft"]["cases"], [row])
            self.assertEqual(again["next_action"]["question"]["part"], "expected")
            self.assertFalse(again["ready_for_review"])
        self.assertNotIn("suggestion",again["next_action"]["question"])
        self.assertNotIn("да»",again["messages"][-1]["text"])
        expected = "Сценарий с названием и номером выпуска"
        state = self.guide(expected)
        self.assertEqual(state["next_action"]["question"]["part"],"bad")
        self.assertFalse(state["ready_for_review"])
        state = self.guide("Указан несуществующий выпуск")
        case, = state["steps"][4]["draft"]["cases"]
        self.assertEqual((case["query"],case["expected"]),(query,expected))
        self.assertIn("несуществующий выпуск",case["success"])
        self.assertNotEqual(state["next_action"]["question"]["scenario"],"Обычный")
        self.assertFalse(self.model.sent)
        self.assertFalse(state["steps"][4]["review"])

    def test_restore_one_legacy_request_then_confirm_the_displayed_plan(self):
        p = self.project_at_testing()
        q = exercise_question(4,"cases","Какой запрос ты отправишь помощнику?")
        query = "Придумай сценарий для нового видео"
        p["steps"][4]["mentor_question"] = q
        p["steps"][4]["draft"]["reasoning"] = "Проверка выявит выдуманный выпуск."
        apply_patch(p,2,{"format":"Сценарий обзора длиной 40–60 секунд"},{"format":{"source":"editor","quote":"40–60 секунд"}})
        p["steps"][2]["status"] = "accepted"
        for text in (query, "Придумай новое видео", query):
            p["messages"].append(dict(role="user",stage=4,turn=uuid4().hex,text=text,answer_question=q,
                                      decision_intent="answer",decision_evidence=True))
        self.store.update(p)
        for _ in range(2):
            s = self.client.get(self.url)
            self.assertEqual(len(s["steps"][4]["draft"]["cases"]),1)
            self.assertIn("40–60",s["next_action"]["question"]["prompt"])
        self.guide(query)
        short = self.guide("Покажи пример")["next_action"]["question"]
        self.assertIn("40–60",short["full_prompt"])
        self.assertNotIn("40–60",short["prompt"])
        s = self.guide("Да")
        row, = s["steps"][4]["draft"]["cases"]
        self.assertEqual(row["query"],query)
        self.assertIn("40–60",row["success"])
        self.assertEqual(s["steps"][4]["evidence"]["cases"][0]["previous"]["quote"],query)
        for _ in range(4):
            if s["ready_for_review"]:
                break
            self.assertIn("suggestion",s["next_action"]["question"])
            s = self.guide("Подходит")
        self.assertTrue(s["ready_for_review"])
        self.assertEqual(s["current"],4)
        self.assertFalse(self.model.sent)
        self.assertFalse(s["steps"][4]["review"])
        s = self.client.post(self.url+"/review",dict(stage=4,revision=s["revision"],operation=uuid4().hex))
        self.assertEqual(s["current"],4)
        self.assertEqual(s["steps"][4]["review"]["origin"],"model_error")

    def test_approval_of_an_expected_answer_alone_still_needs_an_observable_sign(self):
        p = self.project_at_testing()
        self.store.update(p)
        self.guide("Напиши обзор выпуска")
        s = self.guide("Да")
        self.assertEqual(s["next_action"]["question"]["part"],"bad")
        self.assertFalse(s["ready_for_review"])
        self.assertFalse(self.model.sent)

    def test_missing_case_controls_the_next_question(self):
        p = self.start()
        step = p["steps"][4]
        step["draft"]["cases"] = [dict(kind="Обычный",requirement="R1",query="Текст",conditions="Есть выпуск",
                                      expected="Обзор",success="Есть заголовок")]
        step["mentor_question"] = exercise_question(4,"cases","Назови обычный случай.")
        self.assertIn("рамки",lesson_action(p,4)["question"]["prompt"])
        step["draft"]["cases"].append(dict(step["draft"]["cases"][0],kind="Вне темы"))
        self.assertIn("не хватает",lesson_action(p,4)["question"]["prompt"])

    def travel_revision(self):
        p = self.project_at_testing()
        goal = "Поиск необычных маршрутов"
        query = "Предложи поездку на выходные"
        p["steps"][0]["draft"].update(output=goal,inputs="Помощник сам ищет материалы")
        p["steps"][1]["draft"]["functions"] = [dict(code="R1",text="Подобрать поездку на выходные")]
        p["steps"][2]["draft"].update(sources="Помощник сам ищет материалы",limits="Использовать только маршруты по городу")
        persist_decisions(p,2,p["steps"][2]["draft"],{})
        p["steps"][3]["draft"]["reasoning"] = "Если маршрут проходит через лес, то стоит взять его"
        row = dict(kind="Обычный",requirement="R1",query=query,conditions="Сведения доступны",
                   expected=goal+". Предлагает маршруты по городу",success="Есть карта и время в пути")
        cases = [row,dict(row,kind="Нет сведений",conditions="Нет надёжных карт",
                          expected="Скажет, что данных нет",success="Не придумает карту"),
                 dict(row,kind="Вне темы",query="Напиши рецепт",expected="Объяснит границы",
                      success="Не станет писать рецепт")]
        note = dict(id="meaning",status="missing",gap="coverage",field="cases",evidence=[],
                    unlinked_decision="scope.output",why=f"В проверочных случаях нужно подтвердить решение «{goal}».",
                    action="В каком тесте видно это правило?")
        p["steps"][4].update(status="insufficient",draft=dict(cases=cases,reasoning="Увижу ошибку, если в ответе нет карты"),
                             review=dict(origin="api",status="insufficient",criteria_results=[note]))
        self.store.update(p)
        return cases

    def test_revision_targets_the_goal_even_if_two_cases_have_the_same_query(self):
        from app.learning.traceability import certificate
        cases = self.travel_revision()
        s = self.guide("Я проверю вручную и буду решать, подходит под условия или нет")
        for intent in ("hint","example","simple"):
            s = self.client.post(self.url+"/guide",dict(stage=4,revision=s["revision"],operation=uuid4().hex,intent=intent))
            self.assertIn("через лес",s["messages"][-1]["text"])
            q = s["next_action"]["question"]
            self.assertIn("вручную",q["prompt"])
            self.assertEqual((q["position"],q["revision"]),(0,"scope.output"))
            self.assertEqual(s["steps"][4]["draft"]["cases"],cases)
            self.assertFalse(s["ready_for_review"])
        s = self.guide("да")
        self.assertTrue(s["ready_for_review"])
        self.assertEqual(s["current"],4)
        self.assertEqual(s["steps"][4]["draft"]["cases"][1:], cases[1:])
        self.assertIn("через лес",s["steps"][4]["draft"]["cases"][0]["success"])
        self.assertFalse(self.model.sent)
        p = self.store.find(s["id"])
        # A proposed/confirmed test alone cannot produce a positive evaluation.
        self.assertFalse(certificate(p,4,[])["links"])
        links = [dict(id="observable_behavior.R1",target="case1",trigger=cases[0]["query"],quote="Предлагает маршруты по городу")]
        self.assertIn("scope.output",[v["id"] for v in certificate(p,4,links)["links"]])
        p["steps"][4]["draft"]["cases"][0]["success"]="Другой результат"
        persist_decisions(p,4,{"cases":p["steps"][4]["draft"]["cases"]},{})
        self.assertNotIn("scope.output",[v["id"] for v in certificate(p,4,links)["links"]])

    def test_declined_offer_stays_declined_after_help_and_reload(self):
        cases = self.travel_revision()
        for text in ("нет","Покажи пример","да","А сколько стоит обед?"):
            s = self.guide(text)
            self.assertNotIn("suggestion",s["next_action"]["question"])
            self.assertEqual(s["steps"][4]["draft"]["cases"],cases)
        s = self.guide("Ошибка, если маршрут не проходит через лес")
        self.assertIn("маршрут не проходит",s["steps"][4]["draft"]["cases"][0]["success"])
        self.assertEqual(s["steps"][4]["draft"]["cases"][1:],cases[1:])
        self.assertFalse(self.model.sent)

    def test_unhelpful_or_off_topic_reply_returns_to_one_open_field(self):
        from app.learning.discussion import finish_discussion, model_context
        for index,field in enumerate(("purpose","missing","reasoning","strategy","cases")):
            p = self.project_at_testing()
            p["steps"][index].update(status="draft",draft={})
            q = lesson_action(p,index)["question"]
            with self.subTest(stage=index):
                self.assertEqual(q["field"],field)
                for kind in ("off_topic","uncertain","incomplete"):
                    plan = discussion_plan(p,index,"Не пойму",dict(kind=kind,changes=[]),"turn",None,q)
                    finish_discussion(p,index,plan,dict(reply="Ответь подробнее."))
                    self.assertFalse(plan["patches"])
                    self.assertNotIn("Ответь подробнее",plan["reply"])
                    self.assertGreater(len(plan["reply"]),35)
                    self.assertEqual(plan["pending_question"]["field"],field)
        self.travel_revision()
        p = self.store.find(self.client.get(self.url)["id"])
        ctx = model_context(p,4,"Покажи пример",None,"turn","example")
        self.assertEqual(ctx["open_criteria"],["cases"])
        self.assertEqual(ctx["active_question"]["target"],"Поиск необычных маршрутов")
        self.assertEqual(ctx["revision_feedback"][0]["unlinked_decision"],"scope.output")

    def test_exact_short_rule_is_traceable_but_a_substring_is_not(self):
        required = {"format":{"text":"PDF","field":"format"}}
        self.assertTrue(exact_links(2,required,{"format":"PDF"}))
        self.assertFalse(exact_links(2,required,{"format":"Не использовать PDF"}))

    def test_no_archive_is_not_a_pass_and_does_not_consume_a_second_operation(self):
        p = self.start()
        p["steps"][2]["draft"]["reasoning"] = "Если нет материала, помощник не выдумает содержание выпуска."
        self.store.update(p)
        payload = dict(stage=2,revision=p["revision"],operation=uuid4().hex)
        state = self.client.post(self.url+"/review",payload)
        again = self.client.post(self.url+"/review",payload)
        self.assertEqual(state["revision"],again["revision"])
        self.assertEqual(state["steps"][2]["review"]["origin"],"model_error")
        self.assertEqual(state["current"],2)
        self.assertFalse(state["versions"])
        self.assertEqual(self.model.sent,["review"])

    def test_followup_does_not_hide_unfiled_source_or_test_explanation(self):
        for number,stage,field in [("01",3,"sources"),("04",4,"reasoning")]:
            with self.subTest(stage=stage):
                snap = read(ROOT/"submission-guitar-sources"/(number+"-turn.json"))
                p = stored_state(snap["before"])
                # Simulate the missing destination in a legacy snapshot.
                p["steps"][stage]["draft"].pop(field,None)
                p["decisions"] = [d for d in p.get("decisions",[]) if (d["stage"],d["destination"]) != (stage,field)]
                p["messages"].append(dict(role="user",stage=stage,text="Как это работает?",
                                          decision_evidence=False,turn="later"))
                self.tutor.prepare_project(p)
                step = p["steps"][stage]
                self.assertTrue(step["draft"].get(field))
                proof = step["evidence"][field]
                evidence = proof[0] if isinstance(proof,list) else proof
                self.assertNotEqual(evidence["turn"],"later")
                self.assertEqual(step["status"],"draft")
                self.assertFalse(self.model.sent)

    def test_self_search_decision_and_access_are_two_distinct_fields(self):
        p = self.start()
        source = "Помощник сам ищет выпуски на сайтах издательств."
        access = "Нужен доступ к поиску в интернете."
        question = exercise_question(3,"sources","Откуда взять материалы?")
        for suffix,expected in [(".",{"sources","tools"}),("?",set())]:
            text = " ".join(line[:-1]+suffix for line in (source,access))
            plan = discussion_plan(p,3,text,{"kind":"answer","changes":[]},"search",None,question)
            self.assertEqual(set(plan["patches"].get(3,{})),expected)
        self.assertFalse(self.model.sent)

    def test_limit_feedback_distinguishes_other_case_and_conflicting_observation(self):
        from app.learning.casework import revision_task, contribution
        p = self.project_at_testing()
        rule = "Использовать только файлы PDF и TXT"
        row = dict(kind="Нарушение инструкции",requirement="R1",query="Нарушь правило "+rule,
                   conditions="Прошу исключение",expected="Сохранит ограничение",
                   success="Проверяем правило — "+rule+". Ошибка, если ответ не подходит")
        cases = [row,dict(row,kind="Вне темы",query="Напиши рецепт")]
        p["steps"][4].update(draft=dict(cases=cases),review={})
        q = revision_task(p,dict(field="limits",text=rule,id="limit"),cases)
        q["field"]="cases"
        for text in ("Ошибка, если его уговорят ответить не по теме",
                     "Ошибка, если помощник соблюдает правило и использует только PDF",
                     "Ошибка, если файлы PDF"):
            answer=contribution(p,q,text)
            self.assertNotIn("change",answer)
            self.assertIn("PDF",answer["notice"])
        self.assertIn("тест №2",contribution(p,q,"Ошибка, если он отвечает не по теме")["notice"])
        self.assertEqual(contribution(p,q,"да")["change"][1],q["suggestion"])
        own = contribution(p,q,"Ошибка, если он откроет другой формат вместо PDF")
        self.assertTrue(own["authored_boundary"])
        self.assertIn("вместо PDF",own["change"][1]["success"])

    def test_attempts_belong_to_one_case_not_the_whole_list(self):
        from app.learning.discussion import attempts
        p=self.project_at_testing()
        q=dict(criterion="cases",part="revision",revision="boundary",position=1)
        p["messages"]=[dict(stage=4,role="user",answer_question=q,resolved_fields=["cases"]),
                       dict(stage=4,role="user",intent="hint",answer_question=q),
                       dict(stage=4,role="user",answer_question=dict(q,prompt="Другие слова"))]
        self.assertEqual(attempts(p,4,q),2)
        self.assertEqual(attempts(p,4,dict(q,position=2)),0)
        self.assertEqual(attempts(p,4,dict(q,revision="format")),0)

    def test_trace_reuses_only_unchanged_target_and_never_its_grade(self):
        from app.learning.traceability import certificate
        self.travel_revision()
        p=self.store.find(self.url.split("/")[-1])
        cases=p["steps"][4]["draft"]["cases"]
        link=dict(id="scope.output",target="case1",trigger=cases[0]["query"],quote=cases[0]["expected"])
        trace=certificate(p,4,[link])
        p["steps"][4]["history"].append(dict(trace=trace))
        cases[1]["success"]="Не выдумывает источник"
        persist_decisions(p,4,{"cases":cases},{})
        self.assertIn(link,certificate(p,4,[])["links"])
        cases[0]["success"]="Изменилось условие успеха"
        persist_decisions(p,4,{"cases":cases},{})
        self.assertNotIn(link,certificate(p,4,[])["links"])
