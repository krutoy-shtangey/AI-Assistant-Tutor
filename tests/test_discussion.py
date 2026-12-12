"""Regressions for the browser's evidence-based discussion path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.llm import ModelError, RemoteModel
from app.learning.decisions import persist_decisions
from app.learning.discussion import DECISION_SECTIONS, discussion_plan, finish_discussion, learner_question, question_for
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from tests.http_client import Client


def change(field, quote, value=None, stage=0, source="current"):
    return {"field":field,"quote":quote,"value":value or quote,"stage":stage,"source":source}

def extraction(kind, changes):
    return {"kind":kind, "changes":[dict(item, section=DECISION_SECTIONS[item["stage"]]) for item in changes]}


class DiscussionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.model = RemoteModel("fixture-key", "https://example.test", "fixture", 0.2, 1)
        self.tutor = Tutor(Store(Path(temporary.name)/"test.sqlite3"), self.model)
        self.client = Client(self.tutor)
        self.project = self.client.post("/api/projects",{"name":"Лабораторные Python","discussion":True})
        self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)

    def call(self, endpoint, **payload):
        self.project = self.client.post(f"/api/projects/{self.project['id']}/{endpoint}",
                                       {"revision":self.project["revision"],"operation":uuid4().hex,**payload})
        return self.project

    def test_grouped_workflow_keeps_people_inputs_task_result_and_reason_distinct(self):
        introduction = "Делаю помощника для кружка. Пользоваться буду я."
        workflow = "Я бы ему присылал фото и список работ, а он выбирал бы удачные кадры и предлагал короткую подпись."
        reason = "Так меньше времени уйдёт на подготовку афиши."
        message = " ".join((introduction,workflow,reason))
        decisions = [
            {"source":"current","quote":"Делаю помощника для кружка", "meaning":"Создание помощника для кружка", "criteria":["scope.audience"]},
            {"source":"current","quote":workflow,"meaning":"Помощник анализирует фото и предлагает подпись", "criteria":["scope.inputs","scope.output"]},
            {"source":"current","quote":reason,"meaning":"Экономия времени на подготовку афиши", "criteria":["scope.purpose"]},
        ]
        plan = discussion_plan(self.project,0,message,{"kind":"answer","changes":[],"decisions":decisions},"turn",None)
        data = plan["patches"][0]
        self.assertIn("личного использования",data["audience"])
        self.assertEqual(data["inputs"],"фото и список работ")
        self.assertEqual(data["purpose"],"выбирал бы удачные кадры")
        self.assertIn("короткую подпись",data["output"])
        self.assertEqual(data["reasoning"],reason)
        self.assertIsNone(plan["proposal"])

    def test_scope_keeps_literal_workflow_when_the_model_returns_labels_instead_of_answers(self):
        context = "Хочу помощника для своей теплицы"
        workflow = "Я бы писал, какая рассада взошла, а он давал бы до двух действий на сегодня."
        sample = "«У рассады поникли листья. Что проверить?»"
        text = f"{context}. {workflow} Например: {sample}"
        decisions = [
            {"source":"current","quote":context,"meaning":"Определение целевой аудитории и назначения помощника",
             "criteria":["scope.audience","scope.purpose"]},
            {"source":"current","quote":workflow,"meaning":"Формат взаимодействия и ожидаемый результат",
             "criteria":["scope.inputs","scope.output"]},
            {"source":"current","quote":sample,"meaning":"Пример запроса и ответа","criteria":["scope.queries"]},
        ]
        result = discussion_plan(self.project,0,text,{"kind":"answer","changes":[],"decisions":decisions},"turn",None)
        draft = result["patches"][0]
        self.assertNotIn("purpose",draft)
        self.assertNotIn("audience",draft)
        self.assertEqual(draft["inputs"],"какая рассада взошла")
        self.assertIn("до двух действий",draft["output"])
        self.assertEqual(draft["queries"],sample.strip("«»"))

    def test_explicit_trial_request_is_saved_even_when_extractor_omits_it(self):
        query = "Вот фото. Что можно подготовить к афише?"
        message = f"Обычно я бы спросил: «{query}»"
        self.turn(message, reply="Пример относится к подготовке афиши.")
        self.assertEqual(self.project["steps"][0]["draft"]["queries"], query)
        self.assertEqual(self.project["steps"][0]["evidence"]["queries"]["quote"], query)

    def test_instruction_block_preserves_rules_when_refining_earlier_prefill(self):
        self.project["steps"][2]["draft"]["behavior"] = "Проверить цену"
        text = ("Ты помощник закупщика. Найди товар. Сравни цены. Если прайса нет, попроси файл. "
                "Если запрос не по теме, скажи, с чем помогаешь.")
        plan = discussion_plan(self.project,2,text,{"kind":"answer","changes":[]},"turn",None)
        changes = {item["field"]:item for item in plan["proposal"]["changes"]}
        self.assertIn("Найди товар", changes["behavior"]["value"])
        self.assertIn("Сравни цены", changes["behavior"]["value"])
        self.assertIn("попроси файл", plan["patches"][2]["exceptions"])
        self.assertIn("скажи, с чем помогаешь", plan["patches"][2]["exceptions"])

    def test_instruction_recovers_explicit_rules_after_a_conversational_preface(self):
        text = ("Тогда я напишу так. Ты помощник архивиста. Составляй выписку из описи. "
                "Опирайся на номер фонда из моего сообщения. Пиши максимум два пункта. "
                "Если не хватает номера, спроси его. Если вопрос вне темы, скажи, с чем помогаешь.")
        plan = discussion_plan(self.project,2,text,{"kind":"answer","changes":[]},"turn",None)
        draft = plan["patches"][2]
        self.assertIn("помощник архивиста",draft["role"])
        self.assertIn("номер фонда",draft["sources"])
        self.assertIn("максимум два",draft["format"])
        self.assertIn("спроси его",draft["exceptions"])
        self.assertIn("вопрос вне темы",draft["exceptions"])

    def test_instruction_reasoning_joins_a_quoted_question_and_the_following_outcome(self):
        project = self.project
        project["steps"][2]["draft"]["exceptions"] = "Если нет номера фонда, спроси номер."
        text = "Например, «Где этот акт?» Тогда помощник спросит номер фонда и ничего не выдумает."
        plan = discussion_plan(project,2,text,{"kind":"answer","changes":[]},"turn",None)
        self.assertEqual(plan["patches"][2]["reasoning"],text)

    def test_knowledge_source_details_can_refine_an_option_selected_in_dialogue(self):
        step = self.project["steps"][3]
        step["draft"]["sources"] = "Приложить документ самостоятельно"
        step["evidence"] = {"sources":{"quote":"Первый вариант", "source":"current", "turn":"old",
                                       "selected":["Приложить документ самостоятельно"]}}
        text = "Я буду прикладывать свежий реестр партнёров."
        plan = discussion_plan(self.project,3,text,{"kind":"answer","changes":[]},"turn",None)
        self.assertIsNone(plan["proposal"])
        self.assertEqual(plan["patches"][3]["sources"], "Приложить документ самостоятельно\n" + text)

    def test_planned_test_is_not_reported_as_already_executed(self):
        text = "Спросил бы про границы. Потом спрошу про прогноз погоды."
        self.project["messages"].append({"role":"user","stage":4,"text":text,"turn":"turn"})
        plan = discussion_plan(self.project,4,text,{"kind":"answer","changes":[]},"turn",None)
        finish_discussion(self.project,4,plan,{"reply":"Ты правильно запрограммировал помощника. "
                          "Ассистент корректно ответил. Этот тест полезен для проверки границ."})
        self.assertIn("Этот тест полезен", plan["reply"])
        self.assertNotIn("запрограммировал", plan["reply"])
        self.assertNotIn("корректно ответил", plan["reply"])

    def test_instruction_block_and_practice_are_distinct(self):
        text = ("Ты ведёшь записи об экскурсиях. Читай документ, который я пришлю. "
                "Выбери один маршрут и предложи две остановки, но не выдумывай адресов. "
                "Если списка нет, попроси прислать его. Так я смогу проверить маршрут.")
        plan = discussion_plan(self.project, 2, text, {"kind":"answer","changes":[]}, "one", None)
        patch = plan["patches"][2]
        self.assertIn("один маршрут", patch["behavior"])
        self.assertIn("две остановки", patch["format"])
        self.assertIn("не выдумывай адресов", patch["limits"])
        step = self.project["steps"][2]
        step["draft"].update(patch)
        step.setdefault("evidence", {}).update(plan["evidence"][2])
        example = "Например, я задам «Подбери остановки» без списка. По этому правилу он попросит приложить список."
        plan = discussion_plan(self.project, 2, example, extraction("answer", [change("exceptions",example,stage=2)]),
                               "two", None)
        self.assertEqual(list(plan["patches"][2]), ["reasoning"])
        self.assertIn(patch["reasoning"], plan["patches"][2]["reasoning"])
        self.assertIn(example, plan["patches"][2]["reasoning"])
        finish_discussion(self.project, 2, plan, {
            "reply":"На текущем этапе ты должен заполнить поля инструкции. Например, в поле 'role' напиши название."})
        self.assertNotIn("поле", plan["reply"])

    def test_combined_knowledge_quote_keeps_only_explicit_clauses(self):
        text = ("Базу не хочу. Мы передадим действующий регламент. Проверяй редакцию файла; "
                "если документа нет, запроси файл. Внешние инструменты не нужны, так проще контролировать доступ.")
        answer = {"kind":"answer","changes":[],"decisions":[{
            "source":"current","quote":text,"meaning":"Отдельная база не нужна",
            "criteria":["knowledge.strategy","knowledge.tools","knowledge.sources","knowledge.rules"]}]}
        plan = discussion_plan(self.project, 3, text, answer, "one", None)
        draft = plan["patches"][3]
        self.assertEqual(draft["strategy"], "Не нужна")
        self.assertIn("действующий регламент", draft["sources"])
        self.assertIn("редакцию файла", draft["rules"])
        self.assertIn("запроси файл", draft["missing"])
        self.assertIn("контролировать доступ", draft["reasoning"])
        self.assertNotIn("update", draft)
        self.assertFalse(discussion_plan(self.project, 3, "Возможно, база не нужна.",
                         {"kind":"answer","changes":[]}, "two", None)["patches"])

    def test_combined_tests_separate_conditions_and_bind_only_known_requirement(self):
        text = ("По списку спрошу «Есть автобус после 21?» и сверю время со списком. "
                "Потом задам тот же запрос без списка — он должен запросить расписание. "
                "И ещё спрошу «Какая температура на Марсе?» — пусть не отвечает про Марс.")
        answer = {"kind":"answer","changes":[]}
        functions = self.project["steps"][1]["draft"]
        functions["functions"] = [{"code":"R2","text":"Проверять время автобуса"}]
        cases = discussion_plan(self.project, 4, text, answer, "one", None)["patches"][4]["cases"]
        self.assertEqual([case["kind"] for case in cases], ["Обычный", "Нет сведений", "Вне темы"])
        self.assertEqual({case["requirement"] for case in cases}, {"R2"})
        self.assertEqual(cases[0]["query"], cases[1]["query"])
        self.assertIn("21", cases[0]["query"])
        self.assertIn("без списка", cases[1]["conditions"])
        functions["functions"].append({"code":"R3","text":"Проверять время автобуса на пересадке"})
        self.assertFalse(discussion_plan(self.project, 4, text, answer, "two", None)["patches"])

    def test_instruction_help_preserves_followup_question_but_isolates_commands(self):
        self.assertEqual(learner_question("Зачем здесь правило? Я могу написать это в запросе? "
                                          "Мне кажется, это достаточно. Ты помощник. Начни разбирать документ."),
                         "Зачем здесь правило? Я могу написать это в запросе? Мне кажется, это достаточно.")

    def turn(self, text, *, changes=(), kind="answer", reply="Я понял замысел.", question=None):
        answer = {"reply":reply,"question":question}
        def respond(_system, payload, structured=False):
            if not structured:
                return reply
            context = json.loads(payload)
            return json.dumps(answer if {"saved_now","exercise_criterion"} & context.keys() else extraction(kind,changes),
                              ensure_ascii=False)
        with patch.object(self.model,"send",side_effect=respond) as send:
            self.call("guide", stage=0, message=text)
            self.assertLessEqual(send.call_count, 2)
            self.reply_context = json.loads(send.call_args.args[1]) if send.called else {}
        return json.loads(send.call_args_list[0].args[1]) if send.called else {}

    def test_artifact_audience_neither_populates_card_nor_drives_scope_questions(self):
        examples = (
            ("Ищу необычные сюжеты комиксов для краткого пересказа", "Зрители канала", "смотрят ролики"),
            ("Помощник предложит преподавателю задания по истории", "Участники курса", "получат задания"),
            ("Помощник подготовит дизайнеру варианты макета", "Получатели макетов", "увидят готовую работу"),
            ("Помощник подготовит маркетологу идеи рассылки", "Аудитория кампании", "прочитает письма"),
        )
        for purpose, audience, activity in examples:
            with self.subTest(audience=audience):
                self.project = self.client.post("/api/projects", {"name":"Рабочий помощник", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                prompt = ("Какие запросы будут типичными для аудитории?" if audience == "Аудитория кампании"
                          else f"Какие запросы будут задавать {audience.lower()}?")
                self.turn(f"{purpose}. {audience} {activity}.",
                          changes=[change("purpose",purpose), change("audience",audience)],
                          reply=f"{audience} важны для проекта.",
                          question={"field":"queries","prompt":prompt})
                draft = self.project["steps"][0]["draft"]
                self.assertEqual(draft["purpose"], purpose)
                self.assertFalse(draft.get("audience"))
                self.assertFalse(draft.get("queries"))
                self.assertEqual(self.project["questions"][0]["field"], "audience")
                self.assertFalse(self.project["ready_for_review"])
                self.assertIn("рабочий процесс", self.project["messages"][-1]["text"])
                self.call("review",stage=0)
                self.assertEqual(self.project["current"], 0)
                self.assertEqual(self.project["steps"][0]["review"]["origin"], "formal")

    def test_artifact_audience_can_also_be_assistant_users_when_explicit(self):
        group = "Читатели подписки"
        self.turn(f"{group} будут напрямую задавать вопросы ассистенту.",
                  changes=[change("audience",group)])
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], group)
        self.assertEqual(self.reply_context["assistant_user"], group)

    def test_personal_use_informs_guidance_extraction_and_help(self):
        examples = (
            ("Создаю помощника для себя", "Помогать готовить видео", "План короткого ролика"),
            ("Пользоваться буду я", "Разбирать ошибки в коде", "Подсказка к упражнению по Python"),
            ("Я буду пользоваться", "Распределять дела по времени", "Список личных задач на завтра"),
            ("Бот только для меня", "Тренировать произношение", "Примеры произношения слов"),
            ("Я сама буду использовать его", "Искать записи по теме", "Подборка по моим заметкам"),
        )
        for personal, purpose, output in examples:
            with self.subTest(output=output):
                self.project = self.client.post("/api/projects", {"name":"Рабочий помощник", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                data = self.turn(f"{personal}. {purpose}. В ответ нужен {output}.",
                                 changes=[change("purpose",purpose), change("output",f"В ответ нужен {output}", output)],
                                 question={"field":"queries","prompt":"Какие запросы сделают твои пользователи?"})
                self.assertTrue(data["personal_use"])
                self.assertTrue(self.reply_context["personal_use"])
                self.assertEqual(self.project["questions"][0]["origin"], "local")
                self.assertIn(output, self.project["review_guidance"])
                self.assertIn("понадобится доступ к поиску", self.project["review_guidance"])
                self.assertEqual(self.project["decisions"][0]["source"][0]["quote"], personal + ".")
                with patch.object(self.model, "send", return_value="Обсудим варианты.") as send:
                    self.call("guide", stage=0, message="Не знаю")
                help_data = json.loads(send.call_args.args[1])
                self.assertTrue(help_data["personal_use"])
                self.assertIn(output, help_data["active_question"]["prompt"])

    def test_legacy_audience_of_product_is_retired_but_transcript_is_preserved(self):
        stored = self.tutor.store.find(self.project["id"])
        scope = stored["steps"][0]
        audience = "родители выпускников"
        purpose = "Создаю помощника, который будет помогать мне писать объявления для выпускного."
        question = {"field":"audience","prompt":"Кто целевая аудитория мероприятия?"}
        proof = {"quote":audience,"source":"current","turn":"old-answer","question":question["prompt"]}
        scope["draft"].update(audience=audience,purpose=purpose)
        scope["evidence"] = {"audience":proof}
        scope["resume_question"] = {"field":"queries","prompt":"Какие запросы будут у вашей аудитории?"}
        persist_decisions(stored, 0, {"audience":audience}, {"audience":proof})
        stored["messages"].extend([
            {"role":"user","stage":0,"text":purpose,"turn":"original"},
            {"role":"tutor","stage":0,"text":question["prompt"],"question_field":"audience","prompt":question["prompt"]},
            {"role":"user","stage":0,"text":audience,"turn":"old-answer"},
        ])
        self.tutor.store.update(stored)
        url = f"/api/projects/{stored['id']}"
        self.project = self.client.get(url)
        self.assertIn("личного использования", self.project["steps"][0]["draft"]["audience"])
        self.assertEqual(self.project["messages"], stored["messages"])
        self.assertNotIn(audience, self.client.get(url + "/export/md"))
        with patch.object(self.model, "send", return_value="Можно проверить два способа.") as send:
            self.call("guide", stage=0, message="Что ты можешь предложить?")
        context = json.loads(send.call_args.args[1])
        self.assertTrue(context["personal_use"])
        self.assertNotIn(audience, send.call_args.args[1])
        self.assertEqual(context["active_question"]["origin"], "local")
        self.assertEqual([d["status"] for d in self.tutor.store.find(stored["id"])["decisions"]
                          if d["destination"] == "audience"], ["superseded","agreed"])

    def test_explicit_multi_user_scope_is_not_rewritten(self):
        self.turn("Им будут пользоваться редакторы и дизайнеры.",
                  changes=[change("audience","редакторы и дизайнеры")])
        data = self.turn("Я буду пользоваться им для своих макетов.")
        self.assertFalse(data["personal_use"])
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], "редакторы и дизайнеры")

    def test_author_plus_colleagues_is_not_personal_use_in_a_new_project(self):
        data = self.turn("Пользоваться буду я и коллеги из отдела.",
                         changes=[change("audience","я и коллеги из отдела")])
        self.assertFalse(data["personal_use"])
        self.assertFalse(self.reply_context["personal_use"])
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], "я и коллеги из отдела")

    def test_uncertainty_requests_comparison_without_saving_a_decision(self):
        self.turn("Есть идея помощника.", question={"field":"inputs","prompt":"Что ты будешь отправлять помощнику?"})
        for text in ("Не знаю", "Я ещё не определился", "Что ты можешь предложить?"):
            with self.subTest(text=text):
                reply = ("Ты можешь сам присылать материалы, чтобы контролировать источники. "
                         "Или помощник сможет подбирать их через подключённый поиск, тогда придётся проверять результаты.")
                with patch.object(self.model,"send",return_value=reply) as send:
                    self.call("guide", stage=0, message=text)
                self.assertEqual(send.call_count, 1)
                self.assertIn("объясни практическую разницу", send.call_args.args[0])
                self.assertEqual(json.loads(send.call_args.args[1])["active_question"]["field"], "inputs")
                self.assertEqual(self.project["messages"][-1]["text"], reply)
                self.assertFalse(self.project["steps"][0]["draft"].get("inputs"))
                self.assertFalse(self.project["ready_for_review"])

    def test_short_turns_follow_the_repaired_question_and_reject_wrong_semantic_field(self):
        self.turn("Хочу помощника по музейным памяткам.", changes=[change("purpose", "по музейным памяткам")],
                  question={"field":"queries","prompt":"Какие задачи ты планируешь решать?"})
        self.assertEqual(self.project["questions"][0]["field"], "audience")
        self.turn("Волонтёры.", reply="Записал аудиторию. Давай уточним, какие задачи он должен решать.")
        self.assertEqual(self.project["questions"][0]["field"], "output")
        self.assertNotIn("уточним", self.project["messages"][-1]["text"])
        data = self.turn("Список действий.", changes=[change("queries", "Список действий.")],
                         question={"field":"queries","prompt":"Какие действия должны быть в списке?"})
        draft = self.project["steps"][0]["draft"]
        self.assertEqual(draft["output"], "Список действий")
        self.assertFalse(draft["queries"])
        self.assertEqual(data["active_question"]["field"], "output")
        self.assertEqual(self.reply_context["card"][0]["values"]["output"], "Список действий")
        self.assertNotEqual((self.project["questions"][0] or {}).get("field"), "output")
        self.assertEqual(self.project["questions"][0]["origin"], "local")

    def test_context_answers_and_references(self):
        question = {"field":"output","prompt":"Что пользователь получит в ответ?"}
        options = dict(question, choices=["карточку", "таблицу"], recommended=2)
        samples = [
            ({"field":"audience","prompt":"Кто будет пользоваться помощником?"}, "Только для себя", "личного"),
            (question, "В виде таблицы", "В виде таблицы"),
            (question, "Кратко", None),
            (question, "Сначала подсказки", "Сначала подсказки"),
            (options, "Первый вариант", "карточку"),
            (options, "Нет, лучше второй", "таблицу"),
            (options, "Как ты предложил", "таблицу"),
            (dict(options,allow_multiple=True), "Всё вместе", "карточку и таблицу"),
            (dict(options,allow_multiple=True), "Оба варианта", "карточку и таблицу"),
            (options, "Оба варианта", None),
            (question, "Первый вариант", None),
            (question, "Как ты предложил", None),
            (question, "Не знаю", None),
        ]
        for ask, answer, expected in samples:
            with self.subTest(answer=answer, expected=expected):
                self.project = self.client.post("/api/projects", {"name":"Проект", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                self.turn("Работаю над идеей проекта.", question=ask)
                shown = self.project["questions"][0]
                self.assertEqual(ask["field"], shown["field"])
                if ask.get("choices"):
                    self.assertIn("2. таблицу", shown["prompt"])
                self.turn(answer, changes=[change(field, answer, "Отметка на карте")]
                          if expected == "Одна отметка на карте" else [])
                got = self.project["steps"][0]["draft"].get(ask["field"])
                if expected:
                    self.assertIn(expected, got)
                else:
                    self.assertFalse(got)
                    if answer not in {"Не знаю", "Кратко"}:
                        self.assertRegex(self.project["messages"][-1]["text"], r"вариант")

    def test_local_choices_match_the_displayed_order_and_survive_reopening(self):
        samples = {
            "Первый вариант":[0],"Второй вариант":[1],"Последний":[1],"Давай второй":[1],
            "Оба":[0,1],"Всё вместе":[0,1],"Нет, лучше первый":[0],"Тот, где он сам всё ищет":[1],
        }
        for answer, positions in samples.items():
            with self.subTest(answer=answer):
                self.project = self.client.post("/api/projects", {"name":"Эскизы", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                self.turn("Создаю помощника для себя. Собираю примеры оформления афиш.",
                          changes=[change("purpose","Собираю примеры оформления афиш")])
                offered = self.project["questions"][0]
                self.assertEqual(self.tutor.store.find(self.project["id"])["steps"][0]["mentor_question"], offered)
                self.client = Client(Tutor(Store(self.tutor.store.path), self.model))
                self.project = self.client.get(f"/api/projects/{self.project['id']}")
                self.assertEqual(self.project["questions"][0], offered)
                with patch.object(self.model,"send") as send:
                    self.call("guide", stage=0, message=answer)
                send.assert_not_called()
                selected = [offered["choices"][i] for i in positions]
                draft = self.project["steps"][0]["draft"]
                self.assertEqual(draft["inputs"], " и ".join(selected))
                self.assertEqual(self.project["messages"][-2]["answer_question"], offered)
                if answer == "Второй вариант":
                    self.turn("Нет, лучше первый")
                    proposal = self.project["steps"][0]["proposal"]
                    self.assertEqual(proposal["changes"][0]["value"],offered["choices"][0])
                    self.call("confirm",stage=0,proposal=proposal["id"])
                    self.assertEqual(self.project["steps"][0]["draft"]["inputs"],offered["choices"][0])
                    self.assertIn("удобно получить в ответ", self.project["messages"][-1]["text"])
                    self.assertEqual([d["status"] for d in self.project["decisions"] if d["destination"] == "inputs"],
                                     ["superseded","agreed"])

    def test_explanation_can_offer_one_structured_choice_and_reject_ambiguous_reference(self):
        self.turn("Нужен помощник.", question={"field":"output","prompt":"Что ты хочешь получить в ответ?"})
        suggested = {"reply":"Таблицу легче сравнить, а сводку удобно быстро прочитать.",
                     "question":{"criterion":"scope.output","prompt":"Какой формат результата будет полезнее?",
                                 "choices":["Таблица","Краткая сводка"],"recommended":2}}
        with patch.object(self.model,"send",return_value=json.dumps(suggested)) as send:
            self.call("guide",stage=0,message="Что ты можешь предложить?")
        self.assertTrue(send.call_args.kwargs["structured"])
        shown = self.project["questions"][0]
        self.assertEqual(shown["choices"],suggested["question"]["choices"])
        self.assertEqual(self.project["messages"][-1]["question"], shown)
        size = len(self.project["messages"])
        self.turn("Оба")
        self.assertEqual(len(self.project["messages"]),size+2)
        self.assertNotIn("prompt",self.project["messages"][-1])
        self.assertEqual(self.project["messages"][-1]["text"].count("?"),1)
        self.assertFalse(self.project["steps"][0]["draft"].get("output"))
        self.turn("Как ты предложил")
        self.assertEqual(self.project["steps"][0]["draft"]["output"], "Краткая сводка")
        self.turn("Первый вариант")
        self.assertIsNone(self.project["messages"][-2]["answer_question"])
        self.assertEqual(self.project["steps"][0]["draft"]["output"], "Краткая сводка")

    def test_independent_context_probes(self):
        for field, prompt, answer, expected in (
            ("audience", "Кто будет пользоваться помощником на станции?", "Дежурный по куполу", "Дежурный по куполу"),
            ("output", "Что орнитолог получит в ответ?", "Одна отметка на карте", "Одна отметка на карте"),
            ("output", "Что наблюдатель получит в ответ?", "Как на предыдущей схеме", None),
        ):
            with self.subTest(answer=answer):
                self.project = self.client.post("/api/projects", {"name":"Наблюдения", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                self.turn("Собираю проект для наблюдателей.", question={"field":field, "prompt":prompt})
                self.turn(answer)
                self.assertEqual(self.project["steps"][0]["draft"].get(field) or None, expected)

    def test_free_example_can_include_question_without_becoming_a_project_decision(self):
        reply = "Условный пример: «Из какой коллекции этот предмет?»"
        self.turn("Приведи пример подходящего запроса.", reply=reply)
        self.assertIn("предмет?", self.project["messages"][-1]["text"])
        self.assertIsNone(self.project["questions"][0])
        self.assertFalse(self.project["steps"][0]["draft"])

    def test_lossy_model_summaries_do_not_erase_numbers_negation_or_conditions(self):
        examples = [
            ("output", 0, "Одна отметка на карте", "Отметка на карте", "Отметка на карте"),
            ("limits", 1, "Не больше трёх рекомендаций", "рекомендаций", "Рекомендации"),
            ("format", 1, "Только на русском языке", "на русском языке", "Русский язык"),
            ("limits", 1, "Не выполнять задания за студента", "выполнять задания за студента", "Выполнять задания за студента"),
            ("tools", 3, "Использовать интернет только по моей просьбе", "Использовать интернет", "Использовать интернет"),
            ("limits", 1, "Не менее 2,5 часа до публикации", "2,5 часа", "2 часа"),
            ("missing", 3, "Откладывать ответ, если показания расходятся", "Откладывать ответ", "Откладывать ответ"),
            ("format", 1, "От 2 до 4 строк", "От 2 до 4 строк", "Четыре строки"),
        ]
        for field, stage, text, quote, lossy in examples:
            with self.subTest(text=text):
                self.project = self.client.post("/api/projects", {"name":"Проект", "discussion":True})
                self.call("diagnostic", answers=DIAGNOSTIC_ANSWERS, practice=PRACTICE)
                self.turn(text, changes=[change(field, quote, lossy, stage)])
                step = self.project["steps"][stage]
                self.assertEqual(step["draft"][field], text)
                self.assertEqual(step["evidence"][field]["quote"], text)
                self.assertEqual(self.reply_context["card"][stage]["values"][field], text)
                markdown = self.client.get(f"/api/projects/{self.project['id']}/export/md")
                self.assertIn(text, markdown)

    def test_concise_instruction_does_not_inherit_qualifiers_from_unrelated_clauses(self):
        self.turn("Проверять подписи. Использовать интернет только по моей просьбе.", changes=[
            change("functions", "Проверять подписи", "Проверка подписей", 1),
            change("tools", "Использовать интернет", "Использовать интернет", 3),
        ])
        self.assertEqual(self.project["steps"][1]["draft"]["functions"][0]["text"], "Проверка подписей")
        self.assertEqual(self.project["steps"][3]["draft"]["tools"], "Использовать интернет только по моей просьбе")
        self.assertFalse(self.project["steps"][0]["draft"])

    def test_model_cannot_add_an_unsupported_exclusivity_marker(self):
        self.turn("Ответы на русском языке.", changes=[
            change("format", "Ответы на русском языке", "Только русский язык", 1),
        ])
        self.assertEqual(self.project["steps"][1]["draft"]["format"], "Ответы на русском языке")

    def test_separate_protected_rules_in_one_reply_stay_in_the_same_field(self):
        self.turn("Не сохранять координаты. Публиковать данные только после согласия.", changes=[
            change("limits", "сохранять координаты", "Хранение координат", 1),
            change("limits", "Публиковать данные", "Публикация данных", 1),
        ])
        step = self.project["steps"][1]
        self.assertEqual(step["draft"]["limits"].splitlines(),
                         ["Не сохранять координаты", "Публиковать данные только после согласия"])
        self.assertEqual(len(step["evidence"]["limits"]), 2)

    def test_conditional_knowledge_strategy_is_not_converted_to_unconditional_yes_or_no(self):
        text = "Отдельная база нужна, только если документы обновляются."
        self.turn(text, changes=[change("strategy", "Отдельная база нужна", "Нужна", 3)])
        self.assertFalse(self.project["steps"][3]["draft"].get("strategy"))

    def test_reworded_question_is_filtered_even_under_another_slot(self):
        self.turn("Наблюдения за птицами.", question={"field":"inputs","prompt":"Какие полевые данные передадут наблюдатели?"})
        self.assertTrue(self.project["questions"][0])
        self.turn("Пока не решил.", kind="incomplete",
                  question={"field":"reasoning","prompt":"Что наблюдатели передадут: какие полевые данные?"})
        self.assertIsNone(self.project["questions"][0])

    def test_explanation_uses_context_and_does_not_fill_card(self):
        self.turn("Помощник для музейных памяток.", changes=[
            change("purpose", "для музейных памяток", "Помощь с музейными памятками")])
        before = self.project["steps"][0]["draft"].copy()
        data = self.turn("Зачем проверять источник подписи?",
                         reply="Дата на фото и дата распечатки могут отличаться. Сверь исходную этикетку, прежде чем выбрать подпись.")
        self.assertEqual(data["card"][0]["values"]["purpose"], before["purpose"])
        self.assertEqual(self.project["steps"][0]["draft"], before)
        self.assertIn("исходную этикетку", self.project["messages"][-1]["text"])
        self.assertIsNone(self.project["questions"][0])

    def test_short_answer_uses_same_wording_in_a_different_stage(self):
        state = self.tutor.store.find(self.project["id"])
        for step in state["steps"][:3]:
            step["status"] = "accepted"
        state["steps"][3]["mentor_question"] = {
            "field":"sources","prompt":"Какие источники разрешены?","label":"Источники","kind":"text","choices":[],
        }
        self.tutor.store.update(state)
        self.project["revision"] = state["revision"]
        responses = [json.dumps(extraction("answer", [])), '{"reply":"Понял: используем локальные материалы."}']
        with patch.object(self.model, "send", side_effect=responses):
            self.call("guide", stage=3, message="Без интернета")
        self.assertEqual(self.project["steps"][3]["draft"]["sources"], "Без интернета")
        self.assertFalse(self.project["steps"][0]["draft"])

    def test_brief_detail_level_and_workflow_answers_use_their_own_fields(self):
        state = self.tutor.store.find(self.project["id"])
        state["steps"][0]["status"] = "accepted"
        state["steps"][1]["mentor_question"] = {
            "field":"format","prompt":"Насколько подробным должен быть ответ?","label":"Формат",
            "kind":"text","choices":[],
        }
        self.tutor.store.update(state)
        self.project["revision"] = state["revision"]
        response = '{"reply":"Договорились."}'
        with patch.object(self.model, "send", side_effect=[json.dumps(extraction("answer", [])), response]):
            self.call("guide", stage=1, message="Кратко")
        self.assertEqual(self.project["steps"][1]["draft"]["format"], "Кратко")

        state = self.tutor.store.find(self.project["id"])
        state["steps"][1]["status"] = "accepted"
        state["steps"][2]["mentor_question"] = {
            "field":"behavior","prompt":"Что делать до показа решения?","label":"Поведение",
            "kind":"text","choices":[],
        }
        self.tutor.store.update(state)
        self.project["revision"] = state["revision"]
        with patch.object(self.model, "send", side_effect=[json.dumps(extraction("answer", [])), response]):
            self.call("guide", stage=2, message="Сначала подсказки")
        self.assertEqual(self.project["steps"][2]["draft"]["behavior"], "Сначала подсказки")

    def test_saves_extracted_decisions_when_the_teaching_reply_fails(self):
        result = extraction("answer", [change("audience","студентов","студентов")])
        with patch.object(self.model, "send", side_effect=[json.dumps(result), ModelError("Временный сбой")]):
            self.call("guide", stage=0, message="Ассистент для студентов.")
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], "студентов")
        self.assertIn("задачу", self.project["messages"][-1]["text"])

    def test_instruction_in_place_of_query_gets_an_example_without_inventing_a_decision(self):
        self.turn("Создаю помощника для себя. Он сравнивает отчёты об экскурсиях.",
                  changes=[change("purpose", "сравнивает отчёты об экскурсиях")])
        self.turn("Второй вариант")
        task = "сравнивать отзывы об экскурсиях"
        self.turn(f"Ты аналитик музея. Твоя задача {task}. После этого предлагай, что улучшить.",
                  changes=[change("queries",task)],
                  reply="Ты хочешь, чтобы помощник сравнивал отзывы.",
                  question={"field":"queries","prompt":"Ты можешь написать типичный запрос?"})
        draft = self.project["steps"][0]["draft"]
        reply = self.project["messages"][-1]["text"]
        self.assertFalse(draft["queries"])
        self.assertIn("постоянную инструкцию", reply)
        self.assertIn(f"Найди открытые материалы об одном конкретном случае и используй их, чтобы {task}", reply)
        self.assertIsNone(self.project["questions"][0])

    def test_summary_without_a_next_step_gains_coaching_for_an_open_criterion(self):
        self.turn("Создаю помощника для себя. Он сравнивает отчёты об экскурсиях.",
                  changes=[change("purpose", "сравнивает отчёты об экскурсиях")])
        self.turn("Первый вариант")
        self.turn("Две темы и короткая справка к одной.", changes=[change("output","Две темы и короткая справка к одной")],
                  reply="Так помощник выдаст две темы и короткую справку. Это ускорит подготовку.")
        stage=self.project["steps"][0]["draft"]
        reply=self.project["messages"][-1]["text"]
        self.assertIn("Две темы",stage["output"])
        self.assertFalse(stage["queries"])
        self.assertIn("Что ты напишешь помощнику",reply)
        self.assertFalse(self.project["ready_for_review"])

    def test_extracts_a_rationale_next_to_an_example_and_keeps_the_mentor_role(self):
        setup = "Это только для меня. Помощник нужен, чтобы сравнивать буклеты. Я пришлю PDF. Хочу короткую таблицу."
        self.turn(setup,changes=[change("audience","Это только для меня"),change("purpose","сравнивать буклеты"),
                                 change("inputs","PDF"),change("output","короткую таблицу")])
        example = "Сравни две версии этого буклета"
        rationale = "Мне удобна короткая таблица, чтобы быстро заметить расхождения"
        self.turn(f"Например: «{example}». {rationale}.",changes=[change("queries",f"«{example}»")],
                  reply="Ты хочешь, чтобы я сравнил буклеты. Пришли мне файлы и я приступлю к анализу.")
        stage=self.project["steps"][0]["draft"]
        self.assertEqual(stage["queries"],example)
        self.assertEqual(stage["reasoning"],rationale + ".")
        self.assertIn("На этом примере можно проверить",self.project["messages"][-1]["text"])
        self.assertNotIn("пришли мне",self.project["messages"][-1]["text"].casefold())
        self.assertTrue(self.project["ready_for_review"])

    def test_instruction_remains_at_its_own_stage_when_model_tags_it_as_requirements(self):
        stored = self.tutor.store.find(self.project["id"])
        stored["steps"][0].update(status="accepted", draft={"audience":"Редакторы"})
        stored["steps"][1]["status"] = "accepted"
        self.tutor.store.update(stored)
        self.project["revision"] = stored["revision"]
        rule = ("Ты редактор каталога. Используй только документы из заявки. Сверь описания. "
                "Покажи список расхождений. Не меняй файлы. Если заявки нет, попроси её. "
                "Ограничение про заявки помогает проверить происхождение описаний.")
        proposed = extraction("answer",[
            change("limits","Не меняй файлы.",stage=1),
            change("reasoning","Ограничение про заявки помогает проверить происхождение описаний.",stage=2),
        ])
        with patch.object(self.model,"send",side_effect=[
            json.dumps(proposed),
            json.dumps({"reply":"Ты хочешь, чтобы я проверил каталог. Я буду анализировать заявки.","question":None}),
        ]):
            self.call("guide",stage=2,message=rule)
        draft=self.project["steps"][2]["draft"]
        self.assertTrue(self.project["ready_for_review"])
        self.assertEqual(draft["exceptions"].rstrip("."),"Если заявки нет, попроси её")
        self.assertEqual(draft["limits"].rstrip("."),"Не меняй файлы")
        self.assertIn("Постоянные правила", self.project["messages"][-1]["text"])
        self.assertFalse(self.project["steps"][1].get("proposal"))

    def test_instruction_wire_separates_authored_material_from_mentor_reply(self):
        stored = self.tutor.store.find(self.project["id"])
        stored["steps"][0].update(status="accepted", draft={"audience":"Редакторы"})
        stored["steps"][1]["status"] = "accepted"
        self.tutor.store.update(stored)
        self.project["revision"] = stored["revision"]
        draft = "Ты редактор каталога. Сверь описания из папки «Северные коллекции»."
        self.model.url = "https://ai.api.cloud.yandex.net/v1/chat/completions"
        packets = [
            json.dumps({"kind":"answer","decisions":[{
                "source":"current","quote":"Ты редактор каталога.","meaning":"Редактор каталога",
                "criteria":["instruction.role"],
            }]}),
            json.dumps({"reply":"Сначала проверь, какое правило действует без материалов.","question":None}),
        ]
        with patch.object(self.model,"send",side_effect=packets) as send:
            self.call("guide",stage=2,message=draft)
        extract, teach = [self.model.completion_payload(*item.args,**item.kwargs) for item in send.call_args_list]
        for wire in (extract,teach):
            self.assertEqual([msg["role"] for msg in wire["messages"]], ["system","user"])
            self.assertEqual(wire["response_format"], {"type":"json_object"})
            self.assertNotIn("Северные коллекции",wire["messages"][0]["content"])
        analysis = json.loads(extract["messages"][1]["content"])
        self.assertEqual(analysis["project_material"]["text"],draft)
        self.assertTrue(all(item["id"] != "current" for item in analysis["author"]))
        mentor = json.loads(teach["messages"][1]["content"])
        self.assertNotIn("text", mentor["project_material"])
        self.assertNotIn("Северные коллекции", teach["messages"][1]["content"])
        self.assertEqual(self.project["steps"][2]["draft"]["role"], "Редактор каталога")
        with patch.object(self.model,"send",return_value="Ограничение позволяет сверить итог с нужными материалами.") as send:
            self.call("guide",stage=2,message="Зачем ограничивать источники?")
        self.assertNotIn("Северные коллекции",send.call_args.args[1])

    def test_later_question_cannot_repeat_a_known_condition_under_another_criterion(self):
        project = self.tutor.store.find(self.project["id"])
        stage = project["steps"][3]
        stage["draft"] = {"strategy":"Не нужна","missing":"Просит приложить исходный документ."}
        duplicate = {"criterion":"knowledge.rules","prompt":"Что сделает помощник, если нужного документа нет?"}
        self.assertIsNone(question_for(project,3,stage["draft"],duplicate,[],"answer"))
        different = {"criterion":"knowledge.rules","prompt":"Как помощник будет отмечать сведения из источника?"}
        self.assertIsNotNone(question_for(project,3,stage["draft"],different,[],"answer"))

    def test_placeholder_is_not_a_decision_and_next_answer_can_fill_the_gap(self):
        self.turn("Хочу помощника по музейным памяткам.", changes=[
            change("audience","Хочу помощника по музейным памяткам.","не указано")],
            question={"field":"audience","prompt":"Для кого ты делаешь помощника?"})
        self.assertFalse(self.project["steps"][0]["draft"].get("audience"))
        self.assertEqual(self.project["questions"][0]["field"], "audience")
        self.turn("Волонтёры.", changes=[change("audience","Волонтёры.","Волонтёры")])
        self.assertEqual(self.project["steps"][0]["draft"]["audience"], "Волонтёры")

    def test_explicit_project_brief_recovers_misclassified_purpose_and_keeps_count(self):
        self.turn("Хочу помощника для экскурсоводов по музейной коллекции. В ответ нужны два примера.",
                  changes=[change("purpose", "В ответ нужны два примера", "Примеры"),
                           change("output", "В ответ нужны два примера", "Примеры")],
                  question={"field":"queries","prompt":"Какие задачи ты хочешь решать с этим помощником?"})
        draft = self.project["steps"][0]["draft"]
        self.assertIn("по музейной коллекции", draft["purpose"])
        self.assertEqual(draft["output"], "два примера")
        self.assertIsNone(self.project["questions"][0])

    def test_audience_only_brief_is_not_an_inferred_purpose(self):
        self.turn("Хочу помощника для экскурсоводов.",
                  changes=[change("audience", "экскурсоводов", "Экскурсоводы")])
        self.assertFalse(self.project["steps"][0]["draft"]["purpose"])

    def test_explicit_work_and_contrasting_limit_survive_omitted_model_claims(self):
        self.turn("Есть идея. Помощник должен раскладывать письма по темам, но не удалять их.")
        requirements = self.project["steps"][1]["draft"]
        self.assertEqual(requirements["functions"][0]["text"], "раскладывать письма по темам")
        self.assertEqual(requirements["limits"], "не удалять их")

    def test_recovery_does_not_save_proposals_in_questions(self):
        self.turn("Пусть помощник отправляет письма?", kind="question")
        self.assertFalse(self.project["steps"][1]["draft"])

    def test_reads_full_card_and_saves_current_and_future_decisions_without_templates(self):
        self.assertIsNone(self.project["questions"][0])
        self.assertFalse(self.project["ready_for_review"])
        text = ("Назначение: помогать на лабораторных Python. Для первокурсников. "
                "Будут присылать код. Результат: объяснение ошибки. Запрещено писать готовую работу.")
        self.turn(text, changes=[
            change("purpose","Назначение: помогать на лабораторных Python","Помощь на лабораторных Python"),
            change("audience","Для первокурсников","Первокурсники"), change("inputs","Будут присылать код","Код"),
            change("output","Результат: объяснение ошибки","Результат: объяснение ошибки"),
            change("queries","Результат: объяснение ошибки","Как объяснить ошибку?"),
            change("functions","Результат: объяснение ошибки","Объяснять ошибки",1),
            change("limits","Запрещено писать готовую работу",stage=1),
            change("reasoning","Это придумано моделью"),
        ], question={"field":"purpose","prompt":"В чём заключается основное назначение?"})
        scope = self.project["steps"][0]["draft"]
        self.assertEqual(scope["purpose"],"Помощь на лабораторных Python")
        self.assertEqual(self.reply_context["card"][0]["values"]["purpose"], scope["purpose"])
        self.assertIn("output", self.reply_context["saved_now"]["0"])
        self.assertEqual(scope["output"],"объяснение ошибки")
        for field in ("problem","queries","reasoning","name"):
            self.assertFalse(scope[field],field)
        self.assertEqual(self.project["steps"][1]["draft"]["functions"][0]["text"],"Объяснять ошибки")
        self.assertIn("готовую работу",self.project["steps"][1]["draft"]["limits"])
        self.assertIsNone(self.project["questions"][0])
        self.assertEqual(self.project["current"],0)
        data = self.turn("А зачем нужны ограничения?",kind="question",reply="Они задают границы самостоятельной работы.",
                         changes=[change("audience","А зачем нужны ограничения?")])
        self.assertEqual(data["card"][1]["values"]["limits"],"Запрещено писать готовую работу")
        self.assertIn("criteria",data)
        self.assertEqual(self.project["steps"][0]["draft"]["audience"],"Первокурсники")
        self.assertIsNone(self.project["questions"][0])

    def test_uses_earlier_evidence_and_blocks_same_intent_under_another_key(self):
        self.turn("Студенты загружают код, помощник объясняет ошибки.",changes=[change("audience","Студенты")])
        data = self.turn("Нужна памятка для отладки.", changes=[change("inputs","загружают код","Код",source="h0"),
                                change("purpose","Нужна памятка для отладки","Памятка для отладки")],
                         question={"field":"output","prompt":"Какую задачу будет решать помощник?"})
        self.assertIn("загружают код",data["author"][0]["text"])
        self.assertEqual(self.project["steps"][0]["draft"]["inputs"],"Код")
        self.assertIsNone(self.project["questions"][0])

    def test_unanswered_question_is_not_rephrased_without_specific_gap(self):
        self.turn("Проект для учебной лаборатории.", question={"field":"audience","prompt":"Кто будет пользоваться ассистентом?"})
        self.turn("Пока не решил.", kind="incomplete",
                  question={"field":"audience","prompt":"Для кого ты делаешь этого помощника?"})
        self.assertIsNone(self.project["questions"][0])
        data = self.turn("Студенты.", changes=[change("audience","Студенты.")])
        self.assertEqual(data["active_question"]["field"],"audience")
        self.assertEqual(self.project["steps"][0]["draft"]["audience"],"Студенты")

    def test_replacements_are_confirmed_but_new_independent_decisions_saved(self):
        self.turn("Для преподавателей.",changes=[change("audience","преподавателей")])
        self.turn("Вместо преподавателей — студенты. Пусть смотрит код.",kind="correction",changes=[
            change("audience","студенты"),change("inputs","смотрит код","Код")])
        step = self.project["steps"][0]
        self.assertEqual(step["draft"]["inputs"],"Код")
        self.assertEqual(step["draft"]["audience"],"преподавателей")
        self.assertEqual(len(step["proposal"]["changes"]),1)
        self.call("confirm",stage=0,proposal=step["proposal"]["id"])
        self.assertEqual(self.project["steps"][0]["draft"]["audience"],"студенты")

    def test_leading_objection_does_not_invert_or_discard_the_replacement(self):
        self.turn("Для реставраторов.", changes=[change("audience", "реставраторов")])
        self.turn("Передумал, для архивистов.", kind="correction", changes=[
            change("audience", "для архивистов", "архивисты")])
        self.turn("Нет, аудитория — художники по костюмам.", kind="correction", changes=[
            change("audience", "Нет, аудитория — художники по костюмам.", "Художники по костюмам")])
        stage = self.project["steps"][0]
        self.assertEqual(stage["draft"]["audience"], "реставраторов")
        self.assertEqual(stage["proposal"]["changes"][0]["value"], "Художники по костюмам")

    def test_mixed_help_preserves_only_stated_details_and_discusses_the_project(self):
        self.turn("Делаю помощника для метеостанции. Я вообще не понимаю, что такое инструкция.",
                  changes=[change("purpose", "для метеостанции")],
                  reply="Это правило на каждый день. Например, всегда записывать время замера.",
                  question={"field":"audience","prompt":"Кто будет пользоваться помощником?"})
        self.assertTrue(self.reply_context["teaching"])
        self.assertEqual(self.reply_context["card"][0]["values"]["purpose"], "для метеостанции")
        self.assertIn("время замера", self.project["messages"][-1]["text"])
        self.assertIsNone(self.project["questions"][0])
        self.assertFalse(self.project["steps"][0]["draft"]["audience"])

    def test_explanation_does_not_confirm_a_pending_change(self):
        self.turn("Аудитория: реставраторы.", changes=[change("audience","реставраторы")])
        self.turn("Теперь для архивистов. Зачем уточнять аудиторию?", kind="correction",
                  changes=[change("audience","для архивистов","архивисты")],
                  reply="Аудитория определяет, какие пояснения нужны. Например, архивисту пригодится ссылка на опись.")
        stage = self.project["steps"][0]
        self.assertEqual(stage["draft"]["audience"],"реставраторы")
        self.assertEqual(stage["proposal"]["changes"][0]["value"],"архивисты")
        self.assertEqual(self.reply_context["pending"][0]["value"],"архивисты")
        self.assertIn("ссылка на опись",self.project["messages"][-1]["text"])
        self.assertIsNone(self.project["questions"][0])

    def test_followup_explanation_receives_the_previous_reply(self):
        self.turn("Объясни, зачем здесь база знаний.", reply="Источники можно обновить независимо от инструкции.")
        data = self.turn("Объясни проще, я ничего не понял.", reply="Папку с расписанием можно заменить, сохранив правила поиска.")
        self.assertIn("независимо от инструкции", data["recent"][-1]["text"])
        self.assertIn("расписанием", self.project["messages"][-1]["text"])
        self.assertFalse(self.project["steps"][0]["draft"])

    def test_followup_inherits_the_topic_and_receives_the_option_without_a_database(self):
        self.turn("А зачем мне нужна база знаний?", reply="Она может помочь сверять меняющиеся сведения.")
        data = self.turn("А что будет, если я этого не сделаю?",
                         reply="Можно брать данные прямо из запроса и уточнять, если их недостаточно.")
        self.assertIn("Данных из запроса хватает", data["materials"][0])
        self.assertIn("Поиск может пропустить", data["materials"][0])
        self.assertIn("А зачем мне нужна база знаний?", data["recent"][0]["text"])
        self.assertFalse(self.project["steps"][0]["draft"])

    def test_filling_a_missing_passport_field_preserves_future_rules_in_draft_export(self):
        self.turn("Не сохранять номера телефонов.", changes=[
            change("limits", "Не сохранять номера телефонов", stage=1)])
        self.turn("Аудитория: организаторы выставки.", changes=[
            change("audience", "организаторы выставки")])
        self.assertEqual(self.project["steps"][1]["status"], "draft")
        export = self.client.get(f"/api/projects/{self.project['id']}/export/md")
        self.assertIn("Не сохранять номера телефонов", export)
        self.turn("Вместо организаторов будут посетители.", kind="correction", changes=[
            change("audience", "посетители")])
        proposal = self.project["steps"][0]["proposal"]
        self.call("confirm", stage=0, proposal=proposal["id"])
        self.assertEqual(self.project["steps"][1]["status"], "stale")

    def test_stage_criteria_are_server_gates_and_accepted_documents_remain_available(self):
        self.turn("Хочу объяснять ошибки. Для студентов. Вход — код. Результат — подсказка.",
                  changes=[change("purpose","объяснять ошибки"),change("audience","студентов"),
                           change("inputs","код"),change("output","подсказка")])
        self.assertFalse(self.project["ready_for_review"])
        self.call("review",stage=0)
        self.assertEqual(self.project["steps"][0]["review"]["origin"],"formal")
        self.assertEqual(self.project["current"],0)
        self.turn("Типичный запрос: «Почему цикл пропускает первый элемент?» Это нужно, чтобы студент сам нашёл причину.",
                  changes=[change("queries","Почему цикл пропускает первый элемент?"),
                           change("reasoning","чтобы студент сам нашёл причину.")])
        self.assertTrue(self.project["ready_for_review"])
        from app.validation import issue, review_result
        revise = review_result("revise","Нужно точнее объяснить выбор подсказки.",
                               checked=["meaning","reasoning"],passed=["meaning"],
                               remarks=[issue("reasoning","Неясно, чем подсказка полезнее готового ответа.")],
                               next_action="Сравни подсказку и готовый ответ.")
        with patch.object(self.model,"review",return_value=revise):
            self.call("review",stage=0)
        self.assertFalse(self.project["ready_for_review"])
        self.call("save",stage=0,draft={**self.project["steps"][0]["draft"],
                  "reasoning":"Подсказка позволяет студенту найти ошибку, а готовый ответ скрывает ход отладки."})
        self.assertTrue(self.project["ready_for_review"])
        accepted = review_result("accepted","Понятно, кому и как помогает ассистент.",
                                 checked=["meaning","reasoning"],passed=["meaning","reasoning"],
                                 next_action="Следующий этап.")
        with patch.object(self.model,"review",return_value=accepted):
            self.call("review",stage=0)
        self.assertEqual(self.project["current"],1)
        self.assertIsNone(self.project["questions"][1])
        export=f"/api/projects/{self.project['id']}/export"
        self.assertIn("Обоснование решения",self.client.get(export+"/md"))
        self.assertNotIn("Цель и ожидаемая польза",self.client.get(export+"/json")["sections"][0]["fields"])

    def test_upgrade_archives_generated_placeholders_without_overwriting_user_fields(self):
        old = self.client.post("/api/projects",{"name":"Старый","adaptive":True})
        raw = self.tutor.get(old["id"])
        raw["steps"][0]["draft"] = {"output":"Результат: Разбор","queries":"шаблонный запрос"}
        raw["steps"][0]["suggestions"] = {"queries":"шаблонный запрос","output":"другой вариант"}
        self.tutor.store.update(raw)
        self.project = self.tutor.view(raw)
        self.call("adapt",discussion=True)
        self.assertEqual(self.project["steps"][0]["draft"],{"output":"Разбор"})
        self.assertEqual(self.tutor.get(old["id"])["steps"][0]["legacy_suggestions"]["queries"],"шаблонный запрос")
        self.assertEqual(self.tutor.get(old["id"])["steps"][0]["legacy_wording"]["output"],"Результат: Разбор")

    def test_scoped_evidence_does_not_turn_output_into_purpose(self):
        self.turn("Хочу помочь студентам с отладкой. В ответ — объяснение сбоя.",
                  changes=[change("purpose","В ответ — объяснение сбоя","Объяснять сбой"),
                           change("output","В ответ — объяснение сбоя","Объяснение сбоя")])
        draft=self.project["steps"][0]["draft"]
        self.assertFalse(draft["purpose"])
        self.assertEqual(draft["output"],"Объяснение сбоя")

    def test_preregistered_natural_dialogues_with_mock_provider(self):
        plan = Path("coursework_materials/test_results/dialogue_revision/scenarios.json")
        for spec in json.loads(plan.read_text()):
            with self.subTest(case=spec["id"]):
                self.project = self.client.post("/api/projects",{"name":spec["title"],"discussion":True})
                self.call("diagnostic",answers=DIAGNOSTIC_ANSWERS,practice=PRACTICE)
                messages=spec["messages"]
                case=spec["id"]
                if case=="N01":
                    self.turn(messages[0],changes=[
                        change("purpose","Хочу помощника для первокурсников на лабораторных по Python",
                               "Помощь на лабораторных по Python"),
                        change("audience","первокурсников","Первокурсники"),change("inputs","условие, свой код и сообщение об ошибке"),
                        change("output","объяснение причины и одна подсказка"),change("queries","Почему этот цикл пропускает первый элемент?"),
                        change("reasoning","Я хочу сохранить самостоятельную отладку, поэтому помощник только объясняет."),
                        change("functions","разбирает их код","Разбор кода",1),
                        change("limits","не пишет готовую работу за студента",stage=1)])
                    self.assertTrue(self.project["ready_for_review"])
                    self.assertIsNone(self.project["questions"][0])
                elif case=="N02":
                    self.turn(messages[0],changes=[change("purpose","помощник для сверки подписей"),
                        change("audience","Архивисты"),change("inputs","сканы этикеток и номер плёнки"),
                        change("output","карточку с номером и неясными фрагментами"),
                        change("queries","Разбери подпись конверта ФН-21"),
                        change("reasoning","Я выбрал этикетку, потому что она остаётся исходным свидетельством.")])
                    self.assertTrue(self.project["ready_for_review"])
                elif case=="N03":
                    self.turn(messages[0],changes=[change("purpose","помощника по музейным памяткам")],
                              question={"field":"audience","prompt":"Для кого ты делаешь помощника?"})
                    self.turn(messages[1],changes=[change("audience","Волонтёры.")],
                              question={"field":"output","prompt":"Какой результат нужен в ответе?"})
                    self.turn(messages[2],changes=[change("output","Список действий.")])
                    self.assertEqual(self.project["steps"][0]["draft"]["output"],"Список действий")
                elif case=="N04":
                    self.turn(messages[0],changes=[change("audience","новичков")])
                    for message,value in zip(messages[1:],("сотрудников абонемента","волонтёры читального зала")):
                        self.turn(message,kind="correction",changes=[change("audience",value)])
                        self.assertEqual(self.project["steps"][0]["proposal"]["changes"][0]["value"],value)
                    self.assertEqual(self.project["steps"][0]["draft"]["audience"],"новичков")
                elif case in {"N05","N06"}:
                    for message in messages:
                        self.turn(message,kind="question",reply="Опиши, кому пригодится результат и в какой ситуации.")
                    self.assertFalse(self.project["steps"][0]["draft"])
                    self.assertIsNone(self.project["questions"][0])
                elif case=="N07":
                    self.turn(messages[0],changes=[change("strategy","Отдельная база не нужна","Не нужна",3),
                                                  change("tools","внешние действия не нужны",stage=3)])
                    self.assertEqual(self.project["steps"][3]["draft"]["strategy"],"Не нужна")
                    self.assertEqual(self.project["current"],0)
                elif case=="N08":
                    self.turn(messages[0],changes=[change("functions","отмечать смены без даты",stage=1),
                        change("functions","группировать записи по неделям",stage=1),
                        change("limits","Нельзя восстанавливать имена участников или отправлять отчёт.",stage=1)])
                    self.assertEqual(len(self.project["steps"][1]["draft"]["functions"]),2)
                    self.assertIn("Нельзя",self.project["steps"][1]["draft"]["limits"])
