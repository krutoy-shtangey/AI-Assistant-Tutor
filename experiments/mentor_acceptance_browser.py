"""Replay six independent fixture-backed dialogues in Chrome without model transport."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.llm import ModelError, RemoteModel
from app.validation import review_result
from experiments.browser_check import server
from experiments.discussion_context_browser import new_project
from experiments.mentor_acceptance_cases import CASES, claim, extraction, project_turns


class OfflineMentor(RemoteModel):
    trace_version = 0
    def __init__(self):
        super().__init__("local-fixture", "https://example.test", "Локальный проверочный адаптер", 0, 1)
        self.records = {}
        self.asked = []
        self.submission = None

    def open_completion(self, *args, **kwargs):
        raise AssertionError("This browser experiment cannot contact a model provider")

    def send(self, system, user, *, structured=False):
        data = json.loads(user)
        if "request" in data:
            text = data["request"]
        elif "project_material" in data:
            if "text" in data["project_material"]:
                self.submission = data["project_material"]["text"]
            text = self.submission
        else:
            text = next(row["text"] for row in data["author"] if row["id"] == "current")
        self.asked.append(text)
        record = self.records[text]
        packet = record["reply"] if "request" in data or "saved_now" in data else record["extract"]
        if isinstance(packet, Exception):
            raise packet
        return json.dumps(packet, ensure_ascii=False) if isinstance(packet, dict) else packet

    def turn(self, text, extract=None, reply=None, question=None):
        self.records[text] = {"extract":extract, "reply":{"reply":reply,"question":question} if extract else reply}
        return text

    def review(self, project, index):
        return review_result("accepted","Локальный адаптер подтвердил учебные критерии.",
                             checked=["meaning","reasoning"],passed=["meaning","reasoning"],next_action="Продолжай.")


def run_case(page, base, directory, case, model, checkpoints=False):
    from playwright.sync_api import expect

    pid = new_project(page, base, case.title)
    api = f"{base}/api/projects/{pid}"
    protocol, page_errors, seen_questions = [], [], set()
    page.on("pageerror", lambda error: page_errors.append(str(error)))

    def state():
        return page.request.get(api).json()

    def note(**row):
        protocol.append(row)
        save_log()

    def save_log():
        (directory/f"{case.slug}-dialogue.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")

    def say(text):
        box = page.get_by_role("textbox",name="Ваш ответ или вопрос")
        box.fill(text)
        with page.expect_response(lambda response: response.url.endswith("/guide-stream")) as response:
            box.press("Enter")
        assert response.value.ok
        expect(page.get_by_role("button",name="Отправить",exact=True)).to_be_enabled()
        project = state()
        reply = project["messages"][-1]
        bubble = page.locator(".chat-log article.message").last
        shown = bubble.inner_text()
        tail = page.locator(".chat-tail").inner_text()
        note(stage=reply["stage"]+1, user=text, mentor=shown, tail=tail,
             draft=project["steps"][reply["stage"]]["draft"], question=reply.get("question"))
        assert reply["role"] == "tutor" and shown.strip(), text
        assert not any(word in (shown+tail).casefold() for word in
                       ("сведения добавлены в карточку","ответ сохранён","заполните поле","опишите подробнее"))
        if reply.get("question"):
            key = reply["question"]["question_text"] if "question_text" in reply["question"] else reply["question"]["prompt"]
            assert key not in seen_questions, key
            seen_questions.add(key)
            assert key not in tail, tail
        return project, reply, shown

    if case.slug == "comics":
        say(model.turn(f"Создаю помощника для себя. Хочу {case.duty}.",
                       extraction(claim(0,"purpose",case.duty)),reply="От источника зависит, насколько легко перепроверить результат."))
        assert state()["questions"][0]["origin"] == "local"
        project, _, shown = say("Давай второй")
        assert "доступ к источникам" in shown
        assert project["steps"][0]["draft"]["inputs"] == "Помощник сам ищет материалы"
        text = f"Ты аналитик моего канала. Твоя задача {case.duty}. Потом подсказывай, какой ролик сделать."
        project, _, shown = say(model.turn(text, extraction(claim(0,"queries",case.duty)),
                                         reply="Ты хочешь, чтобы помощник анализировал видео.",
                                         question={"field":"queries","prompt":"Какой пример запроса ты напишешь?"}))
        assert "постоянную инструкцию" in shown and "Разовый запрос" in shown
        assert not project["steps"][0]["draft"]["queries"]
    elif case.slug == "undecided":
        project, _, _ = say(model.turn("Не знаю даже, с чего начать", extraction(kind="uncertain"),
                                       reply="Начни с повторяющейся задачи, которая отнимает у тебя время."))
        assert not project["steps"][0]["draft"]
        say(model.turn("Что ты можешь предложить?", reply={
            "reply":"Можно выбрать задачу по планированию или разобрать накопившиеся записи.",
            "question":{"criterion":"scope.purpose","prompt":"Какой из этих подходов тебе ближе?",
                        "choices":["распределять дела по дням",case.duty]}}))
        project, _, _ = say("Давай второй")
        assert project["steps"][0]["draft"]["purpose"] == case.duty
    elif case.slug == "python":
        say(model.turn("Я туплю с циклом", extraction(kind="incomplete"),
                       reply="Начни с места, где код ведёт себя неожиданно. На таком примере проще отделить намёк от готового решения."))
        _, _, shown = say(model.turn("А зачем ограничивать подсказки?",
                                    reply="Один намёк помогает проверить своё понимание цикла. Готовая строка кода скрыла бы причину ошибки."))
        assert "причину ошибки" in shown
    elif case.slug == "documents":
        _, _, shown = say(model.turn("А зачем нужна база знаний?",
                                    reply="Если версия документа меняется, отдельный источник позволяет проверить редакцию. Для разовой проверки можно приложить документ к запросу."))
        assert "отдельный источник" in shown
    elif case.slug == "shop":
        text = model.turn("Хочу помощника покупателям. Каталог часто меняется.",
                          ModelError("Сервис временно недоступен."),reply="Возьми один запрос покупателя и сверь ответ с текущим каталогом.")
        blocked, reply, shown = say(text)
        assert "Сервис временно недоступен" in shown and reply["retry"]
        model.records[text]["extract"] = extraction(claim(0,"audience","покупателям","Покупатели магазина"))
        model.records[text]["reply"] = {"reply":"Возьми реальный запрос покупателя и сверь его с каталогом.","question":None}
        page.get_by_role("button",name="Повторить запрос").click()
        expect(page.get_by_role("button",name="Отправить",exact=True)).to_be_enabled()
        assert len(state()["messages"]) == len(blocked["messages"])

    stage_lessons = {
        1: ("Как понять, что он сделал то, что надо?",
            f"Смотри на видимый результат: {case.result}. Для проверки сравни обычный запрос и запрос без материалов."),
        2: ("Что значит постоянное правило?",
            f"В одном запросе ты задаёшь задачу один раз. Правило «{case.boundary}» действует и во всех следующих разговорах."),
        3: ("Подскажи, как проверить источник.",
            f"Для твоего проекта полезно проверить, откуда взялись {case.material}, когда они обновились и кто имеет доступ."),
        4: ("А зачем три проверки?",
            "Обычный запрос проверяет полезность. Нехватка материала проверяет, не додумывает ли помощник данные. Запрос вне темы проверяет границу."),
    }
    for stage, (text, extract, reply) in enumerate(project_turns(case)):
        if stage in stage_lessons:
            expect(page.locator(".chat-log article.message")).to_have_count(1)
            expect(page.locator(".chat-tail article.message")).to_have_count(0)
            if checkpoints and stage >= 2:
                snapshots = directory/"checkpoints"
                snapshots.mkdir(exist_ok=True)
                (snapshots/f"{case.slug}-{stage + 1}.json").write_text(json.dumps({
                    "origin":"local_browser_fixture","stage":stage+1,"state":state(),
                },ensure_ascii=False,indent=2),encoding="utf-8")
            question, explanation = stage_lessons[stage]
            old_draft = state()["steps"][stage]["draft"]
            after, _, shown = say(model.turn(question,reply=explanation))
            assert explanation in shown and after["steps"][stage]["draft"] == old_draft
        project, _, _ = say(model.turn(text, extract, reply=reply))
        assert not project["steps"][stage].get("proposal"), (case.slug, stage, project["steps"][stage].get("proposal"))
        check = page.get_by_role("button",name="Проверить мой ответ",exact=True)
        expect(check).to_be_visible(timeout=5000)
        with page.expect_response(lambda response: response.url.endswith("/review")):
            check.click()
        expect(page.get_by_role("heading",name="Этап пройден")).to_be_visible()
        assert state()["current"] == stage+1
        note(stage=stage+1, review="accepted")
        label = "Посмотреть итог" if stage == 4 else "Следующий этап"
        page.get_by_role("button",name=label,exact=True).click()

    page.get_by_role("button",name="Экспорт проекта",exact=True).click()
    for label, ext in (("Скачать Markdown","md"),("Скачать JSON","json")):
        with page.expect_download() as downloaded:
            page.get_by_role("link",name=label,exact=True).click()
        downloaded.value.save_as(directory/f"{case.slug}.{ext}")
    export = json.loads((directory/f"{case.slug}.json").read_text())
    md = (directory/f"{case.slug}.md").read_text()
    assert export["status"] == "Завершён" and export["system_instruction"]
    assert export["sections"][0]["fields"]["Целевая аудитория"] == export["sections"][2]["fields"]["Аудитория"]
    assert all(section["status"] == "accepted" for section in export["sections"])
    assert case.boundary in md and case.result in md and case.typical in md
    cases = export["sections"][4]["fields"]["Тестовые случаи"]
    assert len(cases) == 3 and {item["requirement"] for item in cases} == {"R1"}
    note(export="Markdown and JSON", stages=5, tests=len(cases))

    if case.slug == "teacher":
        page.get_by_role("button",name="Закрыть",exact=True).click()
        page.locator('nav[aria-label="Этапы обучения"] button[data-stage="0"]').click()
        change = "Поправка: помощником будет пользоваться Учитель обществознания."
        project, _, _ = say(model.turn(change, extraction(claim(0,"audience","Учитель обществознания"),kind="correction")))
        assert project["steps"][0]["proposal"]
        page.get_by_role("button",name="Подтвердить",exact=True).click()
        expect(page.get_by_role("heading",name="Подтвердить изменение?")).to_have_count(0)
        updated = state()
        assert updated["current"] == 0 and all(step["status"] == "stale" for step in updated["steps"][1:])
        assert not any(version["active"] for version in updated["versions"])
        assert [d["status"] for d in updated["decisions"] if d["stage"]==0 and d["destination"]=="audience"] == ["superseded","agreed"]
        page.get_by_role("button",name="Проверить мой ответ",exact=True).click()
        expect(page.get_by_role("heading",name="Этап пройден")).to_be_visible()
        assert state()["current"] == 1
        for stage in range(1,5):
            page.get_by_role("button",name="Следующий этап",exact=True).click()
            page.get_by_role("button",name="Проверить мой ответ",exact=True).click()
            expect(page.get_by_role("heading",name="Этап пройден")).to_be_visible()
            assert state()["current"] == stage+1
        after = state()
        assert after["completed"] and "Учитель обществознания" in after["versions"][-1]["text"]
        assert not after["versions"][0]["active"] and after["versions"][-1]["active"]
        note(change="accepted", dependent_stages="rechecked", instruction_versions=len(after["versions"]))
    assert not page_errors, page_errors


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--case",choices=[case.slug for case in CASES])
    parser.add_argument("--checkpoints",action="store_true",help="Save isolated starting states for stages 3–5.")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    outcomes = {}
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        model = OfflineMentor()
        with server(Path(tmp)/"routes.sqlite3",model) as base:
            for case in CASES:
                if args.case and args.case != case.slug:
                    continue
                page = browser.new_page(accept_downloads=True,reduced_motion="reduce")
                try:
                    run_case(page,base,args.out,case,model,args.checkpoints)
                    outcomes[case.slug] = "passed"
                except Exception as error:
                    outcomes[case.slug] = {"error":str(error),"url":page.url}
                    page.screenshot(path=args.out/f"{case.slug}-blocked.png")
                finally:
                    page.close()
        browser.close()
    (args.out/"summary.json").write_text(json.dumps(outcomes,ensure_ascii=False,indent=2))
    print(json.dumps({key:(value if isinstance(value,str) else value["error"][:280]) for key,value in outcomes.items()},
                     ensure_ascii=False,indent=2))
    assert all(value == "passed" for value in outcomes.values())


if __name__ == "__main__":
    main()
