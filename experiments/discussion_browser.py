"""Browser regression for the discussion UI using a deterministic model adapter."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.llm import RemoteModel
from app.learning.discussion import DECISION_SECTIONS
from app.validation import review_result
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from experiments.browser_check import server


COMICS_BRIEF = ("Ищу необычные сюжеты комиксов для роликов. Зрители канала смотрят мой видеоряд. "
                "В ответ нужен краткий пересказ сюжета.")


class DiscussionFixture(RemoteModel):
    def __init__(self):
        super().__init__("fixture-key","https://example.test","Тестовый адаптер",0,1)

    def send(self, system, user, *, structured=False):
        if not structured:
            return "Аудитория — те, кто будет пользоваться наставником."
        data=json.loads(user)
        current=next((x["text"] for x in data["author"] if x["id"]=="current"),"")
        if current == COMICS_BRIEF:
            if "saved_now" in data:
                return json.dumps({"reply":"Зрители канала важны для проекта.",
                                   "question":{"field":"queries","prompt":"Какие запросы задают зрители канала?"}})
            return json.dumps({"kind":"answer","changes":[
                {"section":"passport","field":field,"source":"current","quote":quote,"value":quote}
                for field, quote in (("purpose",COMICS_BRIEF.split(".")[0]), ("audience","Зрители канала"),
                                     ("output","В ответ нужен краткий пересказ сюжета"))
            ]})
        if current.startswith("Что такое"):
            return json.dumps({"kind":"explain","changes":[]},ensure_ascii=False)
        items=[
            (0,"purpose","помощник для обучения на лабораторных","Обучение на лабораторных"),
            (0,"audience","студенты","Студенты"),(0,"inputs","свой код","Код"),
            (0,"output","объяснение ошибки и подсказка","Объяснение ошибки и подсказка"),
            (0,"queries","Почему код не запускается?","Почему код не запускается?"),
            (0,"reasoning","Это важно, чтобы студент сам нашёл причину.","Это важно, чтобы студент сам нашёл причину."),
            (1,"functions","объясняет ошибки","Объясняет ошибки"),
            (1,"limits","запрещено писать готовую работу","Запрещено писать готовую работу"),
        ]
        if "saved_now" in data:
            answer = {"reply":"Для самостоятельной отладки подойдёт разбор причины и одна подсказка.",
                      "question":{"field":"output","prompt":"Чего ждёшь в ответе?"}}
        else:
            answer = {"kind":"answer","changes":[
                {"section":DECISION_SECTIONS[index],"field":field,"source":"current","quote":quote,"value":value}
                for index, field, quote, value in items
            ]}
        return json.dumps(answer,ensure_ascii=False)

    def review(self, project, index):
        return review_result("accepted","Определены студенты, вход с кодом и формат подсказки.",
                             checked=["meaning","reasoning"],passed=["meaning","reasoning"],next_action="Продолжай.")


def main():
    from playwright.sync_api import expect, sync_playwright
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp,sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome")
        page=browser.new_page(viewport={"width":1440,"height":920},reduced_motion="reduce")
        errors=[]
        page.on("pageerror",lambda e: errors.append(str(e)))
        with server(Path(tmp)/"discussion.sqlite3",DiscussionFixture()) as base:
            def start(title):
                page.goto(base)
                page.get_by_role("button",name="Создать ассистента",exact=True).click()
                page.locator('#modal input[name="name"]').fill(title)
                page.get_by_role("button",name="Создать проект").click()
                diagnostic=page.locator('[data-form="diagnostic"]')
                for answer in DIAGNOSTIC_ANSWERS.values():
                    diagnostic.get_by_role("button",name=answer,exact=True).click()
                diagnostic.locator('[name="practice"]').fill(PRACTICE)
                diagnostic.get_by_role("button",name="Завершить диагностику").click()
                page.get_by_role("button",name="Начать первый этап").click()

            start("Ролики о комиксах")
            box=page.get_by_role("textbox",name="Ваш ответ или вопрос")
            send=page.get_by_role("button",name="Отправить",exact=True)
            def say(text):
                with page.expect_response(lambda r:r.url.endswith("/guide-stream")) as start:
                    box.fill(text)
                    box.press("Enter")
                assert start.value.ok
                expect(send).to_be_enabled(timeout=15000)
            say(COMICS_BRIEF)
            expect(page.get_by_text("Представь, кто будет открывать чат",exact=False)).to_be_visible()
            expect(page.get_by_text("Какие запросы задают зрители канала?")).to_have_count(0)
            expect(page.get_by_role("button",name="Проверить мой ответ")).to_have_count(0)
            expect(page.get_by_text("Заполните поле",exact=False)).to_have_count(0)
            page.screenshot(path=args.out/"comics_roles.png",animations="disabled")
            start("Лабораторные Python — браузерная проверка")
            say("Что такое аудитория?")
            expect(page.get_by_text("Аудитория — те, кто будет пользоваться наставником.",exact=True)).to_be_visible()
            expect(page.get_by_role("button",name="Проверить мой ответ")).to_have_count(0)
            say("Нужен помощник для обучения на лабораторных. Пользователи — студенты. Передают свой код. "
                "Нужны объяснение ошибки и подсказка. Он объясняет ошибки, запрещено писать готовую работу. "
                "Типичный запрос: «Почему код не запускается?» Это важно, чтобы студент сам нашёл причину.")
            expect(page.get_by_role("button",name="Проверить мой ответ")).to_be_visible()
            expect(page.get_by_text("Чего ждёшь в ответе?",exact=True)).to_have_count(0)
            expect(page.locator(".action-card .stage-summary")).to_have_count(0)
            page.screenshot(path=args.out/"compact_draft.png",animations="disabled")
            page.get_by_role("button",name="Посмотреть черновик").click()
            drawer=page.locator("#assistant-drawer")
            expect(drawer).to_be_visible()
            drawer.get_by_text("Об ассистенте",exact=True).click()
            expect(drawer).to_contain_text("Обучение на лабораторных")
            drawer.get_by_role("button",name="Закрыть карточку").click()
            page.get_by_role("button",name="Проверить мой ответ").click()
            expect(page.get_by_role("heading",name="Этап пройден")).to_be_visible()
            page.screenshot(path=args.out/"accepted_stage.png",animations="disabled")
            page.reload()
            expect(page.get_by_role("heading",name="Требования и ограничения")).to_be_visible()
            pid=page.url.split("/")[-1]
            state=page.request.get(base+"/api/projects/"+pid).json()
            assert state["current"]==1 and state["steps"][1]["draft"]["limits"]=="Запрещено писать готовую работу"
            assert not state["questions"][1]
            assert not errors,errors
            print("Chrome, тестовый адаптер: встречный вопрос, одно описание нескольких решений, компактный черновик,"
                  " карточка, принятие первого этапа, восстановление и ранние ограничения подтверждены.")
        browser.close()


if __name__=="__main__":
    main()
