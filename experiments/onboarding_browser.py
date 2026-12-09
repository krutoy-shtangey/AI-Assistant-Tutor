"""Verify the onboarding flow in Chrome without contacting a model provider."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from app.learning.decisions import persist_decisions
from app.llm import RemoteModel
from app.main import Handler
from app.storage import Store
from experiments.adaptive_walkthrough import PRACTICE
from experiments.browser_check import server
from experiments.discussion_browser import DiscussionFixture


IDEA_REQUEST = "Помоги придумать идею."
IDEA_REPLY = "Для начала можно выбрать помощника по уходу за растениями или по учебным делам."


class Fixture(DiscussionFixture):
    failure = None

    def send(self, system, user, *, structured=False):
        if self.failure:
            return RemoteModel.send(self,system,user,structured=structured)
        data = json.loads(user)
        if any(item["id"] == "current" and item["text"] == IDEA_REQUEST for item in data["author"]):
            if "saved_now" in data:
                assert "помоги ему найти идею через знакомые задачи" in system
                return json.dumps({"reply":IDEA_REPLY,"question":None}, ensure_ascii=False)
            return json.dumps({"kind":"uncertain","changes":[]})
        return super().send(system,user,structured=structured)


def main():
    from playwright.sync_api import expect, sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    directory = parser.parse_args().out
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp,sync_playwright() as pw:
        db = Path(tmp)/"test.sqlite3"
        fixture = Fixture()
        def fake_provider(request, **_):
            raise HTTPError(request.full_url,fixture.failure,"Synthetic error",{},None)
        fixture.opener.open = fake_provider
        server_log, requests, errors, console_errors, checks = [], [], [], [], []
        with patch.object(Handler,"log_message",lambda _,fmt,*args:server_log.append(fmt % args)):
            with server(db,fixture) as base:
                browser = pw.chromium.launch(channel="chrome")
                page = browser.new_page(reduced_motion="reduce")
                page.on("pageerror",lambda e: errors.append(str(e)))
                page.on("console",lambda msg: console_errors.append(
                    {"text":msg.text,"url":msg.location.get("url","").replace(base,"")}
                ) if msg.type == "error" else None)
                page.on("response",lambda r: requests.append([r.request.method,r.url.replace(base,""),r.status])
                        if r.url.startswith(base+"/api/") else None)
                for title,level,answers,practice,failure,notice in (
                    ("Недоступное API","Начальный",("Никогда","Нет","Нет"),"Не знаю",503,"HTTP 503"),
                    ("Исчерпанный лимит","Базовый",("Иногда","Нет","Примерно понимаю"),PRACTICE,429,"Лимит запросов"),
                    ("Третий проект","Продвинутый",("Регулярно","Да, уже есть опыт","Да, знаю"),PRACTICE,None,None),
                ):
                    page.goto(base)
                    page.get_by_role("button",name="Создать ассистента",exact=True).click()
                    page.locator('#modal input[name="name"]').fill(title)
                    page.get_by_role("button",name="Создать проект").click()
                    form = page.locator('[data-form="diagnostic"]')
                    expect(form).to_be_visible()
                    pid=page.url.split("/")[-1]
                    known = level == "Продвинутый"
                    if known:
                        store = Store(db)
                        project = store.find(pid)
                        persist_decisions(project, 0, {"purpose":"Помогать вести дневник наблюдений за птицами"}, {})
                        store.update(project)
                        page.reload()
                    for number,answer in enumerate(answers,1):
                        expect(page.get_by_text(f"Вопрос {number} из 4",exact=True)).to_be_visible()
                        form.get_by_role("button",name=answer,exact=True).click()
                    expect(page.get_by_text("Вопрос 4 из 4",exact=True)).to_be_visible()
                    form.locator('[name="practice"]').fill(practice)
                    fixture.failure=failure
                    form.get_by_role("button",name="Завершить диагностику").click()
                    page.get_by_role("button",name="Начать первый этап").click()
                    expect(page.get_by_role("heading",name="Постановка задачи")).to_be_visible()
                    intro = page.locator(".chat-log").get_by_text(
                        "Задача уже записана." if known else "Какого ИИ-ассистента ты хочешь создать?", exact=False)
                    expect(intro).to_be_visible()
                    expect(page.locator(".chat-log").get_by_text("Начинаем «", exact=False)).to_have_count(0)
                    if known:
                        expect(page.locator(".chat-log").get_by_text(
                            "Какого ИИ-ассистента ты хочешь создать?", exact=False)).to_have_count(0)
                    else:
                        expect(page.get_by_text("Если идеи ещё нет, подберём её вместе.", exact=False)).to_be_visible()
                    persisted=Store(db).find(pid)
                    assert persisted["level"]==level
                    assert [m["kind"] for m in persisted["messages"]]==["opening"]
                    box=page.get_by_role("textbox",name="Ваш ответ или вопрос")
                    send=page.get_by_role("button",name="Отправить",exact=True)
                    expect(send).to_be_enabled()
                    needs_idea = level == "Начальный"
                    box.fill(IDEA_REQUEST if needs_idea else "Что такое аудитория?")
                    box.press("Enter")
                    if notice:
                        expect(page.get_by_text(notice,exact=False)).to_be_visible()
                        expect(intro).to_be_visible()
                        retry=page.get_by_role("button",name="Повторить запрос")
                        expect(retry).to_be_visible()
                        fixture.failure=None
                        retry.click()
                    response = IDEA_REPLY if needs_idea else "Аудитория — те, кто будет пользоваться наставником."
                    expect(page.get_by_text(response,exact=True)).to_be_visible()
                    page.reload()
                    expect(intro).to_have_count(1)
                    page.get_by_role("link",name="Мои проекты").click()
                    expect(page.get_by_role("heading",name="Мои проекты")).to_be_visible()
                    page.locator(f'a[href="#project/{pid}"]').click()
                    expect(intro).to_have_count(1)
                    saved=Store(db).find(pid)
                    assert saved["diagnostic"]==persisted["diagnostic"]
                    assert [m["role"] for m in saved["messages"]]==["tutor","user","tutor"]
                    assert saved.get("decisions", []) == persisted.get("decisions", [])
                    checks.append({"level":level,"known_purpose":known,"asked_for_idea_help":needs_idea,
                                   "simulated_http_error":failure,"opening_count":1,"retried":bool(notice)})
                browser.close()
        assert not errors,errors
        if directory:
            (directory/"after.json").write_text(json.dumps({"checks":checks,"requests":requests,"server_log":server_log,
                "uncaught_errors":errors,"console_errors":console_errors,"paid_calls":0},ensure_ascii=False,indent=2))
        print("Chrome: новое вступление, известное назначение, помощь с идеей, перезагрузка, повторное открытие, 503 и 429 проверены.")


if __name__ == "__main__":
    main()
