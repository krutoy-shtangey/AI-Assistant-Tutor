"""Браузерная проверка диалогового маршрута и съёмка иллюстраций."""

import argparse
from contextlib import contextmanager
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep

from app.llm import DemoModel, ModelError, RemoteModel
from app.main import make_server
from experiments.adaptive_walkthrough import COMMON, DIAGNOSTIC_ANSWERS, PRACTICE, SCENARIOS

@contextmanager
def server(db, model=None):
    with make_server(db, 0, model or DemoModel()) as instance:
        thread = Thread(target=instance.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{instance.server_port}"
        finally:
            instance.shutdown()
            thread.join()

def complete_diagnostic(page):
    form = page.locator('[data-form="diagnostic"]')
    for number, choice in enumerate(DIAGNOSTIC_ANSWERS.values(), 1):
        page.get_by_text(f"Вопрос {number} из 4", exact=True).wait_for()
        form.get_by_role("button", name=choice, exact=True).click()
    form.locator('[name="practice"]').fill(PRACTICE)
    form.get_by_role("button", name="Завершить диагностику").click()
    page.get_by_role("heading", name="Ваш уровень · базовый").wait_for()
    page.get_by_role("button", name="Начать первый этап").click()

def guided_text(page, value, *, quick=False):
    if quick:
        page.get_by_role("button", name=value, exact=True).click()
    else:
        page.get_by_role("textbox", name="Ваш ответ или вопрос").fill(value)
        page.get_by_role("button", name="Отправить", exact=True).click()
    page.get_by_role("button", name="Отправить", exact=True).wait_for()
    assert page.get_by_role("heading", name="Подтвердить изменение?").count() == 0


def fit(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Горизонтальная прокрутка страницы"
    assert page.locator(".workspace-header").evaluate("(el) => el.scrollWidth <= el.clientWidth + 1"), "Переполнение заголовка"

def check_views(page, expect, shot):
    for width, height in [(1280, 800), (1440, 900), (1920, 1080)]:
        page.set_viewport_size({"width": width, "height": height})
        fit(page)
        expect(page.locator(".composer textarea")).to_be_visible()
        page.get_by_role("button", name="Свернуть маршрут").click()
        expect(page.locator(".sidebar")).to_be_hidden()
        page.get_by_role("button", name="Открыть маршрут").click()
        expect(page.locator(".sidebar")).to_be_visible()
        page.get_by_role("button", name="Мой ассистент", exact=True).click()
        expect(page.locator("#assistant-drawer")).to_be_visible()
        page.get_by_role("button", name="Закрыть карточку").click()
        expect(page.locator("#assistant-drawer")).to_be_hidden()
        shot(f"viewport_{width}x{height}")
    page.set_viewport_size({"width": 390, "height": 844})
    fit(page)
    expect(page.locator(".sidebar")).to_be_hidden()
    page.get_by_role("button", name="Открыть маршрут").click()
    expect(page.locator(".sidebar")).to_be_visible()
    page.get_by_role("button", name="Свернуть маршрут").click()
    shot("viewport_390x844")
    page.set_viewport_size({"width": 1440, "height": 900})

class StreamingFixture(RemoteModel):
    """Детерминированный поставщик для проверки браузера без учётных данных."""

    def __init__(self):
        super().__init__("fixture-key", "https://example.test/v1", "Проверка браузера", 0, 1)
        self.interrupted_once = False

    def analyze(self, project, index, message, question, intent):
        if message in {"Расскажи подробнее", "Сбой во время ответа"}:
            return {"kind": "question", "changes": []}
        return DemoModel().analyze(project, index, message, question, intent)

    def stream(self, system, user, cancelled):
        message = json.loads(user)["message"]
        yield "## Пример для проекта\n\n"
        if message == "Сбой во время ответа" and not self.interrupted_once:
            self.interrupted_once = True
            raise ModelError("Соединение с поставщиком прервалось.")
        for index in range(34):
            if cancelled():
                return
            yield f"{index + 1}. Проверяем, какой вопрос поступит из каталога и что увидит покупатель.\n"
            sleep(0.08)
        yield "\n```text\nНомер заказа\n```\n"

def verify_stream(page, expect):
    def select_streaming_route(route):
        if route.request.method != "POST":
            route.continue_()
            return
        data = route.request.post_data_json
        route.continue_(post_data=json.dumps({**data, "discussion": False}))

    # This fixture tests incremental SSE in the legacy adaptive route.
    # The current discussion route generates its structured reply before sending it.
    page.route("**/api/projects", select_streaming_route)
    page.route("**/api/projects/*/adapt", select_streaming_route)
    create = page.get_by_role("button", name="Создать ассистента", exact=True)
    create.click()
    page.locator('#modal input[name="name"]').fill("Проверка длинного ответа")
    page.get_by_role("button", name="Создать проект").click()
    complete_diagnostic(page)
    page.unroute("**/api/projects", select_streaming_route)
    page.unroute("**/api/projects/*/adapt", select_streaming_route)
    area = page.locator(".chat-scroll")
    box = page.get_by_role("textbox", name="Ваш ответ или вопрос")
    send = page.get_by_role("button", name="Отправить", exact=True)
    box.fill("Расскажи подробнее")
    send.click()
    expect(page.locator(".incoming .message-text li").first).to_be_attached()
    expect(box).to_be_focused()
    expect(page.get_by_role("button", name="К последним сообщениям")).to_be_visible(timeout=5000)
    area.evaluate("el => el.scrollTop = 0")
    expect(page.get_by_role("button", name="Остановить ответ")).to_be_visible()
    assert area.evaluate("el => el.scrollTop") == 0
    send.wait_for()
    assert area.evaluate("el => el.scrollTop") == 0
    assert page.locator(".message-text pre code").last.text_content().strip() == "Номер заказа"
    page.get_by_role("button", name="К последним сообщениям").click()
    assert area.evaluate("el => el.scrollHeight - el.clientHeight - el.scrollTop") < 40
    box.fill("Сбой во время ответа")
    send.click()
    expect(page.get_by_text("Соединение с поставщиком прервалось.", exact=True)).to_be_attached()
    retry = page.get_by_role("button", name="Повторить запрос", exact=True)
    expect(retry).to_be_attached()
    retry.click()
    send.wait_for()
    expect(retry).to_have_count(0)
    expect(page.get_by_text("Сбой во время ответа", exact=True)).to_have_count(1)
    expect(page.get_by_text("Соединение с поставщиком прервалось.", exact=True)).to_have_count(0)
    expect(box).to_be_focused()
    box.fill("Расскажи подробнее")
    send.click()
    page.get_by_role("button", name="Остановить ответ").click()
    expect(page.get_by_text("Ответ остановлен.", exact=True)).to_be_attached()

def main():
    from playwright.sync_api import expect, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("coursework_materials/screenshots"))
    parser.add_argument("--channel", choices=("chrome",))
    parser.add_argument("--route-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder, sync_playwright() as p:
        db = Path(folder) / "browser.sqlite3"
        engine = p.chromium.launch(channel=args.channel)
        browser = engine.new_context(viewport={"width": 1440, "height": 900})
        page = browser.new_page()
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        def shot(name):
            page.screenshot(path=args.out / (name + ".png"), animations="disabled")
        with server(db) as base:
            page.goto(base)
            page.get_by_role("heading", name="Мои проекты").wait_for()
            shot("01_home")
            page.get_by_role("button", name="Создать ассистента", exact=True).click()
            shot("02_create")
            page.locator('#modal input[name="name"]').fill("Консультант по каталогу")
            page.get_by_role("button", name="Создать проект").click()
            expect(page.get_by_role("heading", name="Входная диагностика")).to_be_visible()
            shot("03_diagnostic")
            answers = {**COMMON, **SCENARIOS["Интернет-магазин"]}
            complete_diagnostic(page)
            expect(page.get_by_role("heading", name="Постановка задачи")).to_be_visible()
            shot("04_scope")
            check_views(page, expect, shot)
            turns = (
                ("purpose", "audience", "output"),
                ("functions", "limits"),
                ("format", "instruction_reasoning"),
                ("strategy", "tools"),
                ("test_query", "test_expected", "test_reasoning"),
            )
            for stage, fields in enumerate(turns):
                expect(page.get_by_role("button", name="Ввести вручную", exact=True)).to_have_count(0)
                for label in ("Подсказка", "Показать пример", "Объясни проще"):
                    expect(page.get_by_role("button", name=label, exact=True)).to_be_visible()
                for field in fields:
                    guided_text(page, answers[field], quick=field == "audience")
                if name := {2: "07_instruction", 3: "08_knowledge", 4: "09_testing"}.get(stage):
                    shot(name)
                page.get_by_role("button", name="Проверить мой ответ").click()
                expect(page.get_by_role("heading", name="Этап пройден")).to_be_visible()
                if stage == 0:
                    shot("06_corrected")
                    page.get_by_role("button", name="Мой ассистент", exact=True).click()
                    panel = page.locator("#assistant-drawer")
                    panel.get_by_text("Об ассистенте", exact=True).click()
                    expect(panel).to_contain_text(answers["audience"])
                    expect(panel.get_by_text("Пока пусто", exact=True)).to_have_count(0)
                    shot("06a_drawer")
                    page.get_by_role("button", name="Закрыть карточку").click()
                page.get_by_role("button", name="Посмотреть итог" if stage == 4 else "Следующий этап", exact=True).click()
            expect(page.get_by_role("heading", name="Итог обучения")).to_be_visible()
            shot("10_complete")
            page.get_by_role("button", name="Экспорт проекта", exact=True).click()
            shot("11_export")
            with page.expect_download() as download:
                page.get_by_role("link", name="Скачать Markdown").click()
            result = Path(download.value.path()).read_text(encoding="utf-8")
            assert "Завершён" in result and "R1" in result
            project_hash = page.url.split("#", 1)[1]
        with server(db) as restarted:
            page.goto(restarted + "/#" + project_hash)
            expect(page.get_by_role("heading", name="Итог обучения")).to_be_visible()
            shot("12_restored")
        if args.route_only:
            assert not page_errors, page_errors
            print(f"Пять этапов, скачивание Markdown и восстановление проекта проверены. Скриншоты в {args.out}")
            return
        with server(Path(folder) / "streaming.sqlite3", StreamingFixture()) as base:
            page.goto(base)
            verify_stream(page, expect)
        assert not page_errors, page_errors
        log = subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"],
                             capture_output=True, encoding="utf-8", check=True)
        page.set_content("<meta charset=utf-8><title>Функциональные тесты</title>"
                         "<body style='background:#141615;color:#F1F3F2;padding:22px'>"
                         "<h1>Функциональные тесты приложения</h1><pre style='white-space:pre-wrap'>"
                         + escape(log.stdout + log.stderr) + "</pre></body>")
        page.screenshot(path=args.out / "13_functional_tests.png", full_page=True)
        browser.close()
        engine.close()
    print(f"Скриншоты сохранены в {args.out}")

if __name__ == "__main__":
    main()
