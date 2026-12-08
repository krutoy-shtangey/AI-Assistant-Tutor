"""Drive two fresh projects through the Chrome UI with the shared live budget."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.browser_check import server
from experiments.discussion_comprehensive import total, trial, write_record
from experiments.discussion_context_browser import new_project


def run(browser, base, path, model):
    from playwright.sync_api import expect

    titles = {"A":"Уход за улитками в учебном кабинете", "B":"Подготовка радиосвязи любительской регаты"}
    projects = {}
    errors = []
    for key, title in titles.items():
        page = browser.new_page(viewport={"width":1440, "height":920}, accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        projects[key] = (page, new_project(page, base, title))
    print("Открыты A и B. Команда JSON принимает project и одно из say, review, status, export, stop.", flush=True)

    def state(page, project):
        response = page.request.get(f"{base}/api/projects/{project}")
        assert response.ok
        return response.json()

    def status(project):
        stage = project["current"]
        row = project["steps"][min(stage, 4)]
        return {"stage":stage+1 if stage < 5 else "complete", "draft":row["draft"],
                "review":row["review"], "ready_for_review":project["ready_for_review"],
                "question":project["questions"][min(stage,4)], "proposal":row.get("proposal"),
                "last":project["messages"][-1] if project["messages"] else None}

    for i, line in enumerate(sys.stdin, 1):
        try:
            action = json.loads(line)
            if action.get("stop"):
                break
            key = action["project"]
            page, project = projects[key]
            old = state(page,project)
            model.test_label=f"{key}.{i}"
            model.responses=[]
            reqs, started = len(model.ledger.rows), perf_counter()
            name, after = "", old
            if "say" in action:
                name = "guide"
                text = action["say"]
                model.max_tokens = 850 if len(text) > 160 else 420
                with page.expect_response(lambda response: response.url.endswith("/guide-stream"), timeout=90000) as response:
                    box = page.get_by_role("textbox", name="Ваш ответ или вопрос")
                    box.fill(text)
                    box.press("Enter")
                assert response.value.ok
                expect(page.get_by_role("button", name="Отправить", exact=True)).to_be_enabled(timeout=90000)
                after = state(page,project)
            elif action.get("review"):
                name = "review"
                model.max_tokens = 450
                button = page.get_by_role("button", name="Проверить мой ответ")
                if button.is_visible():
                    with page.expect_response(lambda response: response.url.endswith("/review"), timeout=90000):
                        button.click()
                    after = state(page,project)
                    if after["current"] > old["current"]:
                        next_button = page.get_by_role("button", name="Посмотреть итог" if after["completed"] else "Следующий этап", exact=True)
                        next_button.click()
                else:
                    name = "review_unavailable_in_ui"
            elif action.get("export"):
                name = "export"
                page.get_by_role("button", name="Мой ассистент", exact=True).click()
                drawer = page.locator("#assistant-drawer")
                expect(drawer).to_be_visible()
                drawer.get_by_role("button", name="Экспорт проекта" if old["completed"] else "Экспорт черновика").click()
                for label, ext in (("Скачать Markdown","md"), ("Скачать JSON","json")):
                    with page.expect_download() as download:
                        page.get_by_role("link", name=label).click()
                    download.value.save_as(path / f"{key}-export.{ext}")
                page.get_by_role("button", name="Закрыть", exact=True).click()
                page.screenshot(path=path / f"{key}-card.png")
                drawer.get_by_role("button", name="Закрыть карточку").click()
            else:
                print(json.dumps(status(old),ensure_ascii=False), flush=True)
                continue
            write_record(path / f"{key}-{i:02d}-{name}.json", {"action":action,"before":old,"after":after,
                "paid_requests":len(model.ledger.rows)-reqs, "seconds":round(perf_counter()-started,3),
                "model_responses":model.responses})
            print(json.dumps(status(after),ensure_ascii=False), flush=True)
            print("Учтено", model.ledger.previous + total(model.ledger.rows), flush=True)
        except Exception as error:
            print(type(error).__name__, str(error)[:350], flush=True)
    for key, (page, project) in projects.items():
        write_record(path / f"{key}-last.json", state(page, project))
    write_record(path / "browser-errors.json", errors)


def main():
    from playwright.sync_api import sync_playwright
    with trial("chrome") as (path, model), TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        with server(Path(tmp) / "projects.sqlite3", model) as base:
            run(browser, base, path, model)
        browser.close()


if __name__ == "__main__":
    main()
