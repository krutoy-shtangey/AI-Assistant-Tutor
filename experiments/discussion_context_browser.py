"""Metered Chrome rerun of N03 and a short independent context probe."""

import argparse
from decimal import Decimal
import fcntl
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import urlsplit

from app.llm import RemoteModel, load_model
from app.storage import Store
from experiments.browser_check import complete_diagnostic, server
from experiments.discussion_live import AUTHORIZED_YANDEX_LIMIT, BudgetModel, OUT, cumulative_yandex_cost, read, write_record
from experiments.final_evaluation import Ledger


class ReplayModel(RemoteModel):
    def __init__(self, directory):
        super().__init__("local-replay", "https://example.test", "Сохранённые ответы YandexGPT", 0, 1)
        self.directory = directory
        self.ledger = SimpleNamespace(rows=[])
        self.responses = []

    def send(self, system, user, *, structured=False):
        recorded = read(self.directory / f"{self.test_label}.json")["model_responses"]
        response = recorded[len(self.responses)]
        assert response["structured"] == structured
        self.responses.append(response)
        return response["text"]


def new_project(page, base, title):
    page.goto(base)
    page.get_by_role("button", name="Создать ассистента", exact=True).click()
    page.locator('#modal input[name="name"]').fill(title)
    page.get_by_role("button", name="Создать проект").click()
    complete_diagnostic(page)
    return page.url.split("/")[-1]


def run(page, expect, base, store, model, directory):
    scenario = next(case for case in read(OUT / "scenarios.json") if case["id"] == "N03")
    page_errors = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    page.add_init_script("""
      window.observedMentorLengths = [];
      window.addEventListener('DOMContentLoaded', () => {
        new MutationObserver(() => {
          const text = document.querySelector('.incoming .message-text')?.textContent?.trim();
          if (text) window.observedMentorLengths.push(text.length);
        }).observe(document.body, {subtree: true, childList: true, characterData: true});
      });
    """)

    def send(project, title, text):
        state_url = f"{base}/api/projects/{project}"
        old = page.request.get(state_url).json()
        model.test_label = title
        model.responses = []
        length = len(model.ledger.rows)
        button = page.get_by_role("button", name="Отправить", exact=True)
        box = page.get_by_role("textbox", name="Ваш ответ или вопрос")
        page.evaluate("window.observedMentorLengths.length = 0")
        with page.expect_response(lambda response: response.url.endswith("/guide-stream"), timeout=90000) as response:
            box.fill(text)
            box.press("Enter")
        assert response.value.ok
        expect(button).to_be_enabled(timeout=90000)
        state = page.request.get(state_url).json()
        write_record(directory / f"{title}.json", {
            "input": text, "before": old, "after": state, "model_responses": model.responses,
            "reveal_lengths": sorted(set(page.evaluate("window.observedMentorLengths"))),
            "paid_requests": len(model.ledger.rows) - length,
        })
        print(title, state["messages"][-1].get("notice", "ok"), flush=True)
        return state

    project = new_project(page, base, scenario["title"])
    for i, message in enumerate(scenario["messages"], 1):
        state = send(project, f"N03-{i}", message)
        if state["messages"][-1].get("error"):
            return page_errors
    page.get_by_role("button", name="Мой ассистент", exact=True).click()
    drawer = page.locator("#assistant-drawer")
    expect(drawer).to_be_visible()
    drawer.get_by_text("Об ассистенте", exact=True).click()
    page.screenshot(path=directory / "context_card.png")
    drawer.get_by_role("button", name="Закрыть карточку").click()
    page.reload()
    expect(page.get_by_role("textbox", name="Ваш ответ или вопрос")).to_be_visible()
    saved = page.request.get(f"{base}/api/projects/{project}").json()
    assert saved["steps"][0]["draft"] == state["steps"][0]["draft"]
    assert saved["current"] == 0
    assert not page.locator(".action-card .stage-summary").count()
    if page.get_by_role("button", name="Проверить мой ответ").is_visible() and not saved["ready_for_review"]:
        old_count = len(model.ledger.rows)
        page.get_by_role("button", name="Проверить мой ответ").click()
        expect(page.get_by_role("heading", name="Нужно уточнить ответы")).to_be_visible()
        checked = page.request.get(f"{base}/api/projects/{project}").json()
        assert len(model.ledger.rows) == old_count and checked["current"] == 0
        write_record(directory / "formal_review.json", checked["steps"][0]["review"])

    project = new_project(page, base, "Полевые наблюдения за птицами")
    state = store.find(project)
    # Independent probe uses a known starting question and a fresh live reply.
    state["steps"][0]["draft"] = {"purpose":"Отмечать места полевого наблюдения", "audience":"Орнитологи"}
    state["steps"][0]["mentor_question"] = {
        "field":"output", "kind":"text", "label":"Ожидаемый результат",
        "prompt":"Что орнитолог получит в ответ?", "choices":[],
    }
    store.update(state)
    page.reload()
    expect(page.get_by_text("Что орнитолог получит в ответ?", exact=True)).to_be_visible()
    model.max_tokens = 220
    send(project, "independent-map", "Одна отметка на карте")
    return page_errors


def chrome(model, directory):
    from playwright.sync_api import expect, sync_playwright
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "context.sqlite3"
        store = Store(path)
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width":1440, "height":920}, reduced_motion="no-preference")
        with server(path, model) as base:
            errors = run(page, expect, base, store, model, directory)
        browser.close()
        assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--out", type=Path, help="New directory for an offline replay.")
    args = parser.parse_args()
    directory = OUT / "live_context_chrome"
    if args.replay:
        replay = args.out or OUT / "chrome_context_replay"
        replay.mkdir(parents=True, exist_ok=True)
        if any(replay.glob("*.json")):
            parser.error("Use a new --out directory to preserve previous browser results.")
        chrome(ReplayModel(directory), replay)
        return
    if args.out:
        parser.error("--out is only supported with --replay.")
    cfg = load_model()
    if not isinstance(cfg, RemoteModel) or urlsplit(cfg.url).hostname != "ai.api.cloud.yandex.net":
        parser.error("Нужен текущий официальный YandexGPT API.")
    directory.mkdir(exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = cumulative_yandex_cost()
        ledger = Ledger(directory / "requests.json", previous, AUTHORIZED_YANDEX_LIMIT)
        if ledger.rows:
            parser.error("Платные исходы уже существуют; этот план запускается один раз.")
        write_record(directory / "plan.json", {"prior_logged_rub":str(previous),
                     "limit_rub":str(ledger.limit), "N03": "исходные три реплики", "independent": "Одна отметка на карте",
                     "max_tokens": 260, "independent_max_tokens":220,
                     "app_sha256": {str(path):sha256(path.read_bytes()).hexdigest()
                                    for path in sorted(Path("app").rglob("*"))
                                    if path.suffix in {".js", ".css", ".py", ".html"}}})
        model = BudgetModel(cfg, ledger)
        model.max_tokens = 260
        try:
            chrome(model, directory)
        finally:
            total = sum((Decimal(row["reserve_rub"]) for row in ledger.rows), previous)
            write_record(directory / "cost.json", {"before":str(previous), "with_reserves":str(total),
                         "limit":str(ledger.limit), "requests":len(ledger.rows), "preflight":model.preflight})
            print("Итого с резервами:", total, flush=True)


if __name__ == "__main__":
    main()
