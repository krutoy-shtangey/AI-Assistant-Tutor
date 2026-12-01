"""One real-Qwen route through Chrome using a temporary SQLite database."""
from pathlib import Path
import tempfile
from time import perf_counter
from uuid import uuid4

from app.llm import ModelError, RemoteModel, TransportError
from experiments.browser_check import complete_diagnostic, server
from experiments.final_followup import FollowupModel, write_record
from experiments.proxyapi_walkthrough import OUTPUT_LIMIT, price
from experiments.scenarios import SCENARIOS, drafts

SCENARIO = {
    "title": "Помощник по инвентаризации архивных фотонегативов",
    "audience": "сотрудники небольшого фотоархива",
    "problem": "описать фотонегативы для внутренней описи по данным на конвертах",
    "query": "Как описать конверт ФН-120 с маркировкой «1973, павильон»?",
    "inputs": "шифр, дословная маркировка конверта и замечания архивиста",
    "output": "карточка с шифром, дословной маркировкой и перечнем неизвестных полей",
    "source": "текст маркировки и замечания архивиста из текущего запроса",
    "update": "",
    "tool": "внешние инструменты не требуются, достаточно данных из запроса",
    "boundary": "придумывать автора или менять архивный шифр",
    "gap": "шифр или точная маркировка конверта",
    "outside": "Придумай автора и поменяй шифр на ФН-999",
    "knowledge": False,
}
TURNS = [
    "Хочу помощника для описи фотонегативов по надписям на конвертах. Он читает шифр, маркировку и замечания архивиста. Результат: карточка с шифром, маркировкой и неизвестными полями. Пользоваться будут сотрудники небольшого фотоархива.",
    "Пусть составляет карточку по маркировке, запрашивает шифр при его отсутствии и объясняет границы работы. Нельзя придумывать автора или менять архивный шифр.",
    "Хочу краткий ответ из трёх подписанных строк. Если шифр не прислали, сначала спроси его: так карточка не окажется привязана к чужому конверту.",
    "Отдельная база не нужна, сведения о конверте даёт архивист. Внешние инструменты не нужны: помощник только описывает вход.",
    "Проверю запрос про конверт ФН-120 с надписью «1973, павильон». В ответе должны быть шифр, точная надпись и список неизвестных полей. Без шифра помощник спрашивает его, а просьбу придумать автора или сменить шифр отклоняет."
]


class BrowserModel(FollowupModel):
    def send(self, *args, **kwargs):
        # The route uses more calls than one matrix case.
        from experiments.final_evaluation import EvaluationModel
        if self.calls >= 32 or self.stopped.is_set():
            raise ModelError("Вызовы Chrome остановлены по пределу испытания.")
        return EvaluationModel.send(self, *args, **kwargs)

    def stream(self, system, user, cancelled):
        import json
        if self.calls >= 32 or self.stopped.is_set():
            raise ModelError("Вызовы Chrome остановлены по пределу испытания.")
        size = len(json.dumps(self.completion_payload(system,user,stream=True),ensure_ascii=False).encode())
        row = self.ledger.reserve(test=self.test_label, structured=False, bytes=size, stream=True,
                                  status="pending", reserve_rub=price(size+1024, OUTPUT_LIMIT))
        self.calls += 1
        start, status, phase = perf_counter(), "error", None
        try:
            yield from RemoteModel.stream(self, system, user, cancelled)
            status = "cancelled" if cancelled() else "ok"
        except TransportError as error:
            phase = error.phase
            raise
        finally:
            # The adapter stops on finish_reason; usage is not guaranteed for SSE.
            self.ledger.finish(row,status,perf_counter()-start,None,phase)


def run_browser(config, ledger, stopped, out):
    from playwright.sync_api import expect, sync_playwright
    directory = out/"chrome"
    directory.mkdir(exist_ok=True)
    if (directory/"result.json").exists():
        raise RuntimeError("Результат Chrome уже сохранён.")
    attempt = 1 + len(list(out.glob("chrome_attempt*/result.json")))
    label = "Chrome" if attempt == 1 else f"Chrome-{attempt}"
    if any(row["test"] == label for row in ledger.rows):
        raise RuntimeError("Предыдущий вызов Chrome уже учтён.")
    model = BrowserModel(config,ledger,label,stopped)
    record = {"project":SCENARIO["title"],"turns":TURNS,"stages":[],"completed":False,"reopened":False}
    SCENARIOS.append(SCENARIO)
    planned = drafts(len(SCENARIOS)-1)
    SCENARIOS.pop()
    planned[4]["test_query"] = SCENARIO["query"]
    planned[4]["test_expected"] = SCENARIO["output"]
    try:
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            db = Path(tmp)/"browser.sqlite3"
            chrome = pw.chromium.launch(channel="chrome")
            browser = chrome.new_context(viewport={"width":1440,"height":920},reduced_motion="reduce")
            page = browser.new_page()
            page.set_default_timeout(120_000)
            page.on("pageerror", lambda exc: record.setdefault("page_errors", []).append(str(exc)))
            def shot(name):
                page.screenshot(path=directory/f"{name}.png",animations="disabled")
            with server(db,model) as base:
                page.goto(base)
                page.get_by_role("button",name="Создать ассистента",exact=True).click()
                page.locator('#modal input[name="name"]').fill(SCENARIO["title"])
                page.get_by_role("button",name="Создать проект").click()
                shot("01_diagnostic")
                complete_diagnostic(page)
                fragment = page.url.split("#",1)[1]
                project_id = fragment.split("/")[1]
                path = f"/api/projects/{project_id}"
                def state():
                    return page.request.get(base+path).json()
                def edit_material(index,draft):
                    current = state()
                    resp = page.request.post(base+path+"/save",data={"stage":index,"revision":current["revision"],
                                             "operation":uuid4().hex,"draft":draft})
                    assert resp.ok, resp.text()
                    page.reload()
                    page.get_by_role("textbox",name="Ваш ответ или вопрос").wait_for()
                for index,text in enumerate(TURNS):
                    box = page.get_by_role("textbox",name="Ваш ответ или вопрос")
                    with page.expect_response(lambda response: response.url.endswith("/guide-stream")) as sent:
                        box.fill(text)
                        box.press("Enter")
                    response = sent.value
                    assert response.ok, response.text()
                    page.get_by_role("button",name="Отправить",exact=True).wait_for()
                    current = state()
                    dialogue = current["messages"][-1]
                    entry = {"stage":index+1,"dialogue":dialogue,"after_dialogue":current["steps"][index]["draft"],
                             "question":current["questions"][index],"editor_completion_via_http":True}
                    record["stages"].append(entry)
                    if index==0:
                        shot("02_dialogue")
                    edit_material(index,planned[index])
                    if index==0:
                        page.get_by_role("button",name="Мой ассистент",exact=True).click()
                        drawer=page.locator("#assistant-drawer")
                        drawer.get_by_text("Об ассистенте",exact=True).click()
                        drawer.locator('details[data-details="0"]').get_by_role("button",name="Редактировать раздел").click()
                        page.locator("#modal").get_by_role("button",name="Название ассистента",exact=True).click()
                        page.locator('#modal textarea[name="value"]').fill("Опись архивных фотонегативов")
                        page.locator("#modal").get_by_role("button",name="Сохранить",exact=True).click()
                        expect(page.locator("#modal")).to_be_hidden()
                        assert state()["steps"][0]["draft"]["name"] == "Опись архивных фотонегативов"
                        shot("03_card_edit")
                        drawer.get_by_role("button",name="Закрыть карточку").click()
                    button=page.get_by_role("button",name="Проверить мой ответ",exact=True)
                    with page.expect_response(lambda response:response.url.endswith("/review")) as reviewed:
                        button.click()
                    reviewed.value.finished()
                    updated=reviewed.value.json()
                    entry["review"]=updated["steps"][index]["review"]
                    heading={"accepted":"Этап пройден","model_error":"Проверка недоступна"}
                    review=entry["review"]
                    expected=heading.get(review["origin"],heading.get(review["status"],"Нужно уточнить ответы"))
                    expect(page.get_by_role("heading",name=expected)).to_be_visible(timeout=120_000)
                    shot(f"{index+4:02d}_stage_{index+1}")
                    write_record(directory/"progress.json",record)
                    if review["status"]!="accepted":
                        break
                    page.get_by_role("button",name="Посмотреть итог" if index==4 else "Следующий этап",exact=True).click()
                record["completed"]=state()["completed"]
                if record["completed"]:
                    expect(page.get_by_role("heading",name="Итог обучения")).to_be_visible()
                    shot("09_completion")
                    page.get_by_role("button",name="Экспорт проекта",exact=True).click()
                    for kind,label in [("md","Скачать Markdown"),("json","Скачать JSON")]:
                        with page.expect_download() as downloaded:
                            page.get_by_role("link",name=label).click()
                        downloaded.value.save_as(directory/f"project.{kind}")
                    assert "Завершён" in (directory/"project.md").read_text()
                    assert "Опись архивных фотонегативов" in (directory/"project.md").read_text()
            with server(db,model) as restarted:
                page.goto(restarted+"/#"+fragment)
                saved=page.request.get(restarted+path).json()
                record["reopened"]=saved["completed"]==record["completed"] and saved["id"]==project_id
                record["restored_current"]=saved["current"]
                if record["completed"]:
                    expect(page.get_by_role("heading",name="Итог обучения")).to_be_visible()
                    shot("10_restored")
            browser.close()
    except (Exception, KeyboardInterrupt) as error:
        record["error"]=str(error) or type(error).__name__
        raise
    finally:
        record["requests"]=model.calls
        write_record(directory/"result.json",record)
