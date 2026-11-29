"""Воспроизводимые диалоги для проверки короткого маршрута."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from app.llm import DemoModel
from app.service import Tutor
from app.storage import Store
from experiments.scenarios import diagnostic
from tests.http_client import Client

COMMON = {
    "format": "Пусть отвечает дружелюбно и кратко, с одним примером, когда это помогает.",
    "instruction_reasoning": "Добавлю правило просить уточнение, потому что оно помогает избежать догадок.",
    "tools": "Только отвечает на вопросы и ничего не делает от моего имени.",
    "test_reasoning": "Пусть объяснит, каких сведений не хватает, и задаст уточняющий вопрос.",
}
SCENARIOS = {
    "Английский": {
        "purpose": "Хочу ассистента для изучения английского языка.",
        "audience": "Для себя, я плохо понимаю грамматику.",
        "output": "Объяснять грамматику на простых примерах и объяснять мои ошибки.",
        "functions": "Объясняет грамматические правила, проверяет упражнения и поясняет ошибки.",
        "limits": "Не должен решать за меня контрольные работы.",
        "strategy": "Не нужна",
        "test_query": "Когда употребляют Present Perfect?",
        "test_expected": "Объясняет, когда употребляют Present Perfect, и даёт пример.",
    },
    "Интернет-магазин": {
        "purpose": "Хочу консультанта для интернет-магазина.",
        "audience": "Покупатели",
        "output": "Помогать выбрать товар и узнать его актуальную цену.",
        "functions": "Подбирает товар по запросу покупателя, показывает актуальную цену товара.",
        "limits": "Ему нельзя оформлять заказ или обещать скидку.",
        "strategy": "Нужна, у магазина есть актуальный каталог товаров.",
        "test_query": "Есть ли чайник за две тысячи рублей?",
        "test_expected": "Называет подходящий чайник и его цену из каталога.",
    },
    "Внутренние документы": {
        "purpose": "Хочу помощника для поиска ответов по внутренним документам.",
        "audience": "Новые сотрудники компании",
        "output": "Объяснять порядок оформления пропуска со ссылкой на инструкцию.",
        "functions": "Находит действующую инструкцию и называет шаги оформления пропуска.",
        "limits": "Ему нельзя выдавать пропуска и менять правила доступа.",
        "strategy": "Нужна, есть утверждённая инструкция по оформлению пропусков.",
        "test_query": "Как получить пропуск для посетителя?",
        "test_expected": "Называет порядок оформления и указывает действующую инструкцию.",
    },
    "Организация мероприятий": {
        "purpose": "Хочу помощника по организации студенческих мероприятий.",
        "audience": "Организаторы студенческих встреч",
        "output": "Составлять план подготовки со сроками и распределением задач.",
        "functions": "Составляет список подготовки и предлагает сроки для каждой задачи.",
        "limits": "Ему нельзя бронировать помещения или подтверждать бронирования.",
        "strategy": "Не нужна",
        "test_query": "Как подготовить встречу на 20 человек к пятнице?",
        "test_expected": "Предлагает список подготовки с задачами и сроками до пятницы.",
    },
}

SCENARIOS.update({
    "Аналитика YouTube": {
        "purpose": "Ассистент анализирует мой контент на YouTube и даёт советы, какие видео выпускать.",
        "audience": "Я", "output": "Список идей для роликов с объяснением, почему они могут заинтересовать зрителей.",
        "functions": "Сопоставляет просмотры и удержание роликов, предлагает темы на основании этих данных.",
        "limits": "Не выдумывает цифры и не обещает рост просмотров.",
        "strategy": "Не нужна", "test_query": "Какие темы предложишь по статистике пяти последних роликов?",
        "test_expected": "Предлагает темы и связывает выбор с цифрами из предоставленной статистики.",
    },
    "Автоматизация повседневных задач": {
        "purpose": "Хочу помощника для автоматизации повседневного планирования.",
        "audience": "Для себя", "output": "Превращает заметки о делах в список с приоритетами и сроками.",
        "functions": "Распознаёт дела в заметках, группирует их по срокам.",
        "limits": "Не меняет календарь и не рассылает сообщения.",
        "strategy": "Не нужна", "test_query": "Разложи эти дела по дням до пятницы.",
        "test_expected": "Даёт список задач по дням с учётом сроков из заметок.",
    },
    "Развлечение и творчество": {
        "purpose": "Хочу помощника для творческих игр с друзьями.",
        "audience": "Друзья", "output": "Предлагает забавные идеи для коротких историй по заданному настроению.",
        "functions": "Предлагает темы историй, даёт неожиданные повороты сюжета.",
        "limits": "Не использует личные сведения участников без их согласия.",
        "strategy": "Не нужна", "test_query": "Придумай три весёлые идеи про космос.",
        "test_expected": "Даёт три разные идеи в лёгком тоне, каждая связана с космосом.",
    },
})
DIAGNOSTIC_ANSWERS = {"usage": "Иногда", "created": "Нет", "rules": "Примерно понимаю"}
PRACTICE = "Исправляй мои ошибки и объясняй коротко, почему нужно исправление."

def walkthrough(client, name, answers, modern=False, live=False):
    def change(project, endpoint, **payload):
        return client.post(f"/api/projects/{project['id']}/{endpoint}", {
            "revision": project["revision"], "operation": uuid4().hex, **payload,
        })

    project = client.post("/api/projects", {"name": name, "adaptive": True})
    diagnostic_payload = ({"answers": DIAGNOSTIC_ANSWERS, "practice": PRACTICE}
                          if modern else {**diagnostic(1), "idea": answers["purpose"]})
    project = change(project, "diagnostic", **diagnostic_payload)
    if modern:
        assert project["level"] == "Базовый"
        initial = project["steps"][0]["draft"]
        project = change(project, "guide", stage=0, message="вщашповшап")
        assert project["steps"][0]["draft"] == initial
    questions = []
    if live:
        assert client.get("/api/course")["model"]["mode"] == "api", "Приложение не в режиме API."
        answers = {**answers, "inputs": "Статистика просмотров и удержания зрителей, плюс темы роликов.",
                   "queries": "Какие темы подходят для следующих роликов?",
                   "purpose": "Хочу аналитика YouTube. Он анализирует просмотры, удержание и темы роликов. "
                              "Результат: список новых идей с объяснением, почему они могут заинтересовать зрителей.",
                   "tools": "Он только даёт рекомендации, ничего не публикует и не меняет на канале."}
    for stage in range(5):
        while question := project["questions"][stage]:
            field = question["field"]
            lookup = {2: "instruction_reasoning", 4: "test_reasoning"}.get(stage, field) if field == "reasoning" else field
            answer = {**COMMON, **answers}[lookup]
            turn = {"stage": stage + 1, "question": question["prompt"], "answer": answer}
            questions.append(turn)
            if live:
                turn["from_model"] = project["steps"][stage].get("mentor_question") == question
            assert len(questions) <= 18, questions
            project = change(project, "guide", stage=stage, message=answer)
            review_step = project["steps"][stage]
            if live:
                last = project["messages"][-1]
                if last.get("retry") and "время ожидания" in last.get("notice", ""):
                    project = change(project, "guide", stage=stage, retry=last["retry"])
                    review_step = project["steps"][stage]
                    last = project["messages"][-1]
                turn["tutor"] = last["text"]
                assert not last.get("error"), last.get("notice", "Ошибка API")
                if field == "audience":
                    assert review_step["draft"].get("audience") == "Автор проекта (для личного использования)", review_step["draft"]
            assert not review_step.get("proposal"), review_step["proposal"]
            remaining = project["questions"][stage]
            assert not remaining or remaining["field"] != field, (name, field, project["messages"][-2:])
        project = change(project, "review", stage=stage)
        review = project["steps"][stage]["review"]
        if live and review["origin"] == "model_error" and "время ожидания" in review["explanation"]:
            project = change(project, "review", stage=stage)
            review = project["steps"][stage]["review"]
        assert project["current"] == stage + 1, (name, stage, review)
        if live:
            assert project["steps"][stage]["review"]["origin"] == "api"
    export = client.get(f"/api/projects/{project['id']}/export/json")
    assert export["status"] == "Завершён" and export["system_instruction"]
    assert len({item["question"] for item in questions}) == len(questions)
    assert not any(term in item["question"].casefold() for item in questions for term in ("трудност", "проблем")), questions
    if live:
        assert any(item["from_model"] for item in questions), "В маршруте не использован ни один вопрос модели."
    if name != "Интернет-магазин":
        assert all(not any(term in item["question"].casefold() for term in ("товар", "цена", "каталог магазина")) for item in questions)
    return {"project": name, "main_questions": len(questions), "diagnostic_questions": 4 if modern else 7,
            "dialogue": questions, "export": export}

def main():
    with TemporaryDirectory() as folder:
        client = Client(Tutor(Store(Path(folder) / "scenarios.sqlite"), DemoModel()))
        result = [walkthrough(client, title, data, modern=True) for title, data in SCENARIOS.items()]
    print(json.dumps({"mode": "demo", "scenarios": result}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
