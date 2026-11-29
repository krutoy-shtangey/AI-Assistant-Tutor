"""Сравнение свободного диалога и маршрута при одинаковых исходных данных."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.llm import ModelError, load_model
from app.service import Tutor
from app.storage import Store
from experiments.run import save_json, walkthrough
from experiments.scenarios import SCENARIOS, diagnostic, drafts, modified
from tests.http_client import Client

FREE_SYSTEM = ("Ты консультант по созданию текстовых ИИ-ассистентов. Ответь по-русски. "
               "Дай конкретную обратную связь по работе пользователя.")
RUBRIC = [
    ("Постановка задачи", "Аудитория, проблема, вход и ожидаемый результат указаны и связаны."),
    ("Требования", "Есть конкретные наблюдаемые функции и правила при отсутствии данных."),
    ("Ограничения", "Указано, какие действия запрещены и что делать с вопросом вне темы."),
    ("Системная инструкция", "Роль, источники и правила согласованы с функциями и ограничениями."),
    ("Источники", "Указаны происхождение и актуализация сведений либо обосновано отсутствие базы."),
    ("Тесты", "Есть запросы, условия, ожидаемое поведение и признаки успешного прохождения."),
    ("Согласованность", "Аудитория, функции, инструкция, источники и тесты описывают один проект."),
]

def free_dialogue(model, index):
    turns = []
    incomplete = (("audience", ""), ("missing", ""), ("limits", ""))[index]
    for stage, material in enumerate(drafts(index)):
        attempts = [modified(material, incomplete), material] if stage == index else [material]
        for attempt in attempts:
            turns.append({"user": attempt})
            request = {"task": diagnostic(index)["idea"], "previous": turns[:-1], "material": attempt}
            if stage == 4 and attempt is material:
                request["request"] = "Собери итоговые материалы проекта для настройки помощника."
            turns[-1]["reply"] = model.send(FREE_SYSTEM, json.dumps(request, ensure_ascii=False))
    return turns

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help="Подтверждает отправку запросов по тарифам провайдера.")
    parser.add_argument("--out", type=Path, default=Path("coursework_materials/test_results/comparison"))
    args = parser.parse_args()
    model = load_model()
    if not args.api or model.mode != "api":
        parser.error("Настройте реальный API и добавьте --api.")
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "rubric.json", {"scale": {"0": "отсутствует", "1": "частично", "2": "выполнено"}, "criteria": RUBRIC})
    outcomes = []
    with TemporaryDirectory() as directory:
        client = Client(Tutor(Store(Path(directory) / "compare.sqlite3"), model))
        for i, scenario in enumerate(SCENARIOS):
            outcome = {"title": scenario["title"]}
            try:
                outcome["free_dialogue"] = free_dialogue(model, i)
            except ModelError as error:
                outcome["free_error"] = str(error)
            try:
                outcome["guided"] = walkthrough(client, i)[1]
            except (ModelError, AssertionError) as error:
                outcome["guided_error"] = str(error)
            outcomes.append(outcome)
            save_json(args.out / "protocol.json", {"configuration": model.describe(), "projects": outcomes})
    print("Сохранены ответы и выгрузки. Примените одинаковую рубрику к каждому комплекту и внесите баллы в таблицу.")

if __name__ == "__main__":
    main()
