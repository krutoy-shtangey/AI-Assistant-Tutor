"""Подсказки и порядок вопросов для диалогового маршрута."""

from app.learning.course import STAGES
from app.learning.adaptive import EXTRA_FIELDS, adaptive_question

QUESTIONS = [
    {
        "purpose": "Какого ассистента вы хотите создать? Опишите идею своими словами.",
        "audience": "Кто будет пользоваться вашим ассистентом?",
        "problem": "Какую пользу ассистент должен приносить?",
        "queries": "Какой вопрос пользователь мог бы задать ассистенту?",
        "inputs": "Какие данные ассистент получит вместе с этим вопросом?",
        "output": "Что пользователь должен получить в ответ?",
        "name": "Как вы назовёте своего ассистента?",
    },
    {
        "functions": "Добавьте одну основную функцию. Что ассистент делает и как понять, что действие выполнено?",
        "allowed": "Какие действия вы разрешите ассистенту?",
        "limits": "Что ассистенту делать запрещено?",
        "format": "Как должен выглядеть ответ ассистента?",
        "data": "Какие данные нужны, чтобы выполнить эти функции?",
        "missing": "Что ассистент сделает, если ему не хватает данных?",
        "offtopic": "Как ассистент ответит на вопрос вне своей задачи?",
    },
    {
        "role": "Как вы сформулируете роль и задачу ассистента в первом предложении инструкции?",
        "audience": "Как в инструкции описать людей, для которых он работает?",
        "behavior": "Какие правила поведения вы дадите ассистенту?",
        "sources": "Какими источниками вы разрешите ему пользоваться?",
        "limits": "Какие ограничения он должен соблюдать?",
        "format": "Как вы попросите его оформлять ответы?",
        "exceptions": "Что вы предпишете делать в нестандартных ситуациях?",
    },
    {
        "strategy": "Нужна ли вашему ассистенту отдельная база знаний?",
        "sources": "Откуда ассистент возьмёт сведения и как поймёт, что им можно доверять?",
        "update": "Кто будет обновлять эти сведения и как часто?",
        "rules": "Какие правила использования источников вы установите?",
        "missing": "Что ассистент сделает, если нужных сведений в источниках нет?",
        "tools": "Нужны ли внешние инструменты? Если да, для чего?",
    },
    {
        "cases": "Добавьте тест. Начните с обычного запроса и опишите, как вы проверите ответ.",
    },
]

HELP = {
    "hint": "Дай подсказку",
    "example": "Покажи пример",
    "simple": "Объясни проще",
}

DEMO_AUDIENCES = ("Покупатели", "Сотрудники магазина")

def fields(index):
    return {entry[0]: entry[1:] for entry in STAGES[index]["fields"]} | {"reasoning": ("Обоснование решения",)} | {key: (label,) for key, label in EXTRA_FIELDS.get(index, {}).items()}

def next_question(project, index, draft=None):
    if draft is None:
        draft = project["steps"][index]["draft"]
    if project.get("discussion"):
        if project["steps"][index]["status"] == "accepted":
            return None
        return project["steps"][index].get("mentor_question")
    if project.get("adaptive"):
        return adaptive_question(project, index, draft)
    descriptors = fields(index)
    for key, prompt in (*QUESTIONS[index].items(), ("reasoning", STAGES[index]["reasoning"])):
        label, *options = descriptors[key]
        value = draft.get(key)
        if key == "update" and draft.get("strategy") == "Не нужна":
            continue
        choices = []
        if options:
            if isinstance(options[0][0], tuple):
                if not value or any(not all(row.get(part) for part, _ in options[0]) for row in value):
                    return {"field": key, "label": label, "prompt": prompt, "kind": "collection", "choices": []}
                continue
            choices = options[0]
            if value in choices:
                continue
        elif value:
            continue
        if index == 0 and key == "audience" and "магазин" in (project["idea"] + " " + draft.get("purpose", "")).casefold():
            choices = DEMO_AUDIENCES
        return {"field": key, "label": label, "prompt": prompt, "kind": "text", "choices": choices}
    return None
