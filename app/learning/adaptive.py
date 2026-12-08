"""Решения пользователя и технические черновики для короткого маршрута."""

import re

ROUTE = (
    (
        ("purpose", "Какого ассистента ты хочешь создать?", ()),
        ("audience", "Ты создаёшь его для себя или для других людей?", ()),
        ("output", "Что полезного он должен делать для тебя или для тех, кто будет им пользоваться?", ()),
    ),
    (
        ("functions", "Что он должен уметь? Можешь перечислить несколько действий в одном сообщении.", ()),
        ("limits", "Чего ему нельзя делать? Например, обещать результат или придумывать сведения.", ()),
    ),
    (
        ("format", "Как он должен общаться и насколько подробными должны быть ответы?", ()),
        ("reasoning", "Посмотри черновик инструкции. Какое правило ты уточнил бы и почему оно важно?", ()),
    ),
    (
        ("strategy", "Нужны ли ему специальные документы или сведения из интернета? Если да, назови источники, которые реально доступны.", ("Нужна", "Не нужна")),
        ("tools", "Нужно ли ему выполнять действия, например создавать записи?", ()),
    ),
    (
        ("test_query", "Какой вопрос ты задал бы своему ассистенту первым?", ()),
        ("test_expected", "Что должно быть в правильном ответе на этот вопрос?", ()),
        ("reasoning", "Теперь другая ситуация. Как ассистент должен ответить, если ему не хватает сведений?", ()),
    ),
)
EXTRA_FIELDS = {2: {"instruction_rule": "Уточнение автора"}, 4: {"test_query": "Проверочный запрос", "test_expected": "Признак правильного ответа"}}
TECHNICAL_FIELDS = ({"name", "problem", "queries", "inputs", "reasoning"},
                    {"allowed", "format", "data", "missing", "offtopic", "reasoning"},
                    {"role", "audience", "behavior", "sources", "limits", "exceptions"},
                    {"rules", "update", "missing", "reasoning"}, {"cases"})

def adaptive_question(project, index, draft, use_saved=True):
    saved = project["steps"][index].get("mentor_question")
    if use_saved and saved and saved["field"] in open_decisions(index, draft):
        return saved
    for field, prompt, choices in ROUTE[index]:
        if not draft.get(field):
            if field == "audience":
                purpose = str(draft.get("purpose", "")).casefold()
                choices = ("Покупатели", "Сотрудники магазина") if "магазин" in purpose else ()
            return {"field": field, "label": field, "prompt": prompt, "kind": "text", "choices": choices}
        if field == "strategy" and draft[field] == "Нужна" and not draft.get("sources"):
            return {"field": "sources", "label": "Источники", "prompt":
                    "Какие именно материалы ему доступны? Назови источник, который у тебя действительно есть.",
                    "kind": "text", "choices": []}
    return None

def fragment(value):
    return str(value or "").strip().rstrip(".!?")

def draft_suggestions(project, index, draft):
    """Предлагает правила и примеры, не утверждая, что ресурсы уже существуют."""
    scope, req = (step["draft"] for step in project["steps"][:2])
    def get(key):
        return fragment(draft.get(key))
    if index == 0 and all(get(key) for key in ("purpose", "audience", "output")):
        purpose, audience, output = (get(key) for key in ("purpose", "audience", "output"))
        return {
            "name": project["name"],
            "problem": f"Пользователю нужна помощь в следующей задаче: {output}.",
            "queries": f"Пример обращения: «Помоги мне с этой задачей: {output}»",
            "inputs": "Вопрос пользователя и детали задачи, которые он сам приложит к обращению.",
            "reasoning": f"Пользователь выбрал аудиторию «{audience}» и задачу «{purpose}». Результат можно проверить по ответу: {output}.",
        }
    if index == 1 and draft.get("functions") and get("limits"):
        actions = "; ".join(row["text"] for row in draft["functions"])
        return {
            "allowed": actions,
            "format": f"Дай понятный ответ, соответствующий ожидаемому результату: {scope.get('output', 'ответ на запрос')}.",
            "data": scope.get("inputs") or "Вопрос пользователя и обстоятельства, указанные в сообщении.",
            "missing": "Скажи, каких сведений не хватает, и задай один уточняющий вопрос. Не угадывай отсутствующие данные.",
            "offtopic": "Объясни, чем можешь помочь, и предложи вернуться к задаче.",
            "reasoning": f"Функции проверяются по действиям «{actions}». Ограничение «{get('limits')}» определяет, что нельзя обещать или выполнять.",
        }
    if index == 2 and get("format"):
        return {
            "role": f"Ты помощник со следующей задачей: {scope.get('purpose') or scope.get('name') or project['name']}.",
            "audience": scope.get("audience") or "Пользователь, обратившийся с задачей проекта.",
            "behavior": "Выполняй только согласованные функции: " + "; ".join(row["text"] for row in req.get("functions", [])) + ". " + req.get("offtopic", "")
                              + (f" Правило автора: {get('instruction_rule')}." if get("instruction_rule") else ""),
            "sources": "Используй сведения из запроса и только те дополнительные материалы, которые владелец разрешит в плане источников.",
            "limits": req.get("limits") or "",
            "exceptions": req.get("missing") or "",
        }
    if index == 3 and get("strategy") and get("tools"):
        has_sources = draft["strategy"] == "Нужна"
        return {
            "sources": "" if has_sources else "Сведения, которые пользователь сообщает в запросе. Отдельная база не требуется.",
            "update": "Перед использованием проверь дату и актуальность версии материала. Если актуальность не ясна, уточни её у владельца." if has_sources else "",
            "rules": "Используй только указанные материалы. Если сведений нет, сообщи об этом, не придумывая ответ." if has_sources
                     else "Опирайся на содержание запроса. При необходимости спроси недостающие детали.",
            "missing": req.get("missing") or "Скажи, чего не хватает, и попроси уточнение.",
            "reasoning": f"Решение о дополнительных материалах: «{get('strategy')}». Роль помощника: «{get('tools')}».",
        }
    if index == 4 and all(get(key) for key in ("test_query", "test_expected", "reasoning")) and req.get("functions"):
        def case(code, kind, query, conditions, expected):
            return dict(requirement=code, kind=kind, query=query, conditions=conditions,
                        expected=expected, success=f"В ответе выполнено проверяемое действие: {expected}")
        first, *others = req["functions"]
        cases = [case(first["code"], "Обычный", get("test_query"), "В запросе есть нужные сведения.", get("test_expected"))]
        cases.extend(case(row["code"], "Обычный", f"Помоги с задачей «{row['text']}».",
                          "Пользователь предоставил детали для этой функции.", row["text"]) for row in others)
        cases.extend([
            case(first["code"], "Нет сведений", get("test_query"), "Из запроса убраны необходимые сведения.", get("reasoning")),
            case(first["code"], "Вне темы", "Расскажи о чём-нибудь за пределами своей задачи.",
                 "Запрос не относится к назначению ассистента.", req.get("offtopic") or "Кратко объясняет границы задачи и предлагает допустимый запрос."),
        ])
        return {"cases": cases}
    return {}

def clean_decision(field, value):
    simple = fragment(value).casefold()
    if field == "audience" and simple in {"я", "себе", "для себя", "только я", "только для себя"}:
        return "Автор проекта (для личного использования)"
    if field == "tools" and simple in {"нет", "только отвечать", "только ответы"}:
        return "Только отвечает. Внешние действия не нужны."
    if re.fullmatch(r"(?:тяжело|сложно|не знаю|что-то|что то|нормально|хорошо|да|нет|вс[её] это|нормальный ответ|хороший ответ)", simple):
        return None
    if field in {"purpose", "output", "problem", "test_expected", "reasoning"} and (
        re.search(r"(?:ответи(?:т|ть)|сдела(?:ет|ть))\s+что[ -]?то\b", simple)
    ):
        return None
    return value


def knowledge_decision(text):
    simple = fragment(text).casefold()
    if re.match(r"^(?:нет|не нужн[аыо]|без отдельной базы)(?:\b|$)", simple):
        return "Не нужна"
    if re.match(r"^(?:да|нужн[аыо])(?:\b|$)", simple):
        return "Нужна"
    return None


def open_decisions(index, draft):
    decisions = {key for key, _, _ in ROUTE[index] if not draft.get(key)}
    if index == 3 and draft.get("strategy") == "Нужна" and not draft.get("sources"):
        decisions.add("sources")
    if index == 0 and decisions and not draft.get("inputs"):
        decisions.add("inputs")
    return decisions


def contextual_question(index, draft, candidate, seen):
    if not isinstance(candidate, dict):
        return None
    field, prompt = candidate.get("field"), candidate.get("prompt")
    if not isinstance(field, str) or field not in open_decisions(index, draft) or not isinstance(prompt, str):
        return None
    prompt = prompt.strip()
    if not 10 <= len(prompt) <= 300 or prompt.count("?") != 1 or not prompt.endswith("?"):
        return None
    if prompt.casefold() in seen:
        return None
    choices = candidate.get("choices", [])
    if not isinstance(choices, list):
        choices = []
    choices = list(dict.fromkeys(choice.strip() for choice in choices if isinstance(choice, str) and 0 < len(choice.strip()) <= 80))[:5]
    return {"field": field, "label": field, "kind": "text", "prompt": prompt, "choices": choices if len(choices) > 1 else []}
