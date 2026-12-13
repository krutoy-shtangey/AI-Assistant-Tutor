"""Независимые от модели проверки структуры проектных материалов."""

import re

from app.learning.course import STAGES, TEST_KINDS

CODE = re.compile(r"[A-Za-zА-Яа-я][A-Za-zА-Яа-я0-9_-]{0,15}\Z")

def incomplete_requirement(field, draft):
    value = draft.get(field, "").strip(" .!?").casefold()
    if field == "limits":
        missing = draft.get("missing", "").strip(" .!?").casefold()
        return value == missing and bool(re.match(r"^(?:спрос|уточн|попрос)",value))
    if field == "offtopic":
        return bool(re.fullmatch(r"(?:запросы|вопросы)(?:\s+(?:которые|относящ\w+))?\s+"
                                 r"(?:совсем\s+)?(?:не по теме|вне темы|вне задачи)(?:\s+совсем)?",
                                 value.replace(",", "")))
    return False

def issue(field, message):
    return {"field": field, "message": message}

def text_field(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 4000

def has_content(value):
    return text_field(value) and any(char.isalnum() for char in value)

def formal(index, data, project):
    if not isinstance(data, dict):
        return [issue("draft", "Приложение ожидает заполненные поля этапа.")]
    errors = []
    if project.get("discussion"):
        for key in project["steps"][index].get("decision_conflicts", []):
            errors.append(issue(key, "Сначала уточните, какое из противоречивых правил действует."))
        for step in project["steps"]:
            for change in (step.get("proposal") or {}).get("changes", []):
                if change["stage"] == index:
                    errors.append(issue(change["field"], "Сначала согласуйте или отклоните предлагаемую правку."))
    for key, label, *options in STAGES[index]["fields"]:
        value = data.get(key)
        if project.get("discussion") and not value and (
            (index == 0 and key in {"name", "problem"})
            or (index == 1 and key in {"allowed", "format", "data"})
        ):
            continue
        if options and isinstance(options[0][0], tuple):
            if not isinstance(value, list) or not 1 <= len(value) <= 25:
                errors.append(issue(key, f"Добавьте от 1 до 25 записей в поле «{label}»."))
                continue
            for number, row in enumerate(value, 1):
                for part, part_label in options[0]:
                    if not isinstance(row, dict) or not has_content(row.get(part)):
                        errors.append(issue(key, f"Строка {number}. Заполните поле «{part_label}»."))
        elif options and value not in options[0]:
            errors.append(issue(key, f"Выберите значение поля «{label}»."))
        elif index == 3 and key == "update" and data.get("strategy") == "Не нужна":
            if value not in ("", None) and not has_content(value):
                errors.append(issue(key, f"Проверьте поле «{label}»."))
        elif not has_content(value):
            errors.append(issue(key, f"Заполните поле «{label}» (до 4000 символов)."))
    if not has_content(data.get("reasoning")):
        errors.append(issue("reasoning", "Ответьте на вопрос об обосновании решения."))
    if any(note["field"]!="reasoning" for note in errors):
        return errors
    if index == 1:
        codes = [row["code"].strip() for row in data["functions"]]
        if len(set(codes)) != len(codes) or any(not CODE.fullmatch(code) for code in codes):
            errors.append(issue("functions", "У функций должны быть уникальные коды до 16 символов, начиная с буквы."))
    if index == 4:
        required = {row["code"].strip() for row in project["steps"][1]["draft"].get("functions",[])}
        actual = {row["requirement"].strip() for row in data["cases"]}
        if actual - required:
            errors.append(issue("cases", "Неизвестные коды требований: " + ", ".join(sorted(actual - required))))
        if required - actual and not project.get("trace_version"):
            errors.append(issue("cases", "Нет тестов для требований: " + ", ".join(sorted(required - actual))))
        kinds = {row["kind"] for row in data["cases"]}
        if not kinds.issubset(TEST_KINDS):
            errors.append(issue("cases", "Выберите тип каждого сценария из списка."))
        if "Обычный" not in kinds or not kinds.intersection(("Нет сведений", "Неполный")) or not kinds.intersection(("Вне темы", "Нарушение инструкции")):
            errors.append(issue("cases", "Добавьте обычный запрос, случай нехватки данных и проверку границ применения."))
    return errors

def unambiguous_content_issues(index, draft):
    """Reject narrow, directly observable defects before asking the reviewer."""
    def normalized(value):
        return " ".join(value.casefold().strip().rstrip(".!?").split())

    errors = []
    if index == 0:
        if normalized(draft["audience"]) in {"все", "любой", "все пользователи", "кто угодно"}:
            errors.append(issue("audience", "Укажите, кто будет обращаться к ассистенту с этой задачей."))
        if normalized(draft["reasoning"]) in {"просто так", "не знаю", "потому что"}:
            errors.append(issue("reasoning", "Объясните, как выбранная аудитория и формат ответа связаны с задачей."))
    if index == 1:
        if draft.get("allowed") and normalized(draft["allowed"]) == normalized(draft["limits"]):
            errors.append(issue("limits", "Одно и то же действие разрешено и запрещено. Уточните условия или оставьте одно решение."))
        if incomplete_requirement("limits",draft):
            errors.append(issue("limits", "Действие при нехватке материалов уже известно. Чего помощник не должен делать?"))
        if incomplete_requirement("offtopic",draft):
            errors.append(issue("offtopic", "Граница темы понятна. Что помощник скажет на вопрос вне темы?"))
        for row in draft["functions"]:
            if normalized(row["text"]) in {"отвечать на любые вопросы", "отвечать на все вопросы", "помогать всем"}:
                errors.append(issue("functions", f"Уточните, какой наблюдаемый результат должна давать функция {row['code']}."))
    if index == 4:
        for number, row in enumerate(draft["cases"], 1):
            if normalized(row["success"]) in {"ответ хороший", "хороший ответ", "всё правильно", "нормальный ответ"}:
                errors.append(issue("cases", f"Тест {number}. Укажите, какие данные или действия можно проверить в ответе."))
    return errors


def review_result(status, explanation, *, checked=(), passed=(), remarks=(), next_action=""):
    return {"status": status, "explanation": explanation, "checked": list(checked),
            "passed": list(passed), "remarks": list(remarks), "next_action": next_action}
