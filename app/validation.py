"""Независимые от модели проверки структуры проектных материалов."""

import re

from app.learning.course import STAGES, TEST_KINDS

CODE = re.compile(r"[A-Za-zА-Яа-я][A-Za-zА-Яа-я0-9_-]{0,15}\Z")

def issue(field, message):
    return {"field": field, "message": message}

def text_field(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 4000

def formal(index, data, project):
    if not isinstance(data, dict):
        return [issue("draft", "Приложение ожидает заполненные поля этапа.")]
    errors = []
    for key, label, *options in STAGES[index]["fields"]:
        value = data.get(key)
        if options and isinstance(options[0][0], tuple):
            if not isinstance(value, list) or not 1 <= len(value) <= 25:
                errors.append(issue(key, f"Добавьте от 1 до 25 записей в поле «{label}»."))
                continue
            for number, row in enumerate(value, 1):
                for part, part_label in options[0]:
                    if not isinstance(row, dict) or not text_field(row.get(part)):
                        errors.append(issue(key, f"Строка {number}. Заполните поле «{part_label}»."))
        elif options and value not in options[0]:
            errors.append(issue(key, f"Выберите значение поля «{label}»."))
        elif index == 3 and key == "update" and data.get("strategy") == "Не нужна":
            if value not in ("", None) and not text_field(value):
                errors.append(issue(key, f"Проверьте поле «{label}»."))
        elif not text_field(value):
            errors.append(issue(key, f"Заполните поле «{label}» (до 4000 символов)."))
    if not text_field(data.get("reasoning")):
        errors.append(issue("reasoning", "Ответьте на вопрос об обосновании решения."))
    if errors:
        return errors
    if index == 1:
        codes = [row["code"].strip() for row in data["functions"]]
        if len(set(codes)) != len(codes) or any(not CODE.fullmatch(code) for code in codes):
            errors.append(issue("functions", "У функций должны быть уникальные коды до 16 символов, начиная с буквы."))
    if index == 4:
        required = {row["code"].strip() for row in project["steps"][1]["draft"]["functions"]}
        actual = {row["requirement"].strip() for row in data["cases"]}
        if actual - required:
            errors.append(issue("cases", "Неизвестные коды требований: " + ", ".join(sorted(actual - required))))
        if required - actual:
            errors.append(issue("cases", "Нет тестов для требований: " + ", ".join(sorted(required - actual))))
        kinds = {row["kind"] for row in data["cases"]}
        if not kinds.issubset(TEST_KINDS):
            errors.append(issue("cases", "Выберите тип каждого сценария из списка."))
        if "Обычный" not in kinds or not kinds.intersection(("Нет сведений", "Неполный")) or not kinds.intersection(("Вне темы", "Нарушение инструкции")):
            errors.append(issue("cases", "Добавьте обычный запрос, случай нехватки данных и проверку границ применения."))
    return errors

def review_result(status, explanation, *, checked=(), passed=(), remarks=(), next_action=""):
    return {"status": status, "explanation": explanation, "checked": list(checked),
            "passed": list(passed), "remarks": list(remarks), "next_action": next_action}
