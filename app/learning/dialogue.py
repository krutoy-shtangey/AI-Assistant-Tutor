"""План диалога и проверка данных, извлечённых из реплики ученика."""

import re
from uuid import uuid4

from app.learning.guidance import fields, next_question
from app.learning.adaptive import adaptive_question, clean_decision, contextual_question, knowledge_decision
from app.learning.knowledge import for_stage
from app.validation import text_field

KINDS = (
    "answer", "incomplete", "nonsense", "question", "explain", "example", "hint",
    "correction", "off_topic", "conflict", "uncertain",
)
WRITING_KINDS = {"answer", "correction", "conflict", "uncertain"}
REPLACE_KINDS = {"correction", "conflict", "uncertain"}
SOURCES = re.compile(r"\[\[([a-z0-9-]+)\]\]")

def meaningless(text):
    """Отсекает шум до обращения к модели. Связность проверяет сама модель."""
    phrase = text.casefold().strip()
    if not re.search(r"[^\W\d_]", phrase):
        return True
    word = phrase.rstrip(".!?")
    if not word.isalpha():
        return False
    keyboard_runs = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю")
    return (
        bool(re.fullmatch(r"(.)\1{2,}|(.{2,3})\2{2,}", word))
        or (len(word) >= 4 and any(word in row or word in row[::-1] for row in keyboard_runs))
        or (len(word) >= 7 and not re.search(r"[aeiouyаеёиоуыэюя]", word))
        or (word.startswith("вщ") and "шп" in word[2:])
    )

def clarification(question):
    if question and question["field"] == "inputs":
        return ("Не совсем понял ответ. Какие сведения будет получать твой ассистент перед тем, как ответить или выполнить действие?")
    return "Не совсем понял ответ. Попробуй сформулировать его своими словами."

def learning_hint(project, index, question, kind):
    help_kinds = {"question", "explain", "example", "hint"}
    if index == 3 and kind in help_kinds:
        scope = project["steps"][0]["draft"]
        inputs = scope.get("inputs", "").strip()
        context = f"Входные данные твоего проекта сейчас описаны так: «{inputs}». " if inputs else ""
        if project["level"] == "Продвинутый" and kind != "explain":
            return context + ("Укажи источник, кто подтверждает актуальность и что делать, если данные не подтверждены. "
                              "Если нужен внешний поиск, опиши, как его предстоит подключить.")
        return context + ("Например, для постоянно меняющихся сведений подходит утверждённый источник с датой и ответственным. "
                          "Если подтверждённых данных нет, ассистент сообщает об этом и предлагает уточнить запрос. "
                          "Если сведений из запроса хватает, отдельная база может не понадобиться. "
                          "Для обращения к внешнему сервису заранее нужен подключённый инструмент.")
    if kind == "hint" and question and question["field"] == "audience":
        return ("Представь одну ситуацию, в которой ассистент пригодится. Кто будет пользоваться им в этот момент: "
                "ты, знакомая тебе группа или люди с определённой задачей? Выбор остаётся за тобой.")
    return None

def source_links(ids, materials):
    return [{"title": material["title"], "url": material["url"]} for material in materials if material["id"] in ids]

def _reading_value(value, options, text):
    if not text_field(value):
        return None
    value = value.strip()
    if value.casefold() not in text.casefold() or meaningless(value):
        return None
    if options:
        return next((option for option in options if value.casefold() == option.casefold()), None)
    return value

def _append_conflict_value(value, old, text):
    """Keep the saved prefix and validate the user's proposed addition separately."""
    if not isinstance(value, str) or not isinstance(old, str) or not old:
        return None
    prefix = old.rstrip(".!?; ")
    if not value.casefold().startswith(prefix.casefold()):
        return None
    remainder = value[len(prefix):]
    if not remainder or remainder[0] not in ".;\n":
        return None
    addition = _reading_value(remainder.lstrip(".; \n"), None, text)
    if addition:
        combined = old.rstrip(".; ") + "; " + addition
        return combined if text_field(combined) else None
    return None

def _reading_rows(value, columns, text, previous):
    if not isinstance(value, list) or not 1 <= len(value) <= 25:
        return None
    rows = list(previous or [])
    for row in value:
        if not isinstance(row, dict):
            return None
        normalized = {key: _reading_value(row.get(key), None, text) for key, _ in columns}
        if None in normalized.values():
            return None
        identity = ("code",) if "code" in normalized else ("requirement", "kind", "query")
        if not all(key in normalized for key in identity):
            return None
        match = next((index for index, old in enumerate(rows)
                      if all(old.get(key) == normalized[key] for key in identity)), None)
        if match is None:
            rows.append(normalized)
        else:
            rows[match] = normalized
    return rows if len(rows) <= 25 else None

def plan_turn(project, index, text, analysis):
    """Извлекаемые значения должны буквально присутствовать в текущей реплике."""
    kind = analysis["kind"]
    patches = {}
    seen = set()
    draft = project["steps"][index]["draft"]
    history = [entry for entry in project["messages"] if entry.get("stage") == index]
    evidence = [text, *(entry["text"] for entry in reversed(history[-16:])
                        if entry["role"] == "user" and entry.get("decision_evidence", True))]
    for change in analysis["changes"] if kind in WRITING_KINDS else ():
        if not isinstance(change, dict):
            continue
        target, field = change.get("stage"), change.get("field")
        if (type(target) is not int or not 0 <= target <= index or
                (target != index and kind not in REPLACE_KINDS) or not isinstance(field, str) or
                field not in fields(target) or (target, field) in seen):
            continue
        draft = project["steps"][target]["draft"]
        old = draft.get(field)
        _label, *options = fields(target)[field]
        variants = options[0] if options else []
        value = change.get("value")
        if project.get("adaptive") and target == 1 and field == "functions" and isinstance(value, list):
            entries = [_reading_value(item.get("text") if isinstance(item, dict) else item, None, text) for item in value[:12]]
            rows = list(old or [])
            numbers = {row["code"] for row in rows}
            for item in dict.fromkeys(entries):
                if len(rows) >= 23:
                    break
                if not item or not clean_decision("functions", item) or any(row["text"] == item for row in rows):
                    continue
                number = next(number for number in range(1, 26) if f"R{number}" not in numbers)
                numbers.add(f"R{number}")
                rows.append({"code": f"R{number}", "text": item})
                if len(rows) >= 23:
                    break
            value = rows or None
        elif variants and isinstance(variants[0], tuple):
            value = _reading_rows(value, variants, text, old)
        elif project.get("adaptive") and target == 3 and field == "strategy":
            value = knowledge_decision(text) or _reading_value(value, variants, text)
        elif (project.get("adaptive") and target == index == 0 and field == "inputs"
              and re.fullmatch(r"вс[её](?: вместе| варианты)?[.!]?", text.strip(), re.I)):
            question = next_question(project, index)
            choices = question.get("choices", []) if question and question["field"] == "inputs" else []
            value = ", ".join(choices) if len(choices) >= 2 else None
        else:
            excerpts = evidence if project.get("adaptive") and not old and target == index else [text]
            if project.get("adaptive") and field == "inputs" and isinstance(value, list) and 1 <= len(value) <= 12:
                # Some models return a list of input types. Each item still needs exact user evidence.
                parts = [next((match for excerpt in excerpts if (match := _reading_value(item, None, excerpt))), None)
                         for item in value]
                value = ", ".join(dict.fromkeys(parts)) if all(parts) else None
                if not text_field(value):
                    value = None
            else:
                candidate = value
                value = next((match for excerpt in excerpts if (match := _reading_value(candidate, variants, excerpt))), None)
                if value is None and kind == "conflict" and not variants:
                    value = _append_conflict_value(candidate, old, text)
        if project.get("adaptive") and isinstance(value, str):
            value = clean_decision(field, value)
        if value is not None and value != old:
            seen.add((target, field))
            patches.setdefault(target, {})[field] = value

    # Keep explicit declarations from a multi-part opening when the model
    # paraphrases them instead of returning an exact quote.
    if project.get("adaptive") and index == 0 and kind == "answer":
        opening = project["steps"][0]["draft"]
        sentences = re.split(r"(?<=[.!?;])\s+|\n+", text.strip())
        first = sentences[0]
        if len(sentences) > 1 and re.match(r"^(?:(?:я )?хочу|хотел[аи]? бы)\s+\S", first, re.I) and not first.endswith("?"):
            known = patches.setdefault(0, {})
            markers = {
                "inputs": r"(?:вход(?:ные данные)?\s*:|(?:он|помощник|ассистент)\s+(?:получает|читает)\s+)",
                "output": r"(?:результат|выход|ожидаемый результат)\s*:",
            }
            for field, marker in markers.items():
                if not opening.get(field) and field not in known:
                    for sentence in sentences[1:]:
                        match = re.fullmatch(marker + r"\s*(.+)", sentence, re.I)
                        if match and not sentence.endswith("?"):
                            value = clean_decision(field, match[1].strip())
                            if text_field(value) and not meaningless(value):
                                known[field] = value
                                break
            if not opening.get("purpose") and "purpose" not in known and {"inputs","output"} <= known.keys() and text_field(first):
                known["purpose"] = first
            if not known:
                patches.pop(0)

    proposal = None
    already_answered = False
    if patches:
        draft = project["steps"][index]["draft"]
        changes = patches.get(index, {})
        replacing = any(
            bool(draft.get(key)) and (not isinstance(value, list) or draft[key] != value[:len(draft[key])])
            for key, value in changes.items()
        )
        needs_confirmation = (
            kind in {"conflict", "uncertain"} or replacing or any(target != index for target in patches)
            or project["steps"][index]["status"] == "accepted"
        )
        if needs_confirmation:
            changes = []
            for target, updated in patches.items():
                for key, value in updated.items():
                    changes.append({"stage": target, "field": key, "value": value})
            proposal = {"id": uuid4().hex, "changes": changes, "kind": kind}
            patches = {}
        else:
            already_answered = True

    if project.get("adaptive") and kind == "answer" and not patches and not proposal:
        kind = "incomplete"
    prospective = {**project["steps"][index]["draft"], **patches.get(index, {})}
    proposed_question = None
    if project.get("adaptive"):
        previous_prompts = {item["prompt"].casefold() for item in history if item.get("prompt")}
        if not proposal and kind in WRITING_KINDS:
            proposed_question = contextual_question(index, prospective, analysis.get("next_question"), previous_prompts)
        question = proposed_question or adaptive_question(project, index, prospective)
    else:
        question = next_question(project, index, prospective)
    materials = for_stage(index, text) if kind in {"question", "explain", "example", "hint"} else []
    return {"kind": kind, "patches": patches, "proposal": proposal, "next_question": question,
            "materials": materials, "progress": already_answered, "contextual": proposed_question}
