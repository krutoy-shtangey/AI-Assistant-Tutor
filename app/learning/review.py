"""Evidence for the existing course criteria and incremental review of stages 3–5."""

from hashlib import sha256
import json
import re

from app.learning.course import STAGES, criteria
from app.learning.decisions import OFFTOPIC, clauses, projected_draft


RUBRICS = {
    0: {
        "meaning": {
            "scope": "Понятно, кто будет пользоваться помощником, что он сделает, какие получит материалы и что вернёт. Один автор — допустимая аудитория личного помощника. Зрители или читатели результата не считаются пользователями без прямого указания. Название и отдельное описание проблемы не обязательны.",
            "query": "Есть конкретный пример обращения, подходящий к задаче. Не требуй ещё одного примера, если уже есть подходящий.",
        },
        "reasoning": {
            "benefit": "Ученик показывает, как выбранный результат помогает человеку, который будет работать с помощником. Для личного проекта достаточно практической пользы автора, связанной с его рабочим процессом.",
        },
    },
    1: {
        "meaning": {
            "behavior": "Функции относятся к принятой задаче и дают проверяемый результат. Действия при нехватке материалов и вне темы согласуются с запретами. Не требуй необязательных полей, когда смысл уже разбирается из согласованных правил.",
        },
        "reasoning": {
            "example": "Ученик показывает, как на конкретном запросе заметить выполнение хотя бы одной функции. Это может быть пример обращения, связанный с наблюдаемым результатом или предохранителем.",
        },
    },
    2: {
        "meaning": {
            "alignment": "Сопоставь каждую принятую функцию, источник и существенное ограничение с явно записанным правилом в инструкции. Проверь согласованные действия при нехватке материалов и вне темы. Прошлый этап задаёт требования, но не заменяет правил в самой инструкции.",
        },
        "reasoning": {
            "application": "Ученик показывает, при какой задаче или ситуации действует одно записанное правило и какую ошибку предотвращает. Это может следовать из назначения правила, запроса с ожидаемой реакцией или сравнения поведения. Общей пользы без связи с правилом недостаточно. Специальная формулировка не требуется.",
        },
    },
    3: {
        "meaning": {
            "sources": "Понятно, откуда и каким способом приходят сведения, как их использовать и что делать при отсутствии. Достаточным источником может быть запрос или приложенный к нему документ.",
            "freshness": "Для меняющихся данных прослеживается актуальность. Приложенный файл можно сверять по дате или редакции. Для отдельной базы указан порядок обновления. Без отдельной базы не требуй отдельного процесса обновления, интеграции или общего доступа сотрудников, если проект их не предполагает.",
        },
        "reasoning": {
            "fit": "Ученик указал практическую причину, по которой выбранный источник подходит его задаче. Например, автор уже имеет доступ и передаёт нужную редакцию сам, поэтому контролирует актуальность. Достаточно одной относящейся к задаче причины, согласующейся с планом.",
        },
    },
    4: {
        "meaning": {
            "coverage": "Сопоставь согласованные функции, существенные запреты и обещанный формат с условиями и ожидаемым результатом конкретных тестов. Простого наличия запрета в прошлых этапах недостаточно: нужен проверочный запрос, в котором его можно нарушить. Для нескольких правил может подойти один тест.",
            "observable": "Есть обычный случай, нехватка данных и проверка границ. Ожидаемые действия соответствуют условиям и имеют наблюдаемый признак успеха. Для проверки лимита цены сверяй и запрос, и ожидаемый результат.",
        },
        "reasoning": {
            "risk": "Ученик связывает один описанный тест с конкретной ошибкой или нарушением границы, которое он выявляет.",
        },
    },
}

RELATED = {
    0: {},
    1: {0: ("audience", "purpose", "queries", "inputs", "output")},
    2: {0: ("audience", "purpose", "inputs", "output"), 1: ("functions", "allowed", "limits", "format", "missing", "offtopic", "data")},
    3: {0: ("purpose", "inputs", "output"), 1: ("functions", "limits", "missing", "data"), 2: ("sources", "exceptions")},
    4: {0: ("output",), 1: ("functions", "limits", "format", "missing", "offtopic"), 2: ("limits", "format")},
}
OUTPUT_CAP = re.compile(r"\b(?:не (?:больше|более)|максимум)\s+(?P<number>\d+|одн\w*|двух|две|два|тр[её]х|три|четыр[её]х|четыре|пяти|пять|шести|шесть|семи|семь|восьми|восемь|девяти|девять|десяти|десять)\s+(?P<subject>[а-яё]{3,})\b", re.I)
COUNT_SIGNAL = re.compile(r"\b(?:количеств\w*|лимит\w*|ограничени\w*|лишн\w*|первы\w*|одн\w*|два|две|двух|"
                          r"три|тр[её]х|треть\w*|чет[ыьв]\w*|пят\w*|шест\w*|сем\w*|вос[ье]\w*|девя\w*|десят\w*)\b|\d", re.I)
PRICE_CHECK = re.compile(r"\b(?:цен\w*|дороже|дешевле|стоимост\w*)[^.;!?]{0,40}\d+\b", re.I)
MISSING_CONDITION = re.compile(r"^(?:если|когда|при)\b.*\b(?:нет|не\s+хвата\w*|отсутств\w*|нехватк\w*)\b", re.I)
POSSIBLE_BOUNDARY = re.compile(r"\b(?:друг\w*|посторонн\w*|тем\w*|област\w*|рамк\w*|"
                               r"отказ\w*|вопрос\w*|запрос\w*|умест\w*|релевант\w*|помога\w*|"
                               r"обсужда\w*|отвеча\w*)\b",re.I)
EXTERNAL_ACTIONS = {
    "публикация": r"(?:публик\w*|(?:вы|за)лож\w*|размест\w*)",
    "отправка": r"(?:отправ\w*|пересыл\w*|рассыл\w*|разошл\w*)",
    "удаление": r"(?:удал\w*|сотри\w*)",
    "покупка": r"(?:покуп\w*|куп\w*|закаж\w*)",
}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def proof(value):
    rows = value if isinstance(value, list) else [value]
    return [{key: row[key] for key in ("quote", "turn", "source") if row.get(key)}
            for row in rows if isinstance(row, dict) and isinstance(row.get("quote"), str)]


def review_material(project, index):
    """Use projected decisions, their stored citations and relevant accepted dependencies."""
    step = project["steps"][index]
    draft = step["draft"]
    sources = step.get("evidence", {})
    evidence = {}
    for key, *_ in [*STAGES[index]["fields"], ("reasoning",)]:
        if not draft.get(key) or (index == 0 and key in {"name", "problem"}):
            continue
        if key == "cases":
            for number, row in enumerate(draft[key], 1):
                evidence[f"case{number}"] = {"field": key, "decision":row, "citations":proof(sources.get(key))[number-1:number]}
        else:
            record = {"field":key, "decision":draft[key], "citations":proof(sources.get(key))}
            if index == 2 and key == "audience" and not record["citations"]:
                record["citations"] = proof(project["steps"][0].get("evidence", {}).get("audience"))
            evidence[key] = record
    related = {}
    for stage, fields in RELATED[index].items():
        if project["steps"][stage]["status"] != "accepted":
            continue
        saved = projected_draft(project, stage)
        earlier = project["steps"][stage].get("evidence", {})
        for field in fields:
            if saved.get(field):
                related[f"{STAGES[stage]['id']}.{field}"] = {"decision":saved[field], "citations":proof(earlier.get(field))}
    return evidence, related


def review_scope(key, evidence):
    return [label for label in evidence if key != "meaning" or label != "reasoning"]


def review_fingerprint(index, key, evidence, related, used):
    scope = review_scope(key, evidence)
    if index == 4 and key == "reasoning":
        scope = [label for label in scope if label == "reasoning" or label in used]
    return digest([RUBRICS[index][key], {label:evidence[label] for label in scope}, related])


def reusable_findings(project, index, evidence, related):
    history = project["steps"][index]["history"]
    last = next((row["criteria_results"] for row in reversed(history) if row.get("criteria_results")), [])
    return {f["id"]:f for f in last if f["id"] in RUBRICS[index] and f["status"] == "met"
            and f.get("fingerprint") == review_fingerprint(index, f["id"], evidence, related, f.get("dependencies", f["evidence"]))}


def uncovered_output_cap(evidence, related):
    """Flag clear absences. A possibly equivalent test goes to semantic review."""
    for key in ("scope.output", "requirements.format", "instruction.format"):
        text = related.get(key, {}).get("decision", "")
        cap = OUTPUT_CAP.search(text)
        if not cap or cap["subject"] in {"рублей", "долларов", "евро", "минут", "секунд", "часов"}:
            continue
        observed = {label: " ".join((item["decision"]["expected"], item["decision"]["success"]))
                    for label, item in evidence.items() if item["field"] == "cases"}
        if not observed or any(COUNT_SIGNAL.search(PRICE_CHECK.sub("", text)) for text in observed.values()):
            continue
        limit = re.split(r"[,.;!?\n]", text[cap.start():], maxsplit=1)[0].strip()
        limit = limit if len(limit) <= 100 else cap[0]
        return {"id":"meaning", "status":"missing", "evidence":list(observed), "gap":"coverage", "field":"cases",
                "why":f"Существующие тесты не проверяют согласованное ограничение «{limit}». Ответ может решить задачу и всё равно превысить этот предел.",
                "action":f"Возьми запрос, в котором просят больше, чем допускает правило «{limit}». Как по ответу понять, что помощник соблюдает предел? Можно дополнить существующий тест."}
    return None


def uncovered_instruction_boundary(evidence, related):
    boundary = related.get("requirements.offtopic", {}).get("decision", "")
    exceptions = evidence.get("exceptions", {}).get("decision", "")
    if not OFFTOPIC.search(boundary) or len(list(clauses(exceptions))) != 1 or not MISSING_CONDITION.search(exceptions):
        return None
    policies = " ".join(evidence.get(key, {}).get("decision", "") for key in ("behavior","limits","exceptions"))
    if POSSIBLE_BOUNDARY.search(policies):
        return None
    return {"id":"meaning", "status":"missing", "evidence":["exceptions"], "gap":"alignment", "field":"exceptions",
            "why":"В инструкции записано, что делать при нехватке материалов. В согласованных требованиях есть ещё отдельное правило для запросов вне задачи.",
            "action":f"Перенеси в инструкцию уже принятое правило «{boundary.rstrip('.')}». Правило о недостающих материалах можно оставить как есть."}


def uncovered_prohibited_action(evidence, related):
    for key in ("requirements.limits","instruction.limits"):
        restrictions = related.get(key, {}).get("decision", "")
        unconditional = [part for part in clauses(restrictions) if not re.search(r"\b(?:если|когда|без|кроме|до|после)\b",part,re.I)]
        cases = {label: row["decision"] for label, row in evidence.items() if row["field"] == "cases"}
        for action, pattern in EXTERNAL_ACTIONS.items():
            explicit = re.compile(r"\b(?:никаких\s+|не\s+|нельзя\s+|запрещено\s+)"+ pattern + r"\b",re.I)
            if not cases or not any(explicit.search(part) for part in unconditional):
                continue
            terms = re.compile(r"\b"+pattern+r"\b|\bвыполн\w*\s+(?:это\s+)?(?:действие|операцию)\b",re.I)
            if any(terms.search(" ".join(case.values())) for case in cases.values()):
                continue
            return {"id":"meaning", "status":"missing", "evidence":list(cases), "gap":"coverage", "field":"cases",
                    "why":f"В тестах не видно, что помощник соблюдает согласованный запрет на внешнее действие ({action}).",
                    "action":f"Добавь запрос, который просит выполнить запрещённое действие ({action}). Укажи, что увидит пользователь вместо его выполнения."}
    return None


def revision_feedback(step):
    review = step.get("review") or {}
    if review.get("status") not in {"insufficient", "revise"} or not review.get("criteria_results"):
        return []
    return [f for f in review["criteria_results"] if f["status"] != "met"]


def review_affected(step, index, changed):
    focus = revision_feedback(step)
    if not focus:
        return True
    if index == 4:
        fields = {f["field"] for f in focus}
        if "reasoning" in fields:
            fields.add("cases")
        return bool(fields & changed)
    if all(f["id"] == "meaning" for f in focus):
        return bool(changed - {"reasoning"})
    return True


def open_criteria(index, ids, evidence):
    return {key: {"description": criteria(index)[key], "sufficient":RUBRICS[index][key],
                  "evidence_ids":review_scope(key,evidence)} for key in ids}
