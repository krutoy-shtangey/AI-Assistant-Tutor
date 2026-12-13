"""Combine user-authored parts of the requirements exercise into one example."""

import re

from app.learning.decisions import clauses, key, projected_draft

CRITERION = "behavior_check"
QUERY = re.compile(r'^\s*(?:(?:мой\s+|проверочный\s+)?запрос\b\s*(?:был\s+бы\s*[:—-]?|[:—-]|(?=[«"]))|'
                   r'(?:я\s+)?(?:спрошу|напишу|попрошу)\s*[:—-])\s*(.+)', re.I)
COMMAND = re.compile(r"^(?:придумай|составь|подготовь|напиши|покажи|найди|сравни|объясни|посчитай|"
                     r"выбери|подбери|проверь|проанализируй|предложи|сделай|разбери|собери|подскажи|расскажи)\b", re.I)
OUTCOME = re.compile(r"^\s*(хорош(?:ий|им)|удачн(?:ый|ым)|ожидаемый|правильный|плох(?:ой|им)|неудачн(?:ый|ым)|"
                     r"неправильный|успех|ошибка|провал)(?:\s+(?:ответ|результат))?(?:\s+будет)?"
                     r"\s*(?:[:—–-]|если\b)\s*(.+)", re.I)
EXPECTED = re.compile(r"^\s*(?:в ответ (?:жду|хочу|должн\w+ быть)|сработает,? если|пойму,? что .+?,? если)\s+(.+)", re.I)
STOP = {"помощ", "ассис", "это", "ответ", "резул", "делае", "запро", "новог", "новый", "провер", "нужно", "будет", "чтобы"}
HESITATION = re.compile(r"^(?:не знаю|не уверен|наверное|может быть|не помню|пока не|не подходит)\b",re.I)
APPROVE = re.compile(r"(?:да(?:[, ]+добавь)?|добавь(?:\s+(?:это|эту задачу))?|давай добавим)[.!]?",re.I)


def terms(text):
    return {word[:5] for word in key(text).split() if len(word) >= 4 and word[:5] not in STOP}


def parts(message):
    text = message["text"]
    if HESITATION.match(text):
        return
    for part in clauses(text):
        if match := QUERY.match(part):
            yield "query", part, match[1].rstrip(".").strip(" «»\"")
        elif match := OUTCOME.match(part):
            label = "bad" if match[1].lower().startswith(("плох","неудач","неправ","ошиб","провал")) else "expected"
            yield label, part, re.sub(r"^(?:это\s+)?где\s+", "", match[2].strip(), flags=re.I)
        elif match := EXPECTED.match(part):
            yield "expected", part, match[1].strip()
        elif COMMAND.match(part) and "?" not in part:
            yield "query", part, part
        elif ((question := message.get("answer_question") or {}).get("part") in {"expected","alignment"} and "?" not in part
              and len(terms(part)) >= 2 and not COMMAND.match(part)):
            yield "expected", part, part


def classified_parts(raw, text):
    if not isinstance(raw,list):
        return []
    return [dict(part=item["part"],quote=item["quote"]) for item in raw[:3]
            if isinstance(item,dict) and item.get("part") in ("query","expected","bad")
            and isinstance(item.get("quote"),str) and item["quote"] in text and not HESITATION.match(item["quote"])]


def is_supplement(project, text):
    evidence = project["steps"][1].get("evidence",{}).get("reasoning")
    if not isinstance(evidence,list) or not any(item.get("part") == "query" for item in evidence):
        return False
    latest = next((row for row in reversed(project["messages"]) if row["stage"] == 1 and row["role"] == "user"),{})
    return ((latest.get("answer_question") or {}).get("criterion") == CRITERION
            and any(label == "bad" for label,_,_ in parts({"text":text})))


def exercise(project, *, classified=(), turn=None):
    """Group evidence by the course criterion, and keep each fragment's own source turn."""
    step = project["steps"][1]
    draft = projected_draft(project,1)
    supplement = bool(turn and project["messages"]
                      and (project["messages"][-1].get("answer_question") or {}).get("part") == "bad")
    if (step["status"] in {"accepted","stale"} or step.get("proposal") or (draft.get("reasoning") and not supplement)
            or "reasoning" in step.get("cleared_fields", []) or step.get("decision_conflicts")):
        return None
    attempts = [row for row in project["messages"]
                if row["stage"] == 1 and row["role"] == "user" and not row.get("intent") and row.get("turn")
                and (row.get("answer_question") or {}).get("criterion") == CRITERION and not row.get("adopted_example")][-12:]
    supplied = {}
    # A confirmed result is evidence, even when the learner supplies the
    # matching request later. Never attribute the example to the learner.
    accepted = step.get("accepted_example")
    if accepted:
        value = accepted["value"]
        proof = accepted["evidence"]
        if proof.get("turn") and len(terms(value))>=2:
            role = "query" if COMMAND.match(value) or QUERY.match(value) else "expected"
            supplied[role] = {**proof,"value":value}
    for row in attempts:
        extracted = list(parts(row))
        fragments = classified if turn == row["turn"] else row.get("exercise_parts",[])
        for fragment in fragments:
            role, quote = fragment.get("part"), fragment.get("quote")
            if (role, quote) not in {(kind, source) for kind,source,_ in extracted}:
                extracted.append((role,quote,quote))
        for label, quote, value in extracted:
            if len(terms(value)) < (1 if label == "bad" else 2):
                continue
            if label == "query" and supplied.get("query") and not terms(value) & terms(supplied["query"]["value"]):
                supplied = {}
            supplied[label] = {"turn":row["turn"],"source":"history","quote":quote,"value":value}
    if not supplied:
        if len(attempts) >= 2:
            return {"parts":{},"missing":"both","patch":{},"evidence":{}}
        return None
    packet = supplied
    if not {"query","expected"} <= packet.keys():
        return {"parts":packet, "missing":"expected" if "query" in packet else "query", "patch":{}, "evidence":{}}
    query, expected = (packet[name]["value"].rstrip(".!") for name in ("query","expected"))
    query_terms, expected_terms = terms(query), terms(expected)
    # Matching words help assign the function code, but they cannot grade
    # a request/response pair. A request describes a problem, its result
    # usually describes a solution. The semantic review checks their fit.
    ranked = sorted(((len(query_terms & terms(row["text"])),
                      len(expected_terms & terms(row["text"])),row)
                     for row in draft.get("functions", [])), key=lambda r: r[:2], reverse=True)
    function = None
    if ranked:
        query_hits, result_hits, best = ranked[0]
        if query_hits >= 2 and (len(ranked) == 1 or ranked[1][:2] != ranked[0][:2]):
            function = best
        else:
            matches = [row for _,hits,row in ranked if hits >= 2]
            if len(matches) == 1:
                function = matches[0]
    approval = (attempts and (attempts[-1].get("answer_question") or {}).get("part") == "function"
                and APPROVE.fullmatch(attempts[-1]["text"].strip()))
    if not function:
        scope = projected_draft(project,0)
        scope_terms = terms(" ".join(scope.get(field,"") for field in ("queries","purpose","output")))
        shared = terms(query) & terms(expected) & scope_terms
        if not approval and (project["steps"][0]["status"] != "accepted"
                             or len(terms(query) & scope_terms) < 2 or not shared):
            return {"parts":packet,"missing":"function","patch":{},"evidence":{}}
        previous = draft.get("functions", [])
        if len(previous) >= 25 or "functions" in step.get("cleared_fields", []):
            return {"parts":packet,"missing":"function","patch":{},"evidence":{}}
        code = next(f"R{i}" for i in range(1,26) if f"R{i}" not in {row["code"] for row in previous})
        function = {"code":code,"text":f"На запрос «{query}»: {expected}"}
        if len(function["text"]) > 400:
            return {"parts":packet,"missing":"function","patch":{},"evidence":{}}
    citations = {name:{"part":name,**{k:v for k,v in fragment.items() if k != "value"}}
                 for name,fragment in packet.items()}
    if not any(row["code"] == function["code"] for row in draft.get("functions", [])) and approval:
        citations["approval"] = {"turn":attempts[-1]["turn"],"source":"history","quote":attempts[-1]["text"]}
    reasoning = f"{function['code']}. Запрос: «{query}». Хороший ответ: {expected}."
    if "bad" in packet:
        reasoning += f" Плохой ответ: {packet['bad']['value'].rstrip('.!')}."
    if len(reasoning) > 4000:
        return None
    patch, evidence = {"reasoning":reasoning}, {"reasoning":list(citations.values())}
    if function not in draft.get("functions", []):
        patch["functions"] = [*draft.get("functions", []),function]
        prior = step.get("evidence", {}).get("functions")
        evidence["functions"] = [*(prior if isinstance(prior,list) else [prior] if prior else []),
                                 *(value for name,value in citations.items() if name != "bad")]
    return {"parts":packet,"missing":None,"patch":patch,"evidence":evidence}
