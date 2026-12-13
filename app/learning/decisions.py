"""Grounded decisions and their projection into course documents."""
import re
from uuid import uuid4

from app.learning.course import STAGES
from app.validation import has_content, incomplete_requirement


# The identifier describes what the learner decided. Section and field are
# destinations for the existing editor and export, rather than evidence.
REQUIREMENT_FIELDS = {
    "observable_behavior": "functions",
    "project_boundary": "limits",
    "missing_information_policy": "missing",
    "out_of_scope_policy": "offtopic",
    "behavior_check": "reasoning",
}
REQUIREMENT_KEYS = {field: key for key, field in REQUIREMENT_FIELDS.items()}
LEARNING_GOALS = (
    ("purpose", "audience", "queries", "inputs", "output", "reasoning"),
    ("functions", "limits", "missing", "offtopic", "reasoning"),
    ("role", "audience", "behavior", "sources", "limits", "format", "exceptions", "reasoning"),
    ("strategy", "sources", "update", "rules", "missing", "tools", "reasoning"),
    ("cases", "reasoning"),
)

CLAUSES = re.compile(r"(?<=[.!?;])\s+|\n|,\s*(?=(?:сам\b|(?:он|она|ассистент|помощник)\s+(?:не|никогда)\b))", re.I)
TENTATIVE = re.compile(r"^(?:я\s+)?(?:возможно|наверное|может быть|не знаю|не уверен\w*|предположим|если бы)\b", re.I)
UNDECIDED = re.compile(r"^(?:например)\b", re.I)
MISSING = re.compile(
    r"\b(?:нет\s+\w+|(?:названи\w*|данных|материал\w*)\s+нет\b|без\s+\w+|не\s+(?:хватает|указан\w*|назва[лн]\w*|предоставл\w*|"
    r"извест\w*|написа\w*|описал\w*|прилож\w*|прикреп\w*|присла\w*|переда\w*)|"
    r"забы\w*\s+(?:приложить|прикрепить|прислать|передать|указать)|"
    r"нехватк\w*|недостат\w*|отсутств\w*|пропущен\w*)\b", re.I,
)
OFFTOPIC = re.compile(r"\b(?:вне\s+(?:темы|задачи|области)|не\s+по\s+тем[еы]|не\s+относится\s+к|"
                      r"(?:спро[сш]\w*|попро\w*)\s+(?:что[- ]то\s+)?не\s+(?:про|об?|по)\s+\w+|"
                      r"(?:вопрос\w*|запрос\w*)\s+не\s+(?:про|об?|по)\s+\w+|"
                      r"(?:посторонн\w*|нерелевантн\w*|другие|чужие)\s+(?:вопрос\w*|запрос\w*|тем\w*))\b", re.I)
REACTION = re.compile(r"\b(?:уточн\w*|спрос\w*|запрос\w*|запраш\w*|попрос\w*|сообщ\w*|ска(?:жи|жет|зать)|отвеч\w*|ответ\w*|"
                      r"откаж\w*|отказ\w*|верн\w*|перенаправ\w*|останов\w*|прекрат\w*|покаж\w*|выда\w*|объясн\w*)\b", re.I)
CHECK = re.compile(r"\b(?:для проверки|при проверке|чтобы проверить|в тесте|проверю|проверяем|проверим)\b", re.I)
TEST_WITH_OUTCOME = re.compile(
    r"^(?:я\s+)?(?:бы\s+)?(?:проверил\w*|проверю|сверил\w*|сверю)"
    r"\b[^:!?]{0,160}(?:\s*:\s*|,\s*(?:что|ли)\s+)[^!?]{8,}", re.I,
)
CONDITION = re.compile(r"\b(?:если|при|когда|без)\b", re.I)
ABSENCE_CONDITION = re.compile(r"\b(?:если|при|когда)\b|^без\s+",re.I)
BOUNDARY = re.compile(r"\b(?:нельзя|запрещ\w*|не\s+\w+|никогда\s+\w+|только)\b", re.I)
BOUNDARY_DIRECTIVE = re.compile(
    r"^(?:и\s+)?(?:(?:он|она|ассистент\w*|помощник\w*|бот\w*)\s+)?"
    r"(?:не\s+(?:долж\w*|может|будет)|никогда\s+не|ничего\s+не|нельзя|запрещено|"
    r"не\s+(?:надо|нужно)(?:\s+ничего)?)(?:\s+(?P<prohibited>[^\W\d_]+))"
    r"|^(?:он|она|ассистент\w*|помощник\w*|бот\w*)\s+"
    r"(?:(?:долж\w*|будет|может)\s+)?(?P<restricted>[^\W\d_]+)\s+(?:только|лишь|исключительно)\s+\S",
    re.I,
)
BOUNDARY_REVISION = re.compile(r"^(?:нет[,!]|наоборот\b|(?:я\s+)?передумал\w*\b|вместо\b|"
                               r"теперь\b|отмен\w*\b|убер\w*\b|поменя\w*\b)",re.I)


def key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


def classify_rule(text):
    """Recognize explicit condition/response rules without knowing their field."""
    if "?" in text or UNDECIDED.match(text) or TENTATIVE.match(text):
        return ()
    missing, off_topic = MISSING.search(text), OFFTOPIC.search(text)
    if TEST_WITH_OUTCOME.search(text):
        return ("behavior_check",)
    if REACTION.search(text):
        if CHECK.search(text) and CONDITION.search(text):
            return (("behavior_check", "missing_information_policy")
                    if missing else ("behavior_check",))
        if off_topic:
            return ("out_of_scope_policy",)
        if missing and ABSENCE_CONDITION.search(text):
            return ("missing_information_policy",)
    return ()


def clauses(text):
    # Keep quoted examples opaque, even when they contain punctuation.
    cursor = 0
    masked = re.sub(r'«[^»]+»|"[^"\n]+"', lambda m: "x" * len(m[0]), text)
    for boundary in CLAUSES.finditer(masked):
        if part := text[cursor:boundary.start()].strip():
            yield part
        cursor = boundary.end()
    if part := text[cursor:].strip():
        yield part


def tentative_quote(text, quote):
    return any(quote.casefold() in part.casefold() and TENTATIVE.match(part) for part in clauses(text))


def boundary_action(part):
    """Identify a direct project rule, separately from absence policies and examples."""
    if "?" in part or UNDECIDED.match(part) or TENTATIVE.match(part) or classify_rule(part):
        return None
    match = BOUNDARY_DIRECTIVE.match(part.strip())
    if not match:
        return None
    action = match["prohibited"] or match["restricted"]
    return key(action)[:4] if len(action) >= 4 else None


def requirement_claims(claims, author, text, index, kind):
    """Project supported clauses, with the original wording, independent of model labels."""
    if index > 1 or kind not in {"answer", "correction", "conflict"}:
        return claims
    projected, recognized = [], []
    for item in claims:
        if not isinstance(item, dict):
            continue
        item = {key:item[key] for key in ("stage", "field", "source", "quote", "value") if key in item}
        source, quote = item.get("source"), item.get("quote")
        if not isinstance(source, str) or not isinstance(quote, str) or quote.casefold() not in author.get(source, "").casefold():
            projected.append(item)
            continue
        pieces = list(clauses(quote))
        if not any(classify_rule(part) for part in pieces):
            projected.append(item)
            continue
        for part in pieces:
            roles = classify_rule(part)
            if roles:
                # The verification exercise can itself document the condition,
                # but a separate explicit operational rule takes precedence.
                recognized.append((source, part, roles))
            elif BOUNDARY.search(part) and not (UNDECIDED.match(part) or TENTATIVE.match(part)) and "?" not in part:
                recognized.append((source, part, ("project_boundary",)))
    if index == 1:
        for part in clauses(text):
            if roles := classify_rule(part):
                recognized.append(("current", part, roles))
    for source, part, roles in dict.fromkeys(recognized):
        for role in roles:
            if (role == "missing_information_policy" and "behavior_check" in roles
                    and any(other_source == source and other_roles == (role,)
                            for other_source, _, other_roles in recognized)):
                continue
            projected.append({"stage":1, "field":REQUIREMENT_FIELDS[role], "source":source,
                              "quote":part, "value":part.rstrip(".!"), "roles":roles})
    return projected


def criterion_id(stage, field):
    return (REQUIREMENT_KEYS[field] if stage == 1 and field in REQUIREMENT_KEYS
            else f"{STAGES[stage]['id']}.{field}")


def learning_criteria():
    return [{criterion_id(stage, field):label for field, label, *_ in [*spec["fields"], ("reasoning",spec["reasoning"])]
             if field not in {"name", "problem"}} for stage,spec in enumerate(STAGES)]


def route_decisions(decisions):
    """Convert proposed semantic links to candidates, keeping evidence checks downstream."""
    routes = {criterion_id(stage, field):(stage,field)
              for stage,spec in enumerate(STAGES) for field,*_ in [*spec["fields"], ("reasoning",)]
              if field not in {"name", "problem"}}
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        claim = {"source":decision.get("source"),"quote":decision.get("quote"),
                 "value":decision.get("meaning",decision.get("quote"))}
        links = decision.get("criteria")
        for link in links if isinstance(links, list) else ():
            if not isinstance(link, str) or link not in routes:
                continue
            stage, field = routes[link]
            if stage != 1 or field not in {"missing","offtopic","reasoning"}:
                yield dict(claim, stage=stage, field=field)
        # A criterion recognized from the evidence always outranks a hint.
        yield claim


def make_decision(stage, field, value, evidence, status="agreed"):
    proof = evidence if isinstance(evidence, list) else [evidence] if evidence else []
    ids = {criterion_id(stage, field)}
    for item in proof:
        ids.update(item.get("roles", ()))
    return {"id":uuid4().hex, "stage":stage, "destination":field, "meaning":value,
            "source":proof, "criteria":sorted(ids), "status":status}


def persist_decisions(project, stage, changed, evidence):
    records = project.setdefault("decisions", [])
    for field, value in changed.items():
        for record in records:
            if record["stage"] == stage and record["destination"] == field and record["status"] == "agreed":
                record["status"] = "superseded"
        if value:
            records.append(make_decision(stage, field, value, evidence.get(field)))


def remember_unclassified(project, incoming):
    if not incoming:
        return
    records = project.setdefault("decisions", [])
    known = {(record["stage"], key(record["meaning"])) for record in records if record["status"] == "unclassified"}
    for record in incoming:
        identity = record["stage"],key(record["meaning"])
        if identity not in known:
            records.append(record)
            known.add(identity)


def dismiss_proposal(project, step):
    proposal = step.pop("proposal", None)
    if not project.get("discussion") or not proposal or not proposal.get("changes"):
        return
    for change in proposal["changes"]:
        project.setdefault("decisions", []).append(make_decision(
            change["stage"],change["field"],change["value"],change.get("evidence"),"dismissed"))


def active_decisions(project):
    result = []
    for record in project.get("decisions", []):
        step = project["steps"][record["stage"]]
        result.append(dict(record, current=record["status"] == "agreed" and step["status"] != "stale"
                           and record["destination"] not in step.get("cleared_fields", [])))
    for step in project["steps"]:
        for proposal in (step.get("proposal") or {}).get("changes", []):
            record = make_decision(proposal["stage"], proposal["field"], proposal["value"], proposal.get("evidence"), "pending")
            record["id"] = step["proposal"]["id"] + "." + str(proposal["stage"]) + "." + proposal["field"]
            result.append(dict(record, current=False))
    return result


def teaching_history(project):
    """Keep the transcript intact and remove retired evidence from model input."""
    if not project.get("discussion"):
        return project["messages"]
    inactive, current = {}, set()
    for record in active_decisions(project):
        if record["status"] == "unclassified":
            continue
        for item in record["source"]:
            turn, quote = item.get("turn"), item.get("quote")
            if not turn or not isinstance(quote, str) or not quote:
                continue
            if record["current"]:
                current.add((turn,key(quote)))
            else:
                inactive.setdefault(turn,set()).add(quote)
    history = []
    for message in project["messages"]:
        turn = message.get("turn")
        quotes = [quote for quote in inactive.get(turn, ()) if (turn,key(quote)) not in current]
        if not quotes:
            history.append(message)
        elif message["role"] == "user":
            text = message["text"]
            for quote in sorted(quotes,key=lambda quote:(-len(quote),quote)):
                text = re.sub(re.escape(quote)," ",text,flags=re.I)
            text = text.strip(" \t\n,;:.!?–—")
            if has_content(text):
                history.append(dict(message,text=text))
    return history


def projected_draft(project, index):
    step = project["steps"][index]
    draft = step["draft"] | {record["destination"]:record["meaning"] for record in active_decisions(project)
                             if record["stage"] == index and record["current"]}
    if index == 1 and project.get("discussion"):
        recovered, _ = recover_requirements(project)
        draft = recovered | {key:value for key,value in draft.items() if value or key not in recovered}
        if "limits" in recovered and incomplete_requirement("limits",draft):
            draft["limits"] = recovered["limits"]
    if index == 2 and project.get("discussion") and not draft.get("audience"):
        if project["steps"][0]["status"] == "accepted" and (audience := projected_draft(project, 0).get("audience")):
            draft["audience"] = audience
    return draft


def unresolved_topics(project, index, draft):
    """Decide what needs discussion independently of document validation."""
    agreed = {criterion for item in active_decisions(project) if item["stage"] == index and item["current"]
              for criterion in item["criteria"]}
    blocked = set(project["steps"][index].get("decision_conflicts", []))
    for step in project["steps"]:
        blocked.update(change["field"] for change in (step.get("proposal") or {}).get("changes", [])
                       if change["stage"] == index)
    needed = []
    for field in LEARNING_GOALS[index]:
        value = draft.get(field)
        if index == 3 and field == "update" and draft.get("strategy") == "Не нужна":
            continue
        covered = has_content(value) or (field in {"functions","cases"} and isinstance(value,list) and bool(value))
        if field in blocked or (not covered and criterion_id(index,field) not in agreed):
            needed.append(field)
    return needed


def recover_boundaries(project, history):
    """Recover stage-two statements, including ones misfiled in a later stale draft."""
    filtered = {msg.get("turn"):msg["text"] for msg in history if msg["role"] == "user"}
    misplaced, retired = set(), set()
    for record in active_decisions(project):
        if record["destination"] != "limits":
            continue
        quotes = {(item.get("turn"),key(item["quote"])) for item in record["source"]
                  if isinstance(item.get("quote"),str) and not item.get("example")}
        if (record["stage"] > 1 and record["status"] == "agreed"
                and project["steps"][record["stage"]]["status"] == "stale"
                and record["destination"] not in project["steps"][record["stage"]].get("cleared_fields", [])):
            misplaced.update(quotes)
        if record["status"] in {"superseded","dismissed","pending"}:
            retired.update(quotes)
    rules = {}
    for message in project["messages"]:
        origin = message.get("turn")
        if (message["stage"] != 1 or message["role"] != "user" or not message.get("decision_evidence")
                or not origin or message.get("adopted_example")
                or (message.get("answer_question") or {}).get("criterion") == "behavior_check"):
            continue
        if message.get("decision_intent") in {"correction","conflict"} or BOUNDARY_REVISION.match(message["text"]):
            rules.clear()
        for part in clauses(message["text"]):
            anchor = origin,key(part)
            if anchor in retired or not (part in filtered.get(origin,"") or anchor in misplaced):
                continue
            if action := boundary_action(part):
                proof = {"quote":part,"source":"history","turn":origin,"roles":["project_boundary"]}
                rules.setdefault(action,{})[key(part)] = (part.rstrip(".!"),proof)
    if rules and all(len(variants) == 1 for variants in rules.values()):
        lines, sources = zip(*(next(iter(variants.values())) for variants in rules.values()))
        if sum(map(len,lines)) + len(lines) - 1 <= 4000:
            return "\n".join(lines), list(sources)
    return None


def recover_requirements(project):
    """Recover confirmed dialogue evidence written before semantic projection existed."""
    step = project["steps"][1]
    if step["status"] in {"accepted", "stale"} or step.get("proposal"):
        return {}, {}
    draft = step["draft"]
    cleared = set(step.get("cleared_fields", [])) | set(step.get("decision_conflicts", []))
    cited_turns = set()
    for evidence in step.get("evidence", {}).values():
        for item in evidence if isinstance(evidence, list) else [evidence]:
            if item.get("turn"):
                cited_turns.add(item["turn"])
    candidates = {}
    bound_to_gap = ("limits" not in cleared and
                    (not draft.get("limits") or incomplete_requirement("limits",draft)))
    history = teaching_history(project)
    for message in history:
        origin = message.get("turn")
        if message.get("role") != "user" or not message.get("decision_evidence") or not origin:
            continue
        parts = [(part, classify_rule(part)) for part in clauses(message["text"])]
        if message["stage"] == 1 and (message.get("answer_question") or {}).get("criterion") != "behavior_check":
            for part, roles in parts:
                field = "offtopic" if "out_of_scope_policy" in roles else (
                    "limits" if re.match(r"^(?:нельзя|запрещено|никогда не)\s+\w+",part,re.I) else None)
                if (field and field not in cleared and incomplete_requirement(field,draft)
                        and not incomplete_requirement(field,{**draft,field:part})):
                    proof = {"quote":part,"source":"history","turn":origin}
                    candidates.setdefault(field,{})[key(part)] = (part.rstrip(".!"),proof)
        if origin not in cited_turns:
            continue
        for part, roles in parts:
            for role in roles:
                field = REQUIREMENT_FIELDS[role]
                if draft.get(field) or field in cleared:
                    continue
                if (role == "missing_information_policy" and "behavior_check" in roles
                        and any(other == (role,) for _, other in parts)):
                    continue
                proof = {"quote":part,"source":"history","turn":origin,"roles":list(roles)}
                candidates.setdefault(field, {})[key(part)] = (part.rstrip(".!"),proof)
    patches, evidence = {}, {}
    for field, unique in candidates.items():
        if len(unique) == 1:
            patches[field], evidence[field] = next(iter(unique.values()))
    if bound_to_gap and (boundary := recover_boundaries(project,history)):
        patches["limits"], evidence["limits"] = boundary
    return patches,evidence
