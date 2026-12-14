"""Required links between the current registry and the work handed in for review."""

from hashlib import sha256
import json
import re

from app.learning.course import STAGES, criteria
from app.learning.decisions import active_decisions, clauses, criterion_id, key, projected_draft
from app.validation import formal, unambiguous_content_issues

VERSION = 1
TARGETS = {
    2: {0: ("inputs", "output"), 1: ("functions", "limits", "format", "missing", "offtopic", "data")},
    3: {0: ("inputs",), 1: ("data",), 2: ("sources",)},
    4: {0: ("output",), 1: ("functions", "limits", "format", "missing", "offtopic"), 2: ("limits", "format")},
}
LOCATIONS = {
    2: {"inputs": {"sources"}, "data": {"sources", "exceptions"}, "format": {"format", "behavior"},
        "output": {"format", "behavior", "limits", "exceptions"},
        "functions": {"behavior", "format"}, "limits": {"limits", "behavior", "exceptions"},
        "missing": {"exceptions", "behavior"}, "offtopic": {"exceptions", "behavior", "limits"}},
    3: {"inputs": {"sources", "rules"}, "data": {"sources", "rules"}, "sources": {"sources", "rules"}},
}
DESTINATIONS = {2: "инструкции", 3: "плане источников", 4: "проверочных случаях"}
SPLIT_RULES = re.compile(r",\s*(?=(?:и\s+)?(?:не\s+|никаких\s+|запрещено\s+|нельзя\s+))", re.I)
NEGATIVE = re.compile(r"\b(?:не|никак\w*|нельзя|запрещ\w*|без|откаж\w*)\b",re.I)
CONDITIONAL_LIMIT = re.compile(r"\b(?:только|лишь|исключительно)\s+(?P<condition>если|по|при|после|до|когда|без)\s+",re.I)
EXCLUSION = re.compile(r"\b(?:за исключением|кроме)\s+",re.I)
NUMBER_WORDS = ("один одна одно одну одного одной", "два две двух", "три трех трёх", "четыре четырех четырёх",
                "пять пяти", "шесть шести", "семь семи", "восемь восьми", "девять девяти", "десять десяти")
COUNTS = {word:number for number, words in enumerate(NUMBER_WORDS, 1) for word in words.split()}
COUNT_TOKEN = r"(?:\d+|" + "|".join(COUNTS) + r")"
COUNT_NOUN = re.compile(rf"\b(?P<number>{COUNT_TOKEN})\s+(?P<unit>[а-яё]{{4,}})\b", re.I)
MAXIMUM = re.compile(r"\b(?:не\s+(?:больше|более)|максимум|до|не\s+свыше|(?:от\s+)?одн\w*[-–](?:до\s+)?)\s*", re.I)
PERIODS = {
    "today": r"\b(?:сегодня|текущ\w+\s+день|этот\s+день)\b",
    "tomorrow": r"\b(?:завтра|следующ\w+\s+день)\b",
    "day": r"\b(?:(?:в|за|на)\s+(?:один\s+)?день|каждый\s+день|ежедневно)\b",
    "week": r"\b(?:(?:в|за|на)\s+(?:одну\s+)?неделю|каждую\s+неделю|еженедельно)\b",
    "month": r"\b(?:(?:в|за|на)\s+(?:один\s+)?месяц|каждый\s+месяц|ежемесячно)\b",
}
EXTERNAL_ACTIONS = {
    "публикация": r"(?:публик\w*|(?:вы|за)лож\w*|размест\w*)",
    "отправка": r"(?:отправ\w*|пересыл\w*|рассыл\w*|разошл\w*)",
    "удаление": r"(?:удал\w*|сотри\w*)",
    "покупка": r"(?:покуп\w*|куп\w*|закаж\w*)",
}


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def obligations(project, stage):
    """Use current decisions and stable requirement codes. Keep amendments separately traceable."""
    registry = {(item["stage"], item["destination"]):item for item in active_decisions(project) if item["current"]}
    result = {}
    for upstream, fields in TARGETS.get(stage, {}).items():
        if project["steps"][upstream]["status"] != "accepted":
            continue
        draft = projected_draft(project, upstream)
        for field in fields:
            record = registry.get((upstream, field))
            criterion = criterion_id(upstream, field)
            value = draft.get(field)
            if not value:
                continue
            if field == "functions":
                entries = [(f"{criterion}.{row['code']}", row["text"]) for row in value]
            else:
                parts = (list(dict.fromkeys(part for clause in clauses(value) for part in SPLIT_RULES.split(clause)))
                         if field == "limits" else [value])
                entries = [(f"{criterion}.{fingerprint(key(part))[:10]}" if field == "limits" else criterion, part)
                           for part in parts]
            for identity, text in entries:
                entry = {"id":identity,"criterion":criterion,"field":field,"text":text,
                         "decision_id":record["id"] if record else None}
                if stage == 2 and field == "output" and not (
                    compound_cap(entry) or CONDITIONAL_LIMIT.search(text) or EXCLUSION.search(text)
                ):
                    continue
                result[identity] = entry
    return result


def witnesses(project, stage):
    draft = projected_draft(project, stage)
    if stage == 4:
        return {f"case{number}":row for number,row in enumerate(draft.get("cases", []),1)}
    return {field:draft[field] for field in sorted(set().union(*LOCATIONS[stage].values())) if draft.get(field)}


def witness_options(stage, targets):
    options = {}
    for target,value in targets.items():
        parts = value if stage == 4 else {"rule":value}
        for field in ("query","conditions","expected","success") if stage == 4 else ("rule",):
            for number,quote in enumerate(clauses(parts[field]),1):
                options[f"{target}.{field}.{number}"] = (target,field,quote)
    return options


def count_value(match):
    word = match["number"].lower()
    return int(word) if word.isdecimal() else COUNTS[word]


def compound_cap(item):
    """Recognize an explicit maximum on an observable item within a period."""
    if item["field"] not in {"output","format","limits"}:
        return None
    text = item["text"]
    periods = [period for period, pattern in PERIODS.items() if re.search(pattern,text,re.I)]
    if len(periods) == 1 and (lead := MAXIMUM.search(text)) and (count := COUNT_NOUN.match(text,lead.end())):
        return count_value(count), count["unit"].lower()[:4], periods[0]
    return None


def cap_observation(text, cap):
    number, unit, period = cap
    maximum = any(count_value(row) == number and row["unit"].lower().startswith(unit)
                  for marker in MAXIMUM.finditer(text) if (row := COUNT_NOUN.match(text,marker.end())))
    timing = bool(re.search(PERIODS[period],text,re.I)) and not any(
        re.search(pattern,text,re.I) for name, pattern in PERIODS.items() if name != period)
    return maximum, timing


def instruction_preserves_details(item, quote):
    """Reject missing observable qualifiers even when a reviewer supplies a link."""
    if item["field"] not in {"output","format","limits"}:
        return True
    text = item["text"]
    if (cap := compound_cap(item)) and not any(all(cap_observation(part,cap)) for part in clauses(quote)):
        return False
    for pattern in (CONDITIONAL_LIMIT,EXCLUSION):
        condition = pattern.search(text)
        if not condition:
            continue
        evidence = pattern.search(quote)
        if not evidence or condition.groupdict() != evidence.groupdict():
            return False
        source_tail = key(re.split(r"[.;!?]",text[condition.end():],maxsplit=1)[0])
        target_tail = key(re.split(r"[.;!?]",quote[evidence.end():],maxsplit=1)[0])
        if source_tail != target_tail:
            return False
    return True


def compound_instruction_gap(required, targets):
    for identity,item in required.items():
        if item["field"] in {"output","format","limits"} and (
            compound_cap(item) or CONDITIONAL_LIMIT.search(item["text"]) or EXCLUSION.search(item["text"])
        ) and not any(
            instruction_preserves_details(item,clause) for field,value in targets.items()
            if field in LOCATIONS[2][item["field"]] for clause in clauses(value)
        ):
            field = "limits" if item["field"] == "limits" else "format"
            action = ("Добавь в одно правило и предел, и период." if compound_cap(item)
                      else "Верни условие или исключение в то же правило.")
            return {"stage":2,"field":field,"id":identity,
                    "message":f"В инструкции нет полного правила «{item['text'].rstrip('.!?')}».",
                    "action":action + " Остальные части инструкции оставь."}
    return None


def cap_challenge(case, cap):
    number, unit, period = cap
    content = " ".join((case["query"],case["conditions"]))
    return (any(count_value(row) > number and row["unit"].lower().startswith(unit)
                for row in COUNT_NOUN.finditer(content))
            and bool(re.search(PERIODS[period],content,re.I))
            and any(re.search(pattern,content,re.I) for name,pattern in PERIODS.items() if name != period))


def compound_test_gap(required, targets):
    for identity,item in required.items():
        if not (cap := compound_cap(item)):
            continue
        rows = list(targets.items())
        if any(cap_challenge(row,cap) and all(cap_observation(" ".join((row["expected"],row["success"])),cap))
               for _,row in rows):
            continue
        phrase = item["text"].rstrip(".!?")
        selected = next(((number,row) for number,(_,row) in enumerate(rows,1)
                         if cap_observation(" ".join((row["expected"],row["success"])),cap)[0]), None)
        if selected:
            number, _ = selected
            message = f"Тест №{number} уже проверяет количество. Пока из него не видно, что помощник соблюдает период из правила «{phrase}»."
            action = (f"Дополни тест №{number}. Например, в том же запросе попроси больше пунктов и захвати другой период. "
                      "В ожидаемом ответе укажи максимум и период, который помощник должен оставить.")
        else:
            message = f"В тестах пока не проверены вместе количество и период из правила «{phrase}»."
            action = "В одном запросе попроси больше пунктов за другой и нужный периоды. Укажи, сколько пунктов и за какой период будет в правильном ответе."
        return {"stage":4,"field":"cases","id":identity,"message":message,"action":action}
    return None


def model_links(stage, options, response, targets=None):
    """Resolve selected excerpts server-side. The model cannot manufacture quotations."""
    result = []
    for entry in response if isinstance(response,list) and len(response) <= 120 else ():
        if not isinstance(entry,dict) or not isinstance(entry.get("witness"),str):
            continue
        match = options.get(entry["witness"])
        if not match:
            continue
        target, field, quote = match
        if stage == 4:
            trigger_id = entry.get("trigger")
            trigger = options.get(trigger_id) if isinstance(trigger_id,str) else None
            if trigger_id is None:
                # The selected observation already identifies its case. Resolve the
                # actual stimulus from that case when the model omitted the second key.
                trigger = ((target,"query",targets[target]["query"]) if targets and target in targets else
                           next((row for row in options.values() if row[:2] == (target,"query")),None))
            if field not in {"expected","success"} or not trigger or trigger[0] != target or trigger[1] not in {"query","conditions"}:
                continue
        result.append({"id":entry.get("id"),"target":target,"quote":quote,
                       **({"trigger":trigger[2]} if stage == 4 else {})})
    return result


def selected_source_modes(project, stage):
    if stage != 3:
        return []
    evidence = project["steps"][stage].get("evidence",{}).get("sources")
    return [mode for item in (evidence if isinstance(evidence,list) else [evidence]) if isinstance(item,dict)
            for mode in item.get("selected",[])]


def validated_links(stage, required, targets, proposals, source_modes=()):
    """Every link names a current obligation and quotes actual material in its destination."""
    result = {}
    for link in proposals if isinstance(proposals, list) and len(proposals) <= 120 else ():
        if not isinstance(link, dict) or not all(isinstance(link.get(k),str) for k in ("id","target","quote")):
            continue
        identity, target, quote = (link[k].strip() for k in ("id","target","quote"))
        if identity not in required or target not in targets or not key(quote):
            continue
        item, destination = required[identity], targets[target]
        # An entire brief instruction (e.g. «PDF») is not a fragment.
        # Short substrings and partial quotes in tests still do not count.
        if len(key(quote)) < 8 and (stage == 4 or key(quote) != key(item["text"])
                                    or key(quote) != key(destination)):
            continue
        cap = compound_cap(item) if stage in {2,4} else None
        if stage == 4:
            trigger = link.get("trigger")
            if (not isinstance(trigger,str) or len(key(trigger)) < 5
                    or not any(trigger.strip().casefold() in destination[k].casefold() for k in ("query","conditions"))
                    or not any(quote.casefold() in destination[k].casefold() for k in ("expected","success"))):
                continue
            accepted_kinds = {"offtopic":{"Вне темы","Нарушение инструкции"},"missing":{"Нет сведений","Неполный"}}
            if item["field"] in accepted_kinds and destination["kind"] not in accepted_kinds[item["field"]]:
                continue
            if cap and not (
                cap_challenge(destination,cap) and all(cap_observation(
                    " ".join((destination["expected"],destination["success"])),cap))
                and all(cap_observation(quote,cap))
            ):
                continue
        elif target not in LOCATIONS[stage][item["field"]] or quote.casefold() not in destination.casefold():
            continue
        if stage == 2 and not instruction_preserves_details(item,quote):
            continue
        if target == "sources" and key(quote) in {key(mode) for mode in source_modes} and key(quote) != key(item["text"]):
            continue
        if item["field"] == "limits" and not cap and NEGATIVE.search(item["text"]) and not NEGATIVE.search(quote):
            continue
        if item["field"] == "limits" and any(
            re.search(pattern,item["text"],re.I) and not re.search(pattern,quote if stage != 4 else trigger,re.I)
            for pattern in EXTERNAL_ACTIONS.values()
        ):
            continue
        # When both sides state numeric figures, an unrelated number is not proof of the same limit.
        numbers = set(re.findall(r"\d+",item["text"]))
        if numbers and not cap and not numbers <= set(re.findall(r"\d+",quote)):
            continue
        result[identity] = {"id":identity,"target":target,"quote":quote, **({"trigger":trigger.strip()} if stage == 4 else {})}
    return list(result.values())


def exact_links(stage, required, targets):
    if stage == 4:
        links = [{"id":identity,"target":target,"quote":row["expected"],"trigger":row["query"]}
                 for identity,item in required.items() if (cap := compound_cap(item))
                 for target,row in targets.items() if cap_challenge(row,cap)
                 and all(cap_observation(row["expected"],cap))]
        return validated_links(stage, required, targets, links)
    links = []
    for identity,item in required.items():
        quote = re.sub(r"^и\s+(?=не\b)", "", item["text"], flags=re.I) if item["field"] == "limits" else item["text"]
        for target,value in targets.items():
            if quote.casefold() in value.casefold():
                links.append({"id":identity,"target":target,"quote":quote})
            elif stage == 2 and compound_cap(item) and target in LOCATIONS[2][item["field"]]:
                for clause in clauses(value):
                    if instruction_preserves_details(item,clause):
                        links.append({"id":identity,"target":target,"quote":clause})
    return validated_links(stage, required, targets, links)


def unchanged_links(project, stage, required, targets, modes):
    """Reuse evidence, never grades. Verify legacy snapshots against the review hash."""
    step = project["steps"][stage]
    prior = next((r["trace"] for r in reversed(step.get("history",[])) if r.get("trace")), {})
    if prior.get("version") != VERSION:
        return []
    hashes = prior.get("witnesses",{})
    if not hashes and stage==4:
        for record in reversed(project.get("decisions",[])):
            if record["stage"]!=stage or record["destination"]!="cases" or not isinstance(record["meaning"],list):
                continue
            rows = {f"case{i}":r for i,r in enumerate(record["meaning"],1)}
            if fingerprint([required,rows,modes])==prior.get("scope"):
                hashes = {k:fingerprint([required,v,modes]) for k,v in rows.items()}
                break
    return [link for link in prior.get("links",[]) if (k:=link.get("target")) in targets
            and hashes.get(k)==fingerprint([required,targets[k],modes])]


def format_witness(item,required,targets,linked):
    """A composite format needs every line, including numeric constraints."""
    lines = item["text"].splitlines()
    if len(lines)<2:
        return None
    covered = {key(required[k]["text"]) for k in linked if required[k]["field"] in {"output","format"}}
    remaining = [re.sub(r"^(?:главная задача|важно), чтобы ","",line,flags=re.I)
                 for line in lines if line.strip() and key(line) not in covered]
    if not remaining:
        return None
    for target,row in targets.items():
        behavior = linked.get("observable_behavior."+row["requirement"],{})
        if row["kind"]!="Обычный" or behavior.get("target")!=target:
            continue
        if all(any(line.casefold() in row[k].casefold() for k in ("expected","success")) for line in remaining):
            quote = max(remaining,key=lambda line:(len(re.findall(r"\d+",line)),len(line)))
            return dict(id=item["id"],target=target,trigger=row["query"],quote=quote)


def certificate(project, stage, links):
    required, targets = obligations(project,stage), witnesses(project,stage)
    modes = selected_source_modes(project,stage)
    prior = unchanged_links(project,stage,required,targets,modes)
    checked = {v["id"]:v for v in validated_links(stage,required,targets,prior,modes)}
    checked.update({v["id"]:v for v in validated_links(stage,required,targets,links,modes)})
    checked = list(checked.values())
    if stage == 4:
        # A rule copied verbatim into the instruction is the same obligation.
        # A confirmed goal additionally needs a model-linked ordinary function,
        # the unchanged row and the literal goal in that row's expected result.
        proofs = project["steps"][4].get("evidence",{}).get("cases")
        linked = {link["id"]:link for link in checked}
        extra = []
        for identity,item in required.items():
            if identity in linked:
                continue
            if item["field"]=="limits":
                for (target,row),proof in zip(targets.items(),proofs if isinstance(proofs,list) else []):
                    if (row["kind"]=="Нарушение инструкции" and isinstance(proof,dict)
                            and proof.get("confirmed_goal")==fingerprint([item,row])
                            and item["text"] in row["query"] and item["text"] in row["success"]
                            and (("example" in proof and "Ошибка — " in row["success"])
                                 or (proof.get("part")=="revision" and proof.get("quote")
                                     and row["success"].endswith(proof["quote"])))):
                        extra.append(dict(id=identity,target=target,trigger=row["query"],quote=row["success"]))
            if item["field"]!="output" or not isinstance(proofs,list):
                continue
            for (target,row),proof in zip(targets.items(),proofs):
                function = linked.get("observable_behavior."+row["requirement"])
                if (row["kind"]=="Обычный" and function and function["target"]==target
                        and isinstance(proof,dict) and proof.get("confirmed_goal")==fingerprint([item,row])
                        and item["text"].casefold() in row["expected"].casefold()):
                    extra.append(dict(id=identity,target=target,trigger=row["query"],quote=row["expected"]))
        linked.update({v["id"]:v for v in validated_links(stage,required,targets,extra)})
        for identity,item in required.items():
            if identity in linked:
                continue
            if item["field"]=="limits":
                match = next((v for k,v in linked.items() if required[k]["field"]=="limits"
                              and required[k]["text"]==item["text"]),None)
                if match:
                    linked[identity] = dict(match,id=identity)
            elif item["field"]=="format" and (link:=format_witness(item,required,targets,linked)):
                linked[identity]=link
        checked = validated_links(stage,required,targets,list(linked.values()))
    hashes = {k:fingerprint([required,v,modes]) for k,v in targets.items()}
    return {"version":VERSION,"scope":fingerprint([required,targets,modes]),"links":checked,"witnesses":hashes}


def first_gap(project, stage, certificate_data=None):
    required, targets = obligations(project,stage), witnesses(project,stage)
    if stage == 2 and (gap := compound_instruction_gap(required,targets)):
        return gap
    if stage == 4 and (gap := compound_test_gap(required,targets)):
        return gap
    modes = selected_source_modes(project,stage)
    data = certificate_data or {}
    valid = (data.get("version") == VERSION and data.get("scope") == fingerprint([required,targets,modes]))
    links = validated_links(stage,required,targets,data.get("links"),modes) if valid else exact_links(stage,required,targets)
    covered = {link["id"] for link in links}
    for identity,item in required.items():
        if identity not in covered:
            field = {2: {"functions":"behavior","missing":"exceptions","offtopic":"exceptions","inputs":"sources","data":"sources"}.get(item["field"],item["field"]),3:"sources",4:"cases"}[stage]
            return {"stage":stage,"field":field,"id":identity,"message":f"В {DESTINATIONS[stage]} нужно подтвердить решение «{item['text']}»."}
    return None


def completion_gap(project):
    """Check previously accepted work too, including projects saved before link tracking."""
    if not project.get("discussion") or not all(step["status"] == "accepted" for step in project["steps"]):
        return None
    if not project.get("trace_version") and not any((step.get("review") or {}).get("criteria_results") for step in project["steps"]):
        return None
    for stage,step in enumerate(project["steps"]):
        draft = projected_draft(project,stage)
        issues = formal(stage,draft,project) or unambiguous_content_issues(stage,draft)
        if issues:
            return {"stage":stage,**issues[0]}
        review = step.get("review") or {}
        if (review.get("status") != "accepted" or review.get("remarks") or set(review.get("passed",[])) != set(criteria(stage))):
            return {"stage":stage,"field":"reasoning","message":f"Повтори проверку этапа «{STAGES[stage]['title']}»."}
        if stage in TARGETS and (gap := first_gap(project,stage,review.get("trace"))):
            return gap
    return None
