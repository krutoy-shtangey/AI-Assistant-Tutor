"""Required links between the current registry and the work handed in for review."""

from hashlib import sha256
import json
import re

from app.learning.course import STAGES, criteria
from app.learning.decisions import active_decisions, clauses, criterion_id, key, projected_draft
from app.validation import formal, unambiguous_content_issues

VERSION = 1
TARGETS = {
    2: {0: ("inputs",), 1: ("functions", "limits", "format", "missing", "offtopic", "data")},
    3: {0: ("inputs",), 1: ("data",), 2: ("sources",)},
    4: {0: ("output",), 1: ("functions", "limits", "format", "missing", "offtopic"), 2: ("limits", "format")},
}
LOCATIONS = {
    2: {"inputs": {"sources"}, "data": {"sources", "exceptions"}, "format": {"format", "behavior"},
        "functions": {"behavior", "format"}, "limits": {"limits", "behavior", "exceptions"},
        "missing": {"exceptions", "behavior"}, "offtopic": {"exceptions", "behavior", "limits"}},
    3: {"inputs": {"sources", "rules"}, "data": {"sources", "rules"}, "sources": {"sources", "rules"}},
}
DESTINATIONS = {2: "инструкции", 3: "плане источников", 4: "проверочных случаях"}
SPLIT_RULES = re.compile(r",\s*(?=(?:и\s+)?(?:не\s+|никаких\s+|запрещено\s+|нельзя\s+))", re.I)
NEGATIVE = re.compile(r"\b(?:не|никак\w*|нельзя|запрещ\w*|без|откаж\w*)\b",re.I)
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


def model_links(stage, options, response):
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
        if identity not in required or target not in targets or len(key(quote)) < 8:
            continue
        item, destination = required[identity], targets[target]
        if stage == 4:
            trigger = link.get("trigger")
            if (not isinstance(trigger,str) or len(key(trigger)) < 5
                    or not any(trigger.strip().casefold() in destination[k].casefold() for k in ("query","conditions"))
                    or not any(quote.casefold() in destination[k].casefold() for k in ("expected","success"))):
                continue
            accepted_kinds = {"offtopic":{"Вне темы","Нарушение инструкции"},"missing":{"Нет сведений","Неполный"}}
            if item["field"] in accepted_kinds and destination["kind"] not in accepted_kinds[item["field"]]:
                continue
        elif target not in LOCATIONS[stage][item["field"]] or quote.casefold() not in destination.casefold():
            continue
        if target == "sources" and key(quote) in {key(mode) for mode in source_modes} and key(quote) != key(item["text"]):
            continue
        if item["field"] == "limits" and NEGATIVE.search(item["text"]) and not NEGATIVE.search(quote):
            continue
        if item["field"] == "limits" and any(
            re.search(pattern,item["text"],re.I) and not re.search(pattern,quote if stage != 4 else trigger,re.I)
            for pattern in EXTERNAL_ACTIONS.values()
        ):
            continue
        # When both sides state numeric figures, an unrelated number is not proof of the same limit.
        numbers = set(re.findall(r"\d+",item["text"]))
        if numbers and not numbers <= set(re.findall(r"\d+",quote)):
            continue
        result[identity] = {"id":identity,"target":target,"quote":quote, **({"trigger":trigger.strip()} if stage == 4 else {})}
    return list(result.values())


def exact_links(stage, required, targets):
    if stage == 4:
        return []
    links = []
    for identity,item in required.items():
        quote = re.sub(r"^и\s+(?=не\b)", "", item["text"], flags=re.I) if item["field"] == "limits" else item["text"]
        for target,value in targets.items():
            if quote.casefold() in value.casefold():
                links.append({"id":identity,"target":target,"quote":quote})
    return validated_links(stage, required, targets, links)


def certificate(project, stage, links):
    required, targets = obligations(project,stage), witnesses(project,stage)
    modes = selected_source_modes(project,stage)
    checked = validated_links(stage,required,targets,links,modes)
    return {"version":VERSION,"scope":fingerprint([required,targets,modes]),"links":checked}


def first_gap(project, stage, certificate_data=None):
    required, targets = obligations(project,stage), witnesses(project,stage)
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
