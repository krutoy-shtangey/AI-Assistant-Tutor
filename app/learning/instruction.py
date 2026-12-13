"""Build the working instruction from accepted decisions and cited amendments."""

import re
from app.learning.decisions import TENTATIVE, key, projected_draft

# A measurable output specification belongs to the result, even if the current
# lesson question is about something else. Keep the whole clause, not just a number.
OUTPUT_SPEC = re.compile(
    r"\b(?:главн\w+\s+задач\w+|важно|нужно|хочу|долж\w+|вмеща\w+|длин\w+|длительност\w+|"
    r"улож\w+|максимум|не более|не больше|огранич\w+|от \d+)\b", re.I)
MEASURE = re.compile(r"\b\d+(?:\s*[-–—]\s*\d+)?\s*(?:сек\w*|минут\w*|слов\w*|знак\w*|"
                     r"символ\w*|пункт\w*|строк\w*|абзац\w*|страниц\w*|предложени\w*)\b",re.I)
SITUATION = re.compile(r"\b(?:если|когда|на запрос|при запросе|попрошу|спрошу|"
                       r"(?:я|пользователь|автор|кто-то)\s+(?:попро[сш]\w*|спро[сш]\w*)|"
                       r"по просьбе|вместо|без этого правила|избеж\w*|предотврат\w*)\b|[«\"]",re.I)
EFFECT = re.compile(r"\b(?:не\s+\w+|избеж\w*|предотвр\w*|ошиб\w*|откаж\w*|"
                    r"уточн\w*|спросит|попросит|сообщит|вместо|наруш\w*)\b",re.I)


def sentences(text):
    # A conditional with its consequence is one piece of evidence, even
    # when the two halves are separated by a comma.
    return re.split(r"(?<=[.!?;])\s+|\n+",text.strip())


def covered_permission(quote, limits):
    """Restating permission within an explicit allowlist doesn't replace it."""
    match = re.fullmatch(r"можно использовать (?:любые |все )?(.+)",key(quote))
    if not match:
        return False
    return any(re.search(r"\bиспользовать (?:только|лишь|исключительно) " + re.escape(match[1]) + r"$",key(line))
               for line in re.split(r"[.,;\n]", limits or ""))


FORMAT_STATEMENT = re.compile(
    r"^(?:(?:и\s+)?(?:запиши|добавь)\s+в\s+инструкцию\s*:\s*)?"
    r"(?P<quote>(?:в\s+ответе|формат\s+ответа)\s*[:—–]\s*\S.+)",re.I)


def output_specs(text):
    for part in sentences(text):
        if "?" in part or TENTATIVE.match(part) or re.match(r"^(?:например|если)\b",part,re.I):
            continue
        if marked := FORMAT_STATEMENT.match(part):
            yield marked["quote"]
        elif MEASURE.search(part) and (OUTPUT_SPEC.search(part) or MEASURE.fullmatch(part.rstrip(".!"))):
            yield part


def measure_changes(text, draft, basis):
    """Edit a single unambiguous quantity in the learner's own additions.

    A duration may occur both in a role description and in the output.
    Propose one atomic change, keeping the rest of each line verbatim.
    """
    match = re.fullmatch(r"(?:(?:измени|поменяй|сократи|увеличь) (?:длительность|длину|объ[её]м)"
                         r" (?:на|до)|(?:теперь )?(?:длительность|длина|объ[её]м)\s*[-—:]?|теперь)\s*(.+?)[.!]?",
                         text.strip(),re.I)
    if not match or not MEASURE.fullmatch(match[1]):
        return {}
    new = match[1]
    def unit(measure):
        return re.search(r"[^\W\d_]+",measure)[0][:3].casefold()

    previous = set()
    changed = {}
    for field in ("format","behavior"):
        lines = draft.get(field,"").splitlines()
        for i,line in enumerate(lines):
            if line in basis.get(field,[]):
                continue
            for old in MEASURE.finditer(line):
                if unit(old[0]) == unit(new):
                    previous.add(key(old[0]))
                    lines[i] = lines[i].replace(old[0],new)
        value = "\n".join(lines)
        if value and value != draft.get(field):
            changed[field] = value
    return changed if len(previous)==1 else {}


def application(text, question=None):
    """Distinguish a worked example from an edit to a standing rule."""
    if not text or text.endswith("?") or len(key(text).split()) < 6:
        return None
    if re.match(r"^(?:(?:я )?не знаю|не уверен|измени|добавь|запиши|теперь|передумал|вместо этого|пусть)\b",text,re.I):
        return None
    prompted = (question or {}).get("field") == "reasoning"
    if not prompted and not re.match(r"^(?:например|представь\w*)\b",text,re.I):
        return None
    # Keep unrelated format edits out of the explanation and its evidence.
    amendments = set(output_specs(text))
    parts = [part for part in sentences(text) if not any(spec in part for spec in amendments)
             and not TENTATIVE.match(part)]
    explanation = " ".join(parts)
    if (len(key(explanation).split())>=6 and explanation in text and not re.search(r"\bне знаю\b",explanation,re.I)
            and SITUATION.search(explanation) and EFFECT.search(explanation)):
        return {"stage":2,"field":"reasoning","source":"current","quote":explanation,"value":explanation,"literal":True}
    return None


def complete_application(effect, text):
    """Use a later concrete request to finish a previously agreed effect."""
    if (not EFFECT.search(effect) or len(key(text).split()) < 3 or TENTATIVE.match(text)
            or re.search(r"\b(?:подскажи|объясни|не знаю|приведи пример|не уверен)\b",text,re.I)
            or not re.match(r'^(?:[«"]|(?:мой )?запрос\b|я (?:спрошу|попрошу|напишу)\b|'
                            r'(?:найди|составь|покажи|напиши|придумай|объясни|сделай|подбери)\b)',text,re.I)):
        return None
    value = f"Пример запроса — «{text.strip('«»')}». {effect}"
    return value if len(value) <= 4000 else None


def instruction_basis(project):
    """Keep provenance per line so changing the passport does not duplicate its old text."""
    scope, requirements = (projected_draft(project,i) for i in (0,1))
    lines = {}
    def include(field, stage, origin, text, prefix=""):
        if not text:
            return
        for line in text.splitlines():
            if line.strip():
                lead = "" if re.match(r"^(?:если|когда|при|без|на вопрос)\b",line,re.I) else prefix
                lines.setdefault(field,[]).append((lead + line, {"source":"accepted","stage":stage,
                                                                   "field":origin,"quote":line}))
    include("role",0,"purpose",scope.get("purpose"))
    include("audience",0,"audience",scope.get("audience"))
    for row in requirements.get("functions",[]):
        include("behavior",1,"functions",row["text"],row["code"] + " — ")
    include("behavior",1,"allowed",requirements.get("allowed"))
    # Carry the actual use case, distinct from the standing requirements.
    query = scope.get("queries")
    if query and not any(key(query) in key(line) for line,_ in lines.get("behavior",[])):
        include("behavior",0,"queries",query,"Пример обращения — ")
    include("sources",0,"inputs",scope.get("inputs"))
    include("sources",1,"data",requirements.get("data"))
    include("limits",1,"limits",requirements.get("limits"))
    include("format",0,"output",scope.get("output"))
    include("format",1,"format",requirements.get("format"))
    include("exceptions",1,"missing",requirements.get("missing"),"Если данных не хватает — ")
    include("exceptions",1,"offtopic",requirements.get("offtopic"),"Если вопрос вне темы — ")
    return lines


def assemble(project, literal_claims):
    """One migration for unfinished instructions. Never infer consent from tutor prose."""
    step = project["steps"][2]
    if step.get("completion_note") or step.get("proposal") or step.get("decision_conflicts") or step["status"] == "accepted":
        return {}, {}
    basis = instruction_basis(project)
    old = step.get("instruction_basis")
    stamp = {field:[line for line,_ in items] for field,items in basis.items()}
    if old == stamp:
        return {}, {}
    draft = step["draft"]
    # A complete, independently authored instruction must be checked as written.
    # Do not silently add phrases just to make a review pass.
    if old is None and step["status"]!="stale" and all(draft.get(f) for f in (*basis,"reasoning")):
        return {}, {}
    cleared = set(step.get("cleared_fields", []))
    evidence = step.get("evidence",{})
    def citations(field):
        raw = evidence.get(field,[])
        return raw if isinstance(raw,list) else [raw]
    manual = {r["destination"] for r in project.get("decisions",[]) if r["stage"]==2
              and r["status"]=="agreed" and any(c.get("source")=="editor" for c in r["source"])}
    # A rejected edit to one field must not retire the whole multi-decision turn.
    retired = {(c.get("turn"),r["destination"]) for r in project.get("decisions",[]) if r["stage"]==2
               and r["status"] in {"dismissed","superseded","pending"} for c in r["source"]}
    history = [m for m in project["messages"] if m["stage"]==2 and m["role"]=="user" and m.get("turn")
               and m.get("decision_evidence") and m.get("decision_intent","answer")=="answer"
               and not m.get("intent")]
    authored = {}
    misplaced = set()
    if old is None:
        for msg in history:
            text, turn = msg["text"], msg["turn"]
            worked = application(text,msg.get("answer_question"))
            claims = list(literal_claims(text,2))
            if worked:
                claims = [worked, *(item for item in claims if item["quote"] not in worked["quote"])]
                misplaced.add(turn)
            if msg.get("adopted_example") and not list(output_specs(text)):
                continue
            for claim in claims:
                field, quote = claim["field"],claim["quote"]
                if (turn,field) in retired or (field=="reasoning" and draft.get(field)):
                    continue
                authored.setdefault(field,[]).append((claim["value"],{"source":"history","turn":turn,"quote":quote}))
    patch, proof = {}, {}
    for field in sorted(set(basis) | set(authored) | set(old or {})):
        if field in cleared or field in manual:
            continue
        before = draft.get(field,"")
        previous_lines = (old or {}).get(field,[])
        prior = citations(field)
        # An explicit replacement takes precedence over a generated block.
        if old is not None and before and not any(line in before.splitlines() for line in previous_lines):
            continue
        items = list(basis.get(field,[]))
        if old is None and before and step["status"]!="stale" and field not in {"format","reasoning"}:
            continue
        for line in before.splitlines():
            if line in previous_lines:
                continue
            if old is None and prior:
                if all(c.get("turn") in misplaced for c in prior) and field!="reasoning":
                    continue
                if field=="role" and any(c.get("example") and list(output_specs(c.get("quote",""))) for c in prior):
                    continue
                if field=="sources" and re.search(r"\b(?:эти|те же) источники\b",line,re.I):
                    restrictions = [part for part in stamp.get("limits",[]) if re.search(r"\bтолько\b",part,re.I)]
                    if restrictions:
                        items.extend((part,{"source":"accepted","stage":1,"field":"limits","quote":part})
                                     for part in restrictions)
                        continue
            if field=="behavior" and items and prior and all(c.get("turn") and not any(
                    m["turn"]==c["turn"] for m in history) for c in prior):
                continue
            items.append((line,prior or [{"source":"draft","quote":line}]))
        for line,citation in authored.get(field,[]):
            if field=="reasoning":
                items = [(line,citation)]
            elif not before or field=="format" or not items or not prior or list(output_specs(line)):
                items.append((line,citation))
        lines, refs, seen = [], [], set()
        for line, citation in items:
            if key(line) in seen or not key(line):
                continue
            lines.append(line)
            seen.add(key(line))
            for ref in citation if isinstance(citation,list) else [citation]:
                if ref not in refs:
                    refs.append(ref)
        value = "\n".join(lines)
        if value != before and len(value)<=4000:
            patch[field], proof[field] = value, refs
    step["instruction_basis"] = stamp
    return patch, proof


def refinements(project):
    """Show later requirements without changing the historical assessment."""
    step = project["steps"][2]
    base = step.get("instruction_basis")
    if not base or step["status"]=="stale":
        return {}
    draft = projected_draft(project,2)
    result = {}
    for field in ("format","limits"):
        lines = [text for text in draft.get(field,"").splitlines() if text and text not in base.get(field,[])]
        if lines:
            result[field] = "\n".join(lines)
    return result
