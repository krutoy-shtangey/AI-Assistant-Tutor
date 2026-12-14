"""One transition for the draft, decision ledger and dependent reviews."""
from copy import deepcopy

from app.learning.adaptive import EXTRA_FIELDS, draft_suggestions
from app.learning.course import STAGES
from app.learning.decisions import dismiss_proposal, persist_decisions, remember_unclassified
from app.learning.review import review_affected, revision_feedback
from app.learning.casework import revision_task
from app.learning.traceability import obligations


class Problem(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message

def save_draft(project, index, incoming, *, manual_fields=()):
    if not isinstance(incoming, dict):
        raise Problem(400, "Нужен объект с полями черновика.")
    draft = {}
    descriptors = [*STAGES[index]["fields"], ("reasoning", "Обоснование")]
    if project.get("adaptive"):
        descriptors.extend(EXTRA_FIELDS.get(index, {}).items())
    for key, label, *options in descriptors:
        field = incoming.get(key, [] if options and isinstance(options[0][0], tuple) else "")
        if options and isinstance(options[0][0], tuple):
            if not isinstance(field, list) or len(field) > 25:
                raise Problem(400, f"Поле «{label}» допускает до 25 записей.")
            rows = []
            for row in field:
                if not isinstance(row, dict):
                    raise Problem(400, f"Некорректная строка в поле «{label}».")
                if any(not isinstance(row.get(part, ""), str) or len(row.get(part, "")) > 4000 for part, _ in options[0]):
                    raise Problem(400, f"Проверьте длину и тип полей «{label}».")
                rows.append({part: row.get(part, "").strip() for part, _ in options[0]})
            draft[key] = rows
        else:
            if not isinstance(field, str) or len(field) > 4000:
                raise Problem(400, f"Поле «{label}» должно быть текстом до 4000 символов.")
            draft[key] = field.strip()
    step = project["steps"][index]
    if project.get("adaptive") and not project.get("discussion"):
        cleared = set(step.get("cleared_fields", []))
        cleared.difference_update(key for key, value in draft.items() if value)
        submitted = incoming if manual_fields is True else manual_fields
        cleared.update(key for key in submitted if key in draft and not draft[key])
        previous = step.get("suggestions", {})
        derived = {}
        for key, value in draft_suggestions(project, index, draft).items():
            if key not in cleared and (not draft.get(key) or (key in previous and draft.get(key) == previous[key])):
                draft[key] = value
                derived[key] = value
        step["suggestions"] = derived
        if cleared or "cleared_fields" in step:
            step["cleared_fields"] = sorted(cleared)
    if project.get("discussion"):
        submitted = incoming if manual_fields is True else manual_fields
        cleared = set(step.get("cleared_fields", []))
        cleared.difference_update(key for key, value in draft.items() if value)
        for key in submitted:
            step.get("evidence", {}).pop(key, None)
            if key in draft and not draft[key]:
                cleared.add(key)
        step["cleared_fields"] = sorted(cleared)
        if submitted:
            step["decision_conflicts"] = [field for field in step.get("decision_conflicts", []) if field not in submitted]
            changed_manual = {key:draft[key] for key in submitted
                              if key in draft and draft[key] != step["draft"].get(key)}
            persist_decisions(project,index,changed_manual,{key:{"source":"editor","quote":value}
                                                             for key,value in changed_manual.items()})
        for key in ("mentor_question", "resume_question"):
            if question := step.get(key):
                changed_anchor = (question.get("origin") == "local" and
                                  any(draft.get(name) != step["draft"].get(name) for name in ("purpose","output")))
                if draft.get(question["field"]) or changed_anchor:
                    step.pop(key, None)
    if step["draft"] == draft:
        return
    changed = {key for key, value in draft.items() if step["draft"].get(key) != value}
    if index == 0 and changed == {"name"} and step["status"] == "accepted":
        step["draft"] = draft
        return
    revises_decision = (not project.get("discussion") or step["status"] == "accepted"
                        or any(step["draft"].get(key) for key in changed))
    status = "stale" if project.get("discussion") and step["status"] == "stale" else "draft"
    review = step.get("review") if project.get("discussion") and not review_affected(step,index,changed) else None
    if index==4 and "cases" in changed and project.get("discussion"):
        # Editing a different test does not address the assessor's observation.
        notes = revision_feedback(step)
        identity = notes[0].get("unlinked_decision") if notes else None
        before = step["draft"].get("cases",[])
        if identity and (task:=revision_task(project,obligations(project,index).get(identity),before)):
            if before[task["position"]] in draft.get("cases",[]):
                review = step["review"]
    step.update(draft=draft, status=status, review=review)
    if manual_fields:
        step.pop("completion_note",None)
    dismiss_proposal(project,step)
    for later in project["steps"][index + 1:]:
        if (project.get("trace_version") and index in {1,2} and changed == {"format"}
                and later["stage"] == "knowledge"):
            continue  # The source plan has no dependency on the answer format.
        dismiss_proposal(project,later)
        if later["draft"] and revises_decision:
            later["status"] = "stale"
            later["review"] = None
            if project.get("discussion"):
                later.pop("mentor_question", None)
                later.pop("resume_question", None)
    if index <= 2:
        for version in project["versions"]:
            version["active"] = False


def apply_patch(project, index, patch, proof):
    step = project["steps"][index]
    save_draft(project, index, {**step["draft"], **patch})
    if project.get("discussion"):
        stored = {field:step["draft"][field] for field in patch}
        persist_decisions(project,index,stored,proof)
        step.setdefault("evidence",{}).update(proof)
        step["decision_conflicts"] = sorted(set(step.get("decision_conflicts",())) - patch.keys())


def prospective_project(project, index, plan):
    """Prepare once. The model and UI see the state that will actually commit.

    Only mutable project records are copied. The transcript is attached by
    the service once generation has succeeded and cancellation is ruled out.
    """
    result = dict(project)
    for name in ("steps","decisions","versions"):
        if name in project:
            result[name] = deepcopy(project[name])
    step = result["steps"][index]
    remember_unclassified(result,plan["unknown_decisions"])
    for target, patch in sorted(plan["patches"].items()):
        apply_patch(result,target,patch,plan["evidence"].get(target,{}))
    for target in plan["decision_conflicts"].keys() | plan["resolved_conflicts"].keys():
        other = result["steps"][target]
        other["decision_conflicts"] = sorted(
            (set(other.get("decision_conflicts", ())) - set(plan["resolved_conflicts"].get(target, ())))
            | set(plan["decision_conflicts"].get(target, ())))
    if plan["proposal"]:
        dismiss_proposal(result,step)
        step["proposal"] = plan["proposal"]
    if plan.get("accepted_part"):
        step["accepted_example"] = plan["accepted_part"]
    if "reasoning" in plan["patches"].get(index,{}):
        step.pop("accepted_example",None)
    return result
