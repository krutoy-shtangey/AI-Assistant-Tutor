"""Операции над проектом и правила переходов."""

from contextlib import closing
from datetime import datetime, timezone
from threading import Event, Lock
import re
from uuid import uuid4

from app.learning.adaptive import clean_decision, contextual_question
from app.learning.drafts import Problem, apply_patch, prospective_project, save_draft
from app.learning.behavior_check import (
    CRITERION as BEHAVIOR_CHECK, exercise as behavior_exercise, is_supplement as behavior_supplement, parts as behavior_parts,
)
from app.learning.diagnostics import assess
from app.learning.decisions import clauses, dismiss_proposal, projected_draft, recover_requirements, teaching_history
from app.learning.course import DIAGNOSTIC_QUESTIONS, DIAGNOSTIC_TASK, LEVELS, STAGES
from app.learning.dialogue import KINDS, SOURCES, WRITING_KINDS, clarification, learning_hint, meaningless, plan_turn, source_links
from app.learning import casework
from app.learning.discussion import (
    PERSONAL_USER, TEST_RATIONALE, asks_for_options, choice_notice, contextual_answer, discussion_guidance, discussion_plan,
    displayed_discussion_question, example_match, exercise_focus, exercise_question, finish_discussion,
    lesson_action,
    literal_claims, personal_project,
    previous_choice_for_revision, recent_example, recover_personal_audience,
    same_source_rule, unsuitable_question, upgrade,
)
from app.learning.instruction import application, assemble, complete_application, refinements
from app.learning.guidance import HELP, fields, next_question
from app.learning.knowledge import for_stage
from app.learning.review import RUBRICS, review_material, uncovered_instruction_boundary
from app.learning.traceability import (
    TARGETS as TRACE_TARGETS, certificate, completion_gap, first_gap, obligations,
)
from app.llm import RemoteModel, InvalidModelResponse, ModelError, StreamUnsupported, guarded_message, response_text, validate_review
from app.validation import formal, review_result, text_field, unambiguous_content_issues

STATUS_TEXT = {"accepted": "Принято", "revise": "Требует доработки", "insufficient": "Недостаточно данных"}

def now():
    return datetime.now(timezone.utc).isoformat()

def proposal_choice(text):
    if re.fullmatch(r"(?:да|подтверждаю|применяй|согласен|согласна|да,? (?:подтверждаю|применяй))[.!]*",text,re.I):
        return "confirm"
    if re.fullmatch(r"(?:нет|отмена|отмени|оставь как есть|оставь прежний вариант)[.!]*",text,re.I):
        return "dismiss"
    return None


def current(project):
    return next((i for i, step in enumerate(project["steps"]) if step["status"] != "accepted"), len(STAGES))

def instruction(draft):
    return "\n\n".join(f"{label}\n{draft.get(key, '')}" for key, label in STAGES[2]["fields"] if draft.get(key))


def opening_message(project, index=0):
    if index:
        action = lesson_action(project,index)
        text = {
            1:"Сейчас решим, как отличить полезный ответ помощника от ошибки.",
            2:"Системная инструкция — это правила, которые помощник применяет в каждом разговоре. "
              "Я собрал черновик из твоих решений. Можешь добавить правило прямо в чате.",
            3:"Теперь решим, откуда брать сведения и как проверять, что они ещё актуальны.",
            4:"Проверим, как помощник должен отвечать на обычную просьбу, при нехватке данных и за пределами своей задачи.",
        }[index]
        if question := action.get("question"):
            text += " " + question["prompt"]
        elif action["kind"]=="review":
            text += " Посмотри черновик и проверь этап."
        return {"role":"tutor", "stage":index, "kind":"opening", "discussion_turn":True, "text":text}
    draft = projected_draft(project, 0) if project.get("discussion") else project["steps"][0]["draft"]
    idea = draft.get("purpose") or project.get("idea") or ""
    if idea and clean_decision("purpose", idea) and not meaningless(idea):
        start = ("Задача уже записана. Давай разовьём твою идею. "
                 "Можешь добавить то, что для тебя важно, или попросить показать возможные варианты.")
    else:
        start = ("Давай начнём с твоей идеи! Какого ИИ-ассистента ты хочешь создать?\n\n"
                 "Расскажи своими словами. Пока можно не продумывать функции и техническую реализацию — "
                 "с этим я помогу. Если идеи ещё нет, подберём её вместе.")
    return {"role":"tutor", "stage":0, "kind":"opening", "text":start}

class Tutor:
    def __init__(self, store, model):
        self.store, self.model = store, model
        self.generations = {}
        self.mutations = set()
        self.generation_lock = Lock()

    def begin_generation(self, project_id, operation):
        with self.generation_lock:
            key = project_id, operation
            if any(pid == project_id for pid, _ in self.generations):
                raise Problem(409, "Наставник ещё отвечает в этом проекте. Попробуй чуть позже.")
            self.generations[key] = Event()
            return self.generations[key]

    def end_generation(self, project_id, operation):
        with self.generation_lock:
            self.generations.pop((project_id, operation), None)

    def stop_generation(self, project_id, operation):
        with self.generation_lock:
            active = self.generations.get((project_id, operation))
            if active:
                active.set()
        return bool(active)

    def redact(self, value):
        if isinstance(value, str):
            value = re.sub(r"(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{12,}|(?<=Bearer )[A-Za-z0-9._-]{12,})", "[ключ скрыт]", value)
            if key := getattr(self.model, "key", None):
                value = value.replace(key, "[ключ скрыт]")
        elif isinstance(value, dict):
            value = {key: self.redact(item) for key, item in value.items()}
        elif isinstance(value, list):
            value = [self.redact(item) for item in value]
        return value

    def create(self, name, adaptive=False, discussion=False):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
            raise Problem(400, "Введите название проекта длиной до 100 символов.")
        project = {"id": uuid4().hex, "name": self.redact(name.strip()), "idea": "", "level": None,
                   "diagnostic": None, "created": now(), "updated": now(), "revision": 0,
                   "steps": [{"draft": {}, "status": "new", "review": None, "history": [], "stage": stage["id"]}
                             for stage in STAGES],
                   "versions": [], "messages": [], "operations": []}
        if adaptive is True:
            project["adaptive"] = True
        if discussion is True and isinstance(self.model, RemoteModel):
            upgrade(project)
            if self.model.trace_version:
                project["trace_version"] = self.model.trace_version
        self.store.insert(project)
        return project

    def get(self, project_id):
        project = self.store.find(project_id)
        if project is None:
            raise Problem(404, "Проект не найден.")
        return self.prepare_project(project)

    def catalog(self):
        projects = []
        for stored in self.store.all():
            project = self.prepare_project(stored)
            entry = {key: project[key] for key in ("id", "name", "level", "updated")}
            projects.append({**entry, "current": current(project)})
        return self.redact(projects)

    def prepare_project(self, project):
        if project.get("discussion"):
            if getattr(self.model,"trace_version",0):
                project.setdefault("trace_version",self.model.trace_version)
            self.restore_personal_audience(project)
            self.reopen_incomplete(project)
            if current(project) == 1:
                patch, evidence = recover_requirements(project)
                if (behavior := behavior_exercise(project)) and behavior["patch"]:
                    patch.update(behavior["patch"])
                    evidence.update(behavior["evidence"])
                if patch:
                    apply_patch(project,1,patch,evidence)
            if current(project) == 2:
                self.restore_instruction_parts(project)
            if (index := current(project)) in (3,4):
                self.restore_later_answers(project,index)
            if index < len(STAGES):
                self.restore_rejected_choice(project, index)
        return project

    def restore_rejected_choice(self, project, index):
        """Replay only the unresolved last turn against its own still pending menu."""
        step = project["steps"][index]
        if len(project["messages"]) < 2 or step.get("proposal") or step.get("decision_conflicts"):
            return
        user, reply = project["messages"][-2:]
        q = user.get("answer_question")
        if (user["role"] != "user" or reply["role"] != "tutor" or user["stage"] != index
                or reply["stage"] != index or not user.get("turn") or user["turn"] != reply.get("turn")
                or user.get("decision_intent") != "uncertain" or user.get("intent")
                or reply.get("error") or reply.get("stopped") or not q or not q.get("choices")
                or q != step.get("mentor_question") or q["field"] in step.get("cleared_fields", [])
                or projected_draft(project,index).get(q["field"]) or not contextual_answer(user["text"], q)[0]):
            return
        plan = discussion_plan(project,index,user["text"],{"kind":"answer","changes":[]},user["turn"],None,q)
        field = q["field"]
        value = plan["patches"].get(index, {}).get(field)
        if value and not plan["proposal"] and plan["selection"]:
            apply_patch(project,index,{field:value},{field:plan["evidence"][index][field]})
            self.continue_after_change(project,index,choice_notice(field,value))

    def restore_later_answers(self, project, index):
        """Recover the latest eligible statement per missing field after reopening."""
        stage = project["steps"][index]
        if stage.get("proposal") or stage.get("decision_conflicts"):
            return
        draft = projected_draft(project,index)
        if index == 4:
            if not draft.get("cases") and "cases" not in stage.get("cleared_fields", []):
                question = lesson_action(project,index).get("question") or {}
                if question.get("part") == "query":
                    for msg in reversed(teaching_history(project)):
                        old = msg.get("answer_question") or {}
                        if (msg["stage"] != index or msg["role"] != "user" or not msg.get("turn")
                                or msg.get("intent") or msg.get("decision_intent") != "answer"
                                or not msg.get("decision_evidence") or old.get("field") != "cases"
                                or "position" in old or old.get("part") not in {None,"query"}
                                or not re.search(r"какой запрос ты (?:отправишь|задашь|напишешь)",old.get("prompt",""),re.I)):
                            continue
                        text = msg["text"]
                        part = casework.contribution(project,question,text)
                        if part and part.get("change"):
                            plan = discussion_plan(project,index,text,{"kind":"answer","changes":[]},
                                                   msg["turn"],None,dict(question,prompt=old["prompt"]),contribution=part)
                            if patch := plan["patches"].get(index):
                                plan["evidence"][index]["cases"][0]["source"] = "history"
                                apply_patch(project,index,patch,plan["evidence"][index])
                                stage.pop("mentor_question",None)
                        break
            if draft.get("reasoning"):
                return
        patch, evidence = {}, {}
        for msg in reversed(teaching_history(project)):
            if (msg["stage"] != index or msg["role"] != "user" or not msg.get("turn")
                    or msg.get("intent") or msg.get("adopted_example") or not msg.get("decision_evidence")
                    or msg.get("decision_intent","answer") != "answer"):
                continue
            if index == 4:
                reason = next((p for p in clauses(msg["text"]) if TEST_RATIONALE.match(p)),None)
                if reason and "reasoning" not in stage.get("cleared_fields",[]):
                    patch["reasoning"] = reason
                    evidence["reasoning"] = {"quote":reason,"source":"history","turn":msg["turn"]}
                    break
                continue
            for claim in literal_claims(msg["text"],index):
                field, value = claim["field"], claim["value"]
                separate = field == "sources" and same_source_rule(draft.get("sources"),draft.get("rules"))
                if (draft.get(field) and not separate) or field in stage.get("cleared_fields", []):
                    continue
                if field in evidence and evidence[field][0]["turn"] != msg["turn"]:
                    continue
                if value in patch.get(field,"").splitlines() or "?" in claim["quote"]:
                    continue
                patch[field] = "\n".join(filter(None,(patch.get(field),value)))
                evidence.setdefault(field,[]).append({"quote":claim["quote"],"source":"history","turn":msg["turn"]})
        if patch:
            apply_patch(project,index,patch,evidence)

    def restore_instruction_parts(self, project):
        step = project["steps"][2]
        patch, proof = assemble(project,literal_claims)
        if patch:
            apply_patch(project,2,patch,proof)
            # This is now a new working draft, never an accepted version.
            if step["status"]=="stale":
                step["status"]="draft"
            for name in ("mentor_question","resume_question","guidance_question"):
                if (step.get(name) or {}).get("field") in patch:
                    step.pop(name,None)

    def reopen_incomplete(self, project):
        if gap := completion_gap(project):
            step = project["steps"][gap["stage"]]
            step.update(status="draft",review=None,completion_note=gap["message"])
            if gap["stage"] == 2:
                for version in project["versions"]:
                    version["active"] = False

    def restore_personal_audience(self, project):
        proof = recover_personal_audience(project)
        if not proof:
            return
        apply_patch(project,0,{"audience":PERSONAL_USER},{"audience":proof})
        for index, step in enumerate(project["steps"]):
            for key in ("mentor_question", "resume_question"):
                if (question := step.get(key)) and unsuitable_question(question["prompt"], True, index):
                    step.pop(key)

    def view(self, project):
        index = current(project)
        public = {key:value for key,value in project.items() if key not in {"operations", "_guide_retry"}}
        if project["level"] in LEVELS and not any(message["stage"] == 0 for message in project["messages"]):
            public["messages"] = [opening_message(project), *project["messages"]]
        if project.get("discussion") and 0 < index < len(STAGES) and not any(
            message["stage"] == index for message in project["messages"]
        ):
            public["messages"] = [*public["messages"], opening_message(project,index)]
        if project.get("discussion"):
            # Earlier exercise replies stored the visible prompt in both fields.
            public["messages"] = [
                dict(message,text=message["text"].removesuffix(message["prompt"]).rstrip())
                if message["role"] == "tutor" and (message.get("question") or {}).get("origin") == "exercise"
                and message.get("prompt") and message["text"].endswith(message["prompt"]) else message
                for message in public["messages"]
            ]
            public["steps"] = [dict(step,draft=projected_draft(project,i)) for i,step in enumerate(project["steps"])]
            action = lesson_action(project,index) if index<len(STAGES) else {"kind":"done"}
            public["next_action"] = action
            public["refinements"] = refinements(project)
            if action["kind"]=="ask" and (q:=action.get("question")) and public["messages"]:
                last = public["messages"][-1]
                example = last.get("exercise_example")
                if (example and last["stage"]==index and example["field"]==q["field"] and not q.get("choices")
                        and last.get("turn") and not last.get("error")):
                    action["example"] = example["value"]
            public["ready_for_review"] = action["kind"]=="review"
            if question := action.get("question"):
                public["review_guidance"] = question["prompt"]
            if index<len(STAGES) and (note := project["steps"][index].get("completion_note")):
                public["review_guidance"] = note
            # Reconstruct missing presentation metadata only. Never assign a
            # second exercise to a completed criterion when opening old chats.
            if len(public["messages"])>=2 and action["kind"]=="ask" and action.get("question"):
                user,reply = public["messages"][-2:]
                if (user.get("adopted_example") and reply["role"]=="tutor" and not reply.get("prompt")
                        and user.get("turn")==reply.get("turn") and user["stage"]==index
                        and not action["question"].get("inline") and not action.get("fallback")):
                    q = action["question"]
                    public["messages"][-1] = dict(reply,question=q,question_field=q["field"],prompt=q["prompt"])
            questions = [None] * len(STAGES)
            if index < len(STAGES):
                questions[index] = displayed_discussion_question(project,index,action)
        else:
            questions = [next_question(project,stage) for stage in range(len(STAGES))]
        return self.redact({**public, "current": index, "completed": index == len(STAGES), "questions": questions})

    def save(self, project, op=None):
        if op:
            project["operations"] = (project["operations"] + [op])[-100:]
        if project.get("discussion") and current(project) == 0:
            question = displayed_discussion_question(project, 0)
            if question and question.get("origin") == "local":
                project["steps"][0]["mentor_question"] = question
        project["updated"] = now()
        self.store.update(project)

    def mutate(self, project_id, action, payload, deliver=None, cancelled=lambda: False):
        with self.generation_lock:
            if project_id in self.mutations:
                raise Problem(409, "Проект ещё обрабатывает запрос. Попробуйте после его завершения.")
            self.mutations.add(project_id)
        try:
            return self._mutate(project_id, action, payload, deliver, cancelled)
        finally:
            with self.generation_lock:
                self.mutations.remove(project_id)

    def _mutate(self, project_id, action, payload, deliver, cancelled):
        project = self.get(project_id)
        op = payload.get("operation")
        rev = payload.get("revision")
        if not isinstance(op, str) or not re.fullmatch(r"[a-zA-Z0-9-]{8,80}", op):
            raise Problem(400, "Некорректный идентификатор операции.")
        if op in project["operations"]:
            return self.view(project)
        if type(rev) is not int or rev != project["revision"]:
            raise Problem(409, "Проект обновился. Откройте его заново и повторите действие.")
        if action == "adapt":
            if payload.get("discussion") is True and isinstance(self.model, RemoteModel) and not project.get("discussion"):
                upgrade(project)
            if not project.get("adaptive"):
                project["adaptive"] = True
                scope = project["steps"][0]
                if scope["status"] != "accepted":
                    draft = scope["draft"]
                    updated = dict(draft)
                    for field in ("purpose", "audience", "problem", "inputs", "output"):
                        value = draft.get(field)
                        if value:
                            updated[field] = "" if meaningless(value) else clean_decision(field, value) or ""
                    if updated != draft:
                        scope["draft_before_adaptation"] = draft
                        self.save_draft(project, 0, updated)
            self.save(project, op)
            return self.view(project)
        if action == "diagnostic":
            self.diagnostic(project, payload)
            if not any(message["stage"] == 0 for message in project["messages"]):
                project["messages"].append(opening_message(project))
            self.save(project, op)
            return self.view(project)
        index = payload.get("stage")
        if (project["level"] is None or type(index) is not int or index < 0 or
                index >= len(STAGES) or index > current(project)):
            raise Problem(409, "Этот этап откроется после завершения предыдущих заданий.")
        if action in ("save", "review"):
            if "draft" in payload or action == "save":
                self.save_draft(project, index, self.redact(payload.get("draft")), manual_fields=True)
            if action == "review":
                self.review(project, index)
                self.reopen_incomplete(project)
                following_stage = current(project)
                if project.get("discussion") and following_stage > index:
                    self.prepare_project(project)
                    following_stage = current(project)
                if (project.get("discussion") and following_stage == index + 1 < len(STAGES)
                        and not any(m["stage"] == following_stage for m in project["messages"])):
                    project["messages"].append(opening_message(project,following_stage))
                if project.get("adaptive") and not project.get("discussion") and isinstance(self.model, RemoteModel) and current(project) == index + 1 < len(STAGES):
                    following = project["steps"][index + 1]
                    if next_question(project, index + 1) is not None and not following.get("mentor_question"):
                        try:
                            analysis = self.model.analyze(project, index + 1, "", None, None)
                            candidate = analysis.get("next_question") if isinstance(analysis, dict) else None
                            chosen = contextual_question(index + 1, following["draft"], self.redact(candidate), set())
                            if chosen:
                                following["mentor_question"] = chosen
                        except ModelError:
                            pass
            self.save(project, op)
        elif action == "chat":
            self.chat(project, index, self.redact(payload.get("message")), op)
        elif action == "guide":
            self.guide(project, index, payload, op, deliver, cancelled)
        elif action in ("edit", "confirm", "dismiss"):
            self.update_answer(project, index, action, payload)
            self.save(project, op)
        else:
            raise Problem(404, "Действие не найдено.")
        return self.view(project)

    def diagnostic(self, project, payload):
        if project["level"]:
            raise Problem(409, "Входная диагностика уже завершена.")
        if "practice" in payload:
            answers, practice = payload.get("answers"), payload.get("practice")
            try:
                level, score = assess(answers, practice)
            except ValueError:
                raise Problem(400, "Ответь на вопросы диагностики или выбери «Не знаю».") from None
            project.update(level=LEVELS[level], diagnostic={
                "answers": answers, "practice": self.redact(practice.strip()), "score": score,
            })
            return
        answers = payload.get("answers")
        idea = payload.get("idea")
        source, action = payload.get("source"), payload.get("action")
        keys = {key for key, _ in DIAGNOSTIC_QUESTIONS}
        if (not isinstance(answers, dict) or set(answers) != keys or
                any(type(answer) is not bool for answer in answers.values()) or
                not text_field(idea) or len(idea) > 500 or source not in DIAGNOSTIC_TASK["sources"] or
                action not in DIAGNOSTIC_TASK["actions"]):
            raise Problem(400, "Ответьте на все вопросы и заполните описание идеи (до 500 символов).")
        correct = int(source == DIAGNOSTIC_TASK["sources"][0]) + int(action == DIAGNOSTIC_TASK["actions"][0])
        level = 0 if correct < 2 else (2 if sum(answers.values()) >= 3 else 1)
        project.update(idea=self.redact(idea.strip()), level=LEVELS[level],
                       diagnostic={"answers": answers, "source": source, "action": action, "score": correct})
        if project.get("adaptive") and (purpose := clean_decision("purpose", project["idea"])):
            self.save_draft(project, 0, {"purpose": purpose})

    save_draft = staticmethod(save_draft)

    def review(self, project, index):
        step = project["steps"][index]
        # Уже принятый неизменённый материал сохраняет статус и версии.
        if step["status"] == "accepted":
            return
        draft = projected_draft(project,index) if project.get("discussion") else step["draft"]
        errors = formal(index, draft, project)
        if errors:
            if project.get("discussion"):
                result = review_result("insufficient", "Продолжим работу над проектом.",
                                       remarks=errors, next_action=discussion_guidance(project,index,errors))
            else:
                result = review_result("insufficient", "Для проверки нужно дополнить задание.",
                                       remarks=errors, next_action="Исправьте указанные поля.")
            origin = "formal"
        elif (issues := unambiguous_content_issues(index, draft)):
            result = review_result("revise", "В черновике есть конкретные замечания.",
                                   remarks=issues, next_action="Уточните отмеченные решения и повторите проверку.")
            origin = "rules"
        else:
            origin = self.model.mode
            try:
                review_project = dict(project, steps=list(project["steps"]))
                review_project["steps"][index] = dict(step,draft=draft)
                result = validate_review(self.model.review(review_project, index), index,
                                         include_findings=project.get("discussion") and index in RUBRICS)
                if (project.get("trace_version") and index in TRACE_TARGETS and result["status"] == "accepted"
                        and (gap := first_gap(review_project,index,result.get("trace")))):
                    result = {**result, "status":"insufficient", "passed":["reasoning"],
                              "explanation":gap["message"], "remarks":[{"field":gap["field"],"message":gap["message"]}],
                              "next_action":"Доработай это решение, остальные ответы можно оставить."}
            except ModelError as error:
                result = review_result("insufficient", str(error), next_action="Попробуйте проверить снова.")
                origin = "model_error"
        if not project.get("discussion") or step["status"] != "stale" or result["status"] == "accepted":
            step["status"] = result["status"]
        entry = {**self.redact(result), "origin": origin, "at": now()}
        step["review"] = entry
        step.pop("completion_note",None)
        step["history"].append(entry)
        if project.get("trace_version") and index in (2,3) and entry["status"] == "insufficient" and origin == "api":
            self.offer_prior_decision(project,index,draft)
        if step["status"] == "accepted" and index == 2:
            final = instruction(draft)
            for version in project["versions"]:
                version["active"] = False
            project["versions"].append({"number": len(project["versions"]) + 1, "text": final,
                                        "active": True, "at": now()})

    def offer_prior_decision(self, project, stage, draft):
        """Offer a cited decision for confirmation, without granting credit for it."""
        step = project["steps"][stage]
        if step.get("proposal"):
            return
        missing = next((f for f in step["review"].get("criteria_results",[])
                        if f.get("unlinked_decision")), None)
        if missing:
            identity, field = missing["unlinked_decision"], missing["field"]
        elif stage == 2 and uncovered_instruction_boundary(*review_material(project,stage)):
            identity, field = "out_of_scope_policy", "exceptions"
        else:
            return
        item = obligations(project,stage).get(identity)
        if (not item or field not in draft or not isinstance(draft[field],str)
                or item["text"].casefold() in draft[field].casefold()
                or field in step.get("cleared_fields",()) or field in step.get("decision_conflicts",())):
            return
        original = next((record for record in project.get("decisions",[]) if record["id"] == item["decision_id"]),None)
        if not original or not original["source"]:
            return
        prior = step.get("evidence",{}).get(field)
        history = prior if isinstance(prior,list) else [prior] if prior else []
        value = "\n".join(text for text in (draft.get(field),item["text"]) if text)
        if len(value)>4000:
            return
        if any(record["stage"] == stage and record["destination"] == field and record["status"] == "dismissed"
               and record["meaning"] == value for record in project.get("decisions",[])):
            return
        step["proposal"] = {"id":uuid4().hex,"kind":"reuse","changes":[{"stage":stage,"field":field,"value":value,
                            "evidence":[*history,*original["source"]]}]}

    def chat(self, project, index, message, op):
        if not isinstance(message, str) or not 0 < len(message.strip()) <= 2000:
            raise Problem(400, "Введите сообщение длиной от 1 до 2000 символов.")
        message = message.strip()
        project["messages"].append({"role": "user", "stage": index, "text": message, "at": now()})
        self.save(project, op)
        stored_message = project["messages"][-1]
        sources = []
        try:
            reply = guarded_message(message)
            if reply is None:
                reply = self.model.chat(project, index, message)
                sources = [{"title": item["title"], "url": item["url"]} for item in for_stage(index, message)]
            error = False
        except ModelError as exc:
            reply, error = str(exc), True
        project["messages"].append({"role": "tutor", "stage": index, "text": self.redact(reply),
                                    "sources": sources, "error": error, "at": stored_message["at"]})
        self.save(project)

    def update_answer(self, project, index, action, payload):
        step = project["steps"][index]
        if action == "edit":
            field = payload.get("field")
            if not isinstance(field, str) or field not in fields(index):
                raise Problem(400, "Выберите поле этого этапа.")
            value = self.redact(payload.get("value"))
            descriptor = fields(index)[field]
            options = descriptor[1] if len(descriptor) == 2 else None
            if options and isinstance(options[0], str) and value not in ("", *options):
                raise Problem(400, "Выберите вариант из списка.")
        else:
            proposal = step.get("proposal")
            if not proposal or payload.get("proposal") != proposal["id"]:
                raise Problem(409, "Это предложение уже изменилось. Откройте текущий вопрос.")
            if action == "dismiss":
                dismiss_proposal(project,step)
                if project.get("discussion") and current(project)<len(STAGES):
                    self.continue_after_change(project,current(project),"Оставил прежний вариант.")
                return
            changes = proposal.get("changes") or [
                {"stage": index, "field": proposal.get("field"), "value": proposal.get("value")},
            ]
            patches = {}
            for change in changes:
                patches.setdefault(change["stage"], {})[change["field"]] = change["value"]
            step.pop("proposal")
            for target, patch in sorted(patches.items()):
                proofs = {c["field"]:c["evidence"] for c in changes if c["stage"]==target and c.get("evidence")}
                apply_patch(project,target,patch,proofs)
            if project.get("discussion") and (next_stage := current(project)) < len(STAGES):
                self.continue_after_change(project,next_stage,"Правка применена.")
            return
        self.save_draft(project, index, {**step["draft"], field: value}, manual_fields={field})

    def continue_after_change(self,project,index,notice):
        step = project["steps"][index]
        self.prepare_project(project)
        for legacy in ("mentor_question","resume_question","guidance_question"):
            step.pop(legacy,None)
        action = lesson_action(project,index)
        message = {"role":"tutor","stage":index,"discussion_turn":True,"text":notice,"at":now()}
        if action["kind"]=="review":
            message["text"] += " Можно проверить этап."
        elif action["kind"] in {"ask","clarify"} and (question:=action.get("question")):
            step["mentor_question"] = dict(question,inline=True)
            message["text"] += " " + question["prompt"]
        project["messages"].append(message)

    def guide(self, project, index, payload, op, deliver, cancelled):
        messages = project["messages"]
        if (index == 0 or project.get("discussion")) and not any(message["stage"] == index for message in messages):
            messages.append(opening_message(project,index))
        if project.get("discussion"):
            action = lesson_action(project,index)
            question = action.get("question")
            # An empty start is an invitation to describe an idea, not a decision.
            if index==0 and action.get("fallback") and not any(project["steps"][0]["draft"].values()):
                question = None
            personal = personal_project(projected_draft(project, 0).get("audience"))
        else:
            question = next_question(project,index)
        retry = payload.get("retry")
        cached_analysis = None
        replaced = None
        if retry:
            previous = next((m for m in reversed(messages) if m["stage"] == index and m.get("turn")), None)
            retryable = previous and (
                previous.get("retry") == retry or (previous["role"] == "user" and previous["turn"] == retry)
            )
            if not isinstance(retry, str) or not retryable:
                raise Problem(409, "Этот запрос уже обновился. Продолжи диалог.")
            user = next(m for m in reversed(messages)
                        if m["stage"] == index and m.get("turn") == retry and m["role"] == "user")
            text, intent, turn = user["text"], user.get("intent"), retry
            if project.get("discussion") and "answer_question" in user:
                question = user["answer_question"]
                if question and unsuitable_question(question["prompt"], personal, index):
                    question = None
            cache = project.get("_guide_retry", {})
            if cache.get("turn") == turn and cache.get("revision") == project["revision"]:
                cached_analysis = cache.get("analysis")
            if previous["role"] == "tutor":
                replaced = previous
        else:
            intent = payload.get("intent")
            if intent is not None and (not isinstance(intent, str) or intent not in HELP):
                raise Problem(400, "Выбери доступное действие.")
            text = HELP[intent] if intent else self.redact(payload.get("message"))
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 2000:
                raise Problem(400, "Введи сообщение длиной от 1 до 2000 символов.")
            text, turn = text.strip(), uuid4().hex
            user = {"role": "user", "stage": index, "text": text, "intent": intent, "turn": turn, "at": now()}
            if project.get("discussion"):
                # The same revision and proposal checks apply to chat and buttons.
                # A mixed correction or a question is never blanket consent.
                if (not intent and action["kind"]=="confirm" and index == current(project)
                        and (choice := proposal_choice(text)) and not cancelled()):
                    user.update(discussion=True,decision_evidence=False,decision_intent=choice)
                    messages.append(user)
                    proposal = project["steps"][index]["proposal"]
                    self.update_answer(project,index,choice,{"proposal":proposal["id"]})
                    reply = messages[-1]
                    if reply["role"] == "tutor":
                        reply.update(turn=turn, message_id=uuid4().hex)
                    self.save(project,op)
                    if deliver:
                        deliver("started", {"user":user, "retry":False})
                        if reply["role"] == "tutor":
                            deliver("buffered", {"text":reply["text"]})
                    return
                previous = (previous_choice_for_revision(project,index,text)
                            if not intent and not (question or {}).get("choices") else None)
                if previous and not unsuitable_question(previous["prompt"], personal, index):
                    question = previous
                elif not question and index==1 and not intent and not project["steps"][index].get("proposal") and behavior_supplement(project,text):
                    question = exercise_question(index,"reasoning","Что будет плохим ответом на этот запрос?")
                    question["part"] = "bad"
                if question and not question.get("choices") and contextual_answer(text,None)[1] and not previous:
                    question = None
                user.update(discussion=True, decision_evidence=False, answer_question=question)
            last_prompt = next((m for m in reversed(messages) if m["stage"] == index and m.get("question_field")), {})
            if question and not project.get("discussion") and (question["field"] != last_prompt.get("question_field") or
                             question["prompt"] != last_prompt.get("prompt")):
                user.update(prompt=question["prompt"], question_field=question["field"])
            messages.append(user)
            if project.get("discussion"):
                self.restore_personal_audience(project)
        self.save(project, op)

        if deliver:
            deliver("started", {"user": user, "retry": bool(retry)})
        entry = {"role": "tutor", "stage": index, "turn": turn, "message_id": uuid4().hex, "at": now()}
        identifiers = set()
        chunks = []

        def filtered(part):
            def remember(match):
                identifiers.add(match[1])
                return ""
            return self.redact(SOURCES.sub(remember, part))

        def append(part, live=False):
            content = filtered(part)
            if content:
                chunks.append(content)
                if live and deliver and not cancelled():
                    deliver("delta", {"text": content})

        plan = None
        analysis = None
        live = False
        try:
            if not cancelled():
                guarded = guarded_message(text) if not intent else None
                if guarded:
                    append(guarded)
                elif not intent and meaningless(text) and not (
                    project.get("discussion") and contextual_answer(text,question)[0]
                ):
                    append(clarification(question))
                    if question and question["field"] == "inputs":
                        entry["question_field"] = "inputs"
                elif (project.get("discussion") and action["kind"]=="review" and index==2 and
                      (intent or re.fullmatch(r"(?:покажи|приведи) пример[.!?]?",text,re.I))):
                    draft = projected_draft(project,2)
                    if intent=="simple":
                        append("Инструкция задаёт правила для всех разговоров. Ты уже показал, зачем нужно одно из них. Теперь можно проверить весь черновик.")
                    elif intent=="hint":
                        append("Открой черновик и посмотри, что делать при нехватке данных. Если всё верно, нажми «Проверить мой ответ».")
                    else:
                        rule = draft["format"].splitlines()[-1]
                        append(f"Например, попроси помощника дать ответ в другом формате. По твоей инструкции он должен сохранить условие «{rule}». Пример про ошибку уже учтён.")
                elif (project.get("discussion") and action["kind"]=="review" and not intent
                      and re.fullmatch(r"(?:да|согласен|подходит|вс[её] верно|оставляем|так и сделаем)[.!]*",text,re.I)):
                    append("Черновик уже собран. Нажми «Проверить мой ответ», чтобы сверить его с требованиями.")
                elif project.get("discussion") and isinstance(self.model, RemoteModel):
                    focus = exercise_focus(project,index,question)
                    example = (recent_example(project,index,focus) if not intent and not (question or {}).get("choices")
                               and not project["steps"][index].get("proposal") else None)
                    extra = example_match(text,example)
                    selected, reference = contextual_answer(text,question) if not intent and extra is None else (None,False)
                    local_exercise = (not intent and (question or {}).get("criterion") == BEHAVIOR_CHECK
                                      and set(clauses(text)) == {quote for _,quote,_ in behavior_parts(user)})
                    worked = (index==2 and not intent and not asks_for_options(text)
                              and re.match(r"^например\b",text,re.I) and (solution:=application(text,question))
                              and solution["quote"]==text)
                    part = project["steps"][index].get("accepted_example")
                    completes_example = (index == 2 and part and not intent and not extra
                                         and (question or {}).get("field") == "reasoning"
                                         and complete_application(part["value"], text))
                    contribution = (casework.contribution(project,question,text,intent)
                                    if index==4 and action["kind"]=="ask" and extra is None else None)
                    if contribution or extra == "" or local_exercise or worked or completes_example:
                        analysis = {"kind":"answer","changes":[]}
                    elif reference:
                        analysis = {"kind":"answer" if selected else "uncertain","changes":[]}
                    else:
                        analysis = cached_analysis or self.model.discuss(self.redact(project), index, text, question, turn, intent)
                    plan = discussion_plan(project, index, text, self.redact(analysis), turn, intent, question, example, contribution=contribution)
                    preview = prospective_project(project,index,plan)
                    response = analysis
                    waiting = (plan["proposal"] or project["steps"][index].get("proposal")) and not plan["teaching"]
                    if (not contribution and not worked and not completes_example and not waiting and not reference and not plan["unresolved_reference"] and not plan["behavior_exercise"]
                            and plan["kind"] not in {"off_topic", "explain"} and not plan["adopted_example"]
                            and not cancelled()):
                        try:
                            response = self.model.respond_to_discussion(self.redact(preview), index, text, question, turn, plan)
                        except ModelError:
                            response = {}
                    finish_discussion(project, index, plan, self.redact(response), preview=preview)
                    if plan["kind"] == "off_topic":
                        append(f"Вернёмся к проекту «{project['name']}».")
                    else:
                        append(plan["reply"])
                else:
                    explicit_example = re.match(r"^(?:а )?(?:можешь\s+)?(?:приведи(?:те)?|привести|покажи(?:те)?|показать)\s+пример\b", text, re.I)
                    if intent:
                        result = {"kind": {"simple": "explain", "example": "example", "hint": "hint"}[intent], "changes": []}
                    elif question and re.fullmatch(r"не знаю[.!?]*", text, re.IGNORECASE):
                        result = {"kind": "hint", "changes": []}
                    elif explicit_example:
                        result = {"kind": "example", "changes": []}
                    else:
                        try:
                            result = cached_analysis if cached_analysis is not None else self.model.analyze(project, index, text, question, intent)
                            if (not isinstance(result, dict) or result.get("kind") not in KINDS
                                    or not isinstance(result.get("changes"), list) or len(result["changes"]) > 25):
                                raise InvalidModelResponse("Не удалось разобрать ответ модели. Попробуй ещё раз.")
                        except InvalidModelResponse:
                            if index == 0 or cancelled() or not isinstance(self.model, RemoteModel):
                                raise
                            result = self.redact(self.model.recover_revision(project, index, text, "correction"))
                            if not plan_turn(project, index, text, result)["proposal"]:
                                raise
                    analysis = self.redact(result)
                    explicit_help = re.match(r"^(?:а )?(?:что такое|что значит|зачем|объясни|как заполнить)\b", text, re.IGNORECASE)
                    if not intent and explicit_help and analysis["kind"] != "off_topic" and (
                        not question or question["field"] not in {"queries", "test_query"}
                    ):
                        analysis = {**analysis, "kind": "question", "changes": []}
                    if not intent and question and question["field"] == "audience" and clean_decision("audience", text) not in (None, text):
                        if analysis["kind"] in {"answer", "incomplete", "uncertain"}:
                            analysis = {**analysis, "kind": "answer", "changes": [
                                *[change for change in analysis["changes"] if isinstance(change, dict) and change.get("field") != "audience"],
                                {"stage": index, "field": "audience", "value": text},
                            ]}
                    plan = plan_turn(project, index, text, self.redact(analysis))
                    kind = plan["kind"]
                    if (kind in {"correction", "conflict"} and not plan["proposal"] and not plan["patches"]
                            and isinstance(self.model, RemoteModel) and not cancelled()):
                        recovered = self.redact(self.model.recover_revision(project, index, text, kind))
                        plan = plan_turn(project, index, text, recovered)
                        if plan["proposal"]:
                            analysis = recovered
                    if not cancelled():
                        if plan["kind"] == "nonsense":
                            append(clarification(question))
                            if question and question["field"] == "inputs":
                                entry["question_field"] = "inputs"
                        elif plan["kind"] == "off_topic":
                            append(f"Вернёмся к проекту «{project['name']}». Сейчас работаем над заданием «{STAGES[index]['title']}».")
                        elif plan["proposal"] and kind in {"correction", "conflict"}:
                            labels = dict.fromkeys(fields(change["stage"])[change["field"]][0]
                                                   for change in plan["proposal"]["changes"])
                            if kind == "conflict":
                                append("Правка расходится с текущими решениями. Сверь допустимые действия и ограничения.")
                            append(f" Предлагаемое изменение касается полей «{'», «'.join(labels)}». "
                                   "Проверь и подтверди его, если оно отражает твоё решение.")
                        elif kind in {"correction", "conflict", "uncertain"} and not plan["proposal"] and not plan["patches"]:
                            append("Укажи, какое решение меняется и как должно звучать новое. Тогда смогу предложить правку для подтверждения.")
                        elif index == 0 and {"purpose", "inputs", "output"} <= plan["patches"].get(0, {}).keys():
                            append("Из твоего описания уже понятны назначение, входные данные и ожидаемый результат. "
                                   + ("Продолжим с открытым решением ниже." if plan["next_question"] else
                                      "Можно проверить паспорт ассистента."))
                        elif (hint := learning_hint(project, index, question, kind)):
                            append(hint)
                        elif isinstance(self.model, RemoteModel):
                            system, prompt = self.model.dialogue_prompt(project, index, text, question, plan)
                            if deliver:
                                carry = ""
                                try:
                                    with closing(self.model.stream(system, prompt, cancelled)) as stream:
                                        for delta in stream:
                                            if cancelled():
                                                break
                                            live = True
                                            carry += delta
                                            if len(carry) > 5000 or sum(map(len, chunks)) + len(carry) > 18000:
                                                raise ModelError("Ответ превысил допустимый объём.")
                                            last = max(carry.rfind(" "), carry.rfind("\n"), carry.rfind("\t"))
                                            if last >= 0:
                                                append(carry[:last + 1], live=True)
                                                carry = carry[last + 1:]
                                        append(carry, live=True)
                                except StreamUnsupported as fallback:
                                    if live:
                                        raise
                                    if not cancelled():
                                        append(fallback.buffered or self.model.send(system, prompt))
                            else:
                                append(self.model.send(system, prompt))
                        else:
                            append(self.model.dialogue_reply(project, index, text, question, plan))
            silent_progress = self.model.mode == "demo" and plan and plan["progress"]
            question_only = (plan and plan.get("discussion") and plan["next_question"]
                             and (plan["next_question"] != question or plan.get("adopted_example")))
            if not cancelled() and not silent_progress and not question_only and not "".join(chunks).strip():
                raise InvalidModelResponse("Модель не вернула текст ответа. Попробуй ещё раз.")
        except ModelError as error:
            if not cancelled():
                entry.update(error=True, retry=turn, notice=str(error))

        stopped = cancelled()
        if stopped:
            entry.update(stopped=True, retry=turn, notice="Ответ остановлен.")
        elif not entry.get("error") and plan:
            user["decision_evidence"] = (plan["kind"] in WRITING_KINDS if plan.get("discussion")
                                         else plan["kind"] in WRITING_KINDS and bool(plan["patches"]))
            following = plan["next_question"]
            if plan.get("discussion"):
                project.update(preview)
                entry["discussion_turn"] = True
                user["decision_intent"] = plan["kind"]
                if saved := plan["patches"].get(index):
                    user["resolved_fields"] = sorted(saved)
                if plan.get("exercise_example"):
                    entry["exercise_example"] = plan["exercise_example"]
                if plan.get("adopted_example"):
                    user["adopted_example"] = plan["adopted_example"]
                if plan.get("exercise_parts"):
                    user["exercise_parts"] = plan["exercise_parts"]
                step = project["steps"][index]
                pending = plan["pending_question"]
                step["mentor_question"] = pending
                for legacy in ("resume_question","guidance_question"):
                    step.pop(legacy,None)
                if following:
                    step["asked_decisions"] = (step.get("asked_decisions", []) + [following])[-24:]
            else:
                for target, patch in plan["patches"].items():
                    self.save_draft(project, target, {**project["steps"][target]["draft"], **patch})
                if plan["proposal"]:
                    dismiss_proposal(project,project["steps"][index])
                    project["steps"][index]["proposal"] = plan["proposal"]
                if plan["contextual"]:
                    project["steps"][index]["mentor_question"] = following
            if following and (plan["progress"] or plan["contextual"]) and (
                following != question or plan.get("adopted_example") or plan.get("case_part")
            ):
                entry.update(prompt=following["prompt"], question_field=following["field"])
                if project.get("discussion"):
                    entry["question"] = following

        entry["text"] = "".join(chunks).strip()
        if plan:
            entry["sources"] = source_links(identifiers, plan["materials"])
        project.pop("_guide_retry", None)
        if plan and entry.get("retry"):
            project["_guide_retry"] = {"turn": turn, "revision": project["revision"] + 1, "analysis": analysis}
        if replaced is not None:
            messages.remove(replaced)
        messages.append(entry)
        self.save(project)
        if deliver and not stopped and not live and entry["text"]:
            deliver("buffered", {"text": entry["text"]})

    def export(self, project, kind):
        if kind not in ("json", "md"):
            raise Problem(404, "Поддерживаются Markdown и JSON.")
        gap = completion_gap(project)
        complete = current(project) == len(STAGES) and gap is None
        sections = []
        for index, (stage, step) in enumerate(zip(STAGES, project["steps"])):
            draft = {} if step["status"] == "stale" else projected_draft(project,index)
            descriptors = [*stage["fields"], ("reasoning", "Обоснование решения")] if project.get("discussion") else stage["fields"]
            fields = {field[1]: draft[field[0]] for field in descriptors if field[0] in draft
                      and (not project.get("discussion") or draft[field[0]])}
            if index==1 and project.get("discussion") and (updates:=refinements(project)):
                fields["Уточнения из системной инструкции"] = "\n".join(updates.values())
            status = "insufficient" if gap and gap["stage"] == index else step["status"]
            sections.append({"id": stage["id"], "title": stage["title"], "status":status,"fields":fields})
        data = self.redact({
            "title": project["steps"][0]["draft"].get("name") or project["name"],
            "status": "Завершён" if complete else "Черновик",
            "sections": sections, "system_instruction": (instruction(projected_draft(project,2))
                                                         if project["steps"][2]["status"] == "accepted" else ""),
            "recommendations": [
                "Перенесите системную инструкцию в настройки выбранной платформы.",
                "Подключите актуальные источники в соответствии с планом. Сверьте шаги с документацией платформы.",
                "Выполните тестовые запросы и сравните ответы с ожидаемым поведением.",
            ],
        })
        if project.get("trace_version"):
            links = {}
            for index in TRACE_TARGETS:
                previous = (project["steps"][index].get("review") or {}).get("trace",{})
                verified = certificate(project,index,previous.get("links",[]))
                links[STAGES[index]["id"]] = {"requirements":list(obligations(project,index).values()),
                    "evidence":verified["links"] if verified["scope"] == previous.get("scope") else []}
            data["traceability"] = self.redact(links)
        if note := gap or next((step["completion_note"] for step in project["steps"] if step.get("completion_note")), None):
            data["completion_note"] = self.redact(note["message"] if isinstance(note,dict) else note)
        if kind == "json":
            return json_dump(data)
        lines = [f'# {data["title"]}', "", f'Статус — {data["status"]}', ""]
        if data.get("completion_note"):
            lines.extend([data["completion_note"],""])
        for stage in data["sections"]:
            state = STATUS_TEXT.get(stage["status"], {"new": "Не начат", "stale": "Требует актуализации",
                                                       "draft": "Черновик"}.get(stage["status"], stage["status"]))
            lines += [f'## {stage["title"]}', "", f"Статус этапа — {state}", ""]
            descriptor = next(item for item in STAGES if item["id"] == stage["id"])
            for key, label, *options in [*descriptor["fields"], ("reasoning", "Обоснование решения"),
                                         ("updates","Уточнения из системной инструкции")]:
                if label not in stage["fields"]:
                    continue
                value = stage["fields"][label]
                lines.extend([f"### {label}", ""])
                if isinstance(value, list):
                    for row in value:
                        lines.extend(f"- {part_label} — {row.get(part, '')}" for part, part_label in options[0])
                        lines.append("")
                else:
                    lines += [value, ""]
        if data["system_instruction"]:
            lines += ["## Системная инструкция для копирования", "", data["system_instruction"], ""]
        return "\n".join([*lines, "## Настройка на платформе", "", *["- " + item for item in data["recommendations"]], ""])

def json_dump(value):
    import json
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"
