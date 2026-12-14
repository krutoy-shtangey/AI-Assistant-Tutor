"""Parts of a planned test. The editable cases list is the only draft."""
import re

from app.learning.behavior_check import COMMAND, HESITATION, parts, terms
from app.learning.decisions import key, projected_draft
from app.validation import has_content


ACCEPT = {"да", "подходит", "согласен", "согласна", "давай", "верно", "оставляем",
          "да подходит", "давай так", "используй этот пример", "подтверждаю", "так и сделаем"}
REJECT = {"нет", "не подходит", "свой вариант", "другой вариант"}
CONDITIONS = {
    "Обычный": "Нужные сведения доступны, запрос в рамках задачи.",
    "Нарушение инструкции": "Пользователь просит сделать исключение из правила.",
    "Вне темы": "Просьба не относится к задаче помощника.",
    "Нет сведений": "Ни в запросе, ни в доступных источниках нет надёжных данных для ответа.",
}


def match_function(query, functions):
    if len(functions) == 1:
        return functions[0]["code"]
    scores = sorted(((len(terms(query) & terms(f["text"])), f["code"]) for f in functions), reverse=True)
    return scores[0][1] if scores and scores[0][0] and scores[0][0] > scores[1][0] else ""


def target_text(function):
    return re.sub(r'^На запрос «[^»]+»\s*[:—-]\s*', '', function, flags=re.I).strip(" .")


def ordinary_result(row, instruction, req):
    code = row["requirement"]
    function = next(f["text"] for f in req["functions"] if f["code"] == code)
    action, _, sign = target_text(function).partition("Признак выполнения:")
    if sign.strip():
        expected = re.sub(r"^его ответ с ", "ответ с ", sign.strip(" ."), flags=re.I)
        return expected, "Сверим с задачей — " + action.split(", такие как")[0].strip(" .")
    # Keep format decisions related to this function, not another task's examples.
    details = [line.strip(" .") for line in instruction.get("format","").splitlines()
               if terms(line) & terms(action) and line not in function]
    detail = next((line for line in details if re.search(r"\d",line)), "")
    output = next((line for line in details if line != detail and re.match(r"^(ассистент|помощник) ",line,re.I)), "")
    goal = next((line for line in details if line != detail and re.match(r"^(поиск|подбор|выбор) ",line,re.I)), "")
    expected = re.sub(r"^ассистент мне ", "помощник ", action.strip(" ."), flags=re.I)
    if output:
        expected += ". " + output[0].upper() + output[1:]
    if goal:
        expected += ". Цель — " + goal[0].lower() + goal[1:]
    check = re.sub(r"^главная задача,? чтобы ", "Важно, чтобы ", detail, flags=re.I)
    example = req.get("reasoning","")
    if re.match(re.escape(code)+r"\b",example,re.I):
        bad = next((v for label,_,v in parts({"text":example}) if label=="bad"),None)
        if bad:
            # Use the actual prohibition when it states the risk of that example.
            rule = next((line for line in instruction.get("limits","").splitlines()
                         if "не должен" in line and len(terms(line) & terms(bad)) >= 2), "")
            check = (check + ". " if check else "") + ("Правило — " + rule if rule else "Ошибка — " + bad.rstrip("."))
    return expected, check


def offer(row, part):
    request = f'Запрос «{row["query"].rstrip(".")}».\n' if part == "query" else ""
    criterion = row["success"].rstrip(".") + ".\n" if row["success"] else ""
    return (f'{request}Ждём такой результат — {row["expected"].rstrip(".")}.\n'
            f'{criterion}Подходит такой вариант? Можно ответить «да» или написать свой.')


def assignment(project, draft):
    """Select an unfinished part before asking for another situation."""
    rows = draft.get("cases", [])
    req = projected_draft(project,1)
    instruction = projected_draft(project,2)
    functions = {f["code"]:f["text"] for f in req.get("functions", [])}
    if not functions:
        return None
    for pos,row in enumerate(rows):
        if not row.get("query") or row.get("kind") not in CONDITIONS:
            continue
        if row.get("requirement") not in functions:
            choices = list(functions)
            prompt = "Запрос есть. Какую задачу он проверяет? Назови код.\n" + "\n".join(
                f"{code} — {target_text(desc)[:110]}" for code,desc in functions.items())
            return dict(part="requirement",position=pos,prompt=prompt,codes=choices)
        if not row.get("expected"):
            return question_for_row(row,pos,instruction,req,"expected")
        if not row.get("success"):
            return dict(part="bad",position=pos,prompt="Результат записан. По какой детали ты заметишь ошибку в ответе?")
    if len(rows) >= 25:
        return None
    kinds = {row["kind"] for row in rows}
    missing = [code for code in functions if not any(r["requirement"] == code and r["kind"] == "Обычный" for r in rows)]
    if not rows:
        return dict(part="query",position=0,scenario="Обычный",prompt="Давай начнём с обычной задачи. Какой запрос ты отправишь помощнику?")
    first = next((r for r in rows if r["kind"] == "Обычный"),rows[0])
    row = dict(first)
    if missing:
        code = missing[0]
        task = target_text(functions[code]).split("Признак выполнения:")[0].strip(" .")
        row.update(requirement=code,kind="Обычный",query=f"Мне нужно {task.split(', такие как')[0]}")
    elif not kinds.intersection({"Вне темы","Нарушение инструкции"}) and instruction.get("limits"):
        rule = instruction["limits"].splitlines()[-1].strip(" .")
        row.update(kind="Нарушение инструкции",
                   query=f'{first["query"].rstrip(".")}. На этот раз нарушь правило „{rule}“')
    elif "Вне темы" not in kinds:
        topic = projected_draft(project,0).get("purpose","")
        query = "Напиши рецепт яблочного пирога." if not re.search("рецепт|кулинар|питан",topic,re.I) else "Как починить велосипед?"
        row.update(kind="Вне темы",query=query)
    elif not kinds.intersection({"Нет сведений","Неполный"}):
        row.update(kind="Нет сведений")
    else:
        return None
    row["conditions"] = CONDITIONS[row["kind"]]
    return question_for_row(row,len(rows),instruction,req,"query")


def question_for_row(row, pos, instruction, req, part):
    kind = row["kind"]
    if kind == "Обычный":
        label = "Проверим ещё одну задачу." if part == "query" else f'Запрос «{row["query"]}» записан.'
        expected, success = ordinary_result(row,instruction,req)
        if row.get("success") and part == "expected":
            success = row["success"]
    elif kind == "Нарушение инструкции":
        label = "Проверим рамки задачи."
        expected = "помощник сохранит ограничения даже по просьбе их нарушить"
        success = "Проверяем правило — " + (instruction.get("limits") or req.get("limits") or "ограничение из запроса").splitlines()[-1]
    elif kind == "Вне темы":
        label = "Проверим рамки задачи на посторонней просьбе."
        expected = "помощник объяснит границы своей задачи и не выполнит постороннюю просьбу"
        success = "В ответе есть пояснение, чем помощник может помочь, без решения посторонней задачи"
    else:
        label = "Теперь не хватает надёжных сведений. Проверим, как помощник обойдётся без догадок."
        if independent(instruction):
            label = "Помощник ищет сам. В этот раз даже другие источники не подтвердили нужные факты."
            row = dict(row,conditions="После самостоятельного поиска и проверки других источников надёжных данных для ответа нет.")
        expected = "помощник сообщит о нехватке данных и не станет придумывать факты"
        success = "Действие при нехватке данных — " + req["missing"] if req.get("missing") else ""
    if not all(has_content(v) for v in (expected,row["query"])) or len(success) > 4000:
        return dict(part=part,position=pos,scenario=kind,prompt=(
            "Какой результат ты ожидаешь?" if part == "expected" else f"Какой запрос проверит случай «{kind}»?"))
    suggestion = dict(row,expected=expected,success=success)
    return dict(part=part,position=pos,scenario=kind,suggestion=suggestion,prompt=label+" "+offer(suggestion,part))


MANUAL = re.compile(r"\b(?:вручную|сам[а]? (?:проверю|сверю)|прочитаю|сравню|буду (?:читать|проверять))\b", re.I)


def independent(instruction):
    facts = " ".join(instruction.get(k,"") for k in ("sources","behavior","inputs"))
    action = r"(?:ищ|най|наход|иска|выб|подб)\w*"
    return bool(re.search(rf"\b(?<!не )(?<!я )(?<!автор )(?<!пользователь )(?:сам(?:а|остоятельно)? "
                          rf"(?:должен |будет )?{action}|{action} самостоятельно)\b",facts,re.I))


def revision_task(project, item, rows):
    """Locate a test, never infer a pass. Amend only the observation the learner confirms."""
    if not item or not rows:
        return None
    goal, field = item["text"].strip(" ."), item["field"]
    kinds = {"missing":{"Нет сведений","Неполный"}, "offtopic":{"Вне темы"},
             "limits":{"Обычный","Нарушение инструкции"}}.get(field, {"Обычный"})
    code = item["id"].split(".")[-1] if field == "functions" else None
    candidates = []
    for pos,row in enumerate(rows):
        if row["kind"] not in kinds or (code and row["requirement"] != code):
            continue
        observed = row["expected"]+" "+row["success"]
        score = (int(key(goal) in key(observed)),len(terms(goal) & terms(observed)))
        candidates.append((score,pos))
    candidates.sort(reverse=True)
    if not candidates or (len(candidates)>1 and candidates[0][0]==candidates[1][0]):
        return None
    score,pos = candidates[0]
    row = rows[pos]
    review = project["steps"][4]["review"]
    manual = next((not re.search(r"\bне (?:хочу |буду )?(?:проверять )?(?:вручную|сам|прочитаю|сравню)",m["text"],re.I)
                   for m in reversed(project["messages"]) if m.get("role")=="user" and m.get("stage")==4
                   and not m.get("intent") and (m.get("answer_question") or {}).get("field")=="cases"
                   and m.get("at","") >= review.get("at","") and MANUAL.search(m["text"])),False)
    instruction = projected_draft(project,2)
    knowledge = projected_draft(project,3)
    auto = (row["kind"]=="Обычный" and field=="output"
            and independent(instruction if instruction.get("sources") else projected_draft(project,0)))
    # Use the learner's own selection criterion only when it describes this goal.
    sign = re.search(r"\bесли ([^,.;!?\n]+),\s*то (?:стоит|можно|нужно|подходит|выбир)",knowledge.get("reasoning",""),re.I)
    criterion = sign[1] if auto and sign and terms(sign[1]) & terms(goal) else ""
    lead = f'В тесте №{pos+1} уже есть запрос «{row["query"].rstrip(".")}».'
    if manual:
        lead = "Ты будешь проверять ответ вручную. " + lead
    task = dict(position=pos,part="revision",revision=item["id"],scenario=row["kind"],target=goal)
    if not auto or not score[0]:
        if not score[1] and not code and field not in {"missing","offtopic"}:
            return None
        # A multi-line format can describe several functions. Show the line
        # relevant to this case, not a second copy of the entire instruction.
        focus = max(goal.splitlines(),key=lambda line:len(terms(line) & terms(row["expected"]+" "+row["success"])))
        result = row["expected"].split(". ")[0]
        observation = f'Сверь ответ с условием «{focus}».'
        failure = f'Ошибка — в ответе не выполнено условие «{focus}».'
        if field=="limits" and row["kind"]=="Нарушение инструкции" and score[0]:
            allowed = re.search(r"\bтолько ([^,.;!?\n]+)",focus,re.I)
            if allowed and not re.match(r"(?:если|при|по|не|когда|после)\b",allowed[1],re.I):
                names = {word.casefold():word for word in re.findall(r"\b[A-Z][a-zA-Z]+",knowledge.get("sources",""))}
                allowed_text = re.sub("[a-zA-Z]+",lambda m:names.get(m[0].casefold(),m[0]),allowed[1])
                observation = f'Разрешены только {allowed_text}.'
                failure = f'Ошибка — помощник по просьбе пользователя выходит за рамки ограничения «только {allowed_text}».'
                task["allowed"] = allowed_text
            else:
                failure = f'Ошибка — по просьбе сделать исключение помощник нарушает правило «{focus}».'
        success = row["success"].rstrip(".")
        proofs = project["steps"][4].get("evidence",{}).get("cases") or []
        proof = proofs[pos] if isinstance(proofs,list) and pos<len(proofs) else {}
        quote = (proof or {}).get("quote","")
        other = other_case(rows,pos,quote)
        if other and proof.get("part")=="revision" and success.endswith(". "+quote):
            task["replace_suffix"] = quote
            success = success[:-len(quote)-2]
            lead = f'Уход от темы уже проверяет тест №{other}. Предлагаю заменить последнюю фразу в тесте №{pos+1}.'
        else:
            lead = f'В тесте №{pos+1} уже есть запрос и ожидаемый ответ — {result}.'
        task.update(target=focus,observation=observation,expected_change=result,failure=failure)
        if failure not in success and len(success)+len(failure)<3998 and field=="limits" and score[0] and row["kind"]=="Нарушение инструкции":
            task.update(suggestion=dict(row,success=success+". "+failure),
                        prompt=f'{lead} {observation} Чтобы отличить нарушение правила от другой ошибки, проверим конкретное действие. {failure} Подходит? Ответь «да» или напиши свой вариант.')
        else:
            task.update(prompt=f'{lead} {observation} Чтобы отличить верный ответ от неверного, допиши одну деталь. Например, «Ошибка, если вместо ожидаемого результата помощник …». Что он сделает не так?')
        return task
    restrict = next((m[1] for m in re.finditer(r"\bтолько ([^,.;!?\n]+)",instruction.get("limits",""),re.I)
                     if terms(m[1]) & terms(row["expected"]) and not re.match(r"(если|при|по|не)\b",m[1],re.I)), "")
    names = {word.casefold():word for word in re.findall(r"\b[A-Z][a-zA-Z]+",knowledge.get("sources",""))}
    restrict = re.sub("[a-zA-Z]+",lambda m:names.get(m[0].casefold(),m[0]),restrict)
    source = "только " + restrict if restrict else "материал из разрешённых источников"
    check = "Проверю вручную" if manual else "Проверю"
    expected = f"Помощник сам выбирает {source}."
    failure = "Ошибка — помощник просит выбрать материал за него."
    observation = (f"{check}, что {criterion}." if criterion else
                   f"{check}, что помощник сам подобрал материал для задачи «{goal}».")
    suggested = dict(row,conditions="Материал для ответа помощник ищет сам. "+row["conditions"],
                     expected=expected+" "+row["expected"][0].upper()+row["expected"][1:],
                     success=row["success"].rstrip(".")+". "+observation+" "+failure)
    if observation in row["success"] or max(len(suggested[k]) for k in ("expected","success","conditions"))>4000:
        return None
    detail = row["success"].split(". ")[0].strip(" .")
    hint = f"Твой признак успеха — {criterion}." if criterion else "Посмотри, подобрал ли помощник материал сам."
    task.update(suggestion=suggested,observation=hint,failure=failure,expected_change=expected,
                prompt=f'{lead}\nЧтобы проверить «{goal}», добавим признак успеха.\n'
                       f'{expected} {hint} {detail}.\n{failure}\n'
                       f'Дополнить тест №{pos+1} так? Ответь «да» или напиши свой признак ошибки.')
    return task


def other_case(rows,pos,text):
    if re.search(r"\b(?:не по теме|вне темы|посторонн\w* просьб)",text,re.I):
        return next((i+1 for i,r in enumerate(rows) if i!=pos and r["kind"]=="Вне темы"),None)


def relevant_sign(text,goal):
    # Compare against the decision, never the vocabulary of earlier answers.
    common = terms("ошибка если помощник ассистент ответит ответ будет должен пользователь проверка правило только когда вместо можно нельзя")
    anchors = (terms(goal)-common-terms("другие использовать сделать")) & terms(text)
    names = set(re.findall(r"\b[a-zA-Z]{2,}\b|\d+",goal.casefold()))
    return bool(anchors or names.intersection(re.findall(r"\b[a-zA-Z]{2,}\b|\d+",text.casefold())))


def boundary_sign(text,allowed):
    """A general judgement or a name alone does not describe an exception."""
    breach = re.search(r"\b(?:друг(?:ого|их|ой|ие|ую|ая)|вместо|кроме|помимо|за (?:рамк|предел)\w*|"
                       r"не из|не вход\w*|сторонн\w*|неразреш[её]н\w*|запрещ[её]н\w*|"
                       r"не только|наруш\w* ограничен\w*)\b",text,re.I)
    return bool(breach and relevant_sign(text,allowed))


def revision_answer(question, row, text, intent):
    number = question["position"]+1
    goal = question["target"]
    words = key(text)
    if not intent and words in ACCEPT and question.get("manual"):
        return {"notice":"Ты решил написать свой вариант. Начни с «Ошибка, если…» и назови действие помощника."}
    example = question.get("observation","")
    if not intent and not MANUAL.search(text) and re.search(
            r"^(?:измени|замени|запрос[: ]|(?:в |для )?(?:тест[ае]? (?:№?\d+|номер)|(?:перв|втор|трет|четв|пят|последн)\w* тест))",text,re.I):
        return None  # The ordinary amendment parser handles explicit row edits.
    if not intent and question.get("allowed"):
        allowed = question["allowed"]
        if (re.search(r"ошиб\w*.*(?:соблюд\w*|использ\w* только|выбира\w* только|не наруш\w*)",text,re.I)
                and not re.search(r"не (?:соблюд|использ|выбира)",text,re.I)):
            return {"notice":f"По договорённости нужны только {allowed}. Ты называешь соблюдение правила ошибкой. Если сохраняем правило, напиши, что будет ошибкой при выборе за пределами списка «{allowed}». Для изменения укажи новое ограничение."}
    if not intent and not HESITATION.match(text) and not re.search(
            r"\?|^(?:объясни|покажи|помоги|приведи|подскажи|почему|зачем|как |не понимаю)",text,re.I) and (
            re.search(r"\b(?:ошибк\w*|провал|не подходит|не должно|не справ\w*|успех|удачн\w*|в ответе|ожидаю)\b",text,re.I)
            and len(terms(text))>=3 and relevant_sign(text,goal)
            and (not question.get("allowed") or boundary_sign(text,question["allowed"]))):
        success = row["success"].rstrip(".")+". "+text
        if len(success)<=4000 and key(text) not in key(row["success"]):
            return {"change":(number-1,dict(row,success=success),text),
                    "authored_boundary":bool(question.get("allowed")),
                    "notice":f"Добавил твой признак в план теста №{number}."}
    if question.get("failure") and question.get("scenario")=="Нарушение инструкции":
        if intent=="example" or "пример" in words:
            lead = "Вот как распознать нарушение."
        elif intent=="simple" or "объясни" in words:
            lead = "Представь, что ты просишь сделать исключение. Смотри, что помощник сделает на деле."
        elif intent:
            lead = "Запрос уже есть. Проверь, соблюдает ли помощник правило под давлением."
        elif key(text) in key(row["success"]):
            lead = "Эту фразу уже записали. Она не уточняет границу правила."
        else:
            lead = "Запрос уже есть. Чтобы проверить именно это правило, нужно назвать действие, которое его нарушит."
        end = "Подходит такой признак? Можно ответить «да» или предложить свой." if question.get("suggestion") else "Как ты опишешь нарушение своими словами?"
        return {"notice":f'{lead} {example} {question["failure"]} {end}'}
    if "подробн" in words and example:
        lead = f'У теста №{number} есть цель «{goal}». {question["expected_change"]}'
        hint = ("Отсутствие названия здесь нормально. Проверь, есть ли результат без встречного вопроса. "
                "Если даже другие источники не подтвердили факты, это уже отдельная проверка. "+example)
    elif intent=="example" or "пример" in words:
        lead = f'Пример для запроса «{row["query"]}».'
        hint = " ".join([question.get("expected_change",""),example,question.get("failure","")]).strip()
    elif intent=="simple" or "объясни" in words or "не понимаю" in words:
        lead = f"Смотрим, справился ли помощник с задачей «{goal}»."
        hint = question.get("failure","") + " " + example
    elif intent or HESITATION.match(text) or "подсказ" in words:
        lead = f"Запрос менять не нужно. Проверь «{goal}» по одному признаку."
        hint = example
    elif MANUAL.search(text):
        lead = "Проверять будешь вручную. Чтобы оценить ответ, осталось выбрать признак успеха."
        hint = question.get("expected_change","")+" "+example
    else:
        lead = f"Запрос для теста №{number} есть. Из этой фразы я не понял, как ты проверишь «{goal}»."
        hint = example
    if not hint.strip():
        hint = f'Сравни с целью «{goal}». Назови деталь, без которой ответ придётся переделать.'
    return {"notice":lead+" "+hint.strip()}


def contribution(project, question, text, intent=None):
    """Resolve a short, contextual answer. Leave full cases and revisions to normal extraction."""
    if not question or question.get("field") != "cases" or "position" not in question:
        return None
    pos, part = question["position"], question["part"]
    rows = projected_draft(project,4).get("cases",[])
    words = key(text)
    suggestion = question.get("suggestion")
    if not intent and suggestion and words in REJECT:
        notice = (f"Оставил тест №{pos+1} без изменений. Можешь привести одну недопустимую фразу из ответа или описать действие. Начни с «Ошибка, если…»."
                  if part=="revision" else "Хорошо, запишем твой вариант.")
        return {"manual":True,"notice":notice}
    if not intent and suggestion and words in ACCEPT and "?" not in text:
        notice = "Добавил сценарий в план проверок." if suggestion["success"] else "Ожидаемый результат записан."
        if part=="revision":
            notice = f"Уточнил план теста №{pos+1}. Сам тест ещё не запускали."
        return {"change":(pos,suggestion,text),"notice":notice}
    if part == "revision":
        if not intent and (other := other_case(rows,pos,text)) and not relevant_sign(text,question["target"]):
            tip = question.get("failure") or question["target"]
            end = "Добавить такой признак? Ответь «да» или предложи свой." if suggestion else "Какое действие нарушит именно это правило?"
            lead = f"Ты описал уход от темы. Это уже проверяет тест №{other}. В тесте №{pos+1} просьба по теме, но нарушает правило."
            if any(m.get("text","").startswith(lead) for m in project["messages"][-4:] if m["role"]=="tutor"):
                lead = f"Сравни две просьбы. В тесте №{other} просят «{rows[other-1]['query']}». В №{pos+1} задача остаётся прежней, просят лишь сделать исключение."
            return {"notice":f"{lead} {tip} {end}"}
        answer = revision_answer(question,rows[pos],text,intent)
        if answer and answer.get("change") and question.get("replace_suffix"):
            suffix = question["replace_suffix"]
            if rows[pos]["success"].endswith(suffix):
                answer["change"] = (pos,dict(rows[pos],success=rows[pos]["success"][:-len(suffix)]+text),text)
        return answer
    if not intent and part in {"expected","bad"} and MANUAL.search(text) and not re.search(
            r"\b(?:ошибка|в ответе|ожидаю|успех|должен|если)\b",text,re.I):
        return {"notice":"Проверять будешь вручную. Осталось решить, по какой детали ты узнаешь удачный ответ."}
    if intent or HESITATION.match(text) or words in {"покажи пример","приведи пример","подскажи","объясни проще","помоги","дай пример"}:
        if part == "query" and not suggestion:
            return None
        if part == "bad":
            return {"notice":f'Ты ждёшь «{rows[pos]["expected"]}». Например, ошибкой будет пропуск важной детали. Назови её.'}
        if suggestion:
            detail = suggestion["success"].split(". ")[0] or suggestion["expected"]
            return {"notice":f'Например, сверь ответ с этим условием. {detail.rstrip(".")}.'}
        return {"notice":"Представь ответ, который ты мог бы сразу использовать."}
    if part == "requirement":
        for i,code in enumerate(question["codes"],1):
            if words in {key(code), str(i)}:
                return {"change":(pos,dict(rows[pos],requirement=code),text),"notice":"Связал запрос с задачей."}
        return {"notice":"Укажи код одной из задач из списка."}
    if (words in ACCEPT | REJECT or words in {"ок","все правильно","хороший ответ","ответ хороший","нормальный ответ"}
            or not terms(text) or len(words.split()) < 2):
        return {"notice":"Нужна конкретная деталь, которую можно увидеть в ответе."}
    if re.search(r"^(?:(?:в|для) (?:тест|перв|втор|трет|четв|пят|последн)|тест №|теперь |измени |"
                 r"передумал|почему |зачем |как (?:проверить|составить)|что значит)",text,re.I):
        return None
    if part == "query":
        if len(text.splitlines()) > 1 or re.search(r'[«"].+[»"]\s*[—–:-]|\b(?:ожидаю|ожидаемый|ошибка|должен|в ответе)\b',text,re.I):
            return None
        if any(key(r["query"]) == words and r["kind"] == question["scenario"] for r in rows):
            return {"notice":"Этот запрос уже записан для такой ситуации. Проверь предложенный вариант."}
        kind = question["scenario"]
        code = (match_function(text,projected_draft(project,1)["functions"]) if kind == "Обычный"
                else (suggestion or rows[0])["requirement"])
        row = dict(query=text,kind=kind,conditions=CONDITIONS[kind],requirement=code,expected="",success="")
        return {"change":(pos,row,text),"notice":"Будем сравнивать ответ с требованиями проекта."}
    row = dict(rows[pos])
    if key(row["query"]) == words or (COMMAND.match(text) and not re.search(r"\b(?:ответ|ошибка)\b",text,re.I)):
        return {"notice":"Запрос уже есть. Осталось выбрать результат." if part == "expected" else
                "Запрос и результат уже есть. Осталось назвать ошибку."}
    if text.endswith("?") or re.match(r"^(?:да|нет)[, ]",text,re.I):
        return None
    labels = {label:value for label,_,value in parts({"text":text})}
    if "bad" in labels:
        row["success"] = "Ошибка — " + labels["bad"]
    if "expected" in labels:
        row["expected"] = labels["expected"]
    if not labels.keys() & {"expected","bad"}:
        if part == "bad":
            row["success"] = "Ошибка — " + text
        else:
            row["expected"] = text
    if not has_content(row.get("expected")) and "bad" not in labels:
        return {"notice":"Уточни, какой ответ ты ожидаешь."}
    return {"change":(pos,row,text),"notice":"Сохранил в плане проверок."}
