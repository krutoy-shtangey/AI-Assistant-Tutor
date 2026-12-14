"""Grounded decisions and question planning for the interactive mentor."""

import re
from difflib import SequenceMatcher
from uuid import uuid4

from app.learning import casework
from app.learning.adaptive import clean_decision, knowledge_decision
from app.learning.behavior_check import (
    CRITERION as BEHAVIOR_CHECK, classified_parts, exercise as behavior_exercise, parts as behavior_parts,
)
from app.learning.decisions import (
    BOUNDARY_REVISION, MISSING, OFFTOPIC, active_decisions, boundary_action, classify_rule, clauses, criterion_id,
    learning_criteria, make_decision,
    projected_draft, requirement_claims, route_decisions, teaching_history, tentative_quote,
)
from app.learning.course import LEVELS, STAGES, TEST_KINDS, criteria
from app.learning.guidance import fields
from app.learning.instruction import FORMAT_STATEMENT, application, complete_application, covered_permission, measure_changes, output_specs
from app.learning.knowledge import for_stage
from app.learning.drafts import prospective_project
from app.learning.review import revision_feedback
from app.learning.traceability import COUNT_TOKEN, compound_instruction_gap, compound_test_gap, fingerprint, obligations, witnesses
from app.validation import formal, has_content, incomplete_requirement, unambiguous_content_issues

CHANGE_KINDS = {"answer", "correction", "conflict"}

# Catch obvious intent mismatches even if a model labels the text with the wrong field.
QUESTION_INTENTS = {
    "purpose": r"(?:(?:в ч[её]м|каков[ао]?)\s+.*назначени|(?:какую|какие)\s+(?:основн(?:ую|ые)\s+)?задач[уи].*(?:реш|выполня|выполн)|какая\s+(?:основная\s+)?цель)",
    "audience": r"(?:кто\s+.*(?:будет\s+пользоваться|пользуется)|для кого\s+.*(?:помощник|ассистент|делаешь))",
    "inputs": r"(?:что\s+.*(?:переда[её]т|отправля[её]т|пришл[её]т|получает на вход)|какие\s+.*(?:входные данные|передавать))",
    "output": r"(?:что\s+.*(?:получ\w+\s+в ответ|должно быть в ответе)|какой\s+.*(?:ожидаемый\s+результат|результат\s+(?:должен|вы ожидаете|нужно получить)))",
}
QUESTION_CONCEPTS = (
    (r"\b(?:вне темы|не по теме|посторонн\w*\s+(?:вопрос|запрос)\w*)\b", {1:"offtopic",2:"exceptions",4:"cases"}),
    (r"\b(?:если|когда|при)\b[^?]{0,80}\b(?:нет|не хватает|не указан\w*|не прилож\w*|недостат\w*|нехватк\w*)\b",
     {1:"missing",2:"exceptions",3:"missing",4:"cases"}),
    (r"\b(?:из каких источников|откуда\s+(?:он|помощник|ассистент)\s+(?:будет брать|возьмёт)|"
     r"на каких источниках)\b", {2:"sources",3:"sources"}),
    (r"\b(?:как часто|кто будет)\s+[^?]{0,35}\b(?:обновлять|проверять верси\w*)\b", {3:"update"}),
    (r"\b(?:в каком формате|как будет выглядеть ответ)\b", {0:"output",1:"format",2:"format"}),
    (r"\b(?:чего\s+(?:помощник|ассистент)\s+не должен делать|"
     r"какие\s+действия\s+(?:точно\s+)?(?:запрещены|недопустимы)|"
     r"что\s+(?:ты\s+)?(?:запретишь|запрещено))\b", {1:"limits",2:"limits"}),
)
FIELD_PREFIX = re.compile(
    r"^(?:идея|цель|назначение|(?:типичный\s+)?запрос|аудитория|вход(?:ные данные)?|"
    r"результат|ожидаемый результат|выход|ограничения|функции|формат|обоснование)\s*[:—]\s*",
    re.I,
)
OUTPUT_EVIDENCE = re.compile(r"^(?:(?:ожидаемый\s+)?результат\b|(?:на|в)\s+(?:выходе|ответ)\b|выход\s*:)", re.I)
UNSPECIFIED = {"не указано", "не указана", "не определено", "не определена", "неизвестно",
               "не уточнено", "нет информации", "нет данных", "не применимо"}
DECISION_SECTIONS = ("passport", "requirements", "instruction", "knowledge", "tests")
DIRECT_BRIEF = re.compile(
    r"^(?:хочу\s+(?:(?:сделать|создать|разработать)\s+)?|(?:мне\s+)?нужен\s+|"
    r"(?:делаю|создаю|разрабатываю)\s+)(?P<brief>(?:ассистент|помощник|бот)а?\s+"
    r"(?:для\s+[^,:;.!?\n]+?\s+)?(?:по|чтобы|который|на)\s+[^,:;.!?\n]+)", re.I,
)
DECLARED_DUTY = re.compile(
    r"^(?:хочу|нужен|нужна|делаю|создаю)\b[^.!?;]{0,80}\b(?:помощник|ассистент|бот)\w*"
    r"\s*,?\s*(?:который|чтобы он)\s+(?P<duty>[^.!?;]{8,})",re.I,
)
DIRECT_OUTPUT = re.compile(r"^(?:(?:в ответ|на выходе)\s+(?:нуж(?:ен|на|но|ны)|ожида(?:ю|ется|ются)|"
                           r"хочу(?:\s+получить)?)|(?:я\s+)?(?:хочу|ожидаю)\s+получить)\s+", re.I)
WORKFLOW = re.compile(
    r"^(?:(?:я|мы)\s+)?(?:бы\s+)?(?:(?:ему|ей|им)\s+)?(?:буд\w+\s+)?"
    r"(?:кида\w*|скид\w*|присла\w*|присыл\w*|отправ\w*|переда\w*|прикладыва\w*|загружа\w*|"
    r"писа\w*|пиш\w*|напиш\w*|сообщ\w*|описа\w*|описыва\w*|назов\w*),?\s+"
    r"(?:ему\s+|ей\s+)?(?P<input>.+?),\s*а\s+(?:он|она|помощник|ассистент)\s+(?P<work>.+)$", re.I,
)
WORKFLOW_RESULT = re.compile(r"\s+(?:и|а\s+потом)\s+(?:предлаг\w*|предлож\w*|выда\w*|дава\w*|даст|присыла\w*)\s+(?:бы\s+)?(?P<output>.+)$", re.I)
ONLY_RESULT = re.compile(r"^(?:бы\s+)?(?:выда\w*|дава\w*|даст|присыла\w*)\s+(?:бы\s+)?(?P<output>.+)$",re.I)
SCOPE_META = re.compile(r"^(?:определение|описание|уточнение|выбор|формулировка|формат|пример)\s+"
                        r"(?:целевой|аудитори\w*|назначени\w*|взаимодействи\w*|ожидаем\w*|запрос\w*)\b",re.I)
TRADEOFF_REASON = re.compile(r"^так\s+(?:меньше|больше|быстрее|проще|легче|удобнее|надёжнее)\b", re.I)
TYPICAL_QUERY = re.compile(r'^(?:пример\s+запроса|типичн\w*\s+запрос|'
                           r'(?:обычно\s+)?я\s+(?:бы\s+)?(?:спрос\w*|напиш\w*))[^«"]{0,55}'
                           r'[«"](?P<query>[^»"]+)[»"]',re.I)
ROLE_OPENING = re.compile(r"^(?:ты\s+(?:—\s*)?|тебе\s+отводится\s+роль\s+).{3,180}$", re.I)
INSTRUCTION_ROLE = re.compile(r"\b(?:помощник\w*|ассистент\w*|аналитик\w*|редактор\w*|консультант\w*|специалист\w*)\b", re.I)
INSTRUCTION_PREFACE = re.compile(r"^(?:(?:тогда|теперь)\s+)?(?:я\s+)?"
                                 r"(?:напишу|запишу|сформулирую|попробую|вот)\b[^?]{0,80}$",re.I)
INSTRUCTION_DIRECTIVES = {
    "exceptions": re.compile(r"^(?:если|когда|при нехватке)\b[^.!?]{4,}\b(?:попроси|спроси|запроси|уточни|сообщи|верни|откажи|скажи|объясни)\w*",re.I),
    "limits": re.compile(r"^(?:(?:ничего|никогда)\s+)?не\s+\w+|^запрещ\w*",re.I),
    "sources": re.compile(r"^(?:читай|используй|проверяй|бери|опирайся)\b.*(?:\b(?:только|источник\w*|документ\w*|материал\w*|сообщени\w*)\b|\b(?:я|автор|пользователь)\s+(?:пришл\w*|переда\w*|прилож\w*))",re.I),
    "format": re.compile(rf"^(?:дай|выдай|верни|оформляй|покажи|предложи|в ответе|"
                         rf"пиши\s+(?:не больше|не более|максимум|{COUNT_TOKEN}))\b",re.I),
    "behavior": re.compile(r"^(?:найди|выбери|сравни|объясни|разбери|подбери|составь|составляй|проанализируй|выдели|сверь)\b",re.I),
    "reasoning": re.compile(r"^(?:так|тогда)\s+(?:я\s+|мы\s+)?(?:смогу|сможем|можно)\s+\w+.{6,}",re.I),
}
DIRECTIVE_BOUNDARY = re.compile(r",\s+но\s+(?=не\s)|\s+и\s+(?=(?:дай|выдай|предложи|покажи|найди|выбери)\b)",re.I)
KNOWLEDGE_CLAUSES = {
    "sources": re.compile(
        r"^(?:(?:я|мы|пользователь\w*|сотрудник\w*)\s+(?:(?:сам[аи]?|буд\w+)\s+)*"
        r"(?:прилож\w*|прикладыва\w*|прикреп\w*|присыла\w*|пришл\w*|переда\w*)\b|"
        r"(?:помощник|ассистент|бот)\s+(?:(?:сам|самостоятельно|будет|должен)\s+)*"
        r"(?:ищет|искать|бер[её]т|брать|получает|получать)\s+.+\b(?:из|на|в|у)\s+\S+)", re.I),
    "rules": re.compile(r"^(?:сверяй\w*|проверяй\w*|используй\w*|бери)\b.*\b(?:только|верси\w*|редакци\w*|дат\w*|источник\w*)\b", re.I),
    "missing": INSTRUCTION_DIRECTIVES["exceptions"],
    "tools": re.compile(
        r"^(?:(?:мне|ему|помощнику|ассистенту)\s+)?(?:не\s+)?(?:нужен|нужны|требуется)\s+"
        r"(?:доступ\s+к\s+\S+|внешн\w*\s+(?:поиск|инструмент\w*)|поиск в интернете)\b|"
        r"\b(?:внешн\w*\s+(?:поиск\w*|инструмент\w*)|поиск\s+в\s+интернете)\s+(?:не\s+)?"
        r"(?:нуж\w*|треб\w*)\b", re.I),
}
UNAVAILABLE_SOURCE = re.compile(r"\b(?:нет|недоступ\w*|отсутств\w*|не\s+(?:нашл\w*|хват\w*|прилож\w*|откры\w*))\b", re.I)
NO_SEPARATE_BASE = re.compile(
    r"(?:^|[,;]\s*)(?P<decision>(?:у (?:меня|нас) )?нет отдельной базы(?=,\s*(?:я|мы)\s+)"
    r"|(?:отдельн\w*\s+)?баз\w*\s+(?:мне\s+|нам\s+)?"
    r"не\s+(?:хочу|хотим|нуж\w*|треб\w*))\b",re.I)
SOURCE_AFTER_COMMA = re.compile(r",\s*(?=(?:я|мы|пользователь\w*)\s+)",re.I)
KNOWLEDGE_RATIONALE = re.compile(r"\b(?:потому что|так как|(?:и\s+)?так\s+(?:проще|легче|удобнее|надёжнее))\b", re.I)
TEST_QUERY = re.compile(r"\b(?:спрошу|спросим|задам|зададим|запрос)\b[^«\"]{0,80}[«\"]([^»\"]+)[»\"]", re.I)
SAME_TEST_QUERY = re.compile(r"\b(?:тот\s+же|такой\s+же)\s+(?:вопрос|запрос)\b", re.I)
TEST_BOUNDARY = re.compile(r"\b(?:вне темы|не по теме|не\s+отвеча\w*\s+(?:про|на|по))\b", re.I)
TEST_RATIONALE = re.compile(r"^(?:самая\s+важная\s+проверка|отдельно\s+провер\w+|"
                            r"(?:(?:этот|первый|второй|третий|последний)\s+)?(?:тест|проверка)\b.{2,90})"
                            r"[^!?]{0,90}(?:потому что|иначе|так как|можно\s+заметить)",re.I)
CASE_AMENDMENT = re.compile(r"^(?:(?:в|для)\s+(?P<ordinal>перв\w*|втор\w*|трет\w*|четв[её]рт\w*|пят\w*|последн\w*)\s+"
                            r"тест\w*|(?:в|для)\s+тест\w*\s*(?:№\s*)?(?P<number>\d+))\s*[:,—–]?\s*",re.I)
RULE_EFFECT = re.compile(r"^(?:чтобы\s+не\s+\w+|так\s+(?:(?:я|мы|он|она)\s+)?(?:не\s+)?"
                         r"(?:проще|удобнее|надёжнее|избеж\w*|предотврат\w*|смог\w*|успе\w*))\b",re.I)
PLANNED_TEST = re.compile(r"\b(?:спрошу|задам|проверю|попробую|сверю)\b",re.I)
CLAIMED_EXECUTION = re.compile(r"\b(?:запрограммировал\w*|(?:ассистент|помощник)\s+"
                              r"(?:(?:уже|корректно|правильно)\s+)?(?:ответил|отказался|отказал|выполнил|спросил))\b",re.I)
TEST_OBSERVATION = re.compile(r"^(?:[—–:]\s*|и\s+)(?=\S)")
STANDING_TASK = re.compile(r"^твоя\s+(?:основная\s+)?задача\s*(?:[:—–-]\s*)?(.+)", re.I)
PREFERENCE_REASON = re.compile(
    r"^(?:мне\s+(?:достаточно|подход\w*|удобн\w*|важн\w*|нуж\w*)|я\s+выбира\w*|"
    r"так\s+(?:мне|я)\b)[^!?]{3,380}\b(?:чтобы|потому\s+что|так\s+как)\s+\S", re.I,
)
PERSONAL_BENEFIT = re.compile(r"^так\s+(?:я|мы)\s+(?:успе\w+|смог\w+|смож\w+|"
                              r"(?:быстрее|проще|легче|надёжнее)\s+[а-яё]+)\b[^!?]{5,}",re.I)
ASSISTANT_ROLE_REPLY = re.compile(
    r"\b(?:ты\s+хочешь,?\s+чтобы\s+я\b|я\s+(?:приступлю\s+к\s+анализу|должен\s+буду|"
    r"буду\s+(?:искать|анализировать|генерировать|подбирать))\b|"
    r"пришли\s+мне\b[^.!?]{1,140}\bи\s+я\s+(?:начну|приступлю|смогу\s+выдать)\b)", re.I,
)
EMPTY_ACK = re.compile(
    r"^(?:сведения добавлены в карточку|ответ сохран[её]н|я понял замысел|ты хочешь,? чтобы|"
    r"вы хотите,? чтобы|заполните поле|опишите подробнее|"
    r"(?:на текущем этапе\s+)?(?:ты должен|вы должны|нужно)\s+заполнить\s+пол\w*|"
    r"(?:например,\s+)?в поле\b\s*['\"]|"
    r"(?:например,\s+)?в поле\b\s+[a-z])", re.I,
)
def instruction_task(text):
    """Separate an explicit standing role and its duty from a single request."""
    parts = list(clauses(text.strip()))
    if len(parts) < 2 or not ROLE_OPENING.fullmatch(parts[0]):
        return None
    for part in parts[1:]:
        if match := STANDING_TASK.match(part):
            task = match[1].rstrip(".!?").strip()
            if has_content(task):
                return task
    return None
LEARNING_REQUEST = re.compile(
    r"(?:^|[.!?;]\s*)(?:а\s+)?(?:я\s+)?(?:(?:вообще|пока|ещ[её])\s+)?(?:не\s+(?:понимаю|понимаем|понял\w*)\b|"
    r"(?:что такое|что значит|зачем|почему|чем\s+[^.!?;]{0,110}отлича\w*|как понять|"
    r"что будет,\s*если|объясни\w*|приведи\w*)\b)", re.I,
)
CLAUSE_BREAK = re.compile(
    r"(?<=[.!?;])\s+|\n|,(?!\d|\s*(?:если|когда|пока|только|не более|не больше|не менее|не меньше|"
    r"лишь|без|кроме|до|после|при)\b)\s*|\s+[—–]\s+(?=(?:но|зато)\b)", re.I,
)
CONDITIONAL = re.compile(r"\b(?:если|когда|при условии|в случае|(?:лишь|только) (?:после|при|по)|unless|if|when)\b", re.I)
QUALIFIER = re.compile(
    r"\d|[<>≤≥±%]|\b(?:н[еи]|нет|без|только|лишь|исключительно|кроме|минимум|максимум|"
    r"до|после|при|ежедневно|еженедельно|кажд\w*|минимальн\w*|максимальн\w*|"
    r"од(?:ин|на|но|ну|ним|ного|ной)|дв(?:а|е|ух|умя)|тр(?:и|ёх|ех|емя|ёмя)|четыр\w*|пят\w*|"
    r"шест\w*|семь|семи|восемь|восьми|девять|девяти|десять|десяти|"
    r"сотн\w*|тысяч\w*|миллион\w*|полтора|полторы|половин\w*|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|only|not|never|without|"
    r"before|after|at least|at most)\b", re.I,
)
KNOWLEDGE_NEGATION = re.compile(r"\b(?:не\s+(?:нужн\w*|требу\w*)|без\s+(?:\w+\s+)*базы)\b", re.I)
ARTIFACT_PARTICIPANT = re.compile(
    r"\b(?:зрител\w*|читател\w*|слушател\w*|получател\w*|"
    r"(?:аудитори\w*|посетител\w*|клиент\w*|участник\w*)\s+(?:(?:этого|твоего|вашего|создаваемого)\s+)?"
    r"(?:продукт\w*|материал\w*|мероприяти\w*|курс\w*|компани\w*|кампани\w*|публикаци\w*|проект\w*))\b", re.I,
)
ARTIFACT_ACTIVITY = re.compile(
    r"\b(?:смотр\w*|чита\w*|слуша\w*|увид\w*|увиж\w*|получ(?:ат|ают|ает|ит|или|ил[аи]?|ить|ать))"
    r"\s+[^.!?;]{2,}", re.I,
)
ASSISTANT_INTERACTION = re.compile(
    r"\b(?:пользова\w*|работа\w*|обраща\w*|взаимодейств\w*|обща\w*|запрос\w*|вопрос\w*)\b"
    r"[^.!?;]{0,50}\b(?:ассистент\w*|помощник\w*|бот\w*)\b|"
    r"\b(?:ассистент\w*|помощник\w*|бот\w*)\s+(?:будет\s+)?(?:использу\w*|пользу\w*|спрашива\w*)", re.I,
)
DECISION_HELP = re.compile(
    r"^(?:я\s+)?(?:не\s+знаю|(?:ещ[её]\s+)?не\s+определил(?:ся|ась)|"
    r"(?:а\s+)?что\s+(?:ты\s+)?можешь\s+предложить)[.!?\s]*$", re.I,
)
EXPLICIT_REQUIREMENT = re.compile(
    r"(?:^|[.!;\n]\s*)(?:пусть\s+|(?:он|ассистент|помощник|бот)\s+должен\s+)"
    r"(?P<function>[^,.!?;\n]+?)(?:,\s*но\s+(?P<limit>не\s+[^.!?;\n]+))?"
    r"(?=[.!;\n]|$)", re.I,
)
FUNCTION_DIRECTIVE = re.compile(r"^(?:и\s+)?(?:(?:по|из|на основе)\s+[^,.!?;]{2,45}\s+)?"
                                r"(?:пусть\s+|(?:он|ассистент|помощник|бот)\s+должен\s+)\S",re.I)
DECLARED_FUNCTION = re.compile(r"^(?:он|она|помощник|ассистент)\s+"
                               r"(?:совету|предлага|подбира|составля|наход|проверя|объясня)\w*\s+\S",re.I)
COMPOUND_PROHIBITION = re.compile(r",\s*(?:и\s+)?(?=(?:ничего|никогда)\s+не\b)",re.I)
EXPLICIT_PROHIBITION = re.compile(r"^(?:ничего\s+не\s+|никогда\s+не\s+|никаких\s+|не\s+(?:надо|выполнять|"
                                  r"публиковать|выдумывать|отправлять|обещать|раскрывать)\b)",re.I)
FINAL_PROHIBITION = re.compile(r"[^.!?;,]{5,150}\b\w+(?:ть|ти|чь)\s+не\s+(?:надо|нужно|следует)[.!]*$",re.I)


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


def wording(text):
    value = text.strip()
    while (shorter := FIELD_PREFIX.sub("", value)) != value:
        value = shorter.strip()
    return value.strip("«»\"")


def wants_explanation(text):
    return bool(LEARNING_REQUEST.search(re.sub(r"«[^»]+»|\"[^\"]+\"", "", text)))


def learner_question(text):
    parts = iter(clauses(text))
    for part in parts:
        if wants_explanation(part):
            followups = []
            for next_part in parts:
                if ROLE_OPENING.fullmatch(next_part):
                    break
                if next_part.endswith("?") or re.match(r"^(?:я\s+же|мне\s+кажется|у\s+меня)\b", next_part, re.I):
                    followups.append(next_part)
            return " ".join([part, *followups])
    return ""


def asks_for_options(text):
    return bool(DECISION_HELP.fullmatch(text.strip()))


def artifact_participant(text):
    """Flag an artifact audience unless the wording also connects it to assistant use."""
    return isinstance(text, str) and bool(ARTIFACT_PARTICIPANT.search(text) and not ASSISTANT_INTERACTION.search(text))


def unclear_participant_question(prompt):
    return artifact_participant(prompt) or (
        isinstance(prompt, str) and bool(re.search(r"\bаудитори\w*\b", prompt, re.I))
        and not ASSISTANT_INTERACTION.search(prompt)
    )


PERSONAL_USER = "Автор проекта (для личного использования)"
PERSONAL_USE = re.compile(
    r"\b(?:пользоваться|работать\s+с\s+(?:ним|ней|помощником|ассистентом)|"
    r"использовать(?:\s+(?:его|её|ассистента|помощника))?)\s+буду\s+(?:только\s+)?я\b|"
    r"\bя\s+(?:буду|сам\s+буду|сама\s+буду)\s+(?:им\s+)?(?:пользоваться|использовать)\b|"
    r"\b(?:созда\w*|дела\w*|хочу|нужен|нужна)\b[^.!?;]{0,80}\b(?:ассистент\w*|помощник\w*|бот\w*)"
    r"\s+(?:(?:исключительно|только)\s+)?для\s+себя\b|"
    r"\b(?:созда\w*|дела\w*|хочу|нужен|нужна)\s+(?:только\s+)?для\s+себя\s+"
    r"(?:ассистент\w*|помощник\w*|бот\w*)\b|"
    r"\b(?:ассистент\w*|помощник\w*|бот\w*)\s+(?:будет\s+)?(?:только|исключительно)\s+для\s+меня\b", re.I,
)
AUTHOR_HELP = re.compile(
    r"\b(?:ассистент\w*|помощник\w*|бот\w*)\b[^.!?;]{0,80}?"
    r"\b(?:помога\w*\s+мне|мне\s+помога\w*)\b(?!\s+и\s+(?:моим|коллегам|друзьям|другим|команде))", re.I,
)
SHARED_USE = re.compile(
    r"\b(?:я|мне|для\s+себя)\s*,?\s+и\s+\w+|\bмы\s+будем\s+(?:им\s+)?(?:пользоваться|использовать)|"
    r"\b(?:ещ[её]|тоже|также)\s+будут\s+(?:им\s+)?пользоваться|"
    r"\b(?:пользоваться|использовать(?:\s+его)?)\s+будем\b", re.I,
)
OTHER_USERS = re.compile(r"\b(?:друг(?:ие|их)\s+пользовател\w*|они\s+будут|что\s+они\s+"
                         r"(?:отправ\w*|получ\w*|спрашива\w*)|(?:эти|твои|ваши)\s+пользовател\w*|"
                         r"кто\s+ещ[её]\b[^.!?;]{0,40}\b(?:пользова\w*|обраща\w*)|"
                         r"(?:запрос\w*|потребност\w*|ожидани\w*)\s+пользовател\w*|"
                         r"(?:клиентск\w*|пользовательск\w*)\s+сценари\w*)\b", re.I)


def personal_project(audience):
    return isinstance(audience, str) and not SHARED_USE.search(audience) and (
        normalized(audience).removeprefix("это ") in PERSONAL_AUDIENCE | {
            normalized(PERSONAL_USER), "автор проекта", "личное использование", "для личного использования",
            "только для меня", "исключительно для меня",
        }
        or bool(PERSONAL_USE.search(audience))
    )


def unsuitable_question(prompt, personal, index):
    return ((index == 0 and unclear_participant_question(prompt))
            or (personal and (artifact_participant(prompt) or bool(OTHER_USERS.search(prompt)))))


def recover_personal_audience(project):
    """Return exact author evidence only when it can clarify who uses the tool."""
    scope = project["steps"][0]
    audience = projected_draft(project, 0).get("audience")
    old_proof = scope.get("evidence", {}).get("audience", {})
    if not isinstance(old_proof, dict):
        return None
    external_question = unclear_participant_question(old_proof.get("question"))
    if (audience and (personal_project(audience) or not external_question)) or "audience" in scope.get("cleared_fields", []):
        return None
    for msg in reversed(project["messages"]):
        if msg["role"] != "user" or msg.get("intent") or msg["stage"] != 0:
            continue
        text = msg["text"]
        if SHARED_USE.search(text):
            return None
        question = msg.get("answer_question") or {}
        if question.get("field") in {"queries", "cases"}:
            continue
        for clause in re.split(r"(?<=[.!?;])\s+|\n", text):
            if re.search(r'[?«»"“”]|\b(?:если|может быть|возможно|не собираюсь|не буду|не я)\b', clause, re.I):
                continue
            short = (normalized(clause) in PERSONAL_AUDIENCE
                     and (question.get("field") == "audience"
                          or (not question and normalized(clause) in {"для себя", "только для себя"})))
            if short or PERSONAL_USE.search(clause) or (external_question and AUTHOR_HELP.search(clause)):
                return {"quote":clause.strip(),"source":"current","turn":msg.get("turn")}
    return None


def sources(project, message, turn, intent):
    """Keep opening context and recent distinct learner statements across stages."""
    older = [m for m in teaching_history(project) if m["role"] == "user" and m.get("turn") != turn
             and not m.get("intent") and (not m.get("discussion") or m.get("decision_evidence") is not False)]
    pool = {}
    for entry in older[:3] + older[-18:]:
        pool[entry["text"]] = entry
    rows = [{"id": f"h{i}", "text": m["text"], "stage": m["stage"], "turn":m.get("turn")}
            for i, m in enumerate(pool.values())]
    if not intent:
        rows.append({"id": "current", "text": message})
    return rows


def discussion_history(project):
    history = teaching_history(project)
    if not personal_project(projected_draft(project, 0).get("audience")):
        return history
    return [msg for msg in history if msg["role"] != "tutor" or (
        msg.get("question_field") != "audience"
        and not unsuitable_question(msg.get("prompt", ""), True, msg["stage"])
        and not unsuitable_question(msg["text"], True, msg["stage"])
    )]


def decision_fields(index):
    return {key: parts[0] for key, parts in fields(index).items()
            if key not in {"name", "problem", "instruction_rule", "test_query", "test_expected"}}


def readiness_issues(project, index, draft):
    return formal(index, draft, project) or unambiguous_content_issues(index, draft)


def lesson_state(project, index):
    draft = projected_draft(project,index)
    issues = readiness_issues(project,index,draft)
    gaps = list(dict.fromkeys(note["field"] for note in issues))
    return draft, issues, gaps


def exercise_focus(project, index, question=None):
    """Use the currently assigned decision, or the first actionable course gap."""
    action = lesson_action(project,index,candidate=question)
    active = action.get("question")
    if active and not active.get("choices"):
        return active["field"]
    return None


EXAMPLE_AGREEMENT = re.compile(
    r"^(?:да(?:[, ]+подходит)?|подходит|давай(?:те)?\s+так|(?:возьм[её]м|бер[её]м|используй(?:те)?|используем)\s+"
    r"(?:этот\s+)?(?:пример|вариант)|как\s+ты\s+предложил[аи]?)(?:[,.!;]|$)", re.I,
)
EXAMPLE_ACTION = re.compile(
    r"(?:^|\b)(?:действие\s*[:—]\s*|попрос(?:ил[аи]?|ить|и)\s+(?:ассистента|помощника)\s+)(.+?)(?:[.!?]|$)", re.I,
)
EXAMPLE_OBSERVATION = re.compile(
    r"(?:^|\b)(?:признак\s*[:—]\s*|(?:видимым|наблюдаемым)\s+признаком\b[^.!?]*?"
    r"\b(?:может быть|будет|служит|станет)\s+)(.+?)(?:[.!?]|$)", re.I,
)
EXAMPLE_CONDITION = re.compile(r"^(?:(?:но|и)\s+)?(?:только|при условии|при этом|не (?:больше|более|меньше))\b",re.I)


def example_material(index, field, reply, raw=None):
    if not field or not isinstance(reply, str) or not reply:
        return None
    raw = raw if isinstance(raw, dict) and raw.get("criterion") == criterion_id(index, field) else {}
    if field == "functions":
        action, observation = (raw.get(key) for key in ("action", "observation"))
        if not (has_content(action) and has_content(observation)
                and action in reply and observation in reply):
            action_match, observation_match = EXAMPLE_ACTION.search(reply), EXAMPLE_OBSERVATION.search(reply)
            if not action_match or not observation_match:
                return None
            action, observation = action_match[1], observation_match[1]
        value = f"{action.strip().rstrip('.')}. Признак выполнения: {observation.strip().rstrip('.')}"
        if len(value) > 400:
            return None
        parts = [action, observation]
    else:
        quote = raw.get("quote")
        if not has_content(quote) or quote not in reply:
            return None
        if index == 2 and field == "reasoning":
            # The model can cite only its introductory sentence. Prefer the
            # worked situation in the displayed answer over a generic preface.
            for match in re.finditer(r"(?:^|(?<=[.!])\s+)(?:например[, :]*)?(?:если|когда|на запрос|при запросе)\b",reply,re.I):
                sample = reply[match.start():].strip()
                if application(sample, {"field":"reasoning"}) and not wants_explanation(sample):
                    quote = sample
                    break
        if index == 2 and field == "role" and not INSTRUCTION_ROLE.search(quote):
            return None
        value = raw.get("case") if field == "cases" else wording(quote)
        if field == "cases" and (not isinstance(value,dict) or not all(
            has_content(value.get(key)) and value[key] in reply for key in ("query","conditions","expected","success")
        )):
            return None
        if not (checked := _candidate({"stage":index,"field":field,"source":"example","quote":quote,"value":value},
                                      {"example":reply},index,"answer")):
            return None
        value = checked[2]
        parts = [quote]
    return {"field":field,"criterion":criterion_id(index,field),"value":value,"parts":parts}


def example_match(text, example):
    """Return user material beyond the example, or None for an unrelated answer."""
    if not example or text.rstrip().endswith("?") or re.match(r"^\s*(?:нет|не подходит)\b",text,re.I):
        return None
    if re.fullmatch(r"(?:да[, ]+)?(?:подходит(?: этот пример)?|согласен|согласна|оставляем|так и сделаем|бер[её]м)[.!]*",text.strip(),re.I):
        return ""
    if match := EXAMPLE_AGREEMENT.match(text.strip()):
        tail = text.strip()[match.end():].lstrip(" ,.!;—\n")
        return None if re.match(r"^но\b",tail,re.I) and not EXAMPLE_CONDITION.match(tail) else tail
    mentor = example["parts"]
    # Shared topic words are not consent. Outside a multipart action/observation,
    # only a close quotation or an explicit selection adopts the mentor's words.
    if example.get("field") != "functions":
        def copied(part):
            words = normalized(part).split()
            return any(len(words) >= 3 and
                       SequenceMatcher(None,words,normalized(fragment).split()).ratio() >= .90
                       and QUALIFIER.findall(part.casefold()) == QUALIFIER.findall(fragment.casefold())
                       for fragment in mentor)
        pieces = list(clauses(text))
        return "" if copied(text) or (pieces and all(map(copied,pieces))) else None
    matched, extra = False, []
    for part in clauses(text):
        # A copied example may have an additional condition in the same sentence.
        original, *tail = re.split(r"\s*(?:,\s*|\s+)(?=(?:но|только если|при условии|при этом)\b)",part,maxsplit=1,flags=re.I)
        terms = question_terms(original)
        qualifiers = {normalized(word) for word in QUALIFIER.findall(original)}
        similar = any(qualifiers <= {normalized(word) for word in QUALIFIER.findall(fragment)} and (
            normalized(fragment) in normalized(original)
            or (len(terms & question_terms(fragment)) >= 3
                and len(terms & question_terms(fragment)) >= 0.6 * min(len(terms),len(question_terms(fragment))))
        ) for fragment in mentor)
        if similar and (not tail or EXAMPLE_CONDITION.match(tail[0])):
            matched = True
            extra.extend(tail)
        else:
            extra.append(part)
    return "\n".join(extra) if matched else None


def recent_example(project, index, focus):
    """Reuse the last offered example while its task is still active."""
    if not focus:
        return None
    answers = []
    messages = [row for row in project["messages"] if row["stage"] == index]
    for position in range(len(messages)-1,-1,-1):
        row = messages[position]
        if row["role"] == "user":
            answers.append(row)
            continue
        if row.get("error") or row.get("stopped"):
            continue
        previous = messages[position-1] if position else {}
        material = row.get("exercise_example")
        if not material and previous.get("intent") in {"hint","example","simple"} and "exercise_example" not in row:
            material = example_material(index,focus,row["text"])
        if material and material["field"] == focus and row.get("turn"):
            if any(answer.get("adopted_example") == row["turn"] for answer in answers):
                return None
            if not answers or all(example_match(answer["text"],material) is not None for answer in answers):
                return {**material,"turn":row["turn"]}
        if row.get("question") or any(answer.get("adopted_example") for answer in answers):
            return None
    return None


EXERCISE_REASONING = (
    "Чем такой ответ поможет в твоей задаче?",
    "Какой запрос ты отправишь, чтобы проверить, что помощник справляется?",
    "Возьми одно правило из черновика. На каком запросе оно защитит от ошибки?",
    "Почему тебе подходит этот способ получать информацию?",
    "Какую ошибку поможет заметить один из твоих тестов?",
)
REASONING_AFTER_EXAMPLE = (
    "Когда в твоей работе пригодится такой ответ?",
    "Какой запрос ты сам отправишь помощнику?",
    "На каком запросе ты проверишь это правило?",
    "В какой ситуации тебе пригодится этот источник?",
    "Что в ответе сразу выдаст ошибку в твоём тесте?",
)
ADVANCED_REASONING = (
    "Как выбранный формат поможет пользователю выполнить задачу?",
    "Какой запрос проверит это поведение на практике?",
    "Какой запрос покажет, что правило предотвращает ошибку?",
    "Почему выбранный источник подходит по полноте и свежести данных?",
    "Какое нарушение требований выявит один из твоих тестов?",
)


def reasoning_prompt(project, index, after_example=False):
    if after_example:
        return REASONING_AFTER_EXAMPLE[index]
    return (ADVANCED_REASONING if project.get("level") == LEVELS[-1] else EXERCISE_REASONING)[index]
EXERCISE_RETRY = (
    "Что ты написал бы помощнику в первый раз?",
    "Представь два ответа, хороший и плохой. По какой детали ты их отличишь?",
    "Что в ответе выдаст нарушение этого правила?",
    "Как помощник отличит свежий материал от старого?",
    "Какое нарушение ты сможешь заметить в ответе на уже записанный запрос?",
)


def exercise_question(index, field, prompt):
    return {"field":field,"criterion":criterion_id(index,field),"label":decision_fields(index)[field],
            "prompt":prompt,"kind":"text","choices":[],"origin":"exercise"}


def add_choices(question, choices, allow_multiple=False, recommended=None):
    question.update(choices=choices, question_text=question["prompt"], allow_multiple=allow_multiple)
    question["prompt"] += "\n\n" + "\n".join(f"{i}. {item}" for i, item in enumerate(choices, 1))
    if allow_multiple and len(choices) > 1:
        question["prompt"] += ("\n\nМожно выбрать оба подхода или описать свой." if len(choices) == 2
                               else "\n\nМожно выбрать все варианты или описать свой подход.")
    if type(recommended) is int and 1 <= recommended <= len(choices):
        question["recommended"] = recommended
        question["prompt"] += f"\n\nЯ бы начал с варианта {recommended}."
    return question


INPUT_CHOICES = ("Я сам присылаю материалы", "Помощник сам ищет материалы")


def input_choices(draft):
    description = draft.get("output") or draft.get("purpose") or ""
    anchor = f"Для задачи «{description.rstrip('.')}»" if 0 < len(description) <= 120 else "В твоём проекте"
    return add_choices({
        "field":"inputs", "criterion":criterion_id(0,"inputs"), "label":decision_fields(0)["inputs"],
        "kind":"text", "origin":"local",
        "prompt":f"{anchor} что тебе удобнее? Если помощник ищет сам, понадобится доступ к поиску.",
    }, list(INPUT_CHOICES), allow_multiple=True)


def lesson_action(project,index, *, candidate=None, resume=True):
    action = _lesson_action(project,index,candidate=candidate,resume=resume)
    if q:=action.get("question"):
        action["attempts"] = attempts(project,index,q)
    return action


def _lesson_action(project,index, *, candidate=None, resume=True):
    """The same decision drives the reply, the browser and the next incoming turn."""
    step = project["steps"][index]
    if step.get("proposal"):
        return {"kind":"confirm"}
    if step["status"]=="accepted":
        return {"kind":"done"}
    draft, issues, gaps = lesson_state(project,index)
    if project.get("trace_version") and (index==2 or (index==4 and draft.get("cases") and not issues)):
        validate = compound_instruction_gap if index==2 else compound_test_gap
        gap = validate(obligations(project,index),witnesses(project,index))
        if gap:
            prompt = f"{gap['message']} {gap['action']}"
            return {"kind":"clarify","question":exercise_question(index,gap["field"],prompt)}
    review = step.get("review") or {}
    replaced = (review.get("origin")=="api" and not review.get("criteria_results")
                and (index>=2 or (index==0 and any(item["field"] in {"name","problem"}
                                                  for item in review.get("remarks",[])))))
    if (review.get("status") in {"insufficient","revise"} and not replaced
            and review.get("origin") not in {"model_error","formal"}):
        notes = revision_feedback(step) or review.get("remarks",[])
        if notes and notes[0].get("field") in decision_fields(index):
            note = notes[0]
            text = note.get("action") or note.get("message") or review.get("next_action")
            identity = note.get("unlinked_decision")
            item = obligations(project,index).get(identity) if identity and index>=2 else None
            if not text or VAGUE_FEEDBACK.search(text):
                text = discussion_guidance(project,index,[{"field":note["field"],"message":RETRY_HELP[index].get(note["field"],"")}])
            question = exercise_question(index,note["field"],text)
            question.update(review_criterion=note.get("id"),gap=note.get("gap"),reason=note.get("why"))
            if item:
                question.update(revision=identity,target=item["text"])
            if index==4 and note["field"]=="cases":
                task = casework.revision_task(project,item,draft.get("cases"))
                if task:
                    question.update(task)
                    held = step.get("mentor_question") or {}
                    if held.get("manual") and held.get("revision")==identity and held.get("position")==task["position"]:
                        question = held
            if not question.get("part"):
                why = question.get("reason") or ""
                if item or not why or VAGUE_FEEDBACK.search(why):
                    why = focused_help(project,index,question)
                question["prompt"] = f'{why} {text}' if why != text else text
            return {"kind":"revise","question":question}
    if not issues:
        return {"kind":"review"}
    if step.get("decision_conflicts"):
        field = step["decision_conflicts"][0]
        return {"kind":"clarify","question":exercise_question(index,field,discussion_guidance(project,index,issues))}
    held = step.get("mentor_question") if resume else None
    if resume and not held and project["messages"]:
        last = project["messages"][-1]
        if last["role"] == "tutor" and last["stage"] == index and not last.get("error"):
            held = last.get("question") if (last.get("question") or {}).get("choices") else None
    if index == 4 and "cases" in gaps and not (
            candidate and candidate.get("field")=="reasoning" and "reasoning" in gaps):
        if task := casework.assignment(project,draft):
            question = {**exercise_question(index,"cases",task["prompt"]), **task}
            if held and all(held.get(k)==task.get(k) for k in ("position","part","scenario")):
                if held.get("manual") or held.get("full_prompt") == task["prompt"]:
                    question = held
            return {"kind":"ask","question":question}
    for question in (candidate,held):
        if question and question_matches_lesson(project,index,question,draft,gaps):
            return {"kind":"ask","question":question}
    question = guidance_question(project,index,issues)
    return {"kind":"ask","question":question,"fallback":True}


def displayed_discussion_question(project,index,action=None):
    action = action or lesson_action(project,index)
    question = action.get("question")
    if question and question.get("inline"):
        return None
    if action.get("fallback"):
        if index or not question or question["field"]!="inputs":
            return None
        draft = projected_draft(project,0)
        if not draft.get("audience") or not draft.get("purpose"):
            return None
    return question


def question_matches_lesson(project, index, question, draft, gaps):
    field, prompt = question["field"], question["prompt"]
    supported = field in gaps or (index == 1 and field in {"allowed","format","data"} and not draft.get(field))
    personal = personal_project(projected_draft(project,0).get("audience"))
    return (supported and (question.get("origin") == "exercise" or question_subject(index,prompt) in (None,field))
            and not unsuitable_question(prompt,personal,index))


def discussion_guidance(project, index, issues):
    if project["steps"][index].get("decision_conflicts"):
        return "Какое из этих правил оставить? Если подходят оба, скажи, когда действует каждое."
    fields = {note["field"] for note in issues}
    if fields == {"reasoning"}:
        return reasoning_prompt(project,index)
    if index == 0:
        scope = projected_draft(project, 0)
        tips = {
            "purpose": "Какую задачу ты хочешь поручить помощнику?",
            "audience": "Кто будет пользоваться помощником?",
            "inputs": input_choices(scope)["prompt"],
            "output": "Что тебе удобно получить в ответ?",
            "queries": (f"Ты хочешь получать «{scope['output'].rstrip('.')}». Что ты напишешь помощнику в одном таком случае?"
                        if scope.get("output") and len(scope["output"]) <= 80 else
                        "Возьми один реальный случай. Что ты напишешь помощнику?"),
        }
        for field in tips:
            if field in fields:
                return tips[field]
    if index == 1:
        if "missing" in fields:
            materials = projected_draft(project,0).get("inputs","").strip(".!? ")
            if 0 < len(materials) <= 100 and "\n" not in materials:
                return f"Помощник опирается на «{materials}». Что он сделает, если этих сведений не будет?"
            return "Что помощник скажет, если ему не хватит материалов?"
        if "offtopic" in fields:
            return "Что помощник скажет, если его спросят о чём-то не по теме?"
        if "limits" in fields:
            return "Чего помощник не должен делать?"
        return "Возьми одну задачу помощника. Как ты поймёшь, что он справился?"
    if index == 2:
        if "role" in fields:
            return "Какую задачу помощник будет выполнять в каждом разговоре?"
        if "audience" in fields:
            return "Кто будет обращаться к помощнику?"
        if "behavior" in fields:
            return "Какое действие помощник должен выполнить по запросу?"
        if fields <= {"sources","limits","exceptions","format","reasoning"}:
            for field, tip in (
                ("sources","На какие материалы помощник может опираться?"),
                ("limits","Что помощник предложит вместо действия, которое ты запретил?"),
                ("exceptions","Что помощник сделает, если нужного материала не окажется?"),
                ("format","Что должно быть в каждом полезном ответе помощника?"),
            ):
                if field in fields:
                    return tip
        return reasoning_prompt(project,index)
    if index == 3:
        if "strategy" not in fields:
            for field, tip in (
                ("sources","Откуда помощник возьмёт нужную информацию?"),
                ("update","Как ты узнаешь, что пора заменить материал?"),
                ("tools","Нужен ли помощнику доступ к чему-то кроме того, что ты ему отправишь?"),
                ("rules","Когда помощник сможет ссылаться на этот материал?"),
                ("missing","Что помощник скажет, если не сможет открыть нужный материал?"),
            ):
                if field in fields:
                    return tip
        return "База нужна, если помощник регулярно обращается к одной коллекции. Хочешь хранить материалы отдельно или получать их при каждом запросе?"
    if "cases" in fields:
        if task := casework.assignment(project,projected_draft(project,index)):
            return task["prompt"]
        return next(item["message"] for item in issues if item["field"]=="cases")
    return reasoning_prompt(project,index)


GUIDANCE_ORDER = (
    ("purpose","audience","inputs","output","queries"),
    ("missing","offtopic","limits","functions"),
    ("role","audience","behavior","sources","limits","exceptions","format"),
    ("strategy","sources","update","tools","rules","missing"),
    ("cases",),
)


def guidance_question(project, index, issues):
    """Use the same issue for the visible prompt and the next answer's context."""
    if not issues or project["steps"][index].get("decision_conflicts"):
        return None
    fields = {note["field"] for note in issues} & decision_fields(index).keys()
    field = next((name for name in GUIDANCE_ORDER[index] if name in fields),
                 "reasoning" if "reasoning" in fields else None)
    if not field:
        return None
    if (index,field) == (0,"inputs"):
        return input_choices(projected_draft(project,0))
    # Generate the prompt only for the chosen criterion, so an unrelated open
    # field cannot turn a specific question back into a general one.
    return exercise_question(index,field,discussion_guidance(project,index,[note for note in issues if note["field"]==field]))


RETRY_HELP = (
    {
        "purpose":"Назови одну реальную задачу, с которой тебе нужна помощь. Можно начать с «мне нужно, чтобы помощник…».",
        "audience":"Пользователь — тот, кто сам пишет помощнику. Если будешь обращаться только ты, так и укажи.",
        "inputs":"Возьми одну рабочую ситуацию. Можно прислать помощнику уже готовый материал или поручить ему искать самому. Во втором случае понадобится доступ к источникам.",
        "queries":"Для примера подойдёт просьба, которую можно отправить в чат. Возьми одну обычную задачу и напиши, как попросишь её выполнить.",
        "output":"Представь, что ответ уже пришёл. Скажи, что в нём нужно увидеть: например, список, объяснение или готовый черновик.",
        "reasoning":"Подойдёт короткая причина из твоей работы. Например, что станет проще или какую ошибку поможет избежать твой выбор.",
    },
    {
        "missing":"Допустим, для ответа не хватает важного факта. Помощник может спросить именно этот факт или сказать, что без него ответ будет ненадёжным. Выбери подход для своей задачи.",
        "offtopic":"Представь запрос совсем из другой области. Помощник может коротко сказать, в чём он помогает, и предложить вернуться к задаче.",
        "limits":"Здесь нужна конкретная граница. Можно выбрать действие, которое помощник не должен выполнять, или указать, какие материалы ему разрешено использовать.",
        "functions":"Возьми одну задачу из паспорта проекта. Запиши действие и результат, который можно увидеть в ответе.",
        "reasoning":"Представь один обычный запрос и два ответа. В хорошем есть результат, который нужен тебе. В плохом не хватает одной важной детали. Начни с этой детали.",
    },
    {
        "audience":"Укажи, для кого помощник объясняет материал. От этого зависит сложность слов.",
        "role":"Начни инструкцию с одной фразы о том, кому и с какой задачей помогает ассистент.",
        "behavior":"Возьми уже согласованную функцию и запиши её как постоянное правило. Так помощник сможет применять её в каждом разговоре.",
        "sources":"Укажи, откуда брать факты для ответа. Это поможет отличить разрешённый источник от случайной находки.",
        "limits":"Запиши одно уже согласованное ограничение как прямое правило для помощника. Если есть условия или исключения, сохрани их в той же фразе.",
        "exceptions":"Возьми один трудный случай. В правиле сначала опиши, когда он возникает, затем — что должен сделать помощник.",
        "format":"Опиши, из чего должен состоять ответ. Сохрани важные детали из паспорта, например количество, язык или срок.",
        "reasoning":"Представь, что из черновика убрали одно правило. Подойдёт даже короткий ответ вроде «без него помощник выдумает недостающие данные».",
    },
    {
        "strategy":"Если всё нужное помещается в сообщение или приложенный файл, отдельная база может не понадобиться. Она уместна, когда нужно обращаться к одним и тем же материалам много раз.",
        "sources":"Назови конкретный материал, который помощник будет читать. Сообщение, файл и самостоятельный поиск — разные способы получить сведения.",
        "update":"Для меняющихся сведений можно указывать дату или версию. Реши, кто передаст более свежий материал, когда он появится.",
        "tools":"Отдельный инструмент нужен, когда помощник должен сам что-то получить или сделать. Для работы только с присланным текстом можно обойтись без него.",
        "rules":"Выбери одно правило работы с материалом. Например, при расхождении версий помощник может опираться на самую свежую из присланных.",
        "missing":"Если источник недоступен, важно избежать выдуманных фактов. Можно проверить другой разрешённый источник или прямо сказать, что подтверждения нет.",
        "reasoning":"Свяжи выбор с реальной работой: что ты сможешь присылать сам и почему этого достаточно либо зачем нужно хранить материалы отдельно.",
    },
    {
        "cases":"Начни с одной просьбы к помощнику. По ней мы сможем проверить, выполняет ли он твою задачу.",
        "reasoning":"Возьми один тест. Объясни, какую ошибку он поможет заметить. Например, помощник мог нарушить согласованное ограничение.",
    },
)


VAGUE_FEEDBACK = re.compile(
    r"пока неясно,? что именно проверять|опиши наблюдаемый результат|уточни свой ответ|"
    r"подтверди решение в проверочных случаях|обоснуй свой выбор|ответь подробнее|"
    r"в проверочных случаях нужно подтвердить решение", re.I)


def focused_help(project, index, question, *, off_topic=False):
    """Explain one open field using a short, already recorded fact when available."""
    if not question:
        return RETRY_HELP[index]["purpose"] if index==0 else STAGES[index]["goal"]
    field = question["field"]
    draft = projected_draft(project,index)
    scope = projected_draft(project,0)
    fact = next((v for v in (question.get("target"),draft.get(field),scope.get("output"),
                              scope.get("purpose"),scope.get("audience"))
                 if isinstance(v,str) and 2<len(v)<100 and "\n" not in v),None)
    pieces = []
    if off_topic:
        pieces.append(f'Вернёмся к проекту. Эта реплика не объясняет пункт «{question["label"]}».')
    if fact:
        pieces.append(f'Уже есть «{fact.rstrip(".")}».')
    tip = RETRY_HELP[index].get(field)
    if field=="cases" and question.get("target"):
        tip = ("Сопоставь это с одним из твоих тестов. Можно написать «В первом тесте ожидаю…» "
               "и назвать деталь, без которой ответ придётся переделать.")
    if field=="missing" and casework.independent(scope):
        tip = ("Сначала помощник ищет сам. Если даже в других разрешённых источниках нет подтверждения, "
               "важно сказать об этом, чтобы не выдумать факты.")
    if tip:
        pieces.append(tip)
    return " ".join(pieces) or question["prompt"]


def task_key(question):
    return tuple((question or {}).get(k) for k in
                 ("criterion","review_criterion","gap","revision","position","scenario","part"))


def attempts(project,index,question):
    """Count attempts on the same obligation, including across review and reload."""
    count = 0
    for row in reversed(project["messages"]):
        if row["stage"] != index or row["role"] != "user" or row.get("intent") or row.get("decision_intent")=="explain":
            continue
        prior = row.get("answer_question") or row.get("answer_guidance") or {}
        if task_key(prior)!=task_key(question):
            if question.get("revision") and prior.get("revision"):
                continue
            break
        count += 1
    return count


def stalled_question(project,index,question,plan):
    return (not plan["teaching"] and not plan["proposal"]
            and task_key(plan["active_question"])==task_key(question)
            and attempts(project,index,question)>=2)


def retry_help(project,index,question):
    tip = focused_help(project,index,question)
    if question.get("choices"):
        return tip+" Выбери ближайший вариант по номеру или напиши свой."
    if question.get("suggestion"):
        return question.get("failure",tip)+" Если подходит, ответь «да». Можно написать свой вариант."
    if question.get("revision"):
        return tip+" "+question["prompt"]
    if index==0 and question["field"]=="purpose":
        return "Начни с одной работы, которую хочется ускорить. Например, «Хочу, чтобы помощник составлял конспект по моим записям». Какую работу ты поручишь ему?"
    if index==1 and question["field"]=="missing":
        return ("Представь, что ни один доступный источник не подтвердил нужный факт. "
                "Чтобы помощник ничего не выдумал, можно написать «Если факт не подтверждён, скажи об этом и не строй на нём ответ». "
                "Как поступить в твоём проекте?")
    if index==2 and question["field"]=="reasoning":
        rule = projected_draft(project,1).get("limits","").splitlines()
        if rule:
            return (f'Возьми принятое правило «{rule[0]}». Покажи один ответ, в котором оно нарушено. '
                    'Начни с «Если убрать это правило, помощник может…». Так станет видно, зачем оно нужно.')
    if index==4 and question.get("part")=="query":
        query = projected_draft(project,0).get("queries","")
        if isinstance(query,str) and query.strip():
            return f'Уже есть пример из проекта «{query.strip().splitlines()[0]}». Возьми его за основу и напиши одну просьбу, которую можно отправить без пояснений.'
    if index==3 and question["field"]=="strategy":
        return "Речь о постоянном хранилище. Даже без него можно искать сведения во внешних источниках. Нужна ли отдельная база? Можно ответить «да» или «нет»."
    return "Давай заполним только один пункт. "+tip+" "+question["prompt"]


def model_context(project, index, message, question, turn, intent):
    stage = project["steps"][index]
    audience = projected_draft(project, 0).get("audience")
    personal = personal_project(audience)
    draft, issues, gaps = lesson_state(project,index)
    recent = []
    for msg in discussion_history(project)[-5:]:
        if msg.get("turn") == turn or msg.get("error") or msg.get("kind") == "opening":
            continue
        text = msg["text"]
        if msg["stage"] == 2 and msg["role"] == "user" and not msg.get("intent"):
            text = learner_question(text)
        if text:
            recent.append({"role":msg["role"],"text":text[:600]})
    earlier_question = next((m["text"] for m in reversed(recent)
                             if m["role"] == "user" and wants_explanation(m["text"])), "")
    feedback = revision_feedback(stage)
    if feedback:
        gaps = [feedback[0]["field"]]
        question = lesson_action(project,index).get("question") or question
    return {
        "project": project["name"], "stage": index, "level": project["level"],
        "message": message if intent else None,
        "help": intent, "active_question": question,
        "attempts": attempts(project,index,question) if question else 0,
        "goal": STAGES[index]["goal"], "assignment": STAGES[index]["task"], "criteria": criteria(index),
        "assistant_user": audience or None,
        "personal_use": personal,
        "next_decision_context": discussion_guidance(project,index,issues) if not question and issues and draft else None,
        "revision_feedback": [{k:f[k] for k in ("id","field","why","action","unlinked_decision","gap")
                               if k in f} for f in feedback],
        "card": [{"stage": i, "status": step["status"],
                  "values": {} if step["status"] == "stale" else {k:v for k,v in projected_draft(project,i).items() if v}}
                 for i, step in enumerate(project["steps"])],
        "pending": [{"stage": change["stage"], "field": change["field"], "value": change["value"]}
                    for step in project["steps"] for change in (step.get("proposal") or {}).get("changes", [])],
        "author": sources(project, message, turn, intent),
        "evidence": {str(i):step["evidence"] for i,step in enumerate(project["steps"])
                     if step["status"] != "stale" and step.get("evidence")},
        "prior_questions": [item for item in stage.get("asked_decisions", [])
                            if not unsuitable_question(item["prompt"], personal, index)][-12:],
        "recent_dialogue": recent,
        "decision_keys": {section:list(decision_fields(i)) for i, section in enumerate(DECISION_SECTIONS)},
        "learning_criteria": learning_criteria(),
        "open_criteria": gaps,
        "open_decisions": [{"criterion":criterion_id(index, field), "topic":decision_fields(index).get(field, field)}
                           for field in gaps],
        "decisions": [item for item in active_decisions(project)
                      if item["current"] or item["status"] in {"pending", "unclassified"}][-24:],
        "course_materials": for_stage(index, message, earlier_question)[:2] if intent or wants_explanation(message) else [],
    }


def mentor_payload(context, operation):
    """Keep authored evidence and project material in different wire fields."""
    index = context["stage"]
    keys = ("project","stage","level","active_question","assistant_user","personal_use","pending")
    data = {key:context[key] for key in keys}
    if operation != "extract":
        data["attempts"] = context.get("attempts",0)
        data["pending"] = [item if item["stage"] != 2 else {"stage":2,"field":item["field"]}
                           for item in context["pending"]]
    for key in {
        "extract":("learning_criteria","open_criteria"),
        "teach":("goal","open_decisions","next_decision_context"),
        "help":("goal","open_decisions","next_decision_context"),
    }[operation]:
        data[key] = context[key]
    if context["revision_feedback"]:
        data["revision_feedback"] = context["revision_feedback"]
    current = next((row for row in context["author"] if row["id"] == "current"), None)
    history = [row for row in context["author"] if row["id"] != "current" and row["stage"] != 2]
    if operation == "extract":
        history = history[:1] + history[-5:] if len(history) > 6 else history
        data["author"] = [dict(row,text=row["text"][:560]) for row in history]
    elif operation == "help":
        data["author"] = [dict(row,text=row["text"][:400]) for row in history[-3:]]
    else:
        data["author"] = []

    if index == 2 and current and operation != "help":
        data["project_material"] = {"id":"current","type":"assistant_instruction_draft"}
        if operation == "extract":
            data["project_material"]["text"] = current["text"]
        elif wants_explanation(current["text"]):
            data["learner_question"] = learner_question(current["text"])
    elif current and operation != "help":
        data["author"].append(current)

    card = []
    for section in context["card"]:
        values = section["values"]
        if section["stage"] == 2:
            if operation == "extract" and index == 2 and "project_material" in data and values:
                data["project_material"]["previous_draft"] = values
            section = dict(section, documented=list(values))
            values = {}
        card.append(dict(section,values=values))
    # The mentor receives approved facts, never a pasted instruction as
    # a command. Later stages need the actual conditions, not just field names.
    material = context["card"][2]["values"]
    facts = {k:material[k] for k in ("limits","format","sources","exceptions") if material.get(k)}
    if facts and (index>2 or (index==2 and operation!="extract")):
        data["instruction_facts"] = facts
    data["card"] = card
    return data


def question_for(project, index, draft, raw, messages, kind):
    if not isinstance(raw, dict):
        return None
    field, prompt = raw.get("field"), raw.get("prompt")
    if isinstance(raw.get("criterion"), str):
        field = next((name for name in decision_fields(index)
                      if criterion_id(index, name) == raw["criterion"]), None)
    if not isinstance(field, str) or field not in decision_fields(index) or not isinstance(prompt, str):
        return None
    prompt = prompt.strip()
    if not 10 <= len(prompt) <= 300 or not prompt.endswith("?") or prompt.count("?") != 1:
        return None
    described = question_subject(index,prompt) or field
    if described != field:
        return None
    if index == 2 and field == "exceptions" and re.search(r"\b(?:неполн\w*|не хватает|недоста\w*|нет данных)\b",prompt,re.I):
        # A recorded policy can already answer the question even before the
        # learner has copied it into the system instruction.
        if project.get("trace_version") and projected_draft(project,1).get("missing"):
            return None
    audience = (draft if index == 0 else projected_draft(project, 0)).get("audience")
    if unsuitable_question(prompt, personal_project(audience), index):
        return None
    if index == 0 and field == "queries" and not re.search(
            r"\b(?:запрос\w*|пример\w*|вопрос\w*|спрос\w*|напиш\w*|обрат\w*|сказ\w*)", prompt, re.I):
        return None
    if index == 0 and field == "audience" and not re.search(
            r"\b(?:кто|кого|кому|аудитори\w*|пользовател\w*|люд\w*|человек\w*|групп\w*)\b", prompt, re.I):
        return None
    if index == 0 and field != "purpose" and re.search(r"что\s+(?:должен|будет)\s+делать\s+(?:ассистент|помощник)",
                                                         prompt.casefold()):
        return None
    if index == 3 and field == "update" and draft.get("strategy") == "Не нужна":
        return None
    clarification = raw.get("clarification")
    retry = (kind in {"conflict", "uncertain", "incomplete"} and isinstance(clarification, str)
             and len(clarification.strip()) >= 12)
    personal = personal_project(audience)
    asked = [item for item in project["steps"][index].get("asked_decisions", [])
             if not unsuitable_question(item["prompt"], personal, index)]
    gaps = {note["field"] for note in readiness_issues(project,index,draft)}
    if field not in gaps:
        return None
    if any(row["field"] == field for row in asked) and not retry:
        return None
    if any(normalized(row.get("question_text", row["prompt"])) == normalized(prompt) for row in asked):
        return None
    terms = question_terms(prompt)
    if not retry and len(terms) >= 3:
        for row in asked:
            previous = question_terms(row.get("question_text", row["prompt"]))
            if len(previous) >= 3 and len(terms & previous) / len(terms | previous) >= 0.8:
                return None
    # Compare intent keys and wording from the legacy turns as well.
    if not retry and any(m.get("stage") == index and m.get("question_field") == field
                         and not unsuitable_question(m.get("prompt", ""), personal, index) for m in messages):
        return None
    question = {"field":field, "criterion":criterion_id(index,field), "label":decision_fields(index)[field],
                "prompt":prompt, "kind":"text", "choices":[]}
    choices = raw.get("choices")
    if (field not in {"functions", "cases"} and isinstance(choices, list) and 1 <= len(choices) <= 4
            and all(has_content(item) and len(item) <= 120 and not re.search(r"[?\n]", item) for item in choices)
            and len({normalized(item) for item in choices}) == len(choices)):
        if {normalized(item) for item in choices} == {"да", "нет"}:
            if field == "reasoning":
                return None
            raw = dict(raw, allow_multiple=False)
        add_choices(question, [item.strip() for item in choices],
                    raw.get("allow_multiple") is True, raw.get("recommended"))
    return question


def question_subject(index, text):
    for pattern, targets in QUESTION_CONCEPTS:
        if index in targets and re.search(pattern,text,re.I):
            return targets[index]
    return next((key for key, pattern in QUESTION_INTENTS.items()
                 if key in decision_fields(index) and re.search(pattern,text,re.I)), None)


QUESTION_FILLER = {"как", "какой", "какие", "что", "для", "кому", "кто", "каким", "этого", "должен",
                   "должны", "будет", "будут", "ты", "вы", "свой", "ваш", "твой", "об", "под"}


def question_terms(prompt):
    return {word[:5] for word in normalized(prompt).split() if len(word) >= 4 and word not in QUESTION_FILLER}


ORDINAL = re.compile(r"^(?:(?:нет|да)\s+)?(?:(?:лучше|выбираю|давай|бер[её]м)\s+)?"
                     r"((?:перв|втор|четверт)(?:ый|ой|ая|ое|ую|ого)|"
                     r"трет(?:ий|ья|ье|ью|ьего)|последн(?:ий|яя|ее|юю|его)|[1-4])(?:\s+(?:вариант\w*|пункт\w*))?$")
ALL_OPTIONS = re.compile(r"^(?:все(?:\s+(?:вместе|варианты))?|оба(?:\s+варианта)?|обе(?:\s+версии)?)$")
REFERENCE = re.compile(r"^(?:как\s+(?:ты|вы|в|на|раньше|предложено)|этот вариант|тот вариант|так же|давай так)\b")
DESCRIBED_CHOICE = re.compile(r"^(?:тот|та|то)(?:\s+вариант)?\s+(?:где|в котором|в которой)\s+(.+)$")
REVISE_CHOICE = re.compile(r"^(?:нет\s+(?:лучше|давай)|(?:все\s+таки\s+)?лучше)\s+")
NON_DECISION = re.compile(r"^(?:нет|да|ага|ок|понял\w*|не знаю|пока|может|возможно|наверное|"
                          r"я не знаю|(?:я )?не уверен[а]?|затрудняюсь|думаю|предположим|приведи|объясни|подскажи|выбери|реши|как|зачем|почему)(?:\b|$)")
PERSONAL_AUDIENCE = {"я", "себе", "для себя", "только я", "только для себя"}
DETAIL_LEVEL = re.compile(r"^(?:(?:очень|максимально|довольно) )?(?:кратко|коротко|подробно|детально|сжато)(?: и ясно)?$")


def contextual_answer(text, question):
    """Resolve references against choices that the learner actually saw."""
    words = normalized(text)
    choices = (question or {}).get("choices", [])
    if "?" in text:
        return None, False
    for choice in choices:
        if words == normalized(choice):
            return [choice], True
    if (question or {}).get("field") == "strategy":
        approach = re.sub(r"^(?:(?:я )?хочу |будем |давай )", "", words)
        if re.fullmatch(r"(?:получать|искать|брать)(?: их| данные| информацию| материалы)? при каждом запросе|"
                        r"(?:обойдемся )?без (?:отдельной )?базы(?: данных)?|(?:отдельная )?база не нужна|"
                        r"не нужна(?: отдельная база)?", approach):
            return ["Не нужна"], True
        if re.fullmatch(r"хранить (?:их|данные|информацию|материалы) отдельно|нужна(?: (?:отдельная )?база)?", approach):
            return ["Нужна"], True
    if match := ORDINAL.fullmatch(words):
        token = match[1]
        if token.isdecimal() and not choices and words == token:
            return None, False
        if token.startswith("последн"):
            position = len(choices)
        else:
            position = int(token) if token.isdecimal() else next(
                i for i, stem in enumerate(("перв", "втор", "трет", "четверт"), 1) if token.startswith(stem))
        return ([choices[position-1]] if 1 <= position <= len(choices) else None), True
    if ALL_OPTIONS.fullmatch(words):
        matching_count = len(choices) == 2 if words.startswith(("оба", "обе")) else len(choices) > 1
        return (choices if matching_count and question.get("allow_multiple") else None), True
    if described := DESCRIBED_CHOICE.fullmatch(words):
        terms = question_terms(described[1])
        matches = [choice for choice in choices if terms and terms <= question_terms(choice)]
        return (matches if len(matches) == 1 else None), True
    if REFERENCE.match(words):
        recommended = (question or {}).get("recommended")
        explicit_recommendation = re.fullmatch(r"как (?:ты|вы) (?:предложил\w*|рекомендовал\w*)", words)
        if explicit_recommendation and type(recommended) is int and 1 <= recommended <= len(choices):
            return [choices[recommended-1]], True
        return None, True
    return None, False


def selection_value(index, question, selected):
    """Keep the original labels for evidence, map their meaning to the field schema."""
    label = " и ".join(selected)
    polarity = normalized(label)
    descriptor = fields(index).get(question["field"], ())
    if len(descriptor) == 2 and all(isinstance(v, str) for v in descriptor[1]):
        options = {normalized(v): v for v in descriptor[1]}
        if polarity in options:
            return options[polarity]
        for positive in options:
            if "не " + positive in options and polarity in {"да", "нет"}:
                return options[positive if polarity == "да" else "не " + positive]
    if polarity in {"да", "нет"}:
        if question["field"] == "reasoning":
            return ""
        subject = question.get("question_text") or question["prompt"].splitlines()[0]
        return f"{subject} — {label}"
    return label


def choice_notice(field, value):
    if field == "strategy":
        if value == "Не нужна":
            return ("Отдельная база не нужна. Помощник всё равно может искать сведения во внешних "
                    "источниках при каждом запросе, если подключить поиск.")
        return "Выбрали отдельную базу. В ней можно хранить материалы, которые нужны снова и снова."
    return f"Учёл твой выбор «{value}»."


def previous_choice_for_revision(project, index, text):
    if not REVISE_CHOICE.match(normalized(text)):
        return None
    last = next((msg for msg in reversed(project["messages"])
                 if msg["stage"] == index and msg["role"] == "user"), None)
    if not last or not (question := last.get("answer_question")) or not question.get("choices"):
        return None
    if project["steps"][index].get("proposal"):
        return None
    for decision in active_decisions(project):
        if (decision["current"] and decision["stage"] == index and decision["destination"] == question["field"]
                and any(source.get("selected") and source.get("turn") == last.get("turn") for source in decision["source"])):
            return question
    return None


def direct_context_answer(text, field):
    if field == "strategy":
        return knowledge_decision(text)
    fragment = text.rstrip(".!").strip()
    if field != "format" and DETAIL_LEVEL.fullmatch(normalized(fragment)):
        return None
    if (field not in {"audience", "inputs", "output", "format", "tools", "sources", "limits", "missing", "behavior"}
            or not normalized(fragment) or len(normalized(fragment).split()) > 10
            or re.search(r"[.!?;,\n:]", fragment) or NON_DECISION.match(normalized(fragment))):
        return None
    return fragment


def decision_clause(quote, original):
    """Recover a clipped qualifier only within a uniquely located source clause."""
    parts = [part.strip() for part in CLAUSE_BREAK.split(original)]
    enclosing = [part for part in parts if quote.casefold() in part.casefold()]
    if len(enclosing) == 1:
        return enclosing[0]
    return quote


def preserve_qualifiers(value, quote, original, field):
    if field in {"queries", "reasoning"}:
        return value, quote
    clause = decision_clause(quote, original)
    if len(CLAUSE_BREAK.split(clause)) > 1:
        # A leading acceptance or objection changes the conversation, not the
        # meaning of the clause it introduces.
        clause = re.sub(r"^(?:нет|да|пожалуй)\s*,\s*", "", clause, flags=re.I)
        if clause != quote and len(CLAUSE_BREAK.split(clause)) == 1:
            quote = clause
    if field == "functions" and clause != quote:
        start = clause.casefold().find(quote.casefold())
        before, after = clause[:start], clause[start + len(quote):]
        if (re.search(r"\b(?:и|или)\s*$", before, re.I)
                or re.match(r"^\s+(?:и|или)\b", after, re.I)) and not CONDITIONAL.search(clause):
            clause = quote
    if not any(pattern.search(clause) or pattern.search(value) for pattern in (QUALIFIER, CONDITIONAL)):
        return value, quote
    if len(CLAUSE_BREAK.split(clause)) > 1 and normalized(value) != normalized(clause):
        # A summary of several decisions gives no reliable scope for the condition.
        return None, quote
    exact = wording(DIRECT_OUTPUT.sub("", clause) if field == "output" else clause)
    if field == "limits":
        exact = re.sub(r"^но\s+", "", exact, flags=re.I)
    exact = exact.rstrip(".!")
    return (exact, clause) if has_content(exact) and not exact.endswith("?") else (None, quote)


def _candidate(change, author, index, kind, current_question=None, selected=None):
    target, field, source, quote = (change.get(k) for k in ("stage", "field", "source", "quote"))
    if (type(target) is not int or not 0 <= target < len(STAGES) or not isinstance(field, str)
            or field not in decision_fields(target) or not isinstance(source, str)
            or not has_content(quote) or quote.casefold() not in author.get(source, "").casefold()):
        return None
    if target < index and (source != "current" or kind not in {"correction","conflict"}):
        return None
    if not selected and tentative_quote(author[source],quote):
        return None
    value = change.get("value")
    if target == 0 and not selected:
        if field != "queries" and isinstance(value,str) and SCOPE_META.match(value) and normalized(value) not in normalized(quote):
            return None
        if field == "audience" and not SHARED_USE.search(author[source]):
            personal = next((part for part in clauses(author[source]) if PERSONAL_USE.search(part)
                             and not re.search(r'[?«»"“”]|\b(?:если|может быть|возможно|не собираюсь|не буду|не я)\b', part,re.I)),None)
            if personal:
                return target, field, PERSONAL_USER, {"quote":personal,"source":source}
        if field == "purpose" and (PREFERENCE_REASON.match(quote) or TRADEOFF_REASON.match(quote) or PERSONAL_BENEFIT.match(quote)):
            return None
    if (target, field) == (0, "queries") and not selected and instruction_task(author[source]):
        if not re.search(r'[«"]([^»"]+)[»"]', quote):
            return None
    if target == 0 and field in {"audience", "queries"} and artifact_participant(quote):
        direct_answer = (source == "current" and (current_question or {}).get("field") == field
                         and not unclear_participant_question((current_question or {}).get("prompt", "")))
        clause = decision_clause(quote, author[source])
        if artifact_participant(clause) and (not direct_answer or ARTIFACT_ACTIVITY.search(clause)):
            return None
    if field == "queries" and not (selected or
        "?" in quote or re.search(r"\b(?:типичный запрос|пример запроса|запрос)\s*[:—]|[«\"]", quote, re.I)
        or f"«{quote}»".casefold() in author[source].casefold()
        or (source == "current" and (current_question or {}).get("field") == "queries")
    ):
        return None
    if target == 0 and field in {"purpose", "queries"} and (OUTPUT_EVIDENCE.match(quote.strip()) or DIRECT_OUTPUT.match(quote.strip())):
        return None
    if field not in {"queries", "cases"} and quote.rstrip().endswith("?"):
        return None
    personal = field == "audience" and normalized(quote) in PERSONAL_AUDIENCE
    if personal and source == "current" and (current_question or {}).get("field") == field:
        value = clean_decision(field, quote)
    elif target == 3 and field == "strategy":
        clause = decision_clause(quote, author[source])
        if CONDITIONAL.search(clause) or len(list(clauses(quote))) > 1:
            return None
        if not selected:
            value = ("Не нужна" if NO_SEPARATE_BASE.search(clause) or KNOWLEDGE_NEGATION.search(clause) else
                     knowledge_decision(clause) or knowledge_decision(quote) or value)
        if value not in ("Нужна","Не нужна"):
            return None
    elif target == 1 and field == "functions":
        if not isinstance(value, str) or not has_content(value) or len(value) > 400:
            return None
        value = wording(value)
    elif target == 4 and field == "cases":
        keys = ("requirement","kind","query","conditions","expected","success")
        if not isinstance(value, dict) or not all(has_content(value.get(key)) for key in keys) or value["kind"] not in TEST_KINDS:
            return None
        value = {key:value[key].strip() for key in keys}
    else:
        if not has_content(value) or len(value) > 1200:
            return None
        value = wording(value)
        if target == 0 and field == "output" and (tail := DIRECT_OUTPUT.sub("", quote)) != quote:
            value = tail.strip()
        if field == "queries" and not selected:
            quoted_request = re.search(r'[«"]([^»"]+)[»"]', quote)
            value = quoted_request.group(1).strip() if quoted_request else wording(quote)
        if field == "reasoning" and not selected:
            value = wording(quote)
        value = clean_decision(field, value)
        if not value:
            return None
        if field in {"purpose","output","inputs","reasoning"} and value.endswith("?"):
            return None
    if isinstance(value, str) and normalized(value) in UNSPECIFIED:
        return None
    if field not in {"cases", "strategy"} and not personal and not selected and not change.get("roles") and not change.get("literal"):
        value, quote = preserve_qualifiers(value, quote, author[source], field)
        if value is None or len(value) > (400 if field == "functions" else 1200):
            return None
    if field not in {"cases", "strategy"} and not personal and not selected:
        words = normalized(value).split()
        evidence = normalized(quote).split()
        if not any(w in evidence or (len(w) >= 3 and any(
            len(s) >= 3 and s[:min(4,len(w),len(s))] == w[:min(4,len(w),len(s))] for s in evidence
        )) for w in words):
            return None
    proof = {"quote":quote, "source":source}
    if change.get("roles"):
        proof["roles"] = list(change["roles"])
    return target, field, value, proof


def _collection_value(field, previous, value):
    if field == "functions":
        if any(normalized(row["text"]) == normalized(value) for row in previous) or len(previous) >= 25:
            return previous
        codes = {row["code"] for row in previous}
        code = next(f"R{i}" for i in range(1,26) if f"R{i}" not in codes)
        return [*previous, {"code":code,"text":value}]
    signature = ("requirement","kind","query","conditions")
    if any(all(row[k] == value[k] for k in signature) for row in previous) or len(previous) >= 25:
        return previous
    return [*previous, value]


RULE_FIELDS = {"allowed", "limits", "format", "behavior", "exceptions", "rules", "missing", "tools"}
POLICY_ACTION = re.compile(r"\b(?:отве(?:тить|тит|ча\w+)|отказ\w*|откаж\w*|уточн\w*|попрос\w*|"
                           r"поясн\w*|объясн\w*|сообщ\w*|ска(?:жи|жет|зать)|прерв\w*|игнорир\w*|"
                           r"перенаправ\w*|спрос\w*|запрос(?:ить|ит)|запрашива\w*)\b",re.I)


def append_rules(previous, value, prior_proof, proof):
    """Keep distinct, attributed rules from a single reply in their existing field."""
    prior = prior_proof if isinstance(prior_proof, list) else [prior_proof]
    if not proof.get("turn") or any(p.get("turn") != proof["turn"] for p in prior):
        return value, proof
    for line, item in zip(previous.splitlines(), prior):
        if normalized(value) == normalized(line) or proof["quote"] in item["quote"]:
            return previous, prior_proof
    if all(item["quote"] in proof["quote"] for item in prior):
        return value, proof
    return previous + "\n" + value, [*prior, proof]


def literal_claims(text, index):
    if index == 0:
        brief = DIRECT_BRIEF.match(text)
        if brief and (brief.end() == len(text) or text[brief.end()] in ".!,:;\n"):
            yield {"stage":0, "field":"purpose", "source":"current", "quote":brief[0], "value":brief["brief"]}
        if task := instruction_task(text):
            yield {"stage":0, "field":"purpose", "source":"current", "quote":task, "value":task}
        for clause in clauses(text):
            output = DIRECT_OUTPUT.sub("",clause)
            if output != clause and has_content(output) and not clause.endswith("?"):
                yield {"stage":0,"field":"output","source":"current","quote":clause,"value":output,"literal":True}
            if duty := DECLARED_DUTY.match(clause):
                literal = duty["duty"].rstrip(".!")
                yield {"stage":0,"field":"purpose","source":"current","quote":literal,"value":literal,"literal":True}
            if request := TYPICAL_QUERY.match(clause):
                yield {"stage":0,"field":"queries","source":"current","quote":request["query"],"value":request["query"]}
            if workflow := WORKFLOW.fullmatch(clause):
                yield {"stage":0,"field":"inputs","source":"current","quote":workflow["input"],
                       "value":workflow["input"],"literal":True}
                work = workflow["work"]
                if result := WORKFLOW_RESULT.search(work):
                    yield {"stage":0,"field":"output","source":"current","quote":result["output"],
                           "value":result["output"],"literal":True}
                    work = work[:result.start()]
                elif result := ONLY_RESULT.match(work):
                    yield {"stage":0,"field":"output","source":"current","quote":result["output"],
                           "value":result["output"],"literal":True}
                    work = ""
                if has_content(work):
                    yield {"stage":0,"field":"purpose","source":"current","quote":work,
                           "value":work.rstrip(",;.!"),"literal":True}
            if PREFERENCE_REASON.match(clause) or TRADEOFF_REASON.match(clause) or PERSONAL_BENEFIT.match(clause):
                yield {"stage":0,"field":"reasoning","source":"current","quote":clause,"value":clause}
    if index == 2:
        for quote in output_specs(text):
            yield {"stage":2,"field":"behavior" if STANDING_TASK.match(quote) else "format","source":"current","quote":quote,"value":quote,"literal":True}
        parts = list(clauses(text))
        if len(parts) > 2 and INSTRUCTION_PREFACE.fullmatch(parts[0]) and INSTRUCTION_ROLE.search(parts[1]):
            parts = parts[1:]
        if len(parts) > 1 and ROLE_OPENING.fullmatch(parts[0]):
            rules = []
            for clause in parts[1:]:
                fragments = [clause] if CONDITIONAL.search(clause) else DIRECTIVE_BOUNDARY.split(clause)
                for fragment in fragments:
                    field = next((name for name, pattern in INSTRUCTION_DIRECTIVES.items() if pattern.match(fragment)),None)
                    if field:
                        rules.append((field,fragment))
            if INSTRUCTION_ROLE.search(parts[0]) or len({field for field, _ in rules if field != "reasoning"}) >= 2:
                for field, quote in [("role",parts[0]), *rules]:
                    yield {"stage":2,"field":field,"source":"current","quote":quote,"value":quote,"literal":True}
    if index == 3:
        parts = list(clauses(text))
        parts = [part for part in parts if "?" not in part]
        for full in parts:
            if not CONDITIONAL.search(full) and (no_base := NO_SEPARATE_BASE.search(full)):
                yield {"stage":3,"field":"strategy","source":"current","quote":no_base["decision"],"value":"Не нужна"}
        parts = [piece for clause in parts for piece in SOURCE_AFTER_COMMA.split(clause)]
        for clause in parts:
            if re.match(r"^так\s+(?:проще|легче|удобнее|надёжнее)(?:\s*[:,—]|\s+потому)",clause,re.I):
                yield {"stage":3,"field":"reasoning","source":"current","quote":clause,"value":clause,"literal":True}
            for field, pattern in KNOWLEDGE_CLAUSES.items():
                if pattern.search(clause) and (field != "missing" or UNAVAILABLE_SOURCE.search(clause)):
                    rule, explanation = clause, None
                    for separator in re.finditer(r"[:,]\s*", clause):
                        tail = clause[separator.end():]
                        if KNOWLEDGE_RATIONALE.search(tail) and has_content(tail):
                            rule, explanation = clause[:separator.start()], tail
                            break
                    if explanation:
                        yield {"stage":3,"field":"reasoning","source":"current","quote":explanation,
                               "value":explanation,"literal":True}
                    yield {"stage":3,"field":field,"source":"current","quote":rule,"value":rule,"literal":True}
    if index <= 1:
        for requirement in EXPLICIT_REQUIREMENT.finditer(text):
            function, limit = requirement["function"], requirement["limit"]
            if normalized(function).split()[:1] == ["не"]:
                function, limit = None, limit or function
            for field, literal in (("functions",function), ("limits",limit)):
                if literal:
                    yield {"stage":1, "field":field, "source":"current", "quote":literal, "value":literal}
    if index == 1:
        for clause in clauses(text):
            if "?" in clause or classify_rule(clause):
                continue
            if boundary_action(clause) or EXPLICIT_PROHIBITION.match(clause):
                yield {"stage":1,"field":"limits","source":"current","quote":clause,"value":clause,"literal":True,
                       "roles":["project_boundary"]}
            elif FUNCTION_DIRECTIVE.match(clause) and not EXPLICIT_REQUIREMENT.fullmatch(clause.rstrip('.!;')):
                yield {"stage":1,"field":"functions","source":"current","quote":clause,"value":clause,"literal":True}
            elif DECLARED_FUNCTION.match(clause):
                action, *limits = COMPOUND_PROHIBITION.split(clause,maxsplit=1)
                yield {"stage":1,"field":"functions","source":"current","quote":action,"value":action,"literal":True}
                for limit in limits:
                    yield {"stage":1,"field":"limits","source":"current","quote":limit,"value":limit,"literal":True,
                           "addition":True}
            for part in re.split(r",\s*",clause):
                if FINAL_PROHIBITION.fullmatch(part.strip()):
                    yield {"stage":1,"field":"limits","source":"current","quote":part.strip(),"value":part.strip(),
                           "literal":True,"addition":True}


def same_source_rule(sources, rules):
    return bool(sources and rules and KNOWLEDGE_CLAUSES["rules"].search(sources)
                and normalized(sources) == normalized(rules))


def literal_test_cases(text, functions):
    """Recover independent observable cases when the requirement is unambiguous."""
    if not functions:
        return
    previous = None
    for clause in clauses(text):
        explicit = TEST_QUERY.search(clause)
        reused = SAME_TEST_QUERY.search(clause) if not explicit else None
        if explicit:
            query, condition, outcome = explicit[1], clause[:explicit.start()], clause[explicit.end():]
        elif reused and previous:
            condition, separator, outcome = clause[reused.end():].partition("—")
            if not separator or not re.search(r"\b(?:без|нет)\b", condition, re.I):
                continue
            query, prior_requirement = previous
        else:
            continue
        observation = TEST_OBSERVATION.sub("", outcome.strip()).strip()
        condition = condition.strip(" .,:—–")
        if not has_content(observation) or observation.endswith("?"):
            continue
        if reused or re.search(r"^(?:без|при отсутствии)\b",condition,re.I):
            kind = "Нет сведений"
        elif TEST_BOUNDARY.search(observation):
            kind = "Вне темы"
            condition = "Запрос за пределами указанной задачи"
        elif condition and not re.fullmatch(r"(?:и\s+)?(?:ещё|еще|затем|потом)", condition, re.I):
            kind = "Обычный"
        else:
            continue
        if reused:
            code = prior_requirement
        elif len(functions) == 1:
            code = functions[0]["code"]
        else:
            terms = question_terms(" ".join((query, condition, observation)))
            scores = sorted(((len(terms & question_terms(f["text"])),f["code"]) for f in functions),reverse=True)
            if scores[0][0] < 2 or scores[0][0] == scores[1][0]:
                continue
            code = scores[0][1]
        if kind == "Обычный":
            previous = query, code
        yield {"stage":4,"field":"cases","source":"current","quote":clause,
               "value":{"requirement":code, "kind":kind, "query":query,
                        "conditions":condition,"expected":observation,"success":observation}}


def case_amendment(text, cases):
    """Keep the original kind and conditions when the learner refines one named test."""
    for clause in clauses(text):
        marked = CASE_AMENDMENT.match(clause)
        if not marked or len(cases) == 0:
            continue
        ordinal = marked["ordinal"]
        number = (int(marked["number"]) if marked["number"] else len(cases) if ordinal.lower().startswith("послед")
                  else next((i for i, prefix in enumerate(("перв","втор","трет","четв","пят"),1)
                             if ordinal.lower().startswith(prefix)),0))
        if not 1 <= number <= len(cases):
            continue
        saved = cases[number - 1]
        remainder = clause[marked.end():]
        explicit = TEST_QUERY.search(remainder)
        if explicit and (expected := TEST_OBSERVATION.sub("",remainder[explicit.end():].strip())):
            query = explicit[1]
        elif not explicit and re.match(r"^(?:уточню|добавлю|важно|в хорошем ответе|ожидаю)\b",remainder,re.I):
            expected = remainder
            query = saved["query"]
            expected = f"{saved['expected'].rstrip('.')}\n{expected}"
        else:
            continue
        if has_content(expected) and not expected.endswith("?"):
            return number - 1, {**saved,"query":query,"expected":expected,"success":expected}, clause
    return None


def discussion_plan(project, index, text, answer, turn, intent, active_question=None, example=None, *, contribution=None):
    kind = answer["kind"]
    step = project["steps"][index]
    rows = sources(project,text,turn,intent)
    author = {r["id"]:r["text"] for r in rows}
    turns = {r["id"]:r.get("turn") for r in rows}
    patches, evidence, disputed = {}, {}, {}
    drafts = [projected_draft(project, stage) for stage in range(len(STAGES))]
    passport = drafts[0]
    scope = {k:normalized(passport.get(k,"")) for k in ("audience","purpose","inputs","output","queries")}
    selected, reference = contextual_answer(text, active_question) if not intent else (None, False)
    field = (active_question or {}).get("field")
    extra = example_match(text,example)
    amendment = (case_amendment(text,drafts[4].get("cases",[])) if index == 4 and not intent and not reference
                 and not wants_explanation(text) and kind not in {"conflict","question","off_topic"}
                 and step["status"] != "accepted" else None)
    if contribution:
        selected, reference = None, False
        amendment = contribution.get("change")
    if extra is not None:
        selected, reference, kind = None, False, "answer"
    if selected and field and field not in {"functions", "cases"}:
        kind = kind if kind in {"correction", "conflict"} else "answer"
        claims = [{"stage":index, "field":field, "source":"current", "quote":text, "value":selection_value(index, active_question, selected)}]
    else:
        selected = None
        claims = answer["changes"] if not intent and not reference and kind in CHANGE_KINDS else []
        if not intent and not reference:
            neutral = route_decisions(answer.get("decisions", []),active_question if index==1 else None)
            claims = requirement_claims([*claims, *neutral], author, text, index, kind)
    quantities = (measure_changes(text,drafts[2],step.get("instruction_basis",{}))
                  if index == 2 and kind in {"answer","correction"} and not intent and not reference else {})
    if quantities:
        # Keep a narrow correction out of whole-field replacement.
        claims = []
        kind = "correction"
        for name, value in quantities.items():
            prior = step.get("evidence",{}).get(name,[])
            refs = prior if isinstance(prior,list) else [prior]
            disputed[(index,name)] = {"stage":index,"field":name,"value":value,
                                      "evidence":[*refs,{"source":"current","turn":turn,"quote":text}]}
    candidates = []
    instruction_fields = set()
    specs = set()
    additions = set()
    literal = (direct_context_answer(text, field)
               if field and not intent and not reference and kind == "answer" and not active_question.get("choices")
               and not answer.get("decisions") and not step.get("decision_conflicts")
               else None)
    for item in claims:
        if not isinstance(item, dict):
            continue
        if (literal and item.get("stage") == index and item.get("field") == field and item.get("source") == "current"
                and isinstance(item.get("quote"), str) and normalized(item["quote"]) == normalized(text)):
            item = dict(item, value=literal)
        if found := _candidate(item, author, index, kind, active_question, selected):
            candidates.append((found, False))
    if selected and not candidates:
        selected = None
    if reference and not selected:
        kind = "uncertain"
    if not contribution and not intent and not reference and not quantities and (kind == "answer" or (index == 2 and kind == "correction")):
        explicit = list(literal_claims(text, index))
        if kind == "correction":
            explicit = [item for item in explicit if item["quote"] in set(output_specs(text))]
        if index==2:
            specs = set(output_specs(text))
            # The model can label a repeated permission as a new role or
            # explanation. Use the actual quoted rule and retain its scope.
            candidates = [(c,f) for c,f in candidates if not (
                c[0]==2 and c[3]["source"]=="current" and (
                    covered_permission(c[3]["quote"],drafts[2].get("limits"))
                    or any(c[3]["quote"] in spec or spec in c[3]["quote"] for spec in specs)))]
        if index == 2 and any(item["field"] == "role" for item in explicit):
            instruction_fields = {item["field"] for item in explicit} & {"behavior","exceptions","format","limits","sources"}
            candidates = [(candidate,recovery) for candidate,recovery in candidates
                          if not (candidate[0] == 2 and candidate[1] in instruction_fields)]
        if index == 0 and field == "queries" and not wants_explanation(text) and not instruction_task(text):
            quoted = re.search(r'[«"]([^»"]+)[»"]', text)
            if quoted and not any(item["field"] == "queries" for item in explicit):
                explicit.append({"stage":0, "field":"queries", "source":"current",
                                 "quote":quoted[0], "value":quoted[1]})
        if index == 0 and not passport.get("queries") and not any(item["field"] == "queries" for item in explicit):
            for row in reversed(rows[:-1]):
                tests = [dict(item,source=row["id"]) for item in literal_claims(row["text"],0) if item["field"] == "queries"]
                if tests:
                    explicit.extend(tests)
                    break
        if index == 1:
            additions = {item["quote"] for item in explicit if item.get("addition")}
            explicit_boundaries = {item["quote"] for item in explicit if item["field"] == "limits" and boundary_action(item["quote"])}
            if additions or explicit_boundaries:
                candidates = [(candidate,recovery) for candidate,recovery in candidates
                              if not (candidate[:2] in {(1,"limits"),(1,"allowed")} and candidate[3]["source"] == "current"
                                      and any(part in candidate[3]["quote"] or candidate[3]["quote"] in part
                                              for part in additions | explicit_boundaries))]
            missing = {name for name in ("functions","limits","offtopic") if not drafts[index].get(name)}
            for row in rows[:-1]:
                if row["stage"] != index:
                    continue
                for item in literal_claims(row["text"],index):
                    if item["field"] in missing:
                        explicit.append(dict(item,source=row["id"]))
                for part in clauses(row["text"]):
                    if "offtopic" in missing and "out_of_scope_policy" in classify_rule(part):
                        explicit.append({"stage":1,"field":"offtopic","source":row["id"],"quote":part,
                                         "value":part,"roles":["out_of_scope_policy"]})
        if index == 0:
            # A local user/assistant workflow separates evidence that a grouped
            # extraction can mistakenly reuse for both inputs and results.
            workflow_fields = {item["field"] for item in explicit if item.get("literal")}
            workflows = [part for part in clauses(text) if WORKFLOW.fullmatch(part)]
            candidates = [(candidate, recovery) for candidate,recovery in candidates
                          if not (candidate[0] == 0 and candidate[1] in workflow_fields
                                  and candidate[3]["source"] == "current"
                                  and any(candidate[3]["quote"] in part for part in workflows))]
        if index == 3 and any(item["field"]=="sources" for item in explicit):
            # A transfer method is a source. Do not file a rule there in its place.
            candidates = [(c,r) for c,r in candidates if not (c[:2]==(3,"sources")
                          and c[3]["source"]=="current" and KNOWLEDGE_CLAUSES["rules"].search(c[3]["quote"]))]
        if index == 4:
            for row in rows:
                if row["id"] != "current" and row["stage"] != index:
                    continue
                for case in literal_test_cases(row["text"], drafts[1].get("functions", [])):
                    if not any(found[1] == "cases" and found[2]["query"] == case["value"]["query"]
                               and found[2]["kind"] == case["value"]["kind"] for found,_ in candidates):
                        explicit.append(dict(case,source=row["id"]))
            for part in clauses(text):
                if TEST_RATIONALE.match(part):
                    explicit.append({"stage":4,"field":"reasoning","quote":part,"value":part,"source":"current"})
        if index == 2 and kind == "answer" and drafts[2].get("behavior") and not drafts[2].get("reasoning"):
            parts = list(clauses(text))
            if (parts and RULE_EFFECT.match(parts[0]) and len(normalized(parts[0]).split()) >= 4
                    and (field == "reasoning" or len(parts) > 1)):
                rationale = text[:text.find(parts[-1])].strip() if any(s in parts[-1] for s in specs) else text
                explicit.append({"stage":2,"field":"reasoning","source":"current","quote":rationale,
                                 "value":rationale,"literal":True})
        if literal and not any(found[3]["source"] == "current" for found, _ in candidates):
            explicit.insert(0, {"stage":index, "field":field, "source":"current", "quote":text, "value":literal})
        if additions:
            explicit.sort(key=lambda item: bool(item.get("addition")))
        for item in explicit:
            if found := _candidate(item, author, index, kind, active_question):
                stated_boundary = found[:2] == (1,"limits") and boundary_action(item["quote"])
                candidates.append((found, not stated_boundary and item["quote"] not in specs))
    exercise = application(text,active_question) if index == 2 and kind == "answer" and not intent else None
    if exercise and (found := _candidate(exercise, author, index, kind, active_question)):
        candidates = [(candidate, recovery) for candidate, recovery in candidates
                      if candidate[0] != 2 or candidate[3]["source"] != "current" or (candidate[3]["quote"] not in exercise["quote"] and exercise["quote"] not in candidate[3]["quote"])]
        candidates.append((found, False))
    # An accepted partial example and the learner's own request can complete
    # one exercise over two turns. Keep both sources, never invent a request.
    fragment = None
    if (index == 2 and field == "reasoning" and kind == "answer" and not intent and not exercise
            and extra is None and not specs and not drafts[2].get("reasoning")
            and (accepted := step.get("accepted_example"))):
        fragment = complete_application(accepted["value"], text)
        if fragment:
            candidates = [(c,f) for c,f in candidates if not (c[0]==2 and c[3]["source"]=="current"
                          and c[3]["quote"] in text)]
            candidates.append(((2, "reasoning", fragment, {"source":"current","quote":text}), False))
    accepted_part = None
    if extra is not None:
        field = example["field"]
        candidates = [(found,fallback) for found,fallback in candidates
                      if found[3]["source"] == "current" and found[3]["quote"].casefold() in extra.casefold()
                      and ((found[0],found[1]) not in {(index,field),(index,"reasoning")} or found[3]["quote"] in specs)]
        value = example["value"]
        proof = {"quote":text,"source":"current","example":{"turn":example["turn"],"parts":example["parts"]}}
        if field == "reasoning":
            # Never mistake assent for the pupil's prose. Attribute the exact
            # worked example and leave the semantic check to the course reviewer.
            if index==2 and application(value,{"field":"reasoning"}):
                candidates.insert(0, ((index,field,value,proof), False))
            elif index==1 and not (re.search(r"[«\"]|\bзапрос",value,re.I) and len(value.split())>=6):
                accepted_part = {"value":value,"evidence":dict(proof,turn=turn)}
            elif index!=2 and len(value.split())>=5:
                candidates.insert(0, ((index,field,value,proof), False))
            else:
                accepted_part = {"value":value,"evidence":dict(proof,turn=turn)}
        else:
            if field == "functions" and extra and EXAMPLE_CONDITION.match(extra):
                combined = value + "\n" + extra
                if len(combined) <= 400:
                    value = combined
            candidates.insert(0, ((index,field,value,proof), False))
    elif (active_question or {}).get("origin") == "exercise" and field == "reasoning":
        prior = next((row["adopted_example"] for row in reversed(project["messages"])
                      if row["stage"] == index and row.get("adopted_example")),None)
        offered = next((row.get("exercise_example") for row in reversed(project["messages"])
                        if prior and row["role"] == "tutor" and row.get("turn") == prior),None)
        if EXAMPLE_AGREEMENT.fullmatch(text.strip()) or example_match(text,offered) == "":
            candidates = [(found,fallback) for found,fallback in candidates if found[:2] != (index,"reasoning")]
    fragments = []
    if index == 1 and not intent and (active_question or {}).get("criterion") == BEHAVIOR_CHECK:
        fragments = classified_parts(answer.get("exercise_parts"),text)
        examples = [quote.casefold() for _,quote,_ in behavior_parts({"text":text,"answer_question":active_question})]
        examples += [fragment["quote"].casefold() for fragment in fragments]
        candidates = [
            (found, fallback) for found, fallback in candidates
            if found[3]["source"] != "current" or found[:2] == (index,"reasoning")
            or not any(found[3]["quote"].casefold() in quote or quote in found[3]["quote"].casefold()
                       for quote in examples)
        ]
    # Older turns fill holes only. The current question is never evidence
    # that an unrelated historical phrase was its answer.
    answered = {item[:2] for item,_ in candidates if item[3]["source"] == "current"}
    candidates = [(item,recovery) for item,recovery in candidates
                  if item[3]["source"] == "current" or item[:2] not in answered]
    conflicting = {}
    for (target, field, value, proof), recovery in candidates:
        single_choice = (target, field) == (3, "strategy")
        explicit_policy = proof.get("roles") and field in {"missing", "offtopic"}
        if not recovery and proof["source"] == "current" and (single_choice or explicit_policy):
            conflicting.setdefault((target, field), set()).add(normalized(value))
    conflicts = {}
    for (target, field), values in conflicting.items():
        if len(values) > 1:
            conflicts.setdefault(target, set()).add(field)
    unknown = []
    if extra is None and not intent and not reference and kind in CHANGE_KINDS:
        used_quotes = [found[3]["quote"].casefold() for found, _ in candidates]
        for item in answer.get("decisions", []):
            source, quote = (item.get("source"), item.get("quote")) if isinstance(item, dict) else (None,None)
            if (isinstance(source, str) and has_content(quote) and quote.casefold() in author.get(source, "").casefold()
                    and not any(q in quote.casefold() or quote.casefold() in q for q in used_quotes)):
                proof = {"quote":quote,"source":source,"turn":turn if source == "current" else turns.get(source)}
                record = make_decision(index, "unclassified", quote, proof, "unclassified")
                record["criteria"] = []
                unknown.append(record)
    resolved = {}
    for found, recovery in candidates:
        target, field, value, proof = found
        if amendment and (target,field) == (4,"cases"):
            continue
        current_source = proof["source"] == "current"
        if field in conflicts.get(target, ()):
            continue
        if turns.get(proof["source"]):
            proof["turn"] = turns[proof["source"]]
        if proof["source"] == "current":
            proof["turn"] = turn
            if active_question and target == index and field == active_question["field"]:
                proof["question"] = active_question["prompt"]
                if selected:
                    proof["selected"] = selected
        step = project["steps"][target]
        old = (step["draft"].get(field) if (target, field) == (2, "audience") and step["status"] != "accepted"
               else drafts[target].get(field))
        collects_requirements = index == 1 and field == "functions"
        instruction_rule = target == 2 and field in instruction_fields
        previous_evidence = step.get("evidence", {}).get(field)
        previous_citations = previous_evidence if isinstance(previous_evidence,list) else [previous_evidence or {}]
        earlier_turns = {row.get("turn") for row in rows if row.get("stage",target) < target and row.get("turn")}
        refines_instruction = (instruction_rule and current_source and kind == "answer" and old
                               and all(item.get("turn") in earlier_turns for item in previous_citations)
                               and bool(question_terms(old) & question_terms(value))
                               and step["status"] != "accepted")
        rule_value = patches.get(target,{}).get(field,old)
        patchable_limit = (index == target == 1 and field == "limits" and current_source and kind == "answer"
                           and step["status"] not in {"accepted","stale"} and not step.get("proposal")
                           and not BOUNDARY_REVISION.match(text) and field not in step.get("decision_conflicts", []))
        repaired_limit = (patchable_limit and incomplete_requirement("limits",drafts[1])
                          and field not in patches.get(target,{}) and boundary_action(proof["quote"]))
        action = (boundary_action(proof["quote"]) if index == target == 1 and field == "limits" and current_source else None)
        independent_limit = (action and all((prior_action := boundary_action(line)) and prior_action != action
                                            for line in (rule_value or "").splitlines()))
        adds_limit = (patchable_limit and not repaired_limit and rule_value
                      and (proof["quote"] in additions or independent_limit)
                      and field not in step.get("decision_conflicts", []))
        refines_source = (recovery and target == 3 and field == "sources" and old
                          and proof["source"] == "current" and isinstance(previous_evidence,dict)
                          and previous_evidence.get("selected") and step["status"] != "accepted")
        separates_source = (recovery and target == 3 and field == "sources" and current_source
                            and same_source_rule(old,drafts[3].get("rules","")) and step["status"] != "accepted")
        policy = {"missing":MISSING, "offtopic":OFFTOPIC}.get(field) if target == 1 else None
        completes_policy = (policy and old and isinstance(value,str) and current_source and kind == "answer"
                            and policy.search(old) and policy.search(value) and not POLICY_ACTION.search(old)
                            and POLICY_ACTION.search(value) and step["status"] != "accepted")
        if recovery and ((field != "cases" and (old or (field in patches.get(target, {}) and not collects_requirements)))
                         or (target, field) in disputed
                         or field in step.get("cleared_fields", [])) and not (
                             instruction_rule or refines_source or separates_source or adds_limit or repaired_limit or completes_policy):
            continue
        if recovery and collects_requirements and any(
            key[0:2] == (target,field) and key[3]["source"] == proof["source"]
            and key[3]["quote"].casefold() in proof["quote"].casefold()
            for key, fallback in candidates if not fallback
        ):
            continue
        if proof["source"] != "current" and ((old and field != "cases") or field in step.get("cleared_fields", [])):
            continue
        if target == 0 and field in scope:
            key = normalized(value)
            if not key or any(key == other for name,other in scope.items() if name != field):
                continue
            if field == "queries" and scope["output"] and normalized(proof["quote"]) == scope["output"]:
                continue
            scope[field] = key
        collection = field in {"functions", "cases"}
        previous_proposal = disputed.get((target, field))
        existing = patches.get(target, {}).get(field, old)
        if target==2 and field in {"format","behavior"} and proof["quote"] in specs and existing:
            if normalized(value) in normalized(existing):
                continue
            prior = evidence.get(2,{}).get(field,previous_evidence) or []
            prior = prior if isinstance(prior,list) else [prior]
            # Add independent rules to the derived draft. For an edit, only
            # replace an unambiguous earlier amendment, preserving the basis.
            base = step.get("instruction_basis",{}).get(field,[])
            old_specs = [line for line in existing.splitlines() if line not in base and list(output_specs(line))]
            replace = kind != "answer" or BOUNDARY_REVISION.match(text) or bool(old_specs and old_specs[0] not in specs)
            if replace and len(old_specs)==1 and kind == "correction":
                obsolete = old_specs[0]
                prior = [p for p in prior if p.get("quote") != obsolete]
                value = "\n".join(value if line==obsolete else line for line in existing.splitlines())
            else:
                value = existing+"\n"+value
            proof = [*prior,proof]
            refines_instruction = not replace and not previous_proposal
        elif collection:
            previous = previous_proposal["value"] if previous_proposal else existing or []
            value = _collection_value(field, previous, value)
            if value == previous:
                continue
            prior_proof = previous_proposal["evidence"] if previous_proposal else evidence.get(target, {}).get(
                field, step.get("evidence", {}).get(field))
            proof = [*(prior_proof if isinstance(prior_proof, list) else [prior_proof] if prior_proof else []), proof]
        elif field in RULE_FIELDS and kind == "answer" and field in patches.get(target, {}) and not adds_limit:
            value, proof = append_rules(existing, value, evidence[target][field], proof)
        elif instruction_rule and previous_proposal:
            value, proof = append_rules(previous_proposal["value"],value,previous_proposal["evidence"],proof)
        if adds_limit:
            previous = evidence.get(target,{}).get(field,previous_evidence)
            prior = previous if isinstance(previous,list) else [previous] if previous else []
            if normalized(value) in {normalized(line) for line in existing.splitlines()}:
                continue
            value, proof = existing + "\n" + value, [*prior,proof]
        elif action and old and not repaired_limit and field not in patches.get(target,{}):
            previous = old.splitlines()
            matching = [i for i,line in enumerate(previous) if boundary_action(line) == action]
            if len(matching) == 1:
                position = matching[0]
                if normalized(value) == normalized(previous[position]):
                    continue
                previous[position] = value
                unchanged = {normalized(line) for i,line in enumerate(previous) if i != position}
                proof = [*(item for item in previous_citations if normalized(item.get("quote","")) in unchanged),proof]
                value = "\n".join(previous)
        if refines_source and normalized(value) != normalized(old):
            value, proof = old + "\n" + value, [previous_evidence,proof]
            if previous_proposal and previous_proposal["evidence"]["turn"] == turn and (
                previous_proposal["evidence"]["quote"] in proof[-1]["quote"]
                or proof[-1]["quote"] in previous_proposal["evidence"]["quote"]
            ):
                disputed.pop((target,field))
        supplementary_exercise = (field == "reasoning" and target == index and existing
                                  and (exercise or (active_question or {}).get("origin") == "exercise")
                                  and kind == "answer" and step["status"] != "accepted")
        if supplementary_exercise:
            if normalized(value) in {normalized(line) for line in existing.splitlines()}:
                continue
            previous = step.get("evidence", {}).get(field)
            prior = previous if isinstance(previous, list) else [previous] if previous else []
            value, proof = existing + "\n" + value, [*prior, proof]
        if value == existing or (isinstance(existing,str) and isinstance(value,str)
                                 and normalized(value) == normalized(existing)
                                 and QUALIFIER.findall(value.casefold()) == QUALIFIER.findall(existing.casefold())):
            if (current_source and kind in {"answer", "correction"}
                    and field in step.get("decision_conflicts", [])):
                resolved.setdefault(target, set()).add(field)
            continue
        if (kind == "conflict" or target < index or step["status"] == "accepted"
                or (old and not collection and not supplementary_exercise and not refines_source and not adds_limit
                    and not refines_instruction and not separates_source and not repaired_limit
                    and not completes_policy)):
            disputed[(target, field)] = {"stage":target,"field":field,"value":value,"evidence":proof}
            continue
        if fragment and target == 2 and field == "reasoning" and value == fragment:
            proof = [accepted["evidence"], proof]
        patches.setdefault(target,{})[field] = value
        evidence.setdefault(target,{})[field] = proof
    if amendment:
        position, case, quote = amendment
        current_cases = drafts[4].get("cases",[])
        if position == len(current_cases) or current_cases[position] != case:
            recorded = project["steps"][4].get("evidence",{}).get("cases")
            proofs = list(recorded) if isinstance(recorded,list) else []
            proofs.extend({} for _ in range(len(proofs),max(len(current_cases),position+1)))
            proof = {"quote":quote,"source":"current","turn":turn}
            if contribution:
                proof.update(question=active_question["prompt"],part=active_question["part"])
                if proofs[position]:
                    proof["previous"] = proofs[position]
                if case == active_question.get("suggestion"):
                    proof["example"] = active_question.get("full_prompt",active_question["prompt"])
                if case == active_question.get("suggestion") or contribution.get("authored_boundary"):
                    identity = active_question.get("revision")
                    if identity and (item := obligations(project,4).get(identity)):
                        proof["confirmed_goal"] = fingerprint([item,case])
            # Keep the learner's explanation. Only link a risk explicitly
            # shown and accepted with the test (or supplied by the learner).
            reason = drafts[4].get("reasoning","")
            if (contribution and not active_question.get("revision") and position == 0 and reason and case.get("expected")
                    and ("Ошибка — " in case["success"] or "Правило — " in case["success"])
                    and case["success"] not in reason):
                linked = reason.rstrip(".") + ".\nТест 1. " + case["success"]
                if len(linked) <= 4000:
                    patches.setdefault(4,{})["reasoning"] = linked
                    previous = step.get("evidence",{}).get("reasoning",[])
                    evidence.setdefault(4,{})["reasoning"] = [
                        *(previous if isinstance(previous,list) else [previous]),proof]
            proofs[position] = proof
            patches.setdefault(4,{})["cases"] = [*current_cases[:position],case,*current_cases[position+1:]]
            evidence.setdefault(4,{})["cases"] = proofs
    proposal = {"id":uuid4().hex,"kind":kind,"changes":list(disputed.values())} if disputed else None
    behavior = None
    if (index == 1 and not (intent or proposal or conflicts or extra is not None)
            and (active_question or {}).get("criterion") == BEHAVIOR_CHECK and kind in {"answer","incomplete","uncertain"}):
        if behavior := behavior_exercise(project,classified=fragments,turn=turn):
            if behavior["patch"]:
                patches.setdefault(index,{}).update(behavior["patch"])
                evidence.setdefault(index,{}).update(behavior["evidence"])
            elif "reasoning" in patches.get(index,{}):
                behavior = None
    return {"kind":kind,"patches":patches,"evidence":evidence,"proposal":proposal,
            "case_part":contribution,"behavior_exercise":behavior,"exercise_parts":fragments,"accepted_part":accepted_part,
            "progress":bool(patches),"discussion":True,"materials":for_stage(index,text),
            "adopted_example":example["turn"] if extra is not None else None,
            "example_field":example["field"] if extra is not None else None,
            "active_question":active_question,"unresolved_reference":reference and not selected,
            "selection":selected, "instruction_task":instruction_task(text) if index == 0 and not intent else None,
            "teaching":bool(intent or wants_explanation(text) or asks_for_options(text)), "unknown_decisions":unknown,
            "decision_conflicts":{stage:sorted(fields) for stage,fields in conflicts.items()},
            "resolved_conflicts":{stage:sorted(fields) for stage,fields in resolved.items()}}


def repair_passport_question(project, index, draft, plan):
    """Keep the next reply interpretable when a scope question was dropped."""
    if index != 0 or plan["kind"] != "answer" or not draft.get("purpose"):
        return None
    added = plan["patches"].get(0, {})
    if set(added) == {"purpose"} and not draft.get("audience"):
        field, prompt = "audience", "С этим помощником будешь работать ты, кто-то ещё или вы вместе?"
    elif set(added) == {"audience"} and not draft.get("output"):
        field = "output"
        prompt = ("Что тебе было бы удобно получить от помощника в ответ?" if personal_project(draft.get("audience"))
                  else "Что эти пользователи должны получить в ответ?")
    else:
        return None
    return question_for(project, index, draft, {"field":field, "prompt":prompt}, project["messages"], "answer")


def is_conversation_prompt(sentence, index, draft):
    if "?" in re.sub(r'«[^»]+»|"[^"]+"', "", sentence):
        return True
    if not re.search(r"\b(?:давай(?:те)?|уточни\w*|расскажи\w*|назови\w*|опиши\w*)\b",sentence,re.I):
        return False
    return bool(draft.get(question_subject(index,sentence)))


def reply_with_active_question(reply):
    """Keep commentary separate from the single structured learner action."""
    reply = re.sub(r'([!?][»”"])[ \t]+(?=[А-ЯЁA-Z])',r"\1\n",reply)
    parts = []
    for part in clauses(reply):
        prose = re.sub(r'«[^»]+»|"[^"]+"|“[^”]+”', "", part)
        if "?" in prose:
            continue
        directive = re.match(
            r"^(?:теперь\s+|пожалуйста[, ]+|попробуй\s+)?(?:уточни|расскажи|назови|опиши|укажи|"
            r"объясни|выбери|придумай|сформулируй|напиши|подумай|представь|реши|проверь)\b", prose, re.I,
        )
        if directive:
            continue
        parts.append(part)
    return " ".join(parts)


def exercise_already_saved(plan, draft, project):
    if not project["messages"] or plan["kind"] != "answer":
        return False
    last = project["messages"][-1]
    return (last["role"] == "user" and normalized(last["text"]) in
            {normalized(line) for line in draft.get("reasoning","").splitlines()})


def finish_discussion(project, index, plan, response, *, preview=None):
    kind = plan["kind"]
    preview = preview or prospective_project(project,index,plan)
    prospective, issues, gaps = lesson_state(preview,index)
    focus = exercise_focus(project, index, plan["active_question"])
    if plan["teaching"] and not plan["proposal"] and not project["steps"][index].get("proposal"):
        plan["exercise_example"] = example_material(index,focus,response.get("reply",""),response.get("example"))
    raw_question = response.get("question")
    question = (question_for(preview,index,prospective,response.get("question"),project["messages"],kind)
                if not plan["proposal"] and not plan["teaching"]
                and kind not in {"question","explain","example","hint","off_topic"} else None)
    if response.get("offers_choices") and isinstance(raw_question, dict) and not plan["proposal"]:
        candidate = question_for(preview,index,prospective,
                                 {**raw_question,"clarification":"Пользователь попросил сравнить варианты."},
                                 project["messages"],"uncertain")
        previous = plan["active_question"]
        if candidate and candidate["choices"] and (not previous or previous["field"] == candidate["field"] or previous.get("origin")=="exercise"):
            question = candidate
    if not question and not plan["proposal"] and not plan["unresolved_reference"] and not plan["teaching"]:
        question = repair_passport_question(preview,index,prospective,plan)
    reply = response.get("reply", "")
    if index == 4:
        latest = next((msg["text"] for msg in reversed(project["messages"])
                       if msg["role"] == "user" and msg["stage"] == index), "")
        if PLANNED_TEST.search(latest) and CLAIMED_EXECUTION.search(reply):
            reply = " ".join(part for part in clauses(reply) if not CLAIMED_EXECUTION.search(part))
    if ASSISTANT_ROLE_REPLY.search(reply):
        if "queries" in plan["patches"].get(0,{}):
            reply = ("На этом примере можно проверить, хватает ли помощнику исходных материалов "
                     "и понятно ли из запроса, какой ответ ты хочешь получить.")
        elif index == 2:
            reply = ("Постоянные правила действуют и в следующих разговорах. Проверь их на случае без материалов: "
                     "инструкция должна подсказывать помощнику, как продолжить без догадок.")
    if (index == 0 and not plan["teaching"] and isinstance(raw_question, dict)
            and unclear_participant_question(raw_question.get("prompt")) and artifact_participant(reply)):
        reply = ("Те, кто увидит готовую работу, могут отличаться от тех, кто будет работать с помощником. "
                 "На этом этапе важно понять, как именно помощник войдёт в твой рабочий процесс.")
    # Model commentary and a model question are separate. Any interrogative that
    # slips into commentary cannot bypass the validated planning route.
    explanatory = kind in {"explain", "example", "hint"}
    reply = " ".join(part for part in clauses(reply)
                     if not EMPTY_ACK.match(part) and (explanatory or not is_conversation_prompt(part,index,prospective)))
    scope = prospective if index == 0 else projected_draft(project, 0)
    if personal_project(scope.get("audience")) and not plan["teaching"]:
        reply = " ".join(part for part in clauses(reply)
                         if not unsuitable_question(part, True, index))
    if issues or plan["proposal"] or plan["decision_conflicts"]:
        reply = " ".join(part for part in clauses(reply)
                         if not re.search(r"\b(?:можно\s+проверить|готов\w*\s+к\s+проверке|"
                                          r"проверь\s+(?:черновик|этап))\b", part, re.I))
    instruction = plan["instruction_task"]
    if plan["decision_conflicts"]:
        reply = "Здесь описаны разные варианты одного правила. Уточни, какой из них должен действовать."
    elif plan["unresolved_reference"]:
        previous = plan["active_question"]
        if previous and previous.get("choices"):
            reply = ("Какие из показанных вариантов ты имеешь в виду? Можно назвать номер "
                     "или коротко описать нужный подход.")
        elif previous:
            reply = f"Уточни, какой вариант ты имеешь в виду для решения «{previous['label']}»."
        else:
            reply = "Какой именно вариант ты хочешь выбрать? Напиши его своими словами."
    elif instruction and not prospective.get("queries") and not plan["proposal"]:
        question = None
        provided, search = INPUT_CHOICES
        sources = prospective.get("inputs", "")
        if search in sources and provided not in sources:
            example_start = "Найди открытые материалы об одном конкретном случае и используй их"
        elif provided in sources:
            example_start = "Вот материалы по одному случаю. Используй их"
        else:
            example_start = "Возьми один конкретный случай и подбери для него данные"
        reply = ("Ты описал постоянную инструкцию: роль помощника и задачу, которую он выполняет из раза в раз. "
                 "Разовый запрос даёт ему конкретную работу. Например: "
                 f"«{example_start}, чтобы {instruction}». "
                 "Можно адаптировать этот пример, добавив конкретные материалы или период.")
    elif plan["selection"] and not plan["proposal"] and (active := plan["active_question"]):
        if value := plan["patches"].get(index, {}).get(active["field"]):
            reply = choice_notice(active["field"], value)
        if active.get("origin") == "local":
            selected = set(plan["selection"])
            if len(selected) > 1:
                reply = ("Присланные материалы можно использовать сразу. Если помощник дополняет их поиском, "
                         "ему понадобится доступ к источникам, а в ответе нужно отделить находки от твоих материалов.")
            elif INPUT_CHOICES[1] in selected:
                reply = "При самостоятельном поиске помощнику нужен доступ к источникам и способ проверить находки."
            else:
                reply = "Если материалы присылаешь ты, помощник сможет опираться на выбранные тобой источники."
        if not reply:
            reply = ("Теперь этот вариант можно оценить на реальном примере: проверь, хватит ли помощнику "
                     "данных и чем будет полезен результат.")

    if plan["proposal"] and not plan["teaching"]:
        question = None
        reply = "Посмотри, что изменится. Оставляем новый вариант?"
    elif project["steps"][index].get("proposal") and not plan["proposal"]:
        question = None
        if not plan["teaching"]:
            reply = "Сохраним новый вариант или оставим прежний?"
    elif plan["adopted_example"] and not plan["proposal"] and not plan["decision_conflicts"]:
        reply = "Сохранил твой выбор."
        if plan["accepted_part"]:
            question = exercise_question(index,"reasoning",reasoning_prompt(project,index,after_example=True))
        elif "reasoning" in gaps:
            question = exercise_question(index,"reasoning",reasoning_prompt(project,index))
    elif plan["behavior_exercise"]:
        behavior = plan["behavior_exercise"]
        missing = behavior["missing"]
        question = None
        if not missing:
            reply = "Теперь можно сравнить ответ с тем, чего ты ждёшь от помощника."
        else:
            replies = {
                "expected": ("Запрос уже есть.", "Что ты хочешь получить в ответ на этот запрос?"),
                "query": ("Теперь ясно, чего ждать от ответа.", "Что ты напишешь помощнику, чтобы получить такой ответ?"),
                "both": ("Для проверки нужны просьба и то, что ты ждёшь в ответ. Начнём с одной обычной задачи.",
                         "Что ты попросишь помощника сделать первым?"),
                "function": ("Запрос и результат понятны. Пока неясно, какую задачу помощника они проверяют.",
                             "Эту задачу нужно добавить к тому, что помощник уже умеет?"),
            }
            reply, prompt = replies[missing]
            question = exercise_question(index,"reasoning",prompt)
            question["part"] = missing
    elif plan.get("case_part"):
        reply = plan["case_part"]["notice"]
        question = None
    elif (not instruction and not plan["progress"] and not plan["teaching"] and not plan["unresolved_reference"]
          and not plan["decision_conflicts"] and kind in {"answer","incomplete","uncertain"}
          and focus in gaps and plan["active_question"] and not question):
        active = plan["active_question"]
        if active.get("origin")=="exercise" and focus=="reasoning":
            question = exercise_question(index,focus,EXERCISE_RETRY[index])
            reply = RETRY_HELP[index][focus]
        else:
            question = dict(active,inline=True)
            reply = focused_help(project,index,active)
    action = lesson_action(preview,index,candidate=question,resume=False)
    fallback = None
    if action["kind"]=="clarify" and not plan["proposal"]:
        question = None
        fallback = dict(action["question"], inline=True)
        if not plan["teaching"]:
            reply = fallback["prompt"]
    elif plan["proposal"] or action["kind"]=="confirm":
        question = None
    elif action["kind"]=="review":
        question = None
        if not plan["teaching"]:
            reply = reply_with_active_question(reply)
            if plan["progress"] and (len(reply)>240 or re.match(r"^вы\b",reply,re.I)):
                reply = ""
            if plan["progress"] or plan["adopted_example"]:
                if not re.search(r"можно проверить|проверь этап",reply,re.I):
                    reply = (reply + " Можно проверить этап.").strip()
            elif kind in {"answer","incomplete","uncertain","correction","conflict"}:
                if exercise_already_saved(plan,prospective,project):
                    reply = "Этот пример уже учтён. Можно проверить этап."
                else:
                    reply = ("Черновик остался без изменений. Если хочешь что-то поменять, "
                             "напиши, какое правило заменить и на что.")
    elif action["kind"]=="revise":
        question = None  # The review panel already displays this action.
        pending = action["question"]
        if (plan.get("case_part") or {}).get("manual"):
            fallback = dict(pending,manual=True,prompt=(
                f'Какую ошибку ты хочешь заметить в тесте №{pending["position"]+1} при проверке «{pending["target"]}»?'))
            fallback.pop("suggestion",None)
        elif (plan["active_question"] or {}).get("manual") and plan["active_question"].get("revision")==pending.get("revision"):
            fallback = plan["active_question"]
        elif not plan.get("case_part"):
            reply = reply_with_active_question(reply)
            if stalled_question(project,index,pending,plan):
                reply = retry_help(preview,index,pending)
            elif not reply or VAGUE_FEEDBACK.search(reply) or kind=="off_topic":
                reply = focused_help(preview,index,pending,off_topic=kind=="off_topic")
    elif plan.get("case_part") and action.get("question"):
        question = action["question"]
        if plan["case_part"].get("manual"):
            question = dict(question,manual=True,prompt=(
                "Какой результат ты ожидаешь?" if question["part"]=="expected" else
                "Какой свой запрос предложишь для этой ситуации?"))
            question.pop("suggestion",None)
            question.pop("full_prompt",None)
        elif not plan["progress"] and question.get("suggestion"):
            # The original offer remains visible in the transcript. A compact
            # follow-up must still confirm precisely the same row after reload.
            full = question.get("full_prompt",question["prompt"])
            if any(m.get("prompt")==full and m["role"]=="tutor" for m in project["messages"][-10:]):
                question = dict(question,full_prompt=full,prompt="Оставим этот вариант? Напиши «да» или «нет».")
                if stalled_question(project,index,question,plan):
                    reply = "Запрос переписывать не нужно. Если хочешь изменить пример, ответь «нет»."
        elif question.get("part")=="bad" and stalled_question(project,index,question,plan):
            reply = "Закончи фразу «Я попрошу переделать ответ, если…»."
    elif not (plan["teaching"] or instruction or plan["unresolved_reference"] or kind=="off_topic"):
        pending = action.get("question")
        if pending and stalled_question(project,index,pending,plan):
            reply = retry_help(preview,index,pending)
            fallback, question = dict(pending,inline=True), None
        elif pending and action.get("fallback"):
            question = None
            fallback = pending if pending.get("choices") else dict(pending,inline=True)
            if index==1 and "limits" in plan["patches"].get(1,{}):
                reply = "Теперь границы работы понятны."
            reply = (reply_with_active_question(reply) + " " + pending["prompt"]).strip()
        elif pending and pending.get("inline"):
            fallback, question = pending,None
        else:
            question = pending
    if action["kind"]=="ask" and (current := action.get("question")) and not plan.get("case_part"):
        if (kind in {"off_topic","nonsense"} or VAGUE_FEEDBACK.search(reply)
                or (not reply and not plan["progress"] and not plan["unresolved_reference"])):
            reply = focused_help(preview,index,current,off_topic=kind=="off_topic")
            if not plan["teaching"] and not question:
                fallback = current
    if action["kind"] in {"ask","revise","clarify"} and not plan.get("case_part"):
        current = action["question"]
        if re.search(r"можно (?:уже )?проверить этап|этап (?:завершён|пройден)",reply,re.I):
            reply = focused_help(preview,index,current)
        if not plan["teaching"] and plan["progress"] and task_key(current)==task_key(plan["active_question"]):
            others = [decision_fields(index)[k] for k in plan["patches"].get(index,{})
                      if k!=current["field"] and k in decision_fields(index)]
            if others:
                reply = f'Записал «{others[0]}». Отдельно нужен пункт «{current["label"]}». '+focused_help(preview,index,current)
    if question:
        reply = reply_with_active_question(reply)
    if not reply:
        reply = "Давай разберём это на твоём проекте."
    pending = question or fallback
    if not pending and (plan["teaching"] or plan["unresolved_reference"]) and action["kind"]=="ask":
        # A help request keeps the active task only if its criterion is still open.
        active = plan["active_question"]
        if active and question_matches_lesson(preview,index,active,prospective,gaps):
            pending = active
            if not active.get("choices") and active.get("origin")!="exercise":
                pending = dict(active,inline=True)
    plan.update(next_question=question,contextual=question,reply=reply,pending_question=pending)


def upgrade(project):
    project["adaptive"] = project["discussion"] = True
    for step in project["steps"]:
        if step["status"] == "accepted":
            continue
        suggestions = step.pop("suggestions", {})
        discarded = {key:value for key,value in suggestions.items() if step["draft"].get(key) == value}
        if discarded:
            step["legacy_suggestions"] = discarded
            step["draft"] = {key:value for key,value in step["draft"].items() if key not in discarded}
        step.pop("mentor_question", None)
    scope = project["steps"][0]
    if scope["status"] != "accepted":
        draft = scope["draft"]
        reworded = {}
        for field in ("purpose", "output", "inputs", "audience", "queries"):
            if draft.get(field) and (simple := wording(draft[field])) != draft[field]:
                reworded[field] = draft[field]
                draft[field] = simple
        if draft.get("purpose") and normalized(draft["purpose"]) == normalized(draft.get("output", "")):
            reworded.setdefault("purpose", draft.pop("purpose"))
        if reworded:
            scope["legacy_wording"] = reworded
