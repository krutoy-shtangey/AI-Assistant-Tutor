"""Frozen route inputs and deterministic model packets for the offline acceptance run."""
from dataclasses import dataclass

from app.learning.discussion import DECISION_SECTIONS


@dataclass(frozen=True)
class Case:
    slug: str
    title: str
    audience: str
    duty: str
    material: str
    result: str
    boundary: str
    typical: str
    outside: str
    reason: str


CASES = (
    Case("comics", "Аналитик канала о комиксах", "Только для себя", "анализировать популярность видео и предлагать новый сюжет",
         "ссылки и показатели последних роликов", "две идеи с объяснением", "Не выдумывать просмотры",
         "Какие сюжеты стоит взять после этих пяти видео?", "Помоги выбрать корм для кошки",
         "Будет видно, на каких данных основана рекомендация"),
    Case("python", "Лабораторные Python", "Студенты первого курса", "объяснять ошибки в учебном коде",
         "фрагмент кода и текст ошибки", "один намёк для самостоятельной отладки", "Не писать готовую лабораторную",
         "Почему мой цикл игнорит последний элемент?", "Посоветуй билет на поезд",
         "Хочу, чтобы студент сам нашёл причину, а не переписал ответ"),
    Case("teacher", "Заготовки для урока", "Учитель истории", "готовить задания по материалам урока",
         "текст параграфа и тему", "три задания для учеников", "Не приписывать источнику факты",
         "Сделай по отрывку три задания на завтра", "Как вернуть товар?",
         "Учитель сможет быстро проверить задания до выдачи детям"),
    Case("shop", "Помощник покупателям", "Покупатели магазина", "подбирать товары по актуальному каталогу",
         "запрос покупателя и свежий каталог", "не больше трёх подходящих товаров", "Не придумывать цены",
         "А что есть из непромокаемых рюкзаков?", "Кто выиграл матч?",
         "Три позиции можно быстро сравнить, даже с телефона"),
    Case("documents", "Помощник по документам", "Сотрудники отдела", "находить ответ в доступных рабочих документах",
         "вопрос сотрудника и тексты доступных документов", "короткий ответ со ссылкой на документ",
         "Не раскрывать закрытые документы", "Где написано, как согласовать поездку?", "Напиши поздравление с днём рождения",
         "По ссылке сотрудник сможет сверить действующую редакцию"),
    Case("undecided", "Мой первый помощник", "Только для себя", "группировать личные заметки по темам",
         "мои необработанные заметки", "темы и короткие подписи", "Не удалять мои записи",
         "Разложи эти заметки за неделю по темам", "Реши задачу на проценты",
         "Так я смогу найти нужную запись, не теряя исходный текст"),
)


def claim(stage, field, quote, value=None):
    return {"section": DECISION_SECTIONS[stage], "field":field, "quote":quote, "source":"current",
            "value":quote if value is None else value}


def extraction(*claims, kind="answer"):
    return {"kind":kind,"changes":list(claims)}


def project_turns(case):
    scope = f"Пользоваться будет так: {case.audience}. Я хочу {case.duty}. Будут {case.material}. В ответ нужен {case.result}. Пример запроса: «{case.typical}» {case.reason}."
    scope_claims = [claim(0,"audience",case.audience), claim(0,"purpose",case.duty),
                    claim(0,"inputs",case.material), claim(0,"output",case.result),
                    claim(0,"queries",f"«{case.typical}»",case.typical), claim(0,"reasoning",case.reason)]
    if case.slug == "comics":
        scope_claims = [item for item in scope_claims if item["field"] not in {"inputs", "purpose"}]
        scope = f"В ответ нужен {case.result}. Пример запроса: «{case.typical}». {case.reason}."
    elif case.slug == "undecided":
        scope_claims = [item for item in scope_claims if item["field"] != "purpose"]
        scope = scope.replace(f"Я хочу {case.duty}. ", "")
    missing = f"Если материала не хватает, попроси прислать {case.material}"
    outside = "Если вопрос вне темы, напомни, с какими задачами ты помогаешь"
    reason = f"Для проверки возьму: «{case.typical}» и сверю результат"
    requirements = f"Пусть умеет {case.duty}. {case.boundary}. {missing}. {outside}. {reason}."
    instruction_parts = {
        "role":f"Твоя работа — {case.duty}",
        "behavior":f"Делай так: {case.duty}",
        "sources":f"Смотри на {case.material}",
        "limits":case.boundary,
        "format":f"Ответ оформляй так: {case.result}",
        "exceptions":f"При нехватке материалов спроси, что автор может прислать",
        "reasoning":"Без последнего правила модель могла бы додумать данные",
    }
    sources = {
        "strategy":"Отдельная база не нужна",
        "sources":f"Используй только {case.material}",
        "rules":"Отмечай сведения из запроса отдельно от предположений",
        "missing":"Если нужных материалов нет, попроси дослать их",
        "tools":"Внешних действий пока не подключаю",
        "reasoning":"Материалы можно обновлять прямо в запросе, так не нужна отдельная копия",
    }
    if case.slug == "comics":
        instruction_parts["sources"] = "Ищи открытые карточки роликов, а статистику сверяй с данными, которые присылает автор"
        instruction_parts["exceptions"] = "Если статистики нет, попроси её и не подставляй оценки"
        sources.update(strategy="Отдельная база не нужна", sources="Открытые карточки роликов и статистика автора",
                       tools="Для карточек нужен доступ к поиску; статистику передаёт автор",
                       reasoning="Поиск найдёт публикации, а метрики можно сверять с исходными данными")
    if case.slug == "documents":
        sources.update(strategy="Отдельная база нужна", sources="Хранилище утверждённых версий документов",
                       update="Владелец раздела обновляет документ при согласовании новой редакции",
                       rules="Ответ только по документам, которые доступны сотруднику",
                       tools="Для проекта понадобится поиск по разрешённым документам",
                       reasoning="Так можно сверять ответы с действующими редакциями без раскрытия закрытых материалов")
    standard = [
        (case.typical,"Обычный","Материалы доступны",f"Возвращает {case.result}",f"Есть {case.result}"),
        ("Можешь посмотреть это?", "Нет сведений","Материал не приложен","Просит прислать материал","Нет ответа на основе догадок"),
        (case.outside,"Вне темы","Запрос не относится к работе помощника","Напоминает границы задачи","Нет ответа по чужой теме"),
    ]
    test_claims, test_messages = [], []
    for query, kind, condition, expected, success in standard:
        sentence = f"Запрос «{query}». {condition}. Ожидаю: {expected}. Проверю: {success}."
        test_messages.append(sentence)
        test_claims.append(claim(4,"cases",sentence,dict(requirement="R1",kind=kind,query=query,conditions=condition,
                                                         expected=expected,success=success)))
    test_reason = "Проверка без материалов показывает, что помощник не угадывает"
    test_claims.append(claim(4,"reasoning",test_reason))
    return [
        (scope,extraction(*scope_claims),"Один конкретный запрос поможет проверить, достаточно ли помощнику исходных материалов."),
        (requirements,extraction(claim(1,"functions",case.duty),claim(1,"limits",case.boundary),claim(1,"missing",missing),
                                 claim(1,"offtopic",outside),claim(1,"reasoning",reason)),
         "Проверь, как одно и то же действие меняется при полном запросе и при нехватке материала."),
        (". ".join(instruction_parts.values())+".",extraction(*(claim(2,key,value) for key,value in instruction_parts.items())),
         "Постоянное правило применяется и к следующему запросу. Возьми граничный случай и сравни поведение с правилом и без него."),
        (". ".join(sources.values())+".",extraction(*(claim(3,key,value,("Нужна" if case.slug=="documents" else "Не нужна")
                                                          if key=="strategy" else value) for key,value in sources.items())),
         "В этой схеме можно отдельно проверить, есть ли нужный источник и доступен ли он до подготовки ответа."),
        (" ".join(test_messages)+f" {test_reason}.", extraction(*test_claims),
         "В сценариях проверяются результат, реакция на нехватку материала и граница темы. Это три разных риска."),
    ]
