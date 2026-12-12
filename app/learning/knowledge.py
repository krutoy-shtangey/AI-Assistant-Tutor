"""Небольшой учебный корпус и отбор материалов по теме."""

from app.learning.course import STAGES

VERIFIED_ON = "2026-11-28"
ANTHROPIC = ("Anthropic. Building effective AI agents", "https://www.anthropic.com/research/building-effective-agents")
YANDEX_RAG = ("Yandex AI Studio. Технологии поиска и RAG", "https://aistudio.yandex.ru/ru/docs/ai-studio/concepts/search/")
YANDEX_ATELIER = ("Yandex AI Studio. Начало работы с Agent Atelier", "https://aistudio.yandex.ru/ru/docs/ai-studio/quickstart/agent-atelier")
NIST = ("NIST AI 600-1. Generative Artificial Intelligence Profile", "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf")

def material(key, title, topic, content, source, *, platform=None, version=None):
    return {"id": key, "title": title, "topic": topic, "content": content,
            "source": source[0], "url": source[1], "verified_on": VERIFIED_ON,
            "platform": platform, "platform_version": version}

MATERIALS = [
    material("basic", "Языковая модель и ИИ-ассистент", "основы модель архитектура",
             "Модель пишет ответ на основе того, что ей передали. Приложение хранит правила и данные. Если нужно, оно может дать модели документ или запустить поиск.", ANTHROPIC),
    material("system", "Системная инструкция и запрос", "instruction промпт инструкция",
             "Системная инструкция — правила, которые действуют в каждом чате. Запрос — одна конкретная просьба. Например, правило «уточни номер заявки» действует для разных обращений.", ANTHROPIC),
    material("rag", "Поиск по документам и RAG", "knowledge база знаний документы поиск rag",
             "Данных из запроса хватает для разовой задачи, но их надо передавать заново. "
             "Отдельные документы нужны для общих сведений, отсутствующих в запросе. Небольшой стабильный документ можно дать целиком. "
             "Если документов много, приложение сначала ищет нужные фрагменты и передаёт их модели. Этот подход называют RAG. "
             "Поиск может пропустить нужный текст или найти устаревший. Проверь, откуда взялся ответ.", YANDEX_RAG),
    material("tools", "Внешние инструменты", "knowledge инструменты api данные",
             "Инструмент — то, что помощник может попросить приложение сделать. Например, найти товар по коду. Приложение решает, разрешить ли действие и что делать при ошибке.", ANTHROPIC),
    material("limits", "Ошибки языковых моделей", "requirements instruction tests ограничения ошибки",
             "Ответ может звучать уверенно и всё равно содержать ошибку. Сверяй факты с источником. Попробуй и запрос, для которого данных не хватает.", NIST),
    material("evaluation", "Воспроизводимая проверка", "tests тест критерии проверка",
             "До проверки запиши, что спросишь, какие данные дашь и по чему узнаешь хороший ответ. Потом сравни ожидание с тем, что ответил помощник. Один удачный пример говорит только об этом случае.", NIST),
    material("atelier", "Настройка текстового агента в Agent Atelier", "knowledge instruction платформа yandex",
             "Если решишь собрать помощника на платформе, открой её руководство. Возьми свою инструкцию для настройки, а готовые тесты — чтобы проверить ответы.", YANDEX_ATELIER,
             platform="Yandex AI Studio Agent Atelier", version="Веб-версия по документации"),
]

def for_stage(index, question="", earlier_question=""):
    import re
    stage = STAGES[index]
    words = set(re.findall(r"[\w]+", question.lower()))
    earlier = set(re.findall(r"[\w]+", earlier_question.lower()))
    candidates = sorted(MATERIALS, key=lambda item: (
        -len(words.intersection(item["topic"].split())),
        -len(earlier.intersection(item["topic"].split())),
        stage["id"] not in item["topic"].split(), item["platform"] is not None))
    return candidates[:3]
