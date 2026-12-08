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
             "Модель формирует текст по контексту. Приложение задаёт инструкцию, хранит данные и при необходимости подаёт источники или вызывает инструменты. Программно заданный маршрут позволяет контролировать порядок действий.", ANTHROPIC),
    material("system", "Системная инструкция и запрос", "instruction промпт инструкция",
             "Системная инструкция описывает устойчивые правила работы помощника. Запрос пользователя задаёт конкретную задачу. Например, правило «уточни номер заявки» действует для разных обращений.", ANTHROPIC),
    material("rag", "Поиск по документам и RAG", "knowledge база знаний документы поиск rag",
             "Данных из запроса хватает для разовой задачи, но их надо передавать заново. "
             "Отдельные документы нужны для общих сведений, отсутствующих в запросе. Небольшой стабильный документ можно дать целиком. "
             "Если документов много или меняются нужные фрагменты, поиск передаёт модели подходящие отрывки. "
             "Поиск может пропустить нужный текст или найти устаревший. Проверь источник и уточни запрос, если данных не хватает.", YANDEX_RAG),
    material("tools", "Внешние инструменты", "knowledge инструменты api данные",
             "Инструмент выполняет определённое действие, например ищет товар по коду. Модель получает результат вызова. Права доступа, допустимые параметры и обработку ошибок задаёт приложение.", ANTHROPIC),
    material("limits", "Ошибки языковых моделей", "requirements instruction tests ограничения ошибки",
             "Убедительный текст может содержать неверные или выдуманные сведения. При испытаниях проверяйте утверждения по источникам и включайте запросы, для которых данных недостаточно.", NIST),
    material("evaluation", "Воспроизводимая проверка", "tests тест критерии проверка",
             "Зафиксируйте вход, условия и ожидаемое поведение до запуска. Сравнивайте фактический ответ с этим критерием и сохраняйте конфигурацию эксперимента. Ограничивайте выводы размером и составом выборки.", NIST),
    material("atelier", "Настройка текстового агента в Agent Atelier", "knowledge instruction платформа yandex",
             "При переносе проекта сверяйте порядок создания и настройки агента с актуальным руководством платформы. Подготовленные инструкцию и тесты можно использовать как вход для настройки и проверки.", YANDEX_ATELIER,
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
