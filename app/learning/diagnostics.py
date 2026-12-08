"""Нейтральная входная диагностика и проверка практического ответа."""

import re

STEPS = [
    {"key": "usage", "label": "Как часто ты пользуешься нейросетями?",
     "options": ["Никогда", "Иногда", "Регулярно"]},
    {"key": "created", "label": "Создавал ли ты своего ИИ-ассистента?",
     "options": ["Нет", "Пробовал", "Да, уже есть опыт"]},
    {"key": "rules", "label": "Знаешь ли ты, как задать ассистенту постоянные правила?",
     "options": ["Нет", "Примерно понимаю", "Да, знаю"]},
    {"key": "practice", "label": "Как попросить помощника по иностранному языку исправлять твои ошибки и объяснять их?",
     "variants": [
         "Как попросить помощника по иностранному языку исправить ошибки в твоём тексте и объяснить правки?",
         "Как попросить помощника по программированию исправить ошибки в твоём коде и объяснить причину каждой?",
         "Как попросить помощника по математике исправить ошибки в твоём решении и объяснить, где ты ошибся?",
         "Как попросить помощника по письму исправить ошибки в черновике и объяснить каждое исправление?",
     ],
     "lead": "Напиши правило так, как сказал бы его помощнику. Здесь можно ответить «Не знаю»."},
]

def assess(answers, practice):
    """Самооценка уточняет уровень только при наличии практического навыка."""
    if not isinstance(answers, dict) or set(answers) != {step["key"] for step in STEPS[:-1]}:
        raise ValueError
    score = 0
    for step in STEPS[:-1]:
        value = answers[step["key"]]
        if value not in step["options"]:
            raise ValueError
        score += step["options"].index(value)
    if not isinstance(practice, str) or not 0 < len(practice.strip()) <= 600:
        raise ValueError
    message = practice.casefold()
    correction = bool(re.search(r"исправ|покажи[^.]{0,35}ошиб|укажи[^.]{0,35}ошиб|разбир\w*[^.]{0,35}ошиб", message))
    explanation = bool(re.search(r"объясн|поясн|почему|разбир\w*[^.]{0,35}ошиб|какое правило", message))
    if re.search(r"\bне\s+исправляй", message):
        correction = False
    if re.search(r"\bне\s+(?:объясняй|поясняй)", message):
        explanation = False
    practical = int(correction) + int(explanation)
    return (2 if practical == 2 and score >= 4 else 1 if practical == 2 else 0), practical
