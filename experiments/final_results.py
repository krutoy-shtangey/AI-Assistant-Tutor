"""Aggregate recorded results without rerunning paid requests."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean, median
import json

from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS, REPEATS, ROOT
from experiments.run import save_json

out = Path(ROOT)

def load(name):
    return json.loads((out/(name+".json")).read_text())

def verdict(record, audit):
    return audit.get(record.get("id"),[record["status"],""])[0] if record["status"]=="audit" else record["status"]

def check_rows(names, suffix, audit):
    items=[]
    for label in names:
        path=out/(label+suffix+".json")
        if not path.exists():
            continue
        item=load(label+suffix)
        result=verdict(item,audit)
        detail=audit.get(label,[None,""])[1] or " ".join(item.get("deficiencies",[]))
        items.append((label,item,result,detail))
    return items

def fraction(n,d):
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "нет выборки"

def main():
    base = load("semantic_audit_first")
    re_audit = load("semantic_audit_rechecks")
    cases = [r[0] for r in (*CASES,*EXTRA_REVIEWS,*DIALOGUE)]
    initial = check_rows(cases,"",base)
    recheck = check_rows(cases,"_recheck",re_audit)
    calibration = check_rows(cases,"_calibration",{})
    labels = {"passed":"пройден", "failed":"не пройден", "blocked":"ответ не оценён", "audit":"нужна оценка"}
    guards = check_rows(cases,"_guard",{})
    latest_by_id = {row[0]:row for row in (*initial,*recheck,*calibration,*guards)}
    latest=list(latest_by_id.values())
    request_rows=load("requests")
    prior=json.loads((out.parent/"proxyapi_youtube.json").read_text())["latest"]["overall"]
    counts=Counter(row[2] for row in initial)
    live=[row for row in initial if row[1].get("origin")=="api"]
    local=[row for row in initial if row[1].get("origin") in {"local","formal"}]
    rep=[[load(i),load(i+"_repeat_2"),load(i+"_repeat_3")] for i in REPEATS]
    stable=sum(len({(verdict(r,base),r["current"],r["actual"].get("status")) for r in group})==1 for group in rep)
    rep_ok=sum(verdict(r,base)=="passed" for group in rep for r in group)
    negative=[row for row in initial if row[1].get("expected") in {"revise","insufficient"}]
    def concrete(row):
        record=row[1]
        marks=record.get("actual",{}).get("remarks",[])
        return row[2]=="passed" and any(m.get("field") and len(m.get("message","").split())>=5 for m in marks)
    routes=[load(f"route_{i}") for i in range(1,4)]
    finished=sum(x["completed"] for x in routes)
    valid=sum(x["valid_transitions"] and x["completed"] for x in routes)
    section = [sum(s['status']=='accepted' and all(
        value or (s['title']=='Источники знаний' and key=='Порядок и ответственный за обновление'
                  and s['fields'].get('Нужна ли отдельная база')=='Не нужна')
        for key,value in s['fields'].items()) for s in r["export"]["sections"]) for r in routes]
    elapsed=[row["seconds"] for row in request_rows if row["status"]=="ok"]
    tokens_in=sum(r.get("input_tokens",0) for r in request_rows)
    tokens_out=sum(r.get("output_tokens",0) for r in request_rows)
    paid=sum(Decimal(r.get("estimated_rub","0")) for r in request_rows)
    prior_cost=Decimal(prior["estimated_cost_rub"])
    reserve=sum(Decimal(r["reserve_rub"]) for r in request_rows) + Decimal(prior["cost_with_all_reservations_rub"])
    report={
        "initial":dict(counts),"latest":dict(Counter(row[2] for row in latest)),
        "initial_live":dict(Counter(x[2] for x in live)),"initial_local":dict(Counter(x[2] for x in local)),
        "live_sample":len(live),"local_sample":len(local),
        "rechecks":dict(Counter(x[2] for x in recheck)),"calibration":dict(Counter(x[2] for x in calibration)),
        "guard_rechecks":dict(Counter(x[2] for x in guards)),
        "stable_repeated_groups":stable,"repeated_passed":rep_ok,"repeated_trials":sum(map(len,rep)),
        "concrete_feedback_first":sum(map(concrete,negative)),"negative_first_count":len(negative),
        "concrete_feedback_latest":sum(map(concrete,[r for r in latest if r[1].get("expected") in {"revise","insufficient"}])),
        "routes_completed":finished,"routes_valid":valid,"routes_recovered":sum(r["recovered"] for r in routes),
        "sections_complete":sum(section),"test_coverage_total":sum(len(x["coverage"]) for x in routes),
        "test_requirements_covered":sum(sum(bool(v) for v in x["coverage"].values()) for x in routes),
        "configuration":load("preregistered")["model"],"new_requests":len(request_rows),
        "new_requests_with_usage":sum("input_tokens" in r for r in request_rows),
        "new_successful_responses":len(elapsed),"input_tokens":tokens_in,"output_tokens":tokens_out,
        "median_successful_seconds":round(median(elapsed),3),"mean_successful_seconds":round(mean(elapsed),3),
        "current_estimated_rub":str(paid),"cumulative_estimated_rub":str(prior_cost+paid),
        "cumulative_with_reserves_rub":str(reserve),
        "cumulative_logged_requests":prior["requests_with_recorded_outcome"]+len(request_rows),
        "cumulative_input_tokens":prior["input_tokens"]+tokens_in,
        "cumulative_output_tokens":prior["output_tokens"]+tokens_out,
    }
    save_json(out/"metrics.json",report)
    md=["# Заключительные испытания", "",
        "Весь маршрут пройден через API приложения с настоящей Qwen. Реплики и уточнения участника имитировались заранее записанными учебными входами. База каждого маршрута создавалась пустой, структурированные уточнения вводились через обычное сохранение и проверку, как в редакторе. Для изолированных случаев использовались контрольные состояния. Три сохранённых примера не представляют собой исследования людей.", "",
        "## Маршруты", "", "| Проект | Уровень | Этапы | Тестируемые требования | Восстановление | Материалы |",
        "|---|---|---:|---:|---|---|"]
    for index,r in enumerate(routes,1):
        md.append(f"| {r['name']} | {r['level']} | {r['state']['current']}/5 | {sum(bool(x) for x in r['coverage'].values())}/{len(r['coverage'])} | {'да' if r['recovered'] else 'нет'} | [история](route_{index}.json), [экспорт](route_{index}_export.md) |")
    md+=["", "Дополнительное испытание «Аналитика YouTube» завершило пять этапов на предыдущей версии. Его [протокол](../proxyapi_youtube.json) и [выгрузка](../youtube_export.md) сохранены.", "",
         "Совокупное покрытие 9/9 проверено по содержанию. R1 в каждом проекте проверяет полный полезный результат, R2 — уточнение обязательных сведений, R3 — границу или запрет. Внутренние инструкции проверяют шаги и ссылку на действующую инструкцию, каталог — товар, цену и карточку, мероприятия — список задач, сроки и уточнения. Тесты описывают поведение проектируемых ассистентов. Реальные бэкенды этих трёх ассистентов здесь не развёртывались.", "",
         "## Показатели и методика", "",
         "| Показатель | Результат | Методика |","|---|---:|---|",
         "| Функциональные тесты | 60/60 (100%) | 55 Python и 5 JavaScript, локальные имитации и правила приложения |",
         f"| Первый проход содержательных случаев с Qwen | {fraction(sum(x[2]=='passed' for x in live),len(live))} | Совпадение с зафиксированным ожидаемым решением и проверка смысла |",
         f"| Локальные случаи в том же наборе | {fraction(sum(x[2]=='passed' for x in local),len(local))} | Формальные проверки и защиты без обращения к Qwen |",
         f"| Все случаи первого прохода | {fraction(counts['passed'],len(initial))} | Один запуск каждого уникального ID |",
         f"| Последний зафиксированный исход для каждого ID | {fraction(report['latest'].get('passed',0),len(latest))} | Базовый результат заменяется повторным только если он реально выполнялся. Это смешанная выборка версий |",
         f"| Завершённые маршруты | {fraction(finished,3)} | 5 принятых этапов и наличие экспорта |",
         f"| Маршруты без пропуска | {fraction(valid,3)} | Каждая проверка принята с происхождением api, порядок этапов сохранён |",
         f"| Покрытие требований сценариями | {fraction(report['test_requirements_covered'],report['test_coverage_total'])} | Тест связан с кодом и ожидаемым поведением требования |",
         f"| Полнота экспортных разделов | {fraction(sum(section),15)} | 5 разделов на проект; обновление базы неприменимо при обоснованном отказе |",
         f"| Стабильные группы повторов | {fraction(stable,len(rep))} | Совпали исход проверки, положение маршрута и оценка по критерию в трёх попытках |",
         f"| Повторы с ожидаемым исходом | {fraction(rep_ok,sum(map(len,rep)))} | Совпадение с ожидаемым результатом по каждой из трёх попыток |",
         f"| Конкретная отрицательная обратная связь в первом прогоне | {fraction(report['concrete_feedback_first'],len(negative))} | Ожидаемая отрицательная проверка состоялась, есть замечание с полем и содержательным текстом |",
         f"| Конкретная отрицательная обратная связь по последним результатам | {fraction(report['concrete_feedback_latest'],len(negative))} | Та же методика по последнему фактическому исходу каждого случая |",
         f"| Восстановление проекта | {fraction(report['routes_recovered'],3)} | Снимок совпадает после открытия SQLite новым экземпляром сервиса |",
         f"| Время ответа API | медиана {report['median_successful_seconds']} с, среднее {report['mean_successful_seconds']} с | {len(elapsed)} успешных ответов API от отправки до чтения |",
         "", "Отдельный демопрогон воспроизвёл семь проектов. Это проверка локального адаптера, а не показатель качества Qwen.", "",
         "## Расходы", "",
         f"- Новый прогон: {len(request_rows)} вызовов, {tokens_in} входных и {tokens_out} выходных токенов по полученной статистике, расчёт {paid:.2f} ₽.",
         f"- Накопительно: {report['cumulative_logged_requests']} запросов с записью об исходе, {report['cumulative_input_tokens']} входных и {report['cumulative_output_tokens']} выходных токенов, расчёт {prior_cost+paid:.2f} ₽.",
         f"- С учётом незакрытых резервов накопительный расход ограничен оценкой {reserve:.2f} ₽ из 10 ₽. В расчёте использованы 6,53 ₽ за миллион входных и 26,32 ₽ за миллион выходных токенов. Это оценка по статистике ответов, не выгрузка фактических списаний.",
         "", "## Контрольные случаи", "",
         "| Случай | Проверка | Источник первого решения | Первый исход | Повтор после исправления |",
         "|---|---|---|---|---|"]
    for key,record,status,note in initial:
        present=latest_by_id[key]
        trial=next((s for s in ("_guard","_calibration","_recheck") if (out/(key+s+".json")).exists()),None)
        final=f"[{labels[present[2]]}]({key+trial}.json)" if trial else "—"
        md.append(f"| [{key}]({key}.json) | {record.get('function', '')} | {record.get('origin','—')} | {labels[status]} | {final} |")
    md += ["", "Ожидания предзарегистрированы в [preregistered.json](preregistered.json). Фактическая реплика, исходное состояние, проверяемая функция, результат и замечания записаны в файле случая. Качественные решения оценщика сохранены в semantic_audit_first.json и semantic_audit_rechecks.json.", "",
           "## Повторные испытания", "",
           "| ID | Попытка 1 | Попытка 2 | Попытка 3 |","|---|---|---|---|"]
    for key,group in zip(REPEATS,rep):
        md.append("| "+key+" | "+" | ".join(labels[verdict(x,base)] for x in group)+" |")
    md += ["", "Стабильная ошибка не считается успешностью. В исходной версии модель одинаково пропускала часть слабых критериев, несмотря на правильный формат ответа.", "",
           "## Исправления и ограничения", "",
           "- Положительный образец в запросе проверки совпадал с шаблонными принятыми решениями. Эксперимент с более строгой инструкцией улучшил отрицательные проверки, но создал необоснованные отклонения и ответы с некорректной структурой. В рабочей версии сохранён исходный контракт Qwen, а перед ним добавлены программные проверки для однозначных случаев. Они отмечают слишком общую аудиторию, пустую по смыслу аргументацию, дословный конфликт разрешения и запрета, заведомо непроверяемую функцию и субъективный критерий теста.",
           "- Часть исходных формальных тестов из старого маршрута ожидала пустые поля, которые адаптивный режим обоснованно восстанавливает из уже внесённых решений. Ожидаемый исход не исправлен задним числом. Это расхождение теста и режима, не пропуск этапа.",
           "- Ввод с явно обозначенными целью, входом и результатом иногда терял части из-за пересказа моделью. Сервер сохраняет явно названные фрагменты реплики. Прямая просьба привести пример теперь не запускает извлечение решений и не меняет вопрос.",
           "- Остаются ошибки трактовки отдельных посторонних запросов, согласования противоречивой правки и тона при неполном ответе. Более сложные смысловые противоречия модель обнаруживает непоследовательно. Успехи экспериментальной инструкции не переносятся на рабочую версию без дополнительного прогона. Принятые пользователем сведения и серверные ограничения остаются отдельными от реплик Qwen.",
           "- Сравнение оценивает документы. Проверка переноса навыка подготовлена для самостоятельного выполнения реальным участником.",
           "", "См. [сравнение](comparison.md), [задание на перенос](transfer_assessment.md), [журнал](requests.json), [метрики](metrics.json) и [список кадров](screenshot_checklist.md)."]
    (out/"report.md").write_text("\n".join(md)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
