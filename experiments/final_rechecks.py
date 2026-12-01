"""Bounded confirmation of documented defects and recovery of free-mode answers."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.llm import ModelError, load_model
from app.service import Tutor
from app.storage import Store
from experiments.final_evaluation import EvaluationModel, FREE_SYSTEM, Ledger, run_dialogue, run_review
from experiments.final_protocol import CASES, DIALOGUE, EXTRA_REVIEWS, ROOT, SCENARIOS, participant
from experiments.run import save_json
from tests.http_client import Client

SHORT = ("Начни с короткой обратной связи (до 90 слов). Сохраняй решения для финального комплекта. "
         "Итоговый комплект дай до 440 слов, с короткими пунктами и проверяемыми исходами тестов.")
NEGATIVE = {"C03","C05","C07","C09","C13","C17","C21","C26","C27","C28","C29","C30","C31"}
POSITIVE = {"C01","C06","C11","C16","C19"}


def short_free(model, index):
    turns = []
    for step, message in enumerate(participant(index)):
        prompt = {"task":SCENARIOS[index]["title"],"history":turns,"message":message,
                  "request": "Дай итоговый комплект по всем сведениям." if step == 4 else
                             "Кратко прокомментируй решение. Итоговый комплект потребуется после последнего сообщения."}
        try:
            reply = model.send(FREE_SYSTEM + " " + SHORT, json.dumps(prompt, ensure_ascii=False))
        except ModelError as error:
            turns.append({"user":message,"error":str(error)})
            break
        turns.append({"user":message,"reply":reply})
    return {"dialogue":turns,"interactions":len(turns),"requests":model.calls,
            "completed":len(turns)==5 and "reply" in turns[-1]}


def main():
    out = Path(ROOT)
    prior = json.loads((out.parent/"proxyapi_youtube.json").read_text())["latest"]["overall"]
    ledger = Ledger(out/"requests.json", Decimal(prior["cost_with_all_reservations_rub"]))
    config = load_model()
    jobs = [(f"free_{i+1}_recovery",i) for i in range(3)]
    for row in (*CASES,*EXTRA_REVIEWS):
        if row[0] in NEGATIVE | POSITIVE:
            jobs.append((row[0]+"_recheck",row))
    for row in DIALOGUE:
        if row[0] in {"D02","D05","D06","D07","D08","D09","D10","D12","D15","D16","D19"}:
            jobs.append((row[0]+"_recheck",row))
    save_json(out/"recheck_plan.json", {"reason":"Свободная генерация достигла лимита ответа; исходные результаты сохранены. "
              "В проверке черновика приведён только положительный образец; при нескольких явных недостатках он воспроизводился как итог. "
              "В повторных проверках используются те же черновики и критерии.", "short_free_system":FREE_SYSTEM+" "+SHORT,
              "ids":[j[0] for j in jobs]})
    def run(label, data):
        target = out/(label+".json")
        if target.exists():
            return label,"retained"
        model = EvaluationModel(config, ledger, label)
        try:
            if isinstance(data,int):
                result = short_free(model,data)
            else:
                with TemporaryDirectory() as tmp:
                    tutor = Tutor(Store(Path(tmp)/"test.sqlite"),model)
                    evaluator = run_dialogue if data[0].startswith("D") else run_review
                    result = evaluator(model,tutor,Client(tutor,timeout=260),data)
        except (ModelError, AssertionError, OSError) as error:
            result = {"status":"blocked","error":str(error),"requests":model.calls}
        save_json(target,result)
        return label,result.get("status",result.get("completed"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for job in as_completed([pool.submit(run,*job) for job in jobs]):
            print(*job.result(),flush=True)


if __name__ == "__main__":
    main()
