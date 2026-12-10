"""Metered dialogue checkpoints on the currently configured YandexGPT."""
import argparse
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request

from app.llm import ModelError, RemoteModel, TransportError, load_model
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import DIAGNOSTIC_ANSWERS, PRACTICE
from experiments.final_evaluation import Ledger
from experiments.final_followup import read, write_record
from experiments.run import call
from tests.http_client import Client

ROOT=Path("coursework_materials/test_results")
OUT=ROOT/"dialogue_revision"
LIMIT=Decimal("15")
AUTHORIZED_YANDEX_LIMIT = Decimal("150")
# Reserve at the higher published YandexGPT Pro synchronous rate.
RATE=Decimal("0.0012")
TOKENIZER="https://ai.api.cloud.yandex.net/foundationModels/v1/tokenizeCompletion"


def cumulative_yandex_cost():
    estimates = [Decimal(read(p)["with_reserves"]) for p in OUT.glob("live*/cost.json")]
    for journal in (OUT / "comprehensive").glob("*/requests.json"):
        previous = Decimal(read(journal.with_name("run.json"))["estimate_before_rub"])
        estimates.append(previous + sum((Decimal(row["reserve_rub"]) for row in read(journal)), Decimal(0)))
    for journal in (OUT / "live_acceptance").glob("*/requests.json"):
        previous = Decimal(read(journal.with_name("run.json"))["previous"])
        estimates.append(previous + sum((Decimal(row["reserve_rub"]) for row in read(journal)), Decimal(0)))
    return max(estimates)


class BudgetModel(RemoteModel):
    def __init__(self, config, ledger):
        super().__init__(config.key,config.url,config.label,config.temperature,config.timeout)
        self.ledger=ledger
        self.test_label=None
        self.usage=None
        self.max_tokens=850
        self.measured_tokenizer=0
        self.preflight=[]
        self.response=None
        self.responses=[]

    def completion_payload(self, system, user, stream=False, structured=False):
        return super().completion_payload(system,user,stream,structured)|{"max_tokens":self.max_tokens}

    def read_packet(self, response):
        packet=super().read_packet(response)
        usage=packet.get("usage") if isinstance(packet,dict) else None
        if isinstance(usage,dict):
            vals=[usage.get(k) for k in ("prompt_tokens","completion_tokens")]
            if all(type(t) is int and t>=0 for t in vals):
                self.usage=vals
        return packet

    def send(self, system, user, *, structured=False):
        payload=self.completion_payload(system,user,structured=structured)
        data={"modelUri":payload["model"],"messages":[{"role":m["role"],"text":m["content"]}
                                                         for m in payload["messages"]]}
        req=Request(TOKENIZER,data=json.dumps(data,ensure_ascii=False).encode(),
                    headers={"Authorization":"Api-Key "+self.key,"Content-Type":"application/json"})
        size = self.tokenize(req)
        self.measured_tokenizer+=1
        if self.test_label == "N01.1" and self.max_tokens == 440:
            spent=sum((Decimal(row["reserve_rub"]) for row in self.ledger.rows),self.ledger.previous)
            affordable=int((self.ledger.limit-spent)/RATE)-size-128
            if affordable >= 350:
                self.max_tokens=min(self.max_tokens,affordable)
        reserve=(size+128+self.max_tokens)*RATE
        self.preflight.append({"test":self.test_label,"input_tokens":size,"output_cap":self.max_tokens,
                               "reserve_rub":str(reserve)})
        row=self.ledger.reserve(test=self.test_label,estimated_input_tokens=size,limit=self.max_tokens,
                                status="pending",reserve_rub=reserve)
        self.usage=None
        self.response=None
        start,status,phase=perf_counter(),"error",None
        try:
            result=super().send(system,user,structured=structured)
            self.response=result
            self.responses.append({"structured":structured,"text":result})
            status="ok"
            return result
        except TransportError as exc:
            phase=exc.phase
            raise
        finally:
            with self.ledger.lock:
                row.update(status=status,seconds=round(perf_counter()-start,3),phase=phase)
                if self.usage:
                    row.update(input_tokens=self.usage[0],output_tokens=self.usage[1],
                               reserve_rub=str(sum(self.usage)*RATE))
                self.ledger.persist()

    def tokenize(self, req):
        for attempt in range(2):
            try:
                with self.opener.open(req, timeout=self.timeout) as response:
                    return len(json.load(response)["tokens"])
            except HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code != 429:
                    break
            except OSError:
                pass
            except (ValueError, TypeError, KeyError, ModelError):
                break
        raise ModelError("Бесплатный токенизатор недоступен. Платный запрос не отправлен.") from None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true",required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--recheck", action="store_true")
    mode.add_argument("--help-check",action="store_true")
    mode.add_argument("--full", action="store_true", help="Run the eight preregistered scenarios under the cumulative limit.")
    mode.add_argument("--reconcile", action="store_true", help="Run the suite after separating extraction from teaching.")
    mode.add_argument("--verify-extraction", action="store_true", help="Run the suite with named decision sections.")
    mode.add_argument("--final-extraction", action="store_true", help="Run the suite with flat verified claims.")
    mode.add_argument("--check-brief", action="store_true", help="Verify recovery of a brief and suppression of repeated questions.")
    mode.add_argument("--check-literal", action="store_true", help="Verify explicit requirements on the lab-project checkpoint.")
    args = parser.parse_args()
    cfg=load_model()
    if not isinstance(cfg,RemoteModel) or urlsplit(cfg.url).hostname!="ai.api.cloud.yandex.net":
        parser.error("Этот расчёт бюджета предназначен для текущего официального YandexGPT API.")
    before=Decimal(read(ROOT/"acceptance"/"api_totals.json")["cumulative_with_reserves_rub"])
    previous_budget=before
    if args.recheck or args.help_check:
        previous_budget=Decimal(read(OUT/"live"/"cost.json")["with_reserves"])
        first_recheck=OUT/"live_recheck"/"cost.json"
        if first_recheck.exists():
            previous_budget=Decimal(read(first_recheck)["with_reserves"])
        if args.help_check and (OUT/"live_final"/"cost.json").exists():
            previous_budget=Decimal(read(OUT/"live_final"/"cost.json")["with_reserves"])
    scenarios={case["id"]:case for case in read(OUT/"scenarios.json")}
    full = args.full or args.reconcile or args.verify_extraction or args.final_extraction or args.check_brief or args.check_literal
    limit = AUTHORIZED_YANDEX_LIMIT if full else LIMIT
    if full:
        previous_budget = cumulative_yandex_cost()
    path=OUT/("live_literal" if args.check_literal else "live_brief" if args.check_brief else "live_claims" if args.final_extraction else
              "live_extraction" if args.verify_extraction else
              "live_reconciled" if args.reconcile else
              "live_full" if args.full else "live_help" if args.help_check else "live_final" if args.recheck else "live")
    path.mkdir(exist_ok=True)
    with (path/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=Ledger(path/"requests.json",previous_budget,limit)
        if ledger.rows:
            parser.error("Платные исходы уже существуют; этот план запускается один раз.")
        schedule=(("N01",0,950),("N05",0,420),("N05",1,360),("N05",2,360),("N03",0,400),("N03",1,360),
                  ("N03",2,360),("N04",0,380),("N04",1,400),("N04",2,400),
                  ("N06",0,420),("N07",0,580),("N08",0,550),("N02",0,650))
        if args.check_literal:
            schedule=(("N01",0,1000),)
        elif args.check_brief:
            schedule=tuple((key, index, 1000) for key in ("N01", "N03")
                           for index in range(len(scenarios[key]["messages"])))
        elif args.recheck:
            schedule=(("N01",0,440),)
        elif args.help_check:
            schedule=(("N05",1,275),)
        elif full:
            schedule=tuple((key, index, 1000) for key, case in scenarios.items()
                           for index, _ in enumerate(case["messages"]))
        write_record(path/"plan.json",{"schedule":schedule,"prior_logged_rub":str(previous_budget),
                   "limit_rub":str(limit),"reserve_rate_rub_per_token":str(RATE),
                   "model":"YandexGPT (текущий /latest)","input_margin_tokens":128,
                   "scenarios_sha256":sha256((OUT/"scenarios.json").read_bytes()).hexdigest(),
                   "app_sha256":{str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path("app").rglob("*"))
                                 if p.is_file() and p.suffix in {".js", ".css", ".py", ".html"}}})
        model=BudgetModel(cfg,ledger)
        with TemporaryDirectory() as tmp:
            tutor=Tutor(Store(Path(tmp)/"test.sqlite3"),model)
            client=Client(tutor,timeout=140)
            projects={}
            for key, i, output_limit in schedule:
                case=scenarios[key]
                if key not in projects:
                    p=client.post("/api/projects",{"name":case["title"],"discussion":True})
                    projects[key]=call(client,p,"diagnostic",answers=DIAGNOSTIC_ANSWERS,practice=PRACTICE)
                    if args.help_check:
                        projects[key]=call(client,projects[key],"save",stage=0,draft={
                            "purpose":case["messages"][0]})
                old=projects[key]
                model.test_label=f"{key}.{i+1}"
                model.max_tokens=output_limit
                model.response=None
                model.responses=[]
                started = len(ledger.rows)
                p=call(client,old,"guide",stage=0,message=case["messages"][i])
                projects[key]=p
                feedback=p["messages"][-1]
                write_record(path/f"{key}-{i+1}.json",{
                    "scenario":key,"input":case["messages"][i],"before":old,"after":p,
                    "reply":feedback,"questions":p["questions"],"expected":case["expect"],
                    "generation_requests":len(ledger.rows)-started,
                    "model_response":tutor.redact(model.response),
                    "model_responses":tutor.redact(model.responses)})
                print(model.test_label,feedback.get("notice","ok"),flush=True)
                if feedback.get("error") and (not full or any(
                    item in feedback.get("notice","").casefold()
                    for item in ("доступ","токенизатор","бюджет","лимит запросов")
                )):
                    break
        total=sum((Decimal(r["reserve_rub"]) for r in ledger.rows),previous_budget)
        write_record(path/"cost.json",{"before":str(previous_budget),"with_reserves":str(total),"limit":str(limit),
                                      "requests":len(ledger.rows),"tokenizer_calls":model.measured_tokenizer,
                                      "preflight":model.preflight})
        print("Итого с резервами:",total,flush=True)


if __name__=="__main__":
    main()
