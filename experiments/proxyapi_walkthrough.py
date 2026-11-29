"""Один платный контрольный маршрут с ограничением расходов."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.llm import ModelError, RemoteModel, load_model
from app.service import Tutor
from app.storage import Store
from experiments.adaptive_walkthrough import SCENARIOS, walkthrough
from tests.http_client import Client

MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
URL = "https://api.proxyapi.ru/v1/chat/completions"
INPUT_RATE = Decimal("6.53") / 1_000_000
OUTPUT_RATE = Decimal("26.32") / 1_000_000
OUTPUT_LIMIT = 2048


def price(input_tokens, output_tokens):
    return INPUT_RATE * input_tokens + OUTPUT_RATE * output_tokens


class MeteredModel(RemoteModel):
    def __init__(self, model, budget):
        super().__init__(model.key, model.url, model.label, model.temperature, model.timeout)
        self.budget = budget
        self.rows = []

    def completion_payload(self, system, user, stream=False, structured=False):
        payload = super().completion_payload(system, user, stream, structured)
        return {**payload, "max_tokens": OUTPUT_LIMIT}

    def exposure(self):
        return sum((row["charged_bound"] for row in self.rows), Decimal(0))

    def read_packet(self, response):
        packet = super().read_packet(response)
        usage = packet.get("usage") if isinstance(packet, dict) else None
        tokens = [usage.get(key) for key in ("prompt_tokens", "completion_tokens")] if isinstance(usage, dict) else []
        if len(tokens) == 2 and all(type(value) is int and value >= 0 for value in tokens):
            row = self.rows[-1]
            row.update(input_tokens=tokens[0], output_tokens=tokens[1], charged_bound=price(*tokens))
        return packet

    def send(self, system, user, *, structured=False):
        # For this Qwen tokenizer, count bytes conservatively and allow extra room
        # for the provider's message framing. Keep the reservation if usage is unknown.
        payload = self.completion_payload(system, user, structured=structured)
        input_bound = len(json.dumps(payload, ensure_ascii=False).encode()) + 1024
        reserve = price(input_bound, OUTPUT_LIMIT)
        if self.exposure() + reserve > self.budget:
            raise ModelError("Достигнут предел расходов контрольного прогона.")
        row = {"structured": structured, "charged_bound": reserve, "status": "error"}
        self.rows.append(row)
        started = perf_counter()
        try:
            answer = super().send(system, user, structured=structured)
            row["status"] = "ok"
            if structured:
                try:
                    result = json.loads(answer)
                    if isinstance(result, dict):
                        row["result"] = {key: result[key] for key in ("kind", "changes", "next_question", "status", "checked", "passed", "remarks") if key in result}
                except ValueError:
                    row["status"] = "invalid_json"
            return answer
        finally:
            row["seconds"] = round(perf_counter() - started, 3)
            print(f"Запрос {len(self.rows)} · {row['status']} · {row['seconds']:.3f} с", flush=True)

    def report(self):
        measured = [row for row in self.rows if "input_tokens" in row]
        return {
            "requests": len(self.rows), "requests_with_usage": len(measured),
            "structural_requests": sum(row["structured"] for row in self.rows),
            "input_tokens": sum(row["input_tokens"] for row in measured),
            "output_tokens": sum(row["output_tokens"] for row in measured),
            "estimated_cost_rub": str(sum((row["charged_bound"] for row in measured), Decimal(0))),
            "cost_with_unknown_usage_reserved_rub": str(self.exposure()),
            "api_seconds": round(sum(row["seconds"] for row in self.rows), 3),
            "budget_rub": str(self.budget),
            "requests_detail": [{**row, "charged_bound": str(row["charged_bound"])} for row in self.rows],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--budget", default="10", type=Decimal)
    args = parser.parse_args()
    if not args.budget.is_finite() or not 0 < args.budget <= 10:
        parser.error("--budget должен быть больше 0 и не больше 10 рублей.")
    configured = load_model()
    if not isinstance(configured, RemoteModel) or (
        configured.url, configured.label, configured.temperature, configured.timeout
    ) != (URL, MODEL, 0.3, 60):
        parser.error("Укажите полную конфигурацию ProxyAPI в локальном .env.")
    model = MeteredModel(configured, args.budget)
    report = {"mode": model.mode, "model": model.label, "completed": False}
    name = "Аналитика YouTube"
    started = perf_counter()
    try:
        with TemporaryDirectory() as folder:
            client = Client(Tutor(Store(Path(folder) / "youtube.sqlite"), model), timeout=185)
            result = walkthrough(client, name, SCENARIOS[name], modern=True, live=True)
        report.update(completed=True, questions=result["main_questions"], dialogue=result["dialogue"])
    except (AssertionError, ModelError, OSError, KeyError) as error:
        # Only report explicit, sanitized assertions from the route. Transport metadata is printed below.
        report["issue"] = str(error) if isinstance(error, (AssertionError, ModelError)) else type(error).__name__
    report.update(model.report(), elapsed_seconds=round(perf_counter() - started, 3))
    print(json.dumps(report, ensure_ascii=False, indent=2).replace(model.key, "[ключ скрыт]"))
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
