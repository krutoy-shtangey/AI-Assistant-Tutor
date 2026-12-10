"""Prepare an isolated SQLite project from a recorded, already reachable stage."""
import argparse
from pathlib import Path

from app.service import current
from app.storage import Store
from experiments.discussion_architecture_replay import stored_state
from experiments.discussion_live import read


def prepare_checkpoint(source, destination, stage):
    if destination.exists():
        raise ValueError("Для контрольной точки нужен новый файл SQLite.")
    record = read(source)
    if not isinstance(record,dict):
        raise ValueError("Нужен снимок состояния проекта.")
    view = record.get("state") or record.get("before")
    if (not isinstance(view,dict) or not view.get("discussion") or not view.get("level")
            or len(view.get("steps", [])) != 5 or current(view) != stage - 1):
        raise ValueError("В снимке должен быть открыт указанный этап.")
    # Do not mark earlier stages as accepted or write decisions during import.
    state = stored_state(view)
    store = Store(destination)
    store.insert(state)
    return state["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--stage",type=int,choices=(3,4,5),required=True)
    args = parser.parse_args()
    try:
        print(prepare_checkpoint(args.source,args.out,args.stage))
    except ValueError as exc:
        parser.error(str(exc))
