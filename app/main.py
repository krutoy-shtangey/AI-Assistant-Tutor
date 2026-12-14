"""Локальный HTTP-интерфейс приложения."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from app.learning.diagnostics import STEPS as DIAGNOSTIC_STEPS
from app.learning.course import DIAGNOSTIC_QUESTIONS, DIAGNOSTIC_TASK, STAGES, TEST_KINDS
from app.learning.knowledge import MATERIALS
from app.llm import load_model
from app.service import Problem, Tutor, json_dump
from app.storage import Conflict, Store

STATIC = Path(__file__).resolve().parent / "static"
ROOT = STATIC.parents[1]
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/conversation.js": ("conversation.js", "text/javascript")}

def build_id():
    digest = hashlib.sha256()
    for folder, pattern in ((ROOT/"app", "*.py"), (STATIC, "*"), (ROOT/"prompts", "*.txt")):
        for path in sorted(folder.rglob(pattern)):
            if path.is_file() and not path.name.startswith("."):
                digest.update(path.relative_to(ROOT).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


# Snapshot once, so an old Python process cannot claim a newer on-disk build.
BUILD = build_id()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    @property
    def tutor(self):
        return self.server.tutor

    def reply(self, body, status=200, mime="application/json", disposition=None):
        if mime == "application/json" and not isinstance(body, str):
            body = json_dump(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def payload(self):
        if self.headers.get_content_type() != "application/json":
            raise Problem(415, "Ожидается запрос в формате JSON.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512_000:
                raise Problem(413, "Запрос слишком большой или пустой.")
            data = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError, RecursionError):
            raise Problem(400, "Некорректный JSON.") from None
        if not isinstance(data, dict):
            raise Problem(400, "Ожидается объект JSON.")
        return data

    def do_GET(self):
        self.dispatch()
    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        try:
            host = self.headers.get("Host", "")
            parsed_host = urlsplit("//" + host).hostname
            if parsed_host not in {"localhost", "127.0.0.1", "::1"}:
                raise Problem(403, "Приложение доступно только на локальном компьютере.")
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != host:
                raise Problem(403, "Запрос с другого сайта заблокирован.")
            self.route(urlsplit(self.path).path)
        except Problem as error:
            self.reply({"error": error.message}, error.status)
        except Conflict:
            self.reply({"error": "Проект изменился во время запроса. Обновите страницу и проверьте сохранённый черновик."}, 409)
        except (sqlite3.DatabaseError, json.JSONDecodeError, KeyError, TypeError, IndexError, AttributeError):
            self.reply({"error": "Не удалось прочитать или сохранить данные проекта. Проверьте файл SQLite."}, 500)

    def guide_stream(self, project_id, payload):
        operation = payload.get("operation")
        if not isinstance(operation, str) or not re.fullmatch(r"[a-zA-Z0-9-]{8,80}", operation):
            raise Problem(400, "Некорректный идентификатор операции.")
        stopped = self.tutor.begin_generation(project_id, operation)
        opened = False
        disconnected = False

        def deliver(event, data):
            nonlocal opened, disconnected
            if disconnected:
                return
            try:
                if not opened:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store, no-transform")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    opened = True
                envelope = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                self.wfile.write(f"event: {event}\ndata: {envelope}\n\n".encode())
                self.wfile.flush()
            except OSError:
                disconnected = True
                stopped.set()

        try:
            project = self.tutor.mutate(project_id, "guide", payload, deliver, stopped.is_set)
        except (Problem, Conflict, sqlite3.DatabaseError) as error:
            if not opened:
                raise
            message = error.message if isinstance(error, Problem) else "Проект изменился во время запроса. Текст можно отправить повторно."
            deliver("failure", {"message": message})
            return
        finally:
            self.tutor.end_generation(project_id, operation)
        deliver("done", project)

    def route(self, path):
        if self.command == "GET":
            if path in ASSETS:
                filename, mime = ASSETS[path]
                return self.reply((STATIC / filename).read_bytes(), mime=mime)
            if path == "/api/course":
                return self.reply({"build": BUILD, "stages": STAGES, "kinds": TEST_KINDS, "diagnostic_questions": DIAGNOSTIC_QUESTIONS,
                                   "diagnostic_task": DIAGNOSTIC_TASK, "diagnostic_steps": DIAGNOSTIC_STEPS, "model": self.tutor.model.describe()})
            if path == "/api/knowledge":
                return self.reply(MATERIALS)
            if path == "/api/projects":
                return self.reply(self.tutor.catalog())
            match = re.fullmatch(r"/api/projects/([a-f0-9]{32})(?:/export/(json|md))?", path)
            if match:
                project = self.tutor.get(match[1])
                if match[2]:
                    kind = match[2]
                    return self.reply(self.tutor.export(project, kind), mime="application/json" if kind == "json" else "text/markdown",
                                      disposition=f'attachment; filename="assistant-project.{kind}"')
                return self.reply(self.tutor.view(project))
        if self.command == "POST":
            if path == "/api/projects":
                data = self.payload()
                return self.reply(self.tutor.view(self.tutor.create(data.get("name"), data.get("adaptive"), data.get("discussion"))), 201)
            deletion = re.fullmatch(r"/api/projects/([a-f0-9]{32})/delete", path)
            if deletion:
                if self.payload().get("confirm") is not True:
                    raise Problem(400, "Подтвердите удаление проекта.")
                if not self.tutor.store.delete(deletion[1]):
                    raise Problem(404, "Проект не найден.")
                return self.reply({"deleted": True})
            stream = re.fullmatch(r"/api/projects/([a-f0-9]{32})/(guide-stream|guide-stop)", path)
            if stream:
                payload = self.payload()
                if stream[2] == "guide-stream":
                    return self.guide_stream(stream[1], payload)
                operation = payload.get("operation")
                if not isinstance(operation, str):
                    raise Problem(400, "Не указан запрос наставника.")
                return self.reply({"stopped": self.tutor.stop_generation(stream[1], operation)})
            match = re.fullmatch(r"/api/projects/([a-f0-9]{32})/(diagnostic|save|review|chat|guide|edit|confirm|dismiss|adapt)", path)
            if match:
                return self.reply(self.tutor.mutate(match[1], match[2], self.payload()))
        raise Problem(404, "Страница не найдена.")

def make_server(database, port, model=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.tutor = Tutor(Store(database), model or load_model())
    return server

def main():
    parser = argparse.ArgumentParser(description="Обучающий ИИ-ассистент")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=ROOT / "data/projects.sqlite3")
    args = parser.parse_args()
    with make_server(args.db, args.port) as server:
        print(f"Ассистент Практикум · http://127.0.0.1:{server.server_port} · {server.tutor.model.label} · {BUILD}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    main()
