"""Обращение к штатному HTTP-обработчику через локальную пару сокетов."""

from http.client import HTTPResponse
import json
import socket
from threading import Thread
from types import SimpleNamespace

from app.main import Handler

def request(tutor, method, path, data=None, headers=None, timeout=6):
    body = b"" if data is None else (data if isinstance(data, bytes) else json.dumps(data).encode())
    request_headers = {"Host": "localhost", "Content-Length": str(len(body)), **(headers or {})}
    if data is not None:
        request_headers.setdefault("Content-Type", "application/json")
    raw = "\r\n".join([f"{method} {path} HTTP/1.1",
                      *(f"{key}: {value}" for key, value in request_headers.items()), "", ""]).encode("ascii")
    client, server = socket.socketpair()
    client.settimeout(timeout)
    def handle():
        with server:
            Handler(server, ("127.0.0.1", 0), SimpleNamespace(tutor=tutor))
    worker = Thread(target=handle, daemon=True)
    worker.start()
    try:
        with client:
            client.sendall(raw + body)
            response = HTTPResponse(client)
            response.begin()
            return response.status, dict(response.getheaders()), response.read()
    finally:
        worker.join(timeout=timeout)

class Client:
    def __init__(self, tutor, timeout=6):
        self.tutor = tutor
        self.timeout = timeout
    def send(self, method, path, payload=None):
        status, headers, data = request(self.tutor, method, path, payload, timeout=self.timeout)
        if status >= 400:
            raise AssertionError((status, path, data.decode()))
        if headers["Content-Type"].startswith("application/json"):
            return json.loads(data)
        return data.decode()
    def post(self, path, payload):
        return self.send("POST", path, payload)
    def get(self, path):
        return self.send("GET", path)
