#!/usr/bin/env python3
"""Reproduce el corte de stream: pide, lee el primer trozo y cierra el socket.

Sirve para comprobar que la captura conserva lo que el motor ya había emitido en vez de
quedar con `content: ""` (que es lo que hacía parecer que el gateway truncaba la respuesta).
"""
import json
import os
import socket
import ssl
import sys
import time
from urllib.parse import urlparse

HOST = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 11435
MODEL = sys.argv[3] if len(sys.argv) > 3 else "Qwen4-35B-A3B-Basalt"


def api_key() -> str:
    conf = json.load(open(os.path.expanduser("~/.config/llm-server/conf.json")))
    return (conf.get("api_auth") or {}).get("api_key") or ""


body = json.dumps({
    "model": MODEL,
    "stream": True,
    "max_tokens": 512,
    "messages": [{"role": "user",
                  "content": "Escribe un párrafo largo sobre el mar, sin repetir frases."}],
}).encode()

sock = socket.create_connection((HOST, PORT), timeout=60)
sock.sendall(
    f"POST /v1/chat/completions HTTP/1.1\r\nHost: {HOST}:{PORT}\r\n"
    f"Authorization: Bearer {api_key()}\r\nContent-Type: application/json\r\n"
    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
)

got = 0
deadline = time.time() + 120
while time.time() < deadline and got < 900:
    chunk = sock.recv(4096)
    if not chunk:
        break
    got += len(chunk)
    if got > 700:                      # ya hay respuesta en vuelo: cortamos como un cliente
        break
sock.close()                            # broken pipe para el gateway
print(f"recibidos {got} bytes y cerrado el socket")
