"""A stand-in for the Ollama server, so the LLM code paths run in tests without a real model."""
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["fake:1b", "fake-embed:latest", "slow:1b"]
LOADED = ["fake:1b"]
UNLOADED = []


def guess(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ("password", "verify", "suspend", "login", "account")):
        return "phishing"
    if any(w in t for w in ("unsubscribe", "offer", "free", "buy", "%")):
        return "spam"
    return "valid"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": m} for m in MODELS]})
        elif self.path == "/api/ps":
            self._send({"models": [{"name": m} for m in LOADED]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/generate" and req.get("keep_alive") == 0:
            UNLOADED.append(req["model"])
            self._send({"done": True})
            return
        if self.path == "/api/chat" and req["model"] == "slow:1b":
            import time
            time.sleep(1.5)
        if self.path == "/api/chat":
            assert req["format"]["properties"]["label"]["enum"] == ["phishing", "spam", "valid"]
            text = req["messages"][-1]["content"]
            self._send({"message": {"role": "assistant",
                                    "content": json.dumps({"label": guess(text), "confidence": 77})},
                        "prompt_eval_count": len(text) // 4, "eval_count": 9})
        elif self.path == "/api/embed":
            vecs = []
            for t in req["input"]:
                h = hashlib.sha256(guess(t).encode()).digest() + hashlib.sha256(t.encode()).digest()
                vecs.append([(b - 128) / 128 for b in h[:48]])
            self._send({"embeddings": vecs})
        else:
            self._send({"error": "not found"}, 404)


def start():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
