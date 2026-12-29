"""Parent-owned HTTP stub. Every execution is billed, including duplicates."""

import threading
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from agentx.llm import Reply, decode, encode
from agentx.runtime import Item
from agentx.runtime.receipts import Receipt, Ticket, current_ticket

MODEL = "inventory-fake-v1"
SHEET = Item("sheet.A07", "台账 27 件，盘点 24 件。在途未核。")
PRICE = 280  # 100 input tokens at 2, 20 output tokens at 4 (all simulated).


def decide(data):
    action = dict(
        action="finish", calls=[], answer="", refs=[], question="", options=[], reason=""
    )
    if not data["tools"]:
        action["answer"] = "独立任务完成"
    elif not data["feedback"]:
        call = dict(name="read_sheet", arguments=encode({"lot": "A07"}))
        action.update(action="tools", calls=[call])
    elif data["feedback"][0]["status"] == "approval_declined":
        action.update(action="insufficient", answer="读取被拒，无法核对。")
    else:
        # A lost pairing or a restarted investigation must fail the experiment.
        [receipt] = data["feedback"]
        assert receipt["status"] == "ok" and receipt["refs"] == [SHEET.ref]
        assert data["items"] == [asdict(SHEET)]
        action.update(answer="盘点比台账少 3 件。在途未核，原因待查。", refs=[SHEET.ref])
    return asdict(Reply(encode(action), MODEL, 100, 20))


class Journal:
    """Lives outside all killed workers. Controls only visibility and response timing."""

    def __init__(self):
        self.events = []
        self.visible = True
        self.hold = False
        self.executed = threading.Event()
        self.release = threading.Event()
        self.pair = None
        self._receipts = {}
        self._lock = threading.Lock()

    def accept(self, data):
        ticket = data["ticket"]
        key = ticket["run_id"], ticket["call_id"]
        with self._lock:
            if data["lookup"]:
                result = self._receipts.get(key) if self.visible else None
                self.events.append(dict(event="lookup", ticket=ticket, found=bool(result)))
            else:
                result = dict(ticket=ticket)
                price = 0
                if ticket["kind"] == "model":
                    result["reply"] = decide(data["input"])
                    price = PRICE
                else:
                    assert data["input"] == {"lot": "A07"}
                    result["items"] = [asdict(SHEET)]
                self.events.append(dict(event="execute", ticket=ticket, micros=price))
                self._receipts[key] = result
                self.executed.set()
        if data["lookup"] and self.pair:
            self.pair.wait(timeout=20)
        elif not data["lookup"] and self.hold:
            assert self.release.wait(timeout=30)
        return result


@contextmanager
def endpoint(journal):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if self.path != "/receipt" or not 0 < size < 20_000:
                    return self.send_error(400)
                result = journal.accept(decode(self.rfile.read(size).decode()))
                body = encode(result).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Killing a worker while its HTTP request is in flight is intentional.
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server.server_port
        finally:
            journal.release.set()
            server.shutdown()
            thread.join()


class Provider:
    name = "inventory-lab"
    model = MODEL

    def __init__(self, client, pause):
        self.client: httpx.AsyncClient = client
        self.pause = pause

    async def _post(self, ticket, payload=None):
        response = await self.client.post(
            "/receipt", json=dict(ticket=asdict(ticket), lookup=payload is None, input=payload)
        )
        response.raise_for_status()
        data = response.json()
        if data is None:
            return None
        return Receipt(
            Ticket(**data["ticket"]),
            reply=Reply(**data["reply"]) if "reply" in data else None,
            items=tuple(Item(**row) for row in data["items"]) if "items" in data else None,
        )

    async def generate(self, request):
        receipt = await self._post(current_ticket(), decode(request.data))
        self.pause("http.received")
        return receipt.reply

    async def read(self, args):
        receipt = await self._post(current_ticket(), args.model_dump())
        self.pause("tool.http.received")
        return receipt.items

    async def lookup(self, ticket):
        return await self._post(ticket)
