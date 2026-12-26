"""Connectors turn each enterprise source into LlamaIndex Documents with access metadata."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests
from docx import Document as Docx
from llama_index.core import Document
from pypdf import PdfReader

from .security import FILE_ACL, TICKET_ROLES

HIDDEN = ["doc_id_hint", "allowed_roles", "source_type"]  # not embedded, not sent to the LLM


def _make(doc_id: str, text: str, source: str, source_type: str, roles: list[str]) -> Document:
    return Document(
        id_=doc_id,
        text=text,
        metadata={"source": source, "source_type": source_type, "allowed_roles": list(roles)},
        excluded_embed_metadata_keys=HIDDEN,
        excluded_llm_metadata_keys=HIDDEN,
    )


def _sections_from_docx(path: Path) -> str:
    out = []
    for p in Docx(path).paragraphs:
        heading = p.style.name.startswith(("Heading", "Title"))
        out.append(f"## {p.text}" if heading else p.text)
    return "\n".join(out)


def load_files(folder: Path) -> list[Document]:
    """Markdown, PDF and Word documents."""
    readers = {
        ".md": lambda p: p.read_text(),
        ".pdf": lambda p: "\n".join(page.extract_text() for page in PdfReader(p).pages),
        ".docx": _sections_from_docx,
    }
    return [
        _make(f"file:{p.name}", readers[p.suffix](p), p.name, "document", FILE_ACL.get(p.name, ["admin"]))
        for p in sorted(folder.iterdir())
        if p.suffix in readers
    ]


def load_spreadsheet(path: Path) -> list[Document]:
    """One Document per row, written as 'column: value' so it can be searched."""
    frame = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    roles = FILE_ACL.get(path.name, ["admin"])
    docs = []
    for i, row in frame.iterrows():
        text = "; ".join(f"{col.replace('_', ' ')}: {row[col]}" for col in frame.columns)
        docs.append(_make(f"sheet:{path.name}:{i}", text, path.name, "spreadsheet", roles))
    return docs


class TicketAPI:
    """A small local REST service that stands in for Jira/Zendesk: bearer token + pagination."""

    TOKEN = "demo-token"  # public demo value for the local mock only

    def __init__(self, seed: Path):
        self.items: list[dict] = json.loads(seed.read_text())
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, payload: dict):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorised(self) -> bool:
                if self.headers.get("Authorization") == f"Bearer {api.TOKEN}":
                    return True
                self._send(401, {"error": "unauthorised"})
                return False

            def do_GET(self):
                if not self._authorised():
                    return
                url = urlparse(self.path)
                if url.path != "/tickets":
                    return self._send(404, {"error": "not found"})
                page = int(parse_qs(url.query).get("page", ["1"])[0])
                chunk = api.items[(page - 1) * 4 : page * 4]
                self._send(200, {"items": chunk, "next": page + 1 if page * 4 < len(api.items) else None})

            def do_POST(self):
                if not self._authorised():
                    return
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if len(api.items) >= 30:
                    return self._send(429, {"error": "demo ticket limit reached"})
                ticket = {"id": f"TCK-{101 + len(api.items)}", "status": "open",
                          "priority": data.get("priority", "medium"),
                          "title": data["title"][:120], "body": data.get("body", "")[:1000]}
                api.items.append(ticket)
                self._send(201, ticket)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


class TicketClient:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.trust_env = not self.base_url.startswith("http://127.0.0.1")
        self.session.headers["Authorization"] = f"Bearer {token}"

    def list(self) -> list[dict]:
        page, items = 1, []
        while page:
            res = self.session.get(f"{self.base_url}/tickets", params={"page": page}, timeout=10)
            res.raise_for_status()
            data = res.json()
            items += data["items"]
            page = data["next"]
        return items

    def create(self, title: str, body: str, priority: str = "medium") -> dict:
        res = self.session.post(f"{self.base_url}/tickets", timeout=10,
                                json={"title": title, "body": body, "priority": priority})
        res.raise_for_status()
        return res.json()

    def documents(self) -> list[Document]:
        return [
            _make(f"ticket:{t['id']}",
                  f"Ticket {t['id']}: {t['title']}\n{t['body']}\nPriority: {t['priority']}. Status: {t['status']}.",
                  t["id"], "ticket", TICKET_ROLES)
            for t in self.list()
        ]
