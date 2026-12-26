"""Wires sources, index and agent together."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .agent import Copilot
from .connectors import TicketAPI, TicketClient, load_files, load_spreadsheet
from .data_gen import build
from .index import KnowledgeIndex
from .llm import LLM
from .sql import SQLTool


def create_copilot(root: Path | None = None) -> Copilot:
    root = build(Path(root or os.getenv("EKC_DATA_DIR") or Path(tempfile.mkdtemp(prefix="ekc-"))))
    api = TicketAPI(root / "data" / "tickets.json")
    tickets = TicketClient(api.url, api.TOKEN)
    llm = LLM()
    index = KnowledgeIndex()

    def documents():
        return (load_files(root / "documents") + load_spreadsheet(root / "data" / "inventory.xlsx")
                + tickets.documents())

    copilot = Copilot(index, SQLTool(root / "data" / "company.db", llm), tickets, llm)
    copilot.documents_fn, copilot.data_root, copilot.api = documents, root, api
    index.sync(documents())
    return copilot
