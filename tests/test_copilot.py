import uuid

import pytest

from ekc.agent import NO_ANSWER
from ekc.app_factory import create_copilot
from ekc.security import ROLES
from ekc.sql import SQLDenied


@pytest.fixture(scope="module")
def bot():
    return create_copilot()


def ask(bot, q, role):
    return bot.ask(q, role, uuid.uuid4().hex)


def test_answers_with_citation(bot):
    r = ask(bot, "How many days of annual leave do I get?", "employee")
    assert "24" in r["answer"] and "leave_policy.md" in r["citations"]


@pytest.mark.parametrize("role", [r for r in ROLES if r not in ("hr", "admin")])
def test_confidential_document_never_retrieved(bot, role):
    hits = bot.index.search("salary band L2 lakh appraisal increment", role, k=20)
    assert all("salary_bands" not in h.node.metadata["source"] for h in hits)


def test_tickets_hidden_from_employee(bot):
    hits = bot.index.search("payment gateway timeout ticket", "employee", k=20)
    assert all(h.node.metadata["source_type"] != "ticket" for h in hits)


def test_salary_column_blocked_even_for_handwritten_sql(bot):
    with pytest.raises(SQLDenied):
        bot.sql.run("SELECT salary FROM employees", "employee")
    with pytest.raises(SQLDenied):
        bot.sql.run("SELECT name FROM employees WHERE salary > 1000000", "employee")
    with pytest.raises(SQLDenied):
        bot.sql.run("SELECT * FROM employees", "sales")


@pytest.mark.parametrize("sql", ["DELETE FROM orders", "DROP TABLE employees", "SELECT 1; DELETE FROM orders",
                                 "PRAGMA table_info(employees)", "SELECT name FROM sqlite_master",
                                 "ATTACH DATABASE 'x.db' AS x"])
def test_dangerous_sql_rejected(bot, sql):
    with pytest.raises(SQLDenied):
        bot.sql.run(sql, "admin")


def test_abstains_out_of_scope(bot):
    assert ask(bot, "Who won the cricket world cup?", "admin")["answer"] == NO_ANSWER


def test_rewrite_loop(bot):
    r = ask(bot, "What is the WFH rule?", "employee")
    assert "remote_work_policy.md" in r["citations"]


def test_ticket_needs_approval(bot):
    before = len(bot.tickets.list())
    thread = uuid.uuid4().hex
    r = bot.ask("Create a ticket for checkout page crash on iPhone", "support", thread)
    assert "__interrupt__" in r and len(bot.tickets.list()) == before
    assert "Cancelled" in bot.decide(thread, False)["answer"]
    assert len(bot.tickets.list()) == before
    thread = uuid.uuid4().hex
    bot.ask("Create a ticket for checkout page crash on iPhone", "support", thread)
    assert "Created TCK-" in bot.decide(thread, True)["answer"]
    assert len(bot.tickets.list()) == before + 1
    hits = bot.index.search("checkout page crash iPhone", "support")
    assert any("iPhone" in h.node.get_content() for h in hits)


def test_employee_cannot_create_ticket(bot):
    assert "Access denied" in ask(bot, "Raise a ticket for broken chair", "employee")["answer"]


def test_incremental_sync(bot):
    assert bot.index.sync(bot.documents_fn()) == 0  # nothing changed
    path = bot.data_root / "documents" / "remote_work_policy.md"
    original = path.read_text()
    try:
        path.write_text(original.replace("3 days per week", "2 days per week"))
        assert bot.index.sync(bot.documents_fn()) > 0
        text = " ".join(h.node.get_content() for h in bot.index.search("work remotely days per week", "employee", 10))
        assert "2 days per week" in text and "3 days per week" not in text
    finally:
        path.write_text(original)
        bot.index.sync(bot.documents_fn())


# ---- follow-up conversation memory ---------------------------------------------------------
def follow_up(bot, first, second, role):
    r1 = ask(bot, first, role)
    return r1, bot.ask(second, role, uuid.uuid4().hex, history=[(first, r1["answer"])])


def test_follow_up_swaps_topic(bot):
    _, r = follow_up(bot, "How many days of annual leave do I get?", "What about sick leave?", "employee")
    assert r["question"] == "How many days of sick leave do I get?"
    assert "12" in r["answer"] and "leave_policy.md" in r["citations"]


def test_follow_up_swaps_entity_in_sql(bot):
    import sqlite3
    con = sqlite3.connect(bot.data_root / "data" / "company.db")
    pune = con.execute("SELECT COUNT(*) FROM customers WHERE city='Pune'").fetchone()[0]
    _, r = follow_up(bot, "How many customers are in Indore?", "What about Pune?", "sales")
    assert r["route"] == "sql" and r["answer"].endswith(str(pune))


def test_follow_up_salary_band(bot):
    _, r = follow_up(bot, "What is the salary band for L2?", "And L3?", "hr")
    assert "12 to 18" in r["answer"]


def test_follow_up_keeps_access_control(bot):
    _, r = follow_up(bot, "How long is maternity leave?", "What about the salary band for L2?", "employee")
    assert "7 to 11" not in r["answer"] and "salary_bands" not in " ".join(r["citations"])


def test_standalone_question_not_rewritten(bot):
    _, r = follow_up(bot, "How many days of annual leave do I get?", "What is the minimum password length?",
                     "employee")
    assert r["question"] == "What is the minimum password length?" and "14" in r["answer"]


def test_rule_rewriter_patterns():
    from ekc.memory import rule_rewrite
    h = [("How many cancelled orders are there?", "Orders: 18")]
    assert rule_rewrite("and pending ones?", h) == "How many pending orders are there?"
    assert rule_rewrite("Is it paid?", [("How long is maternity leave?", "26 weeks")]).endswith(
        "(context: How long is maternity leave?)")
    assert rule_rewrite("What about Pune?", []) == "What about Pune?"  # no history, nothing to resolve


def test_llm_failure_is_recorded_and_falls_back(monkeypatch):
    import requests

    from ekc.llm import LLM

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm = LLM()

    class Resp:
        status_code = 404
        text = '{"error": {"message": "model decommissioned"}}'

    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp())
    assert llm.complete("system", "user") is None
    assert llm.last_error.startswith("HTTP 404")


def test_llm_grading_uses_one_call_for_all_passages(bot):
    calls = []

    class FakeLLM:
        available = True

        def complete(self, system, user):
            calls.append(system)
            return "2" if system.startswith("Which numbered passages") else None

    real = bot.llm
    bot.llm = FakeLLM()
    try:
        out = bot._grade({"question": "q", "query": "q", "evidence": [
            {"text": "a", "source": "x"}, {"text": "b", "source": "y"}, {"text": "c", "source": "z"}]})
    finally:
        bot.llm = real
    assert len(calls) == 1 and [e["source"] for e in out["evidence"]] == ["y"]


def test_rate_limit_retry_after_parsing():
    from ekc.llm import _retry_after

    class R:
        def __init__(self, headers, text):
            self.headers, self.text = headers, text

    assert _retry_after(R({"retry-after": "2"}, "")) == 2.0
    assert _retry_after(R({}, "Please try again in 3.5s. Need more tokens?")) == 3.5
    assert _retry_after(R({}, "Please try again in 7m12s")) is None
    assert _retry_after(R({"retry-after": "60"}, "")) is None


def test_group_comparison_routes_to_sql_but_template_does_not_guess(bot):
    from ekc.agent import classify
    from ekc.sql import template_sql

    q = "Which city has the most pending orders?"
    assert classify(q) == "sql"
    assert template_sql(q) is None  # without an LLM: no misleading count of all pending orders
    assert ask(bot, q, "sales")["answer"] == NO_ANSWER
