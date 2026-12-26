"""Question -> read-only SQL, with two independent safety layers."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import sqlglot
from sqlglot import exp

from .llm import LLM
from .security import TABLE_ACL

CITY = r"\b(indore|bhopal|pune|jaipur|nagpur)\b"
DEPT = r"\b(sales|hr|support|engineering|finance)\b"


class SQLDenied(Exception):
    pass


def template_sql(question: str) -> str | None:
    """Used when no LLM key is set. Covers common analytics questions only."""
    q = question.lower()
    city = re.search(CITY, q)
    dept = re.search(DEPT, q)
    city_name = city.group(1).title() if city else None
    status = re.search(r"\b(pending|cancelled|delivered)\b", q)
    if re.search(r"\b(most|least|lowest)\b", q):
        return None  # comparisons across groups need the LLM; a template would answer a different question

    if "salar" in q:
        where = f" WHERE lower(department)='{dept.group(1)}'" if dept else ""
        if "average" in q or "avg" in q:
            if dept:
                return f"SELECT ROUND(AVG(salary)) AS average_salary FROM employees{where}"
            return "SELECT department, ROUND(AVG(salary)) AS average_salary FROM employees GROUP BY department"
        return f"SELECT name, department, salary FROM employees{where} ORDER BY salary DESC LIMIT 5"
    if "employee" in q or "staff" in q or "headcount" in q:
        conds = []
        if dept:
            conds.append(f"lower(department)='{dept.group(1)}'")
        if city_name:
            conds.append(f"city='{city_name}'")
        where = f" WHERE {' AND '.join(conds)}" if conds else ""
        if "by department" in q or "each department" in q:
            return "SELECT department, COUNT(*) AS employees FROM employees GROUP BY department"
        return f"SELECT COUNT(*) AS employees FROM employees{where}"
    if "top" in q and "customer" in q:
        return ("SELECT c.name, c.city, SUM(o.amount) AS revenue FROM orders o JOIN customers c "
                "ON c.id=o.customer_id WHERE o.status='delivered' GROUP BY c.id, c.name, c.city "
                "ORDER BY revenue DESC LIMIT 5")
    if "revenue" in q or "sales total" in q or "total sales" in q:
        if "by city" in q or "each city" in q:
            return ("SELECT c.city, SUM(o.amount) AS revenue FROM orders o JOIN customers c ON c.id=o.customer_id "
                    "WHERE o.status='delivered' GROUP BY c.city ORDER BY revenue DESC")
        join = f" JOIN customers c ON c.id=o.customer_id AND c.city='{city_name}'" if city_name else ""
        return f"SELECT SUM(o.amount) AS revenue FROM orders o{join} WHERE o.status='delivered'"
    if "order" in q:
        where = f" WHERE status='{status.group(1)}'" if status else ""
        return f"SELECT COUNT(*) AS orders FROM orders{where}"
    if "customer" in q:
        where = f" WHERE city='{city_name}'" if city_name else ""
        return f"SELECT COUNT(*) AS customers FROM customers{where}"
    return None


class SQLTool:
    def __init__(self, db: Path, llm: LLM):
        self.db, self.llm = db, llm

    def schema(self, role: str) -> str:
        return "\n".join(f"{t}({', '.join(sorted(c))})" for t, c in TABLE_ACL[role].items())

    def generate(self, question: str, role: str) -> str | None:
        answer = self.llm.complete(
            "Write one SQLite SELECT statement for the question. Use only these tables and columns:\n"
            f"{self.schema(role)}\norders.status is delivered, pending or cancelled. Revenue counts delivered "
            "orders only. Return at most 20 rows. If the schema cannot answer, reply NONE. Reply with SQL only.",
            question,
        )
        if answer is None:
            return template_sql(question)
        answer = re.sub(r"^```(sql)?|```$", "", answer.strip()).strip()
        return None if answer.upper() == "NONE" else answer

    def validate(self, sql: str) -> str:
        """Layer 1: parse the statement and accept a single SELECT without side effects."""
        try:
            parsed = sqlglot.parse(sql, read="sqlite")
        except sqlglot.errors.SqlglotError as exc:
            raise SQLDenied("could not parse the query") from exc
        if len(parsed) != 1 or not isinstance(parsed[0], (exp.Select, exp.Union)):
            raise SQLDenied("only a single SELECT statement is allowed")
        return sql.strip().rstrip(";")

    def run(self, sql: str, role: str) -> tuple[list[str], list[tuple]]:
        """Layer 2: read-only connection plus a SQLite authorizer that enforces table and column rights."""
        sql = self.validate(sql)
        allowed = TABLE_ACL[role]

        def authorizer(action, arg1, arg2, _db, _trigger):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and arg1 in allowed and (not arg2 or arg2 in allowed[arg1]):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        con.set_authorizer(authorizer)
        steps = 0

        def budget():
            nonlocal steps
            steps += 1
            return steps > 1000  # abort runaway queries

        con.set_progress_handler(budget, 1000)
        try:
            cur = con.execute(sql)
            return [d[0] for d in cur.description], cur.fetchmany(50)
        except sqlite3.DatabaseError as exc:
            raise SQLDenied(f"role '{role}' is not allowed to run this query") from exc
        finally:
            con.close()
