"""Builds a fictional company ("Nimbus Retail") with several kinds of data source.
Everything here is synthetic. No real company or person is described."""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from docx import Document as Docx
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

LEAVE = """# Leave Policy

## Annual leave
Every full-time employee gets 24 days of paid annual leave per calendar year.
Up to 8 unused days can be carried forward to the next year.

## Sick leave
Employees get 12 days of paid sick leave per year. A medical certificate is
needed for sick leave longer than 3 consecutive days.

## Parental leave
Maternity leave is 26 weeks. Paternity leave is 4 weeks.
"""

SECURITY = """# Information Security Policy

## Passwords and access
Passwords must be at least 14 characters. Multi-factor authentication is mandatory
for email, VPN and the CRM.

## Incident reporting
A suspected security incident must be reported to the security team within 1 hour.

## Devices
Company laptops must use full disk encryption. USB storage devices are not allowed.
"""

REMOTE = """# Remote Work Policy

## Eligibility
Employees may work remotely up to 3 days per week after completing probation.
Probation lasts 3 months.

## Allowance
A one-time home office allowance of INR 15,000 is paid to hybrid employees.
"""

TRAVEL = {
    "Travel booking": "Domestic flights must be booked at least 7 days before travel. "
    "Economy class is used for all flights shorter than 6 hours.",
    "Daily allowance": "The daily meal allowance is INR 1,200 in metro cities and INR 800 elsewhere.",
    "Expense claims": "Expense claims must be submitted within 15 days of the trip with original receipts.",
}

SALARY_BANDS = {
    "Salary bands": "Band L1 is INR 4 to 6 lakh per year. Band L2 is INR 7 to 11 lakh per year. "
    "Band L3 is INR 12 to 18 lakh per year.",
    "Appraisal cycle": "Appraisals happen every April. The average increment budget for this year is 9 percent.",
}

SALES_PLAYBOOK = {
    "Discount rules": "Account executives can approve discounts up to 10 percent. "
    "Discounts between 10 and 20 percent need the sales head's approval. Discounts above 20 percent are not allowed.",
    "Lead qualification": "A lead is qualified when budget, authority, need and timeline are all confirmed.",
}

CITIES = ["Indore", "Bhopal", "Pune", "Jaipur", "Nagpur"]
FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Vivaan", "Isha", "Arjun", "Sara", "Rohan", "Anika"]
LAST = ["Sharma", "Verma", "Patel", "Iyer", "Khan", "Joshi", "Nair", "Gupta"]


def _docx(path: Path, title: str, sections: dict[str, str]) -> None:
    doc = Docx()
    doc.add_heading(title, 0)
    for head, body in sections.items():
        doc.add_heading(head, 1)
        doc.add_paragraph(body)
    doc.save(path)


def _pdf(path: Path, title: str, sections: dict[str, str]) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"])]
    for head, body in sections.items():
        story += [Paragraph(head, styles["Heading2"]), Paragraph(body, styles["BodyText"])]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def _database(path: Path) -> None:
    rng = random.Random(42)
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, city TEXT, segment TEXT);
        CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT,
                            amount REAL, status TEXT);
        CREATE TABLE employees(id INTEGER PRIMARY KEY, name TEXT, department TEXT,
                               city TEXT, salary REAL);
        """
    )
    for i in range(1, 41):
        con.execute("INSERT INTO customers VALUES(?,?,?,?)",
                    (i, f"{rng.choice(FIRST)} Traders {i}", rng.choice(CITIES),
                     rng.choice(["Retail", "Wholesale", "Online"])))
    for i in range(1, 301):
        day = date(2026, 1, 1) + timedelta(days=rng.randrange(330))
        con.execute("INSERT INTO orders VALUES(?,?,?,?,?)",
                    (i, rng.randint(1, 40), day.isoformat(), rng.randrange(2000, 90000, 500),
                     rng.choices(["delivered", "pending", "cancelled"], [80, 14, 6])[0]))
    for i in range(1, 61):
        con.execute("INSERT INTO employees VALUES(?,?,?,?,?)",
                    (i, f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                     rng.choice(["Sales", "HR", "Support", "Engineering", "Finance"]),
                     rng.choice(CITIES), rng.randrange(400000, 1800000, 25000)))
    con.commit()
    con.close()


def _tickets() -> list[dict]:
    items = [
        ("Payment gateway timeout during checkout", "Customers see a timeout after 30 seconds on UPI payments. "
         "Workaround: retry with card. Fix: increased gateway timeout to 60 seconds.", "high", "resolved"),
        ("Invoice PDF shows wrong GST number", "The old GST number is printed on invoices for Pune orders. "
         "The billing template needs an update.", "medium", "open"),
        ("Warehouse barcode scanner not syncing", "Scanners in the Bhopal warehouse stop syncing after a Wi-Fi change. "
         "Fix: re-pair the scanner with the new network profile.", "high", "resolved"),
        ("CRM export is slow", "Exporting more than 10,000 customers takes over 5 minutes.", "low", "open"),
        ("Password reset email not arriving", "Reset emails were landing in spam. Fix: corrected the SPF record.",
         "medium", "resolved"),
        ("Mobile app crashes on order history", "Crash happens on Android 12 when there are more than 200 orders.",
         "high", "open"),
    ]
    return [{"id": f"TCK-{100 + i}", "title": t, "body": b, "priority": p, "status": s}
            for i, (t, b, p, s) in enumerate(items, 1)]


def build(root: Path) -> Path:
    """Create all sources under ``root``. Safe to call repeatedly."""
    docs, data = root / "documents", root / "data"
    done = root / ".complete"
    if done.exists():
        return root
    for folder in (docs, data):
        folder.mkdir(parents=True, exist_ok=True)
    (docs / "leave_policy.md").write_text(LEAVE)
    (docs / "security_policy.md").write_text(SECURITY)
    (docs / "remote_work_policy.md").write_text(REMOTE)
    _pdf(docs / "travel_policy.pdf", "Travel and Expense Policy", TRAVEL)
    _docx(docs / "salary_bands_confidential.docx", "Salary Bands (Confidential)", SALARY_BANDS)
    _docx(docs / "sales_playbook.docx", "Sales Playbook", SALES_PLAYBOOK)
    pd.DataFrame(
        [("SKU-001", "Steel water bottle", 420, 100, "Indore"), ("SKU-002", "Cotton tote bag", 35, 80, "Pune"),
         ("SKU-003", "Desk lamp", 12, 40, "Bhopal"), ("SKU-004", "Wireless mouse", 260, 75, "Indore"),
         ("SKU-005", "Notebook pack", 58, 60, "Jaipur")],
        columns=["sku", "product", "units_in_stock", "reorder_level", "warehouse"],
    ).to_excel(data / "inventory.xlsx", index=False)
    _database(data / "company.db")
    (data / "tickets.json").write_text(json.dumps(_tickets(), indent=2))
    done.write_text("ok")
    return root
