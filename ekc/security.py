"""Role based access control. One table decides who may see which data."""
ROLES = ["employee", "sales", "support", "hr", "admin"]

# File name -> roles allowed to retrieve it. Unknown files are admin only (deny by default).
FILE_ACL = {
    "leave_policy.md": ROLES,
    "security_policy.md": ROLES,
    "remote_work_policy.md": ROLES,
    "travel_policy.pdf": ROLES,
    "salary_bands_confidential.docx": ["hr", "admin"],
    "sales_playbook.docx": ["sales", "admin"],
    "inventory.xlsx": ["sales", "support", "admin"],
}
TICKET_ROLES = ["support", "admin"]

# table -> columns each role may read
_ALL_EMP = {"id", "name", "department", "city", "salary"}
_PUBLIC_EMP = {"id", "name", "department", "city"}
_CUSTOMERS = {"id", "name", "city", "segment"}
_ORDERS = {"id", "customer_id", "order_date", "amount", "status"}

TABLE_ACL: dict[str, dict[str, set[str]]] = {
    "employee": {"employees": _PUBLIC_EMP},
    "sales": {"employees": _PUBLIC_EMP, "customers": _CUSTOMERS, "orders": _ORDERS},
    "support": {"employees": _PUBLIC_EMP, "customers": _CUSTOMERS},
    "hr": {"employees": _ALL_EMP},
    "admin": {"employees": _ALL_EMP, "customers": _CUSTOMERS, "orders": _ORDERS},
}
