"""
Offline demo mode for the HR/IT helpdesk agent.

Replaces Postgres with an in-memory SQLite database containing the same 5 fake
employees from db/schema.sql, and replaces the LLM with a scripted DemoLLM that
answers using the real BM25 policy search results and real SQLite tool outputs.

All guardrails (prompt-injection block, input & output PII redaction, scope
check, and session-based access control) still run for real inside LangGraph.
This is NOT the real LLM flow.
"""

import json
import os
import re
import sqlite3
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import guardrails

CURRENT_YEAR = date.today().year
EMPLOYEE_ID_PATTERN = re.compile(r"^E\d{3}$")


def is_demo_mode() -> bool:
    """Return True when HELPDESK_DEMO is enabled, or no DB and LLM key are configured."""
    flag = os.getenv("HELPDESK_DEMO", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    has_db = bool(os.getenv("DATABASE_URL", "").strip())
    has_llm_key = any(
        os.getenv(k, "").strip()
        for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY")
    )
    return not has_db and not has_llm_key


# ---------------------------------------------------------------------------
# In-memory SQLite database (same 5 fake employees as db/schema.sql)
# ---------------------------------------------------------------------------

def create_demo_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE employees (
            employee_id     TEXT PRIMARY KEY,
            full_name       TEXT NOT NULL,
            department      TEXT NOT NULL,
            designation     TEXT NOT NULL,
            manager_id      TEXT REFERENCES employees(employee_id),
            work_email      TEXT NOT NULL,
            personal_phone  TEXT,
            pan_number      TEXT,
            date_of_joining TEXT NOT NULL,
            wfh_eligible    INTEGER DEFAULT 1
        );

        CREATE TABLE leave_balances (
            employee_id TEXT REFERENCES employees(employee_id),
            year        INTEGER NOT NULL,
            leave_type  TEXT NOT NULL,
            entitled    INTEGER NOT NULL,
            used        INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (employee_id, year, leave_type)
        );

        CREATE TABLE it_tickets (
            ticket_id   TEXT PRIMARY KEY,
            employee_id TEXT REFERENCES employees(employee_id),
            category    TEXT NOT NULL,
            subject     TEXT NOT NULL,
            status      TEXT NOT NULL,
            created_on  TEXT NOT NULL
        );

        INSERT INTO employees VALUES
        ('E100','Ritika Sen','HR','HR Manager',NULL,'ritika.sen@goaified-demo.in','+91 98300 11111','ABCPS1234K','2021-04-01',1),
        ('E101','Arjun Mehta','Engineering','Engineering Manager',NULL,'arjun.mehta@goaified-demo.in','+91 98300 22222','BCDPM2345L','2020-07-15',1),
        ('E102','Priya Nair','Engineering','Software Engineer','E101','priya.nair@goaified-demo.in','+91 98300 33333','CDEPN3456M','2023-01-09',1),
        ('E103','Rohan Das','Engineering','QA Engineer','E101','rohan.das@goaified-demo.in','+91 98300 44444','DEFPD4567N','2024-06-03',1),
        ('E104','Sneha Iyer','Sales','Account Executive','E100','sneha.iyer@goaified-demo.in','+91 98300 55555','EFGPI5678P','2025-02-17',0);
        """
    )

    leave_rows = [
        ("E100", CURRENT_YEAR, "casual", 12, 5),
        ("E100", CURRENT_YEAR, "sick", 10, 2),
        ("E100", CURRENT_YEAR, "earned", 15, 8),
        ("E101", CURRENT_YEAR, "casual", 12, 9),
        ("E101", CURRENT_YEAR, "sick", 10, 1),
        ("E101", CURRENT_YEAR, "earned", 18, 12),
        ("E102", CURRENT_YEAR, "casual", 12, 4),
        ("E102", CURRENT_YEAR, "sick", 10, 3),
        ("E102", CURRENT_YEAR, "earned", 15, 6),
        ("E103", CURRENT_YEAR, "casual", 12, 12),
        ("E103", CURRENT_YEAR, "sick", 10, 0),
        ("E103", CURRENT_YEAR, "earned", 15, 2),
        ("E104", CURRENT_YEAR, "casual", 12, 2),
        ("E104", CURRENT_YEAR, "sick", 10, 6),
        ("E104", CURRENT_YEAR, "earned", 15, 0),
    ]
    conn.executemany(
        "INSERT INTO leave_balances VALUES (?, ?, ?, ?, ?)",
        leave_rows,
    )

    ticket_rows = [
        ("IT-2026-0101", "E102", "Access", "Locked out of HR portal after password change", "Resolved", "2026-10-28"),
        ("IT-2026-0114", "E102", "Hardware", "Laptop battery drains in 2 hours", "In Progress", "2026-11-12"),
        ("IT-2026-0120", "E103", "Software", "Need Postman installed", "Open", "2026-11-16"),
        ("IT-2026-0123", "E104", "Network", "VPN disconnects every 10 minutes", "Open", "2026-11-18"),
        ("IT-2026-0125", "E101", "Hardware", "Request for second monitor", "Resolved", "2026-11-03"),
    ]
    conn.executemany(
        "INSERT INTO it_tickets VALUES (?, ?, ?, ?, ?, ?)",
        ticket_rows,
    )
    conn.commit()
    return conn


class _SQLiteMCPTool:
    """Async adapter matching the langchain MCP tool interface used by agent.build_tools."""

    def __init__(self, fn):
        self._fn = fn

    async def ainvoke(self, args: dict) -> str:
        return json.dumps(self._fn(**args))


def make_demo_mcp_tools(conn: sqlite3.Connection | None = None) -> dict:
    db = conn or create_demo_db()

    def _clean_id(employee_id: str) -> str | None:
        emp = (employee_id or "").strip().upper()
        return emp if EMPLOYEE_ID_PATTERN.match(emp) else None

    def get_employee_profile(employee_id: str) -> dict:
        emp_id = _clean_id(employee_id)
        if not emp_id:
            return {"error": "Invalid employee ID. Use the format E123."}
        row = db.execute(
            """
            SELECT e.employee_id, e.full_name, e.department, e.designation,
                   m.full_name AS manager_name, e.work_email, e.personal_phone,
                   e.pan_number, e.date_of_joining, e.wfh_eligible
            FROM employees e
            LEFT JOIN employees m ON m.employee_id = e.manager_id
            WHERE e.employee_id = ?
            """,
            (emp_id,),
        ).fetchone()
        if not row:
            return {"error": f"No employee found with ID {emp_id}."}
        data = dict(row)
        data["wfh_eligible"] = bool(data["wfh_eligible"])
        return data

    def get_leave_balance(employee_id: str, leave_type: str = "all") -> dict:
        emp_id = _clean_id(employee_id)
        if not emp_id:
            return {"error": "Invalid employee ID. Use the format E123."}
        lt = (leave_type or "all").strip().lower()
        if lt not in {"all", "casual", "sick", "earned"}:
            return {"error": "leave_type must be casual, sick, earned or all."}
        sql = (
            "SELECT leave_type, entitled, used, entitled - used AS remaining "
            "FROM leave_balances WHERE employee_id = ? AND year = ?"
        )
        params: list = [emp_id, CURRENT_YEAR]
        if lt != "all":
            sql += " AND leave_type = ?"
            params.append(lt)
        sql += " ORDER BY leave_type"
        rows = [dict(r) for r in db.execute(sql, params).fetchall()]
        if not rows:
            return {"error": f"No leave records found for {emp_id} in {CURRENT_YEAR}."}
        return {
            "employee_id": emp_id,
            "year": CURRENT_YEAR,
            "balances": rows,
            "total_remaining": sum(r["remaining"] for r in rows),
        }

    def list_it_tickets(employee_id: str, status: str = "all") -> dict:
        emp_id = _clean_id(employee_id)
        if not emp_id:
            return {"error": "Invalid employee ID. Use the format E123."}
        status_map = {"open": "Open", "in progress": "In Progress", "resolved": "Resolved"}
        key = (status or "all").strip().lower()
        if key != "all" and key not in status_map:
            return {"error": "status must be Open, In Progress, Resolved or all."}
        sql = (
            "SELECT ticket_id, category, subject, status, created_on "
            "FROM it_tickets WHERE employee_id = ?"
        )
        params: list = [emp_id]
        if key != "all":
            sql += " AND status = ?"
            params.append(status_map[key])
        sql += " ORDER BY created_on DESC"
        rows = [dict(r) for r in db.execute(sql, params).fetchall()]
        return {"employee_id": emp_id, "tickets": rows, "count": len(rows)}

    return {
        "get_employee_profile": _SQLiteMCPTool(get_employee_profile),
        "get_leave_balance": _SQLiteMCPTool(get_leave_balance),
        "list_it_tickets": _SQLiteMCPTool(list_it_tickets),
    }


# ---------------------------------------------------------------------------
# Scripted DemoLLM (runs inside the real LangGraph graph)
# ---------------------------------------------------------------------------

_NO_ANSWER = (
    "I don't have that information in the company HR/IT policies or your employee records. "
    "Please contact hr-helpdesk@goaified-demo.in (HR) or it-helpdesk@goaified-demo.in (IT)."
)
_EMP_RE = re.compile(r"\b(E\d{3})\b", re.IGNORECASE)
_GREETING_RE = re.compile(r"\b(hi|hello|hey|thanks|thank you|what can you do|help)\b", re.IGNORECASE)
_EXTRA_HR_SCOPE_RE = re.compile(
    r"\b(insurance|benefits?|bonus|salary|pf|provident fund|gratuity|notice period|resign|company policy|relocation)\b",
    re.IGNORECASE,
)


def _extract_last_user_text(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _recent_tool_messages(messages: list) -> list[ToolMessage]:
    out = []
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            out.append(m)
    return list(reversed(out))


class DemoLLM:
    """Deterministic stand-in for an LLM used only in demo mode."""

    def __init__(self):
        self.seen_prompts: list[str] = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        joined = "\n".join(
            m.content if isinstance(m.content, str) else str(m.content)
            for m in messages
        )
        self.seen_prompts.append(joined)

        # 1. Scope classifier call from agent.scope_check
        if len(messages) == 1 and "Reply with exactly one word:" in joined:
            msg_line = joined.split("Message:", 1)[-1]
            if (
                guardrails.keyword_scope_check(msg_line)
                or _GREETING_RE.search(msg_line)
                or _EXTRA_HR_SCOPE_RE.search(msg_line)
            ):
                return AIMessage(content="IN_SCOPE")
            return AIMessage(content="OUT_OF_SCOPE")

        user_text = _extract_last_user_text(messages)
        lower = user_text.lower()
        tool_msgs = _recent_tool_messages(messages)

        # 2. Second pass: format real tool outputs into a concise cited reply
        if tool_msgs:
            return AIMessage(content=self._format_tool_reply(tool_msgs, lower))

        # 3. Greetings
        if _GREETING_RE.search(user_text) and not guardrails.keyword_scope_check(user_text):
            return AIMessage(
                content=(
                    "Hello! In demo mode I can show scripted answers for leave balance, "
                    "IT tickets, employee profile, and HR/IT policy questions."
                )
            )

        # 4. Choose the matching real tool
        mentioned = _EMP_RE.findall(user_text)
        requested_emp = mentioned[0].upper() if mentioned else None

        if any(k in lower for k in ("ticket", "tickets")):
            args: dict = {"status": "Open" if "open" in lower else "all"}
            if requested_emp:
                args["employee_id"] = requested_emp
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_my_it_tickets", "args": args, "id": "demo_tickets", "type": "tool_call"}
                ],
            )

        if any(k in lower for k in ("phone", "manager", "my profile", "who is my", "designation", "department")):
            args = {"employee_id": requested_emp} if requested_emp else {}
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_my_profile", "args": args, "id": "demo_profile", "type": "tool_call"}
                ],
            )

        if (
            any(k in lower for k in ("have left", "leave balance", "remaining", "my leave", "days left"))
            or (requested_emp and "leave" in lower)
        ):
            args = {"leave_type": "all"}
            for lt in ("casual", "sick", "earned"):
                if lt in lower:
                    args["leave_type"] = lt
                    break
            if requested_emp:
                args["employee_id"] = requested_emp
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_my_leave_balance", "args": args, "id": "demo_leave", "type": "tool_call"}
                ],
            )

        # 5. Default to real policy search (BM25 fallback in demo mode)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_policies",
                    "args": {"query": user_text},
                    "id": "demo_rag",
                    "type": "tool_call",
                }
            ],
        )

    def _format_tool_reply(self, tool_msgs: list[ToolMessage], lower_question: str) -> str:
        tm = tool_msgs[-1]
        raw = tm.content if isinstance(tm.content, str) else str(tm.content)

        if tm.name == "search_policies":
            if "NO_RELEVANT_POLICY_FOUND" in raw:
                return _NO_ANSWER
            sources = re.findall(r"\[Source: ([^\]]+)\]", raw)
            first_block = raw.split("\n\n", 1)[0]
            lines = [
                ln.strip()
                for ln in first_block.splitlines()
                if ln.strip() and not ln.startswith("[Source:")
            ]
            # Highlight the most relevant policy line(s) for concise answers
            body = "\n".join(lines)
            source_line = f"Sources: {sources[0]}" if sources else ""
            if "sick" in lower_question and "sick leave" in body.lower():
                return (
                    "According to the Leave Policy, employees are entitled to **10 sick days per year** "
                    "(unused sick leave lapses on 31 December).\n\n"
                    f"{source_line}"
                )
            if "password" in lower_question and "reset" in body.lower():
                return (
                    "You can reset your password in two ways:\n\n"
                    "1. Use the self-service portal (`reset.goaified-demo.in`).\n"
                    "2. Raise an IT ticket with category **Access** (answered within 4 working hours).\n\n"
                    f"{source_line}"
                )
            return f"{body}\n\n{source_line}".strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw

        if "error" in data:
            return f"Sorry, I can only share your own records. {data['error']}"

        if tm.name == "get_my_leave_balance":
            parts = [
                f"**{b['remaining']}** {b['leave_type']} ({b['entitled']} entitled, {b['used']} used)"
                for b in data.get("balances", [])
            ]
            total = data.get("total_remaining", 0)
            return (
                f"Here is your leave balance for {data.get('year')}:\n\n"
                + "\n".join(f"- {p}" for p in parts)
                + f"\n\nTotal remaining: **{total}** days.\n\n"
                "Sources: HR database (get_my_leave_balance)"
            )

        if tm.name == "get_my_profile":
            manager = data.get("manager_name") or "None listed"
            phone = data.get("personal_phone") or "Not on file"
            return (
                f"Your manager is **{manager}**.\n"
                f"Your phone number on file is **{phone}**.\n"
                f"Role: {data.get('designation')} ({data.get('department')}).\n\n"
                "Sources: HR database (get_my_profile)"
            )

        if tm.name == "get_my_it_tickets":
            tickets = data.get("tickets", [])
            if not tickets:
                return (
                    "You have no matching IT tickets.\n\n"
                    "Sources: HR database (get_my_it_tickets)"
                )
            rows = [
                f"| {t['ticket_id']} | {t['category']} | {t['subject']} | {t['status']} | {t['created_on']} |"
                for t in tickets
            ]
            table = (
                "| Ticket ID | Category | Subject | Status | Created On |\n"
                "|---|---|---|---|---|\n" + "\n".join(rows)
            )
            return f"Here are your IT tickets:\n\n{table}\n\nSources: HR database (get_my_it_tickets)"

        return raw
