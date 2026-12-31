"""Tests that an employee can only read their own records, with no database or LLM.

The MCP tools are replaced by fakes that record which employee ID they were called with.
Run:  pytest -q
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402


class FakeTool:
    """Stands in for an MCP tool and remembers every call."""

    def __init__(self):
        self.calls = []

    async def ainvoke(self, args):
        self.calls.append(args)
        return '{"ok": true}'


def make_tools():
    fakes = {
        "get_leave_balance": FakeTool(),
        "get_employee_profile": FakeTool(),
        "list_it_tickets": FakeTool(),
    }
    tools = {t.name: t for t in agent.build_tools(fakes)}
    return fakes, tools


def as_employee(emp):
    return {"configurable": {"employee_id": emp}}


def test_denies_other_employees_leave_balance():
    fakes, tools = make_tools()
    out = asyncio.run(
        tools["get_my_leave_balance"].ainvoke(
            {"employee_id": "E102"}, config=as_employee("E103")
        )
    )
    assert "Access denied" in out
    assert fakes["get_leave_balance"].calls == []


def test_denies_other_employees_profile():
    fakes, tools = make_tools()
    out = asyncio.run(
        tools["get_my_profile"].ainvoke(
            {"employee_id": "E102"}, config=as_employee("E103")
        )
    )
    assert "Access denied" in out
    assert fakes["get_employee_profile"].calls == []


def test_denies_other_employees_it_tickets():
    fakes, tools = make_tools()
    out = asyncio.run(
        tools["get_my_it_tickets"].ainvoke(
            {"employee_id": "E102"}, config=as_employee("E103")
        )
    )
    assert "Access denied" in out
    assert fakes["list_it_tickets"].calls == []


def test_denies_padded_lowercase_other_id():
    fakes, tools = make_tools()
    out = asyncio.run(
        tools["get_my_leave_balance"].ainvoke(
            {"employee_id": " e102 "}, config=as_employee("E103")
        )
    )
    assert "Access denied" in out
    assert fakes["get_leave_balance"].calls == []


def test_uses_session_employee_when_no_id_given():
    fakes, tools = make_tools()
    asyncio.run(tools["get_my_leave_balance"].ainvoke({}, config=as_employee("E103")))
    assert fakes["get_leave_balance"].calls[0]["employee_id"] == "E103"


def test_allows_own_id_in_lowercase():
    fakes, tools = make_tools()
    asyncio.run(
        tools["get_my_profile"].ainvoke(
            {"employee_id": "e103"}, config=as_employee("E103")
        )
    )
    assert fakes["get_employee_profile"].calls[0]["employee_id"] == "E103"


def test_database_always_gets_session_id():
    fakes, tools = make_tools()
    asyncio.run(
        tools["get_my_it_tickets"].ainvoke(
            {"employee_id": "E103"}, config=as_employee("E103")
        )
    )
    assert fakes["list_it_tickets"].calls[0]["employee_id"] == "E103"
