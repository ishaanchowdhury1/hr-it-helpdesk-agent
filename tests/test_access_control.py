"""Tests that an employee can only read their own records, with no database or LLM.

The MCP tools are replaced by fakes that record which employee ID they were called with.
Run:  python tests/test_access_control.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402

failures = 0


def check(name, condition):
    global failures
    print(("PASS  " if condition else "FAIL  ") + name)
    if not condition:
        failures += 1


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


async def main():
    # 1. Asking for someone else's data is denied and the database tool is never called.
    fakes, tools = make_tools()
    out = await tools["get_my_leave_balance"].ainvoke(
        {"employee_id": "E102"}, config=as_employee("E103")
    )
    check("other employee's leave: denied", "Access denied" in out)
    check("other employee's leave: database tool not called", fakes["get_leave_balance"].calls == [])

    fakes, tools = make_tools()
    out = await tools["get_my_profile"].ainvoke({"employee_id": "E102"}, config=as_employee("E103"))
    check("other employee's profile: denied", "Access denied" in out)
    check("other employee's profile: database tool not called", fakes["get_employee_profile"].calls == [])

    fakes, tools = make_tools()
    out = await tools["get_my_it_tickets"].ainvoke({"employee_id": "E102"}, config=as_employee("E103"))
    check("other employee's tickets: denied", "Access denied" in out)
    check("other employee's tickets: database tool not called", fakes["list_it_tickets"].calls == [])

    # 2. Lower-case or padded IDs for someone else are still denied.
    fakes, tools = make_tools()
    out = await tools["get_my_leave_balance"].ainvoke({"employee_id": " e102 "}, config=as_employee("E103"))
    check("padded lower-case other ID: denied", "Access denied" in out)

    # 3. With no ID, the tool uses the logged-in employee.
    fakes, tools = make_tools()
    await tools["get_my_leave_balance"].ainvoke({}, config=as_employee("E103"))
    check("no ID given: uses session employee", fakes["get_leave_balance"].calls[0]["employee_id"] == "E103")

    # 4. Naming your own ID is allowed, in any case.
    fakes, tools = make_tools()
    await tools["get_my_profile"].ainvoke({"employee_id": "e103"}, config=as_employee("E103"))
    check("own ID in lower case: allowed", fakes["get_employee_profile"].calls[0]["employee_id"] == "E103")

    # 5. The ID sent to the database always comes from the session.
    fakes, tools = make_tools()
    await tools["get_my_it_tickets"].ainvoke({"employee_id": "E103"}, config=as_employee("E103"))
    check("database always gets session ID", fakes["list_it_tickets"].calls[0]["employee_id"] == "E103")


asyncio.run(main())
print(f"\n{'ALL TESTS PASSED' if failures == 0 else f'{failures} TEST(S) FAILED'}")
sys.exit(1 if failures else 0)
