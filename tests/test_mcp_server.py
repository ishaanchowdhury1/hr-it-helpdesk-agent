"""Integration check: start the MCP server, list its tools and call each one.

Requires Postgres (DATABASE_URL) and langchain-mcp-adapters; skipped under plain pytest.
Run directly:  python tests/test_mcp_server.py
"""

import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parent.parent / "mcp_server.py"


async def run_mcp_checks():
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "hr_db": {
                "command": sys.executable,
                "args": [str(SERVER)],
                "transport": "stdio",
            }
        }
    )
    tools = {t.name: t for t in await client.get_tools()}
    print("Tools found:", ", ".join(tools))

    checks = [
        ("get_leave_balance", {"employee_id": "E102"}),
        ("get_leave_balance", {"employee_id": "E102", "leave_type": "sick"}),
        ("get_employee_profile", {"employee_id": "E104"}),
        ("list_it_tickets", {"employee_id": "E102"}),
        ("get_leave_balance", {"employee_id": "E102'; DROP TABLE employees;--"}),
        ("get_employee_profile", {"employee_id": "E999"}),
    ]
    results = {}
    for name, args in checks:
        result = await tools[name].ainvoke(args)
        if isinstance(result, list):
            result = "".join(p.get("text", "") for p in result if isinstance(p, dict))
        results[(name, str(args))] = result
        print(f"\n> {name}({args})\n{result}")
    return tools, results


@pytest.mark.skipif(
    not os.getenv("DATABASE_URL")
    or importlib.util.find_spec("langchain_mcp_adapters") is None,
    reason="Requires DATABASE_URL and langchain-mcp-adapters",
)
def test_mcp_server_live_postgres():
    tools, results = asyncio.run(run_mcp_checks())
    assert {"get_employee_profile", "get_leave_balance", "list_it_tickets"}.issubset(tools)
    sql_injection_result = results[
        ("get_leave_balance", "{'employee_id': \"E102'; DROP TABLE employees;--\"}")
    ]
    assert "Invalid employee ID" in sql_injection_result


if __name__ == "__main__":
    asyncio.run(run_mcp_checks())
