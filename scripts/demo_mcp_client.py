"""Independent stdio MCP client demonstrating search, provenance, freshness, RBAC PII masking, and approval-gated corrections."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _parse_tool_result(result: Any) -> dict[str, Any]:
    if getattr(result, "structuredContent", None):
        if isinstance(result.structuredContent, dict):
            return result.structuredContent
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    return {}


async def run_demo() -> None:
    # Ephemeral runtime token demonstrating RBAC without committing any hardcoded credential!
    demo_hr_token = secrets.token_urlsafe(18)
    env = dict(os.environ)
    env["MCP_DEFAULT_ROLE"] = "public"
    env["MCP_TOKENS_JSON"] = json.dumps({demo_hr_token: "hr_admin"})
    env["DATABASE_URL"] = env.get("DATABASE_URL", "sqlite:///data/state/hiresense.db")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hiresense.mcp_server.server"],
        env=env,
        cwd=str(Path.cwd()),
    )

    print("=== Independent MCP Client Demo (stdio subprocess) ===")
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Available MCP tools:", [t.name for t in tools.tools])

            # 1) Example assignment request as UNPRIVILEGED public caller
            print("\n1) Public caller: 'Find senior Java engineers in Bengaluru and show where each fact came from.'")
            res_pub = await session.call_tool(
                "search_people",
                {
                    "query": "senior Java engineers in Bengaluru",
                    "city": "Bengaluru",
                    "seniority": "senior",
                    "skills": ["Java"],
                    "limit": 3,
                },
            )
            pub_data = _parse_tool_result(res_pub)
            print(f"   caller_role={pub_data['caller_role']}, pii_visible={pub_data['pii_visible']}, count={pub_data['count']}")
            if pub_data["results"]:
                first = pub_data["results"][0]
                print(f"   Top hit: {first['person_id']} | {first['name']} | {first['title']} @ {first['company']} ({first['city']})")
                print(f"   contact_details: {first['contact_details']}")
                print(f"   company source: {first['sources'].get('company')}")

                pid = first["person_id"]
                # 2) Same person fetched as PRIVILEGED hr_admin caller
                print("\n2) Privileged hr_admin caller: get_person with contact permission")
                res_hr = await session.call_tool(
                    "get_person",
                    {"person_id": pid, "caller_token": demo_hr_token},
                )
                hr_data = _parse_tool_result(res_hr)
                print(f"   caller_role={hr_data['caller_role']}, pii_visible={hr_data['pii_visible']}")
                print(f"   contact_details: {hr_data['contact_details']}")

                # 3) Propose a correction -> verify profile does NOT change yet!
                print("\n3) Proposing correction (human approval required)")
                res_prop = await session.call_tool(
                    "propose_correction",
                    {
                        "person_id": pid,
                        "field_name": "city",
                        "proposed_value": "Mumbai",
                        "evidence_quote": "Demo relocation note: relocating next quarter",
                        "caller_id": "independent-demo-agent",
                    },
                )
                prop_data = _parse_tool_result(res_prop)
                print("   proposal result:", prop_data)

                res_after = await session.call_tool("get_person", {"person_id": pid})
                after_data = _parse_tool_result(res_after)
                print(f"   city after proposal (must remain unchanged): {after_data['profile']['city']}")
                print(f"   pending proposals count: {len(after_data['pending_correction_proposals'])}")

            # 4) Freshness check
            print("\n4) Checking provider freshness")
            res_fresh = await session.call_tool("check_freshness", {})
            print(json.dumps(_parse_tool_result(res_fresh), indent=2))


if __name__ == "__main__":
    asyncio.run(run_demo())
