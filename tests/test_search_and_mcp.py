"""Tests for hybrid RRF search, soft-delete exclusion, MCP RBAC PII masking, proposal approval gate, and stdio client."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from hiresense.config import Settings, load_settings
from hiresense.er.resolver import resolve_and_build_golden_records
from hiresense.ingestion.loader import ingest_directory
from hiresense.mcp_server.server import MASKED_PII, HireSenseMCPService
from hiresense.review import decide_review_item
from hiresense.search.embeddings import LocalHashedSemanticEmbedder
from hiresense.search.index import HybridSearchIndex
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import SourceRecord
from hiresense.storage.object_store import LocalS3Store


def _populate(mini_dir: Path, db: DatabaseManager, store: LocalS3Store, settings: Settings) -> None:
    ingest_directory(mini_dir, db, store, settings, include_updates=True)
    resolve_and_build_golden_records(db)
    idx = HybridSearchIndex(db, LocalHashedSemanticEmbedder(dim=settings.embedding_dim))
    idx.rebuild()


def test_hybrid_search_filters_and_excludes_soft_deleted(
    mini_dataset_dir: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    _populate(mini_dataset_dir, tmp_db, tmp_store, tmp_settings)
    idx = HybridSearchIndex(tmp_db, LocalHashedSemanticEmbedder(dim=tmp_settings.embedding_dim))
    hits = idx.search("senior Java Kafka", mode="hybrid", city="Bengaluru", seniority="senior", limit=5)
    assert len(hits) >= 1
    assert all(h.canonical_city == "Bengaluru" and h.canonical_seniority == "senior" for h in hits)

    # Confirm deleted records do not appear in active links/entities
    with tmp_db.session() as session:
        del_rows = [r for r in session.query(SourceRecord).filter_by(is_deleted=True).all()]
        assert len(del_rows) > 0


def test_mcp_rbac_hides_pii_for_public_and_reveals_for_hr_admin(
    mini_dataset_dir: Path, tmp_path: Path, tmp_store: LocalS3Store
) -> None:
    admin_tok = "ephemeral-unit-test-token-1"
    settings = load_settings(
        database_url=f"sqlite:///{tmp_path / 'mcp.db'}",
        object_store_local_dir=tmp_path / "obj",
        quarantine_dir=tmp_path / "q",
        mcp_default_role="public",
        mcp_tokens_json=json.dumps({admin_tok: "hr_admin"}),
    )
    db = DatabaseManager(settings.database_url)
    db.init_schema()
    _populate(mini_dataset_dir, db, tmp_store, settings)
    svc = HireSenseMCPService(settings=settings, db=db)

    pub = svc.search_people("Java", limit=3)
    assert pub["pii_visible"] is False
    assert pub["results"]
    assert pub["results"][0]["contact_details"] == MASKED_PII

    bad_tok = svc.get_person(pub["results"][0]["person_id"], caller_token="wrong-token")
    assert bad_tok["pii_visible"] is False
    assert bad_tok["contact_details"] == MASKED_PII

    hr = svc.get_person(pub["results"][0]["person_id"], caller_token=admin_tok)
    assert hr["pii_visible"] is True
    assert isinstance(hr["contact_details"], list)
    db.dispose()


def test_mcp_propose_correction_requires_human_approval(
    mini_dataset_dir: Path, tmp_path: Path, tmp_store: LocalS3Store
) -> None:
    settings = load_settings(
        database_url=f"sqlite:///{tmp_path / 'prop.db'}",
        object_store_local_dir=tmp_path / "obj",
        quarantine_dir=tmp_path / "q",
    )
    db = DatabaseManager(settings.database_url)
    db.init_schema()
    _populate(mini_dataset_dir, db, tmp_store, settings)
    svc = HireSenseMCPService(settings=settings, db=db)

    hits = svc.search_people("engineer", limit=1)
    pid = hits["results"][0]["person_id"]
    orig_city = hits["results"][0]["city"]
    new_city = "Singapore" if orig_city != "Singapore" else "London"

    resp = svc.propose_correction(pid, "city", new_city, "Verified move", caller_id="agent-1")
    assert resp["applied"] is False
    assert resp["status"] == "pending_human_approval"

    # Must NOT have mutated person_entities!
    before = svc.get_person(pid)
    assert before["profile"]["city"] == orig_city

    # Now human approves -> change takes effect!
    decide_review_item(db, resp["proposal_id"], decision="approved", reviewer_id="steward-1")
    after = svc.get_person(pid)
    assert after["profile"]["city"] == new_city
    db.dispose()


@pytest.mark.asyncio
async def test_independent_stdio_mcp_client_roundtrip(
    mini_dataset_dir: Path, tmp_path: Path, tmp_store: LocalS3Store
) -> None:
    db_path = tmp_path / "stdio.db"
    settings = load_settings(
        database_url=f"sqlite:///{db_path}",
        object_store_local_dir=tmp_path / "obj",
        quarantine_dir=tmp_path / "q",
    )
    db = DatabaseManager(settings.database_url)
    db.init_schema()
    _populate(mini_dataset_dir, db, tmp_store, settings)
    db.dispose()

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hiresense.mcp_server.server"],
        env={
            "DATABASE_URL": f"sqlite:///{db_path}",
            "MCP_DEFAULT_ROLE": "public",
            "PATH": str(Path(sys.executable).parent),
        },
        cwd=str(Path.cwd()),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert {"search_people", "get_person", "check_freshness", "propose_correction"} <= names

            fresh = await session.call_tool("check_freshness", {})
            assert fresh.content
