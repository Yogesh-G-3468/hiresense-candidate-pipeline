"""Database session management and idempotent PostgreSQL/SQLite initialization."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from hiresense.storage.models import Base


class DatabaseManager:
    """Manages SQLAlchemy engine, sessions, and backend-specific search indexes."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self.is_postgres = database_url.startswith(("postgresql", "postgres"))
        self.is_sqlite = database_url.startswith("sqlite")

        if self.is_sqlite and database_url != "sqlite:///:memory:":
            raw_path = database_url.replace("sqlite:///", "", 1)
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)

        connect_args = {"check_same_thread": False, "timeout": 30} if self.is_sqlite else {}
        self.engine: Engine = create_engine(
            database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )

        if self.is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn, _conn_record) -> None:  # type: ignore[no-untyped-def]
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA foreign_keys=ON;")
                cur.execute("PRAGMA synchronous=NORMAL;")
                cur.close()

        self._session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            class_=Session,
        )

    def init_schema(self) -> None:
        """Create all relational tables and backend-specific full-text/vector indexes."""
        if self.is_postgres:
            with self.engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(self.engine)
        if self.is_postgres:
            self._init_pg_search_objects()
        elif self.is_sqlite:
            self._init_sqlite_fts()

    def _init_pg_search_objects(self) -> None:
        dim = int(self.embedding_dim)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS candidate_search_pg (
                        person_id VARCHAR(64) PRIMARY KEY REFERENCES person_entities(person_id) ON DELETE CASCADE,
                        search_text TEXT NOT NULL,
                        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
                        embedding vector({dim}) NOT NULL,
                        updated_at TIMESTAMPTZ DEFAULT NOW()
                    )
                    """
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_candidate_search_pg_tsv "
                    "ON candidate_search_pg USING gin (tsv)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_candidate_search_pg_hnsw "
                    "ON candidate_search_pg USING hnsw (embedding vector_cosine_ops) "
                    "WITH (m = 16, ef_construction = 64)"
                )
            )

    def _init_sqlite_fts(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS candidate_fts
                    USING fts5(person_id UNINDEXED, search_text, tokenize='porter unicode61')
                    """
                )
            )

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def dispose(self) -> None:
        self.engine.dispose()
