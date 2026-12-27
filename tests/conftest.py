"""Shared pytest fixtures creating isolated temp SQLite DBs, object stores, and mini datasets."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from hiresense.config import Settings, load_settings
from hiresense.data_gen.generator import generate_dataset
from hiresense.storage.db import DatabaseManager
from hiresense.storage.object_store import LocalS3Store


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    return load_settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        object_store_backend="local",
        object_store_local_dir=tmp_path / "objstore",
        quarantine_dir=tmp_path / "quarantine",
        output_dir=tmp_path / "outputs",
        llm_mode="offline",
        checkpoint_every_n=50,
    )


@pytest.fixture()
def tmp_db(tmp_settings: Settings) -> DatabaseManager:
    db = DatabaseManager(tmp_settings.database_url, embedding_dim=tmp_settings.embedding_dim)
    db.init_schema()
    yield db
    db.dispose()


@pytest.fixture()
def tmp_store(tmp_settings: Settings) -> LocalS3Store:
    return LocalS3Store(tmp_settings.object_store_local_dir, bucket=tmp_settings.s3_bucket)


@pytest.fixture()
def mini_dataset_dir(tmp_path: Path) -> Path:
    d = tmp_path / "mini_raw"
    generate_dataset(
        d,
        seed=7,
        n_people=220,
        target_provider_c=30,
        base_reference_date=dt.date(2026, 12, 26),
    )
    return d
