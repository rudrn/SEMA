import sqlite3
from pathlib import Path

from sqlalchemy import URL, create_engine, event, make_url
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from sema.config import Settings

from .models import Base

SCHEMA_VERSION = 1


def open_database(settings: Settings) -> Engine:
    if settings.database_url:
        url = make_url(settings.database_url)
    else:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        url = URL.create("sqlite", database=str(settings.data_dir / "sema.db"))
    if url.get_backend_name() != "sqlite":
        raise ValueError("DATABASE_URL must use SQLite")

    options = (
        {"poolclass": StaticPool} if url.database in {None, "", ":memory:"} else {}
    )
    engine = create_engine(
        url, connect_args={"check_same_thread": False, "timeout": 1}, **options
    )

    @event.listens_for(engine, "connect")
    def configure_connection(connection, _) -> None:
        cursor = connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    try:
        with engine.begin() as connection:
            # New research databases should release pages after successful export.
            # Existing databases retain their layout without a blocking VACUUM.
            if connection.exec_driver_sql("PRAGMA page_count").scalar_one() == 0:
                connection.exec_driver_sql("PRAGMA auto_vacuum=FULL")
            connection.exec_driver_sql("PRAGMA journal_mode=WAL")
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
            if version == 0:
                Base.metadata.create_all(connection)
                connection.exec_driver_sql(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise ValueError(f"unsupported SQLite schema version {version}")
    except BaseException:
        engine.dispose()
        raise
    return engine


def acquire_scheduler(engine: Engine) -> sqlite3.Connection | None:
    """An exclusive sidecar lock is released by SQLite if the scheduler process dies."""
    database = engine.url.database
    if database in {None, "", ":memory:"}:
        return None
    filename = Path(database).resolve()
    lock = sqlite3.connect(
        str(filename) + ".scheduler", timeout=0, check_same_thread=False
    )
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError as error:
        lock.close()
        if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
            raise ValueError("a scheduler already owns this database") from None
        raise
    return lock
