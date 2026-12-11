from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from sema.application.contracts import ACTIVE, RunStatus
from sema.application.ports import QueueFull, RunConflict
from sema.application.protocol import RESEARCH_PROTOCOL_VERSION

from .models import Event, Run


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def run_document(row: Run) -> dict:
    return {
        "schema_version": 1,
        "id": row.id,
        "status": row.status,
        "input": row.request,
        "limits": row.limits,
        "research": row.research,
        "reason": row.reason,
        "created_at": row.created_at,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
        "last_event_sequence": row.last_event_sequence,
    }


class SQLiteRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @contextmanager
    def _write(self) -> Iterator[Session]:
        with Session(self.engine) as session, session.begin():
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield session

    def _event(self, session: Session, row: Run, kind: str, payload: dict) -> None:
        row.last_event_sequence += 1
        session.add(
            Event(
                run_id=row.id,
                sequence=row.last_event_sequence,
                time=timestamp(),
                kind=kind,
                payload=payload,
            )
        )

    def create(
        self,
        request: dict,
        limits: dict,
        max_pending: int,
        checkpoint: dict | None = None,
    ) -> dict:
        with self._write() as session:
            count = session.scalar(
                select(func.count()).select_from(Run).where(Run.status == "pending")
            )
            if count >= max_pending:
                raise QueueFull("pending run queue is full")
            row = Run(
                id=str(uuid4()),
                request=request,
                limits=limits,
                status="pending",
                created_at=timestamp(),
                research=checkpoint or {},
                last_event_sequence=0,
            )
            session.add(row)
            session.flush()
            self._event(session, row, "run_created", {"status": "pending"})
            return run_document(row)

    def get(self, run_id: str) -> dict | None:
        with Session(self.engine) as session:
            row = session.get(Run, run_id)
            return run_document(row) if row is not None else None

    def pending(self, limit: int) -> list[str]:
        with Session(self.engine) as session:
            return list(
                session.scalars(
                    select(Run.id)
                    .where(Run.status == "pending")
                    .order_by(Run.created_at, Run.id)
                    .limit(limit)
                )
            )

    def claim(self, run_id: str, provenance: dict | None = None) -> dict | None:
        with self._write() as session:
            row = session.get(Run, run_id)
            if row is None or row.status != "pending":
                return None
            row.status = "running"
            row.started_at = timestamp()
            self._event(
                session,
                row,
                "run_started",
                {
                    "status": "running",
                    "research_protocol_version": RESEARCH_PROTOCOL_VERSION,
                    **({"source": provenance} if provenance else {}),
                },
            )
            return run_document(row)

    def append(self, run_id: str, kind: str, payload: dict, research: dict) -> None:
        with self._write() as session:
            row = session.get(Run, run_id)
            if row is not None and row.status == "running":
                row.research = research
                self._event(session, row, kind, payload)

    def _terminate(
        self, session: Session, row: Run, status: RunStatus, reason: str
    ) -> None:
        row.status, row.reason, row.finished_at = status, reason, timestamp()
        state = row.research
        if "hypotheses" in state:
            row.research = {
                **state,
                "hypotheses": [
                    {**item, "status": status, "branch_status": status}
                    if item["status"] == "running"
                    else item
                    for item in state["hypotheses"]
                ],
            }
        self._event(session, row, "run_finished", {"status": status, "reason": reason})

    def finish(self, run_id: str, status: RunStatus, reason: str) -> dict | None:
        if status in ACTIVE:
            raise ValueError("finish requires a terminal status")
        with self._write() as session:
            row = session.get(Run, run_id)
            if row is None or row.status != "running":
                return None
            self._terminate(session, row, status, reason)
            return run_document(row)

    def cancel(self, run_id: str) -> dict | None:
        with self._write() as session:
            row = session.get(Run, run_id)
            if row is None:
                return None
            if row.status in ACTIVE:
                self._terminate(session, row, "cancelled", "cancelled_by_user")
            elif row.status != "cancelled":
                raise RunConflict("the run is already terminal")
            return run_document(row)

    def recover(self) -> list[dict]:
        with self._write() as session:
            interrupted = list(
                session.scalars(select(Run).where(Run.status == "running"))
            )
            for row in interrupted:
                self._terminate(
                    session, row, "interrupted", "previous_scheduler_stopped"
                )
            return [
                run_document(row)
                for row in session.scalars(
                    select(Run).where(Run.finished_at.is_not(None))
                )
            ]

    def purge_finished(self, run_id: str) -> None:
        with self._write() as session:
            row = session.get(Run, run_id)
            if row is not None and row.finished_at is not None:
                session.execute(delete(Event).where(Event.run_id == run_id))
                session.delete(row)

    def events(self, run_id: str, after: int, limit: int | None) -> list[dict]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(Event)
                .where(Event.run_id == run_id, Event.sequence > after)
                .order_by(Event.sequence)
                .limit(limit)
            )
            return [
                {
                    "schema_version": 1,
                    "run_id": row.run_id,
                    "sequence": row.sequence,
                    "time": row.time,
                    "kind": row.kind,
                    "payload": row.payload,
                }
                for row in rows
            ]

    def healthy(self) -> bool:
        try:
            with self.engine.connect() as connection:
                return connection.exec_driver_sql("PRAGMA user_version").scalar() == 1
        except SQLAlchemyError:
            return False
