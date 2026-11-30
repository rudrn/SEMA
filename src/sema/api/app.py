import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.types import ASGIApp, Receive, Scope, Send

from sema.application.contracts import ResearchRequest
from sema.application.ports import QueueFull, RunConflict
from sema.application.process import MathExecutor
from sema.application.run_manager import RunManager
from sema.bootstrap import running_manager
from sema.config import Settings
from sema.llm.base import Provider

MAX_REQUEST_BYTES = 64 * 1024
EventID = Annotated[int, Header(alias="Last-Event-ID", ge=0, le=2**63 - 1)]


class LimitSubmissionBody:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") != "/v1/runs"
        ):
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                await JSONResponse({"detail": "research request is too large"}, 413)(
                    scope, receive, send
                )
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break
        sent = False

        async def replay() -> dict:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def _manager(request: Request) -> RunManager:
    return request.app.state.manager


async def _require(manager: RunManager, run_id: UUID) -> dict:
    row = await manager.get(str(run_id))
    if row is None:
        raise HTTPException(404, "run not found")
    return row


def create_app(
    settings: Settings | None = None,
    *,
    provider: Provider | None = None,
    math: MathExecutor | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configuration = settings if settings is not None else Settings()
        async with running_manager(
            configuration, provider=provider, math=math
        ) as manager:
            application.state.manager = manager
            yield

    application = FastAPI(title="SEMA", version="1", lifespan=lifespan)
    application.add_middleware(LimitSubmissionBody)

    @application.get("/health")
    async def health(request: Request) -> JSONResponse:
        manager = _manager(request)
        ready = await manager.healthy()
        return JSONResponse(
            {"status": "ok" if ready else "unavailable"}, 200 if ready else 503
        )

    @application.post("/v1/runs", status_code=202)
    async def submit(body: ResearchRequest, request: Request) -> dict:
        try:
            row = await _manager(request).submit(body)
        except QueueFull as error:
            raise HTTPException(429, str(error)) from error
        return {"schema_version": 1, "run_id": row["id"], "status": row["status"]}

    @application.post("/v1/runs/{run_id}/resume", status_code=202)
    async def resume_run(run_id: UUID, request: Request) -> dict:
        try:
            row = await _manager(request).resume(str(run_id))
        except QueueFull as error:
            raise HTTPException(429, str(error)) from error
        except RunConflict as error:
            raise HTTPException(409, str(error)) from error
        if row is None:
            raise HTTPException(404, "run not found")
        return {"schema_version": 1, "run_id": row["id"], "status": row["status"]}

    @application.get("/v1/runs/{run_id}")
    async def run_status(run_id: UUID, request: Request) -> dict:
        row = await _require(_manager(request), run_id)
        result = {
            key: value
            for key, value in row.items()
            if key not in {"input", "research", "events", "protocol", "source"}
        }
        research = row["research"]
        return {
            **result,
            "hypotheses": len(research.get("hypotheses", [])),
            "verified_solutions": len(research.get("solutions", [])),
            "usage": research.get("usage", {}),
        }

    @application.get("/v1/runs/{run_id}/solutions")
    async def solutions(run_id: UUID, request: Request) -> dict:
        row = await _require(_manager(request), run_id)
        return {
            "schema_version": 1,
            "run_id": row["id"],
            "solutions": row["research"].get("solutions", []),
        }

    @application.get("/v1/runs/{run_id}/report")
    async def report(
        run_id: UUID,
        request: Request,
        format: Literal["markdown", "json", "typst", "pdf"] = "markdown",
    ) -> Response:
        manager = _manager(request)
        row = await _require(manager, run_id)
        if row["finished_at"] is None:
            raise HTTPException(409, "report is available after the run finishes")
        if format == "json":
            return JSONResponse(await manager.report_document(row))
        extension, media_type = {
            "markdown": ("md", "text/markdown"),
            "typst": ("typ", "text/plain"),
            "pdf": ("pdf", "application/pdf"),
        }[format]
        path = await manager.published_report(row, extension)
        if path is None:
            raise HTTPException(503, f"{format.upper()} export is unavailable")
        return FileResponse(path, media_type=media_type, filename=path.name)

    @application.post("/v1/runs/{run_id}/cancel")
    async def cancel(run_id: UUID, request: Request) -> dict:
        try:
            row = await _manager(request).cancel(str(run_id))
        except RunConflict as error:
            raise HTTPException(409, str(error)) from error
        if row is None:
            raise HTTPException(404, "run not found")
        return {"schema_version": 1, "run_id": row["id"], "status": row["status"]}

    @application.get("/v1/runs/{run_id}/events")
    async def events(
        run_id: UUID,
        request: Request,
        last_event_id: EventID = 0,
    ) -> StreamingResponse:
        manager = _manager(request)
        await _require(manager, run_id)
        identity = str(run_id)

        async def stream() -> AsyncIterator[str]:
            cursor = last_event_id
            loop = asyncio.get_running_loop()
            heartbeat = loop.time() + 10
            while not await request.is_disconnected():
                items = await manager.events(identity, cursor, 100)
                for item in items:
                    cursor = item["sequence"]
                    data = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                    yield f"id: {cursor}\nevent: {item['kind']}\ndata: {data}\n\n"
                row = await manager.get(identity)
                if row is None or (
                    row["finished_at"] and cursor >= row["last_event_sequence"]
                ):
                    return
                if not items:
                    if loop.time() >= heartbeat:
                        yield ": heartbeat\n\n"
                        heartbeat = loop.time() + 10
                    await asyncio.sleep(0.1)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return application


app = create_app()
