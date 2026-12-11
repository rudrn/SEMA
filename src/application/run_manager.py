import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Literal

from sema.agent.families import collect_families
from sema.config import Limits, Settings
from sema.llm.base import Provider
from sema.llm.deepseek import DeepSeek
from sema.mathematics.simplest_equations import equivalent_family
from sema.reporting.files import (
    archive_path,
    read_published_report,
    save_reports,
)
from sema.reporting.pdf import PDFExportError
from sema.reporting.provenance import source_provenance

from .contracts import ResearchRequest
from .ports import RunConflict, RunRepository
from .process import MathExecutor, MathProcess
from .protocol import report_protocol
from .research import conduct

logger = logging.getLogger(__name__)


class RunManager:
    def __init__(
        self,
        repository: RunRepository,
        settings: Settings,
        *,
        provider: Provider | None = None,
        math: MathExecutor | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.math = math if math is not None else MathProcess()
        key = (
            settings.deepseek_api_key.get_secret_value()
            if settings.deepseek_api_key
            else ""
        )
        if provider is None and key.strip():
            provider = DeepSeek(
                key, settings.deepseek_base_url, settings.deepseek_model
            )
        self.provider = provider
        self._database = asyncio.Lock()
        self._reports = asyncio.Lock()
        self._lifecycle = asyncio.Lock()
        self._wake = asyncio.Event()
        self._active: dict[str, asyncio.Task] = {}
        self._scheduler: asyncio.Task | None = None
        self._closing = False
        self._source: dict | None = None

    async def db[T](self, operation: Callable[..., T], *args: object) -> T:
        async with self._database:
            task = asyncio.create_task(asyncio.to_thread(operation, *args))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # Finish the transaction before releasing the database lock.
                await asyncio.gather(task, return_exceptions=True)
                raise

    async def start(self) -> None:
        if self._scheduler is not None:
            raise RuntimeError("run manager already started")
        self._source = await asyncio.to_thread(source_provenance)
        for row in await self.db(self.repository.recover):
            await self._save_report(row)
        self._closing = False
        self._scheduler = asyncio.create_task(self._schedule())
        self._wake.set()

    async def close(self) -> None:
        if self._scheduler is None:
            return
        self._closing = True
        self._wake.set()
        await self._scheduler
        self._scheduler = None
        interrupted = []
        async with self._lifecycle:
            active = list(self._active.items())
            for run_id, task in active:
                row = await self.db(
                    self.repository.finish, run_id, "interrupted", "scheduler_shutdown"
                )
                if row is not None:
                    self._stop(task)
                    interrupted.append(row)
        await asyncio.gather(*(task for _, task in active), return_exceptions=True)
        for row in interrupted:
            await self._save_report(row)

    async def submit(
        self, request: ResearchRequest, *, checkpoint: dict | None = None
    ) -> dict:
        limits = self.settings.limits(
            request.search_budget,
            exhaustive=request.mode == "agent" and not request.expand_auxiliary_search,
        )
        payload = request.model_dump(mode="json")
        payload["auxiliary_parameters"] = request.auxiliary_parameters.model_dump(
            mode="json", exclude_unset=True
        )
        if request.equation.kind == "pde" and request.equation.traveling_wave is None:
            payload["equation"].pop("traveling_wave", None)
        try:
            return await self.db(
                self.repository.create,
                payload,
                asdict(limits),
                self.settings.max_pending_runs,
                checkpoint,
            )
        finally:
            self._wake.set()

    async def resume(self, run_id: str) -> dict | None:
        source = await self.get(run_id)
        if source is None:
            return None
        if source["status"] not in {"budget_exhausted", "interrupted", "cancelled"}:
            raise RunConflict(
                "only interrupted, cancelled or budget-exhausted runs can be resumed"
            )
        request = ResearchRequest.model_validate(source["input"])
        checkpoint = {**source["research"], "resumed_from": run_id}
        return await self.submit(request, checkpoint=checkpoint)

    async def cancel(self, run_id: str) -> dict | None:
        task = asyncio.create_task(self._cancel(run_id))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def _cancel(self, run_id: str) -> dict | None:
        async with self._lifecycle:
            row = await self.db(self.repository.cancel, run_id)
            if row is None:
                row = await self.get(run_id)
                if row is not None and row["status"] != "cancelled":
                    raise RunConflict("the run is already terminal")
                return row
            task = self._active.get(run_id)
            if row is not None and task is not None:
                self._stop(task)
        if row is not None and task is not None:
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
        if row is not None:
            await self._save_report(row)
        return row

    @staticmethod
    def _stop(task: asyncio.Task) -> None:
        if task.cancelling() == 0:
            task.cancel()

    async def healthy(self) -> bool:
        return (
            self._scheduler is not None
            and not self._scheduler.done()
            and await self.db(self.repository.healthy)
        )

    async def wait(self, run_id: str) -> dict:
        while True:
            row = await self.get(run_id)
            if row is None:
                raise KeyError(run_id)
            if row["finished_at"] is not None:
                task = self._active.get(run_id)
                if task is not None:
                    await asyncio.gather(asyncio.shield(task), return_exceptions=True)
                elif "events" not in row:
                    await self._save_report(row)
                return row
            await asyncio.sleep(0.05)

    def _finished(self, run_id: str, task: asyncio.Task) -> None:
        self._active.pop(run_id, None)
        self._wake.set()
        if not task.cancelled():
            task.exception()

    async def _schedule(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            if self._closing:
                return
            available = self.settings.max_concurrent_runs - len(self._active)
            if available > 0:
                for identity in await self.db(self.repository.pending, available):
                    async with self._lifecycle:
                        row = await self.db(
                            self.repository.claim, identity, self._source
                        )
                        if row is not None:
                            task = asyncio.create_task(self._run(row))
                            self._active[identity] = task
                            task.add_done_callback(
                                lambda finished, run_id=identity: self._finished(
                                    run_id, finished
                                )
                            )

    async def _run(self, row: dict) -> None:
        run_id = row["id"]
        try:
            request = ResearchRequest.model_validate(row["input"])
            limits = Limits(**row["limits"])

            async def emit(kind: str, payload: dict, state: dict) -> None:
                await self.db(self.repository.append, run_id, kind, payload, state)

            async def draft_report(status: str, reason: str) -> dict:
                current = await self.db(self.repository.get, run_id)
                assert current is not None
                return await self._document_from_db(
                    {**current, "status": status, "reason": reason}
                )

            status, reason = await conduct(
                request,
                limits,
                emit,
                self.math,
                self.provider,
                checkpoint=row["research"] or None,
                draft_report=draft_report,
            )
            finished = await self.db(self.repository.finish, run_id, status, reason)
        except Exception as error:
            logger.error(
                "Unexpected research error for %s (%s)", run_id, type(error).__name__
            )
            finished = await self.db(
                self.repository.finish, run_id, "failed", "unexpected research error"
            )
        if finished is not None:
            await self._save_report(finished)

    async def get(self, run_id: str) -> dict | None:
        row = await self.db(self.repository.get, run_id)
        if row is not None:
            return row
        return await asyncio.to_thread(
            read_published_report,
            self.settings.reports_dir,
            self.settings.report_archive_dir,
            run_id,
        )

    async def events(self, run_id: str, after: int, limit: int) -> list[dict]:
        items = await self.db(self.repository.events, run_id, after, limit)
        if items:
            return items
        row = await self.get(run_id)
        return [
            event
            for event in (row or {}).get("events", [])
            if event["sequence"] > after
        ][:limit]

    async def report_document(self, row: dict) -> dict:
        if "events" in row:
            return row
        # Serialize with publication so events cannot be read after their SQL rows are removed.
        async with self._reports:
            with suppress(OSError, ValueError):
                archived = await asyncio.to_thread(
                    read_published_report,
                    self.settings.reports_dir,
                    self.settings.report_archive_dir,
                    row["id"],
                )
                if archived is not None:
                    return archived
            return await self._document_from_db(row)

    async def _document_from_db(self, row: dict) -> dict:
        events = await self.db(self.repository.events, row["id"], 0, None)
        source = next(
            (
                event["payload"].get("source")
                for event in events
                if event["kind"] == "run_started"
            ),
            None,
        )
        research = row["research"]
        hypotheses = research.get("hypotheses", [])
        solutions = research.get("solutions", [])
        families = collect_families(
            {hypothesis["id"]: hypothesis for hypothesis in hypotheses},
            {solution["id"]: solution for solution in solutions},
            research.get("solution_relationships"),
        )
        results = [
            part
            for hypothesis in hypotheses
            for result in [hypothesis.get("result", {})]
            for part in result.get("components", [result])
        ]
        analysis = research.get("analysis", {})
        skipped = [
            {
                "weight": degree,
                "status": "skipped",
                "reason": "above_configured_maximum",
            }
            for degree in analysis.get("pole_orders", [])
            if degree > row["limits"]["max_degree"]
        ]
        unresolved = sum(part.get("unresolved_branches", 0) for part in results)
        statuses = [
            {
                "id": trial["id"],
                "auxiliary": trial["auxiliary"],
                "family": trial.get("family", "polynomial"),
                "weight": trial["degree"],
                "status": trial.get("branch_status", trial["status"]),
                **{
                    key: trial[key]
                    for key in ("root_degree", "integrate", "coefficients", "basis")
                    if key in trial
                },
            }
            for trial in hypotheses
        ]
        attempted = {
            (
                item["auxiliary"],
                equivalent_family(item["auxiliary"], item["family"]),
                item["weight"],
            )
            for item in statuses
        }
        attempted_keys = {
            key
            for item in hypotheses
            for key in [
                item.get("trial_key"),
                *(alias["trial_key"] for alias in item.get("aliases", [])),
            ]
        }
        attempted_classes = {item.get("canonical_key") for item in hypotheses}
        for trial in analysis.get("admissible_hypotheses", []):
            if trial.get("canonical_key", "") in attempted_classes:
                continue
            auxiliary, family, degree = (
                trial["auxiliary"],
                trial["family"],
                trial["weight"],
            )
            if (
                trial["trial_key"] not in attempted_keys
                if "trial_key" in trial
                else (
                    auxiliary,
                    equivalent_family(auxiliary, family),
                    degree,
                )
                not in attempted
            ):
                skipped.append(
                    {
                        **trial,
                        "status": "skipped",
                        "reason": "execution_ended"
                        if row["status"] != "completed"
                        else "reduction_unavailable"
                        if analysis.get("status") == "reduction_required"
                        else "outside_selected_strategy",
                    }
                )
        skipped.extend(
            {
                "weight": item["pole_order"]["text"],
                "status": "unsupported",
                "reason": "no_eligible_power_substitution",
            }
            for item in analysis.get("fractional_pole_orders", [])
            if not any(
                trial.get("root_degree")
                and Fraction(trial["weight"], trial["root_degree"])
                == Fraction(item["pole_order"]["text"])
                for trial in [*analysis.get("admissible_hypotheses", []), *statuses]
            )
        )
        metrics = research.get("metrics", {})
        discoveries = {
            item["id"]: item for item in metrics.get("verified_discoveries", [])
        }
        family_discoveries = []
        for family in families:
            results_for_family = [
                discoveries[item["id"]]
                for item in family["realizations"]
                if item["id"] in discoveries
            ]
            if results_for_family:
                first = min(results_for_family, key=lambda item: item["wall_seconds"])
                family_discoveries.append({**first, "family_id": family["id"]})
        metrics = {
            **metrics,
            "attempted_hypotheses": len({item.get("trial_key") for item in hypotheses}),
            "coefficient_systems": sum(
                "coefficient_system" in part for part in results
            ),
            "solved_coefficient_systems": sum(
                part.get("status") == "verified" for part in results
            ),
            "unresolved_branches": unresolved,
            "family_discoveries": family_discoveries,
            "catalog_results_reused": sum(
                len(item.get("catalog_reuses", [])) for item in hypotheses
            ),
            "canonical_families": sum(
                not family["specialization_of"] for family in families
            ),
            "verified_realizations": sum(
                len(family["realizations"]) for family in families
            ),
            "time_to_first_verified_seconds": next(
                (
                    item["wall_seconds"]
                    for item in metrics.get("verified_discoveries", [])
                ),
                None,
            ),
        }
        return {
            **row,
            "execution_status": row["status"],
            "search_coverage": {
                "trials": statuses,
                "excluded_balances": analysis.get("excluded_balances", []),
                "fractional_pole_orders": analysis.get("fractional_pole_orders", []),
                **research.get("hypothesis_coverage", {}),
            },
            "algebraic_completeness": "unresolved"
            if unresolved
            or any(
                part.get("algebraic_completeness") == "unresolved" for part in results
            )
            or any(
                item["status"] not in {"verified", "inconsistent"} for item in statuses
            )
            else "resolved_within_tested_systems"
            if statuses
            else "not_evaluated",
            "unresolved_branches": unresolved,
            "skipped_hypotheses": skipped,
            "research": {**research, "solution_families": families, "metrics": metrics},
            "events": events,
            "protocol": report_protocol(events),
            "source": source,
        }

    async def published_report(
        self, row: dict, extension: Literal["md", "typ", "pdf"]
    ) -> Path | None:
        path = archive_path(self.settings.report_archive_dir, row["id"], extension)
        if not path.is_file() or (extension == "pdf" and "events" not in row):
            await self._save_report(row)
        return path if path.is_file() else None

    async def _save_report(self, row: dict) -> None:
        async with self._reports:
            try:
                report = await asyncio.to_thread(
                    read_published_report,
                    self.settings.reports_dir,
                    self.settings.report_archive_dir,
                    row["id"],
                )
                if report is not None:
                    events = report.get("events", [])
                    if (
                        report.get("id") != row["id"]
                        or len(events) != row["last_event_sequence"]
                    ):
                        raise ValueError("published evidence does not match the run")
                elif "events" in row:
                    report = row
                else:
                    report = await self._document_from_db(row)
                pending_publication = (
                    await self.db(self.repository.get, row["id"]) is not None
                )
                await asyncio.to_thread(
                    save_reports,
                    self.settings.reports_dir,
                    self.settings.report_archive_dir,
                    report,
                    publish_latest=pending_publication,
                )
            except (OSError, ValueError, PDFExportError) as error:
                logger.warning(
                    "Could not export report for run %s: %s", row["id"], error
                )
                return
            await self.db(self.repository.purge_finished, row["id"])
