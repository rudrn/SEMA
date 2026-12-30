from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from sema.application.contracts import SearchBudget


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", allow_inf_nan=False
    )

    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    database_url: str | None = None
    data_dir: Path = Path(".data")
    reports_dir: Path = Path("reports")
    max_run_seconds: Annotated[float, Field(gt=0)] = 86_400
    max_tool_seconds: Annotated[float, Field(gt=0)] = 3_600
    max_agent_steps: Annotated[int, Field(ge=1)] = 128
    max_tool_calls: Annotated[int, Field(ge=1)] = 4_096
    max_agent_tokens: Annotated[int, Field(ge=1)] = 4_096_000
    max_concurrent_runs: Annotated[int, Field(ge=1)] = 2
    max_pending_runs: Annotated[int, Field(ge=1)] = 32
    max_ansatz_degree: Annotated[int, Field(ge=1, le=8)] = 4

    @property
    def report_archive_dir(self) -> Path:
        return self.data_dir / "run-reports"

    def limits(self, request: SearchBudget, *, exhaustive: bool = False) -> "Limits":
        if exhaustive:
            return Limits(
                request.run_seconds,
                min(
                    request.tool_seconds or self.max_tool_seconds, self.max_tool_seconds
                ),
                request.agent_steps,
                request.tool_calls,
                request.tokens,
                min(request.max_degree or 8, 8),
                request.cas_seconds,
            )
        return Limits(
            min(request.run_seconds or self.max_run_seconds, self.max_run_seconds),
            min(request.tool_seconds or self.max_tool_seconds, self.max_tool_seconds),
            min(request.agent_steps or self.max_agent_steps, self.max_agent_steps),
            min(request.tool_calls or self.max_tool_calls, self.max_tool_calls),
            min(request.tokens or self.max_agent_tokens, self.max_agent_tokens),
            min(request.max_degree or self.max_ansatz_degree, self.max_ansatz_degree),
            min(request.cas_seconds, self.max_run_seconds)
            if request.cas_seconds
            else None,
        )


@dataclass(frozen=True)
class Limits:
    run_seconds: float | None
    tool_seconds: float
    agent_steps: int | None
    tool_calls: int | None
    tokens: int | None
    max_degree: int
    cas_seconds: float | None = None
