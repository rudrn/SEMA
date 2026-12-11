from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def message(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class StructuredResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tokens: int = 0
    model: str | None = None
    finish_reason: str | None = None


class ProviderError(RuntimeError):
    """A provider request failed or violated the chat protocol."""


class ConfigurationError(ValueError):
    """Agent mode requires a configured provider."""


class Provider(Protocol):
    async def chat(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int
    ) -> StructuredResponse: ...
