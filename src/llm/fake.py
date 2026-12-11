from collections import deque
from collections.abc import Iterable

from .base import ProviderError, StructuredResponse


class FakeProvider:
    def __init__(self, responses: Iterable[StructuredResponse]) -> None:
        self.responses = deque(responses)
        self.requests: list[tuple[list[dict], list[dict], int]] = []

    async def chat(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int
    ) -> StructuredResponse:
        self.requests.append((messages, tools, max_tokens))
        if not self.responses:
            raise ProviderError("fake provider script exhausted")
        return self.responses.popleft()
