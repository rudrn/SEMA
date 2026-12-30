import httpx
from pydantic import BaseModel, Field, ValidationError

from .base import ProviderError, StructuredResponse, ToolCall


class Function(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    arguments: str = Field(max_length=16_384)


class Call(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    function: Function


class Message(BaseModel):
    content: str | None = None
    tool_calls: list[Call] | None = Field(default=None, max_length=32)


class Choice(BaseModel):
    message: Message
    finish_reason: str | None = None


class Usage(BaseModel):
    total_tokens: int = Field(ge=0)


class Completion(BaseModel):
    model: str
    choices: list[Choice] = Field(min_length=1)
    usage: Usage


class DeepSeek:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._key = api_key
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._reasoning_options = (
            {"reasoning": {"effort": "none"}}
            if httpx.URL(base_url).host in {"polza.ai", "api.polza.ai"}
            else {"thinking": {"type": "disabled"}}
        )
        self.model = model
        self._transport = transport

    async def chat(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int
    ) -> StructuredResponse:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(120, connect=15), transport=self._transport
            ) as client:
                response = await client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._key}"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        **({"tools": tools} if tools else {}),
                        **self._reasoning_options,
                        "max_tokens": max_tokens,
                    },
                )
                response.raise_for_status()
            completion = Completion.model_validate_json(response.content)
        except httpx.ConnectTimeout:
            raise ProviderError(
                "DeepSeek connection or TLS negotiation timed out"
            ) from None
        except httpx.TimeoutException:
            raise ProviderError("DeepSeek response timed out") from None
        except httpx.ConnectError:
            raise ProviderError("DeepSeek connection failed") from None
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"DeepSeek returned HTTP {error.response.status_code}"
            ) from None
        except (httpx.HTTPError, ValidationError, ValueError):
            raise ProviderError(
                "DeepSeek request failed or response has an invalid format"
            ) from None
        choice = completion.choices[0]
        calls = tuple(
            ToolCall(call.id, call.function.name, call.function.arguments)
            for call in choice.message.tool_calls or []
        )
        if len({call.id for call in calls}) != len(calls):
            raise ProviderError("DeepSeek returned duplicate tool call IDs")
        return StructuredResponse(
            choice.message.content or "",
            calls,
            completion.usage.total_tokens,
            completion.model,
            choice.finish_reason,
        )
