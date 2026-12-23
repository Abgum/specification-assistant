"""Prompt -> validated Pydantic object. Claude for real use, a scripted fake for tests."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import anthropic
from pydantic import BaseModel, ValidationError

from tender_assistant.config import Settings

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMError(Exception):
    """The model gave no usable output. The message is shown to the user."""


@dataclass(frozen=True)
class LLMResult[T: BaseModel]:
    output: T
    model: str
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    def complete[T: BaseModel](
        self, *, model: str, system: str, user: str, schema: type[T]
    ) -> LLMResult[T]: ...

    def count_tokens(self, *, model: str, system: str, user: str) -> int: ...


class ClaudeProvider:
    def __init__(self, api_key: str | None, effort: Effort, max_tokens: int) -> None:
        # Without a key the SDK looks for other credentials (e.g. `ant auth login`).
        self._client = anthropic.Anthropic(api_key=api_key)
        self._effort: Effort = effort
        self._max_tokens = max_tokens

    def complete[T: BaseModel](
        self, *, model: str, system: str, user: str, schema: type[T]
    ) -> LLMResult[T]:
        try:
            response = self._client.messages.parse(
                model=model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._effort},
            )
        except ValidationError as error:
            raise LLMError("Model beklenen biçimde cevap vermedi.") from error
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
            raise LLMError("Claude API anahtarı geçersiz ya da yetkisiz.") from error
        except anthropic.NotFoundError as error:
            raise LLMError(f"Model bulunamadı: {model}. config.toml dosyasını kontrol edin.") from (
                error
            )
        except anthropic.RateLimitError as error:
            raise LLMError("Claude API istek sınırı aşıldı, biraz sonra deneyin.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Claude API hatası ({error.status_code}).") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Claude API'ye ulaşılamadı.") from error
        except TypeError as error:
            # The SDK raises TypeError when it finds no credentials at all.
            raise LLMError("Claude API anahtarı yok. .env dosyasına ekleyin.") from error
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(f"Model cevabı tamamlanmadı: {response.stop_reason}")
        usage = response.usage
        return LLMResult(
            output=response.parsed_output,
            model=response.model,
            input_tokens=usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            output_tokens=usage.output_tokens,
        )

    def count_tokens(self, *, model: str, system: str, user: str) -> int:
        try:
            return self._client.messages.count_tokens(
                model=model, system=system, messages=[{"role": "user", "content": user}]
            ).input_tokens
        except (anthropic.AnthropicError, TypeError) as error:
            raise LLMError(f"Token sayılamadı: {error}") from error


class FakeLLM:
    """Returns what the test's ``respond`` function returns. No network, no cost."""

    def __init__(self, respond: Callable[[type[BaseModel], str], BaseModel]) -> None:
        self._respond = respond
        self.calls: list[tuple[str, str]] = []

    def complete[T: BaseModel](
        self, *, model: str, system: str, user: str, schema: type[T]
    ) -> LLMResult[T]:
        self.calls.append((system, user))
        output = schema.model_validate(self._respond(schema, user).model_dump())
        return LLMResult(output, model, len(system + user) // 4, 50)

    def count_tokens(self, *, model: str, system: str, user: str) -> int:
        return len(system + user) // 4


def build_llm_provider(settings: Settings) -> LLMProvider:
    key = settings.anthropic_api_key
    return ClaudeProvider(
        key.get_secret_value() if key else None, settings.llm.effort, settings.llm.max_tokens
    )


def cost_usd(settings: Settings, model: str, input_tokens: int, output_tokens: int) -> float | None:
    """None when config.toml has no price for the model: unknown is not free."""
    price = settings.prices.get(model)
    if price is None:
        return None
    return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
