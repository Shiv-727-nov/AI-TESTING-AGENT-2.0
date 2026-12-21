"""A scripted `LLMProvider` for tests.

Injected as `FlowReconstructionService(provider=FakeProvider(...))`, so service
and API tests never touch a network or an API key. It implements the existing
`app.llm.base.LLMProvider` Protocol and imports no vendor SDK — provider
independence is the property under test, not an accident.

Responses are scripted **in order**, one per call, which is what makes a repair
round observable: script the first call to return a flow the validator will
reject and the second to return a clean one, then assert the service called
twice. An unscripted extra call fails loudly rather than silently repeating.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Self

from pydantic import BaseModel, ValidationError

from app.core.errors import LLMError
from app.llm.base import REPAIRABLE_OUTPUT, LLMResult, LLMUsage

#: What a scripted response may be: a ready model, a dict validated against the
#: requested schema, an exception to raise, or a callable given the call.
Response = BaseModel | dict[str, Any] | Exception | Callable[..., Any]


@dataclass(frozen=True)
class RecordedCall:
    """Everything the service passed to the provider, for later assertions."""

    index: int
    schema: type[BaseModel]
    prompt: str
    system: str | None
    model: str | None
    max_output_tokens: int | None
    purpose: str | None
    #: The per-purpose budget controls the caller chose. Recorded so a test can
    #: assert that a stage asked for the ceiling and thinking level it should,
    #: which is the only way to check a cost control without a real provider.
    thinking_level: str | None = None


@dataclass
class FakeProvider:
    """A provider that returns whatever the test scripted.

    FakeProvider(flow)                      # one successful call
    FakeProvider(LLMError("boom"))          # one failing call
    FakeProvider(bad_flow, good_flow)       # a repair round
    FakeProvider.always(flow)               # any number of calls
    """

    responses: list[Response] = field(default_factory=list)
    name: str = "fake"
    model: str = "fake-model-1"
    usage: LLMUsage = field(
        default_factory=lambda: LLMUsage(
            input_tokens=1200, output_tokens=850, cache_read_input_tokens=64
        )
    )
    latency_ms: int = 42
    stop_reason: str = "end_turn"
    response_metadata: dict[str, Any] = field(default_factory=lambda: {"request_id": "req_fake_1"})
    #: True to reuse the final scripted response for every further call.
    repeat_last: bool = False
    calls: list[RecordedCall] = field(default_factory=list, init=False)

    def __init__(self, *responses: Response, **kwargs: Any) -> None:
        # Varargs are friendlier than a list at every call site, so the
        # generated dataclass __init__ is replaced rather than used directly.
        scripted = list(responses)
        self.responses = scripted or list(kwargs.pop("responses", []))
        self.name = kwargs.pop("name", "fake")
        self.model = kwargs.pop("model", "fake-model-1")
        self.usage = kwargs.pop(
            "usage", LLMUsage(input_tokens=1200, output_tokens=850, cache_read_input_tokens=64)
        )
        self.latency_ms = kwargs.pop("latency_ms", 42)
        self.stop_reason = kwargs.pop("stop_reason", "end_turn")
        self.response_metadata = kwargs.pop("response_metadata", {"request_id": "req_fake_1"})
        self.repeat_last = kwargs.pop("repeat_last", False)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.calls = []

    @classmethod
    def always(cls, response: Response, **kwargs: Any) -> Self:
        """A provider that answers every call the same way."""
        return cls(response, repeat_last=True, **kwargs)

    @classmethod
    def failing(cls, message: str = "provider returned unusable output", **kwargs: Any) -> Self:
        """A provider whose every call raises `LLMError`, like a real one would."""
        return cls.always(
            LLMError(message, details={"provider": kwargs.get("name", "fake")}), **kwargs
        )

    # --- the Protocol ---------------------------------------------------------

    def generate_structured(
        self,
        *,
        schema: type[BaseModel],
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        purpose: str | None = None,
        thinking_level: str | None = None,
    ) -> LLMResult:
        index = len(self.calls)
        self.calls.append(
            RecordedCall(
                index=index,
                schema=schema,
                prompt=prompt,
                system=system,
                model=model,
                max_output_tokens=max_output_tokens,
                purpose=purpose,
                thinking_level=thinking_level,
            )
        )

        response = self._response_for(index)
        if isinstance(response, Exception):
            raise response
        if callable(response) and not isinstance(response, BaseModel):
            response = response(schema=schema, prompt=prompt, purpose=purpose)

        if isinstance(response, BaseModel):
            parsed = response
        else:
            # A real provider validates against the requested schema and raises
            # LLMError when that fails; mirror both halves of that contract.
            #
            # **Including the parts a repair needs.** `app.llm.gemini` marks
            # this failure repairable, attaches the pydantic problems as
            # `output_problems`, and hands over the text it could not validate
            # as `raw_output` - which together are the entire input to a repair
            # prompt. A double that omitted them could not exercise the repair
            # path at all, and a stage whose repair budget had quietly stopped
            # working would still look fine here.
            try:
                parsed = schema.model_validate(response)
            except ValidationError as exc:
                raise LLMError(
                    "provider output did not validate against the requested schema",
                    details={
                        "provider": self.name,
                        "schema": schema.__name__,
                        "error_type": type(exc).__name__,
                        "stop_reason": self.stop_reason,
                        REPAIRABLE_OUTPUT: True,
                        "output_problems": [
                            {
                                "path": ".".join(str(part) for part in error["loc"]),
                                "type": error["type"],
                                "message": error["msg"],
                            }
                            for error in exc.errors()[:20]
                        ],
                    },
                    raw_output=json.dumps(response, default=str),
                ) from exc

        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=model or self.model,
            usage=self.usage,
            latency_ms=self.latency_ms,
            stop_reason=self.stop_reason,
            response_metadata=dict(self.response_metadata),
        )

    def _response_for(self, index: int) -> Response:
        if index < len(self.responses):
            return self.responses[index]
        if self.repeat_last and self.responses:
            return self.responses[-1]
        raise AssertionError(
            f"FakeProvider was called {index + 1} time(s) but only "
            f"{len(self.responses)} response(s) were scripted"
        )

    # --- assertions -----------------------------------------------------------

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def prompts(self) -> list[str]:
        return [call.prompt for call in self.calls]

    @property
    def purposes(self) -> list[str | None]:
        return [call.purpose for call in self.calls]

    @property
    def last_call(self) -> RecordedCall:
        if not self.calls:
            raise AssertionError("the provider was never called")
        return self.calls[-1]
