"""What an LLM call costs, in the currency the budget is denominated in.

The piece that turns token ceilings into a money ceiling. Token and call
envelopes bound *usage*; only a price turns them into a guarantee about ₹500, and
until this module existed the project-wide ledger could say "1,000,000 output
tokens remain" without being able to say that was ₹300 — more than the budget.

**Three rates, because Google charges three.** Text, image and video input share
one rate; audio input is dearer; and output is priced *including reasoning*, so
thinking tokens are output tokens for billing and are counted as such here.
Getting that last point wrong would understate every Gemini 3 call by the 70-97%
of output that this project's own audit log shows is thinking.

**Decimal, never float.** Money is computed in `Decimal` and stored in a
`NUMERIC` column, so a budget comparison is exact rather than nearly exact. A
binary float would make a ceiling check depend on representation error, which is
the same mistake the ShopSphere transcript itself calls out about monetary
totals.

**Conversion is configuration, not a lookup.** No exchange-rate service is
called. The USD→INR rate is a setting with a deliberately conservative default,
so a rate move cannot silently raise the real cost of the budget, and the
difference between that rate and the one the card is billed at is what the
reserve outside the enforced ceiling is for.

Pure: no database, no provider, no network, no clock.
"""

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from enum import StrEnum

from app.config import Settings

#: Tokens are priced per million.
PER_MILLION = Decimal(1_000_000)

#: What money is rounded to when reported. Reservations round *up* (see
#: `Pricing.cost`), so a ceiling is never crossed by a rounding artefact.
MONEY = Decimal("0.000001")


class InputModality(StrEnum):
    """Which input rate applies to a call.

    Not the medium of the *source document* — a transcript circulated as a PDF is
    `TEXT`, because what reaches the provider is text. `AUDIO` is for a call that
    actually sends audio bytes, which is dearer per token.
    """

    TEXT = "text"
    AUDIO = "audio"


@dataclass(frozen=True)
class Pricing:
    """The verified per-million rates, and the currency conversion.

    Rates are USD per million tokens, as published; `usd_to_inr` converts to the
    currency the budget is written in. Held as `Decimal` so no step of the
    calculation passes through binary floating point.
    """

    input_per_million_usd: Decimal
    audio_input_per_million_usd: Decimal
    output_per_million_usd: Decimal
    usd_to_inr: Decimal
    currency: str = "INR"

    @classmethod
    def from_settings(cls, settings: Settings, model: str | None = None) -> "Pricing":
        """The rates for `model` from `LLM_MODEL_PRICES`, else the single card (R-10)."""
        listed = settings.llm_model_prices.get(model) if model else None
        if listed is not None:
            audio = listed.audio_input if listed.audio_input is not None else listed.input
            return cls(
                input_per_million_usd=Decimal(str(listed.input)),
                audio_input_per_million_usd=Decimal(str(audio)),
                output_per_million_usd=Decimal(str(listed.output)),
                usd_to_inr=Decimal(str(settings.llm_usd_to_inr)),
                currency=settings.llm_price_currency,
            )
        return cls(
            input_per_million_usd=Decimal(str(settings.llm_price_input_per_million_usd)),
            audio_input_per_million_usd=Decimal(
                str(settings.llm_price_audio_input_per_million_usd)
            ),
            output_per_million_usd=Decimal(str(settings.llm_price_output_per_million_usd)),
            usd_to_inr=Decimal(str(settings.llm_usd_to_inr)),
            currency=settings.llm_price_currency,
        )

    # --- rates ---------------------------------------------------------------------

    def input_rate(self, modality: InputModality) -> Decimal:
        """Cost of one input token, in the budget's currency."""
        per_million = (
            self.audio_input_per_million_usd
            if modality is InputModality.AUDIO
            else self.input_per_million_usd
        )
        return per_million * self.usd_to_inr / PER_MILLION

    @property
    def output_rate(self) -> Decimal:
        """Cost of one output token, in the budget's currency.

        Output *includes reasoning* in Google's pricing, so this rate applies to
        thinking tokens too and callers must pass them inside `output_tokens`.
        """
        return self.output_per_million_usd * self.usd_to_inr / PER_MILLION

    @property
    def priced(self) -> bool:
        """Whether any rate is set at all.

        All-zero rates mean cost cannot bind, which is why the token and call
        envelopes remain as a backstop rather than being removed once money is
        enforced.
        """
        return any(
            rate > 0
            for rate in (
                self.input_per_million_usd,
                self.audio_input_per_million_usd,
                self.output_per_million_usd,
            )
        )

    # --- what a call costs ----------------------------------------------------------

    def cost(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        modality: InputModality = InputModality.TEXT,
        rounding: str = ROUND_CEILING,
    ) -> Decimal:
        """The cost of one call, in the budget's currency.

        `output_tokens` must already include thinking tokens, because that is how
        the output rate is priced.

        Rounded **up** by default, so a reservation can only ever over-reserve.
        A reconciliation of real usage passes `ROUND_HALF_UP` instead: it is
        recording a fact rather than guarding a ceiling, and systematically
        rounding every recorded call upward would drift the ledger away from the
        invoice.
        """
        total = (
            Decimal(max(input_tokens, 0)) * self.input_rate(modality)
            + Decimal(max(output_tokens, 0)) * self.output_rate
        )
        return total.quantize(MONEY, rounding=rounding)

    def actual_cost(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        modality: InputModality = InputModality.TEXT,
    ) -> Decimal:
        """The cost of a call that has already happened, rounded to nearest."""
        return self.cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            modality=modality,
            rounding=ROUND_HALF_UP,
        )

    def worst_case_cost(
        self,
        *,
        estimated_input_tokens: int,
        max_output_tokens: int,
        modality: InputModality = InputModality.TEXT,
    ) -> Decimal:
        """What a call could cost at its ceiling, for the pre-flight reservation.

        Input is an estimate and output is the ceiling the call is *allowed* to
        reach, which is what makes admission preventive: a call is refused when
        it could exceed the budget, not once it has. The estimate only affects
        admission — `actual_cost` reconciles against the provider's own counts
        afterwards — so an imprecise input estimate costs headroom, never
        accuracy.
        """
        return self.cost(
            input_tokens=estimated_input_tokens,
            output_tokens=max_output_tokens,
            modality=modality,
        )


def estimate_text_tokens(text: str, *, chars_per_token: float) -> int:
    """A deliberately high token estimate for a prompt, for admission only.

    Counting tokens properly needs the vendor's tokenizer, which would mean a
    vendor import at the seam and (on some providers) a network call — to decide
    whether we can afford a call. So the estimate is characters over a
    configurable divisor, rounded up and never below 1 for non-empty text.

    `chars_per_token` is set *low* on purpose: a smaller divisor yields more
    estimated tokens and therefore a larger reservation, which errs toward
    refusing a call rather than admitting one that cannot be afforded. The real
    figure is reconciled from `usage_metadata` immediately after the call.
    """
    if chars_per_token <= 0:
        raise ValueError(f"chars_per_token must be > 0, got {chars_per_token}")
    if not text:
        return 0
    # R-11: Indic, CJK and similar scripts take about a token per character,
    # not one per three - a Hindi or Tamil transcript estimated at the Latin
    # rate was reserved at a third of its real input.
    dense = sum(1 for char in text if _is_dense_script(char))
    estimated = Decimal(len(text) - dense) / Decimal(str(chars_per_token)) + Decimal(dense)
    return max(int(estimated.to_integral_value(rounding=ROUND_CEILING)), 1)


#: Unicode ranges whose characters tokenize at about one token each: Indic
#: scripts (Devanagari to Sinhala), Thai, Myanmar, Ethiopic, Hangul and CJK.
_DENSE_RANGES = (
    (0x0900, 0x0DFF),
    (0x0E00, 0x0E7F),
    (0x1000, 0x109F),
    (0x1200, 0x137F),
    (0x1100, 0x11FF),
    (0x3040, 0x30FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF),
)


def _is_dense_script(char: str) -> bool:
    code = ord(char)
    if code < 0x0900:
        return False
    return any(low <= code <= high for low, high in _DENSE_RANGES)
