"""Transcript evidence and flow fixtures for the M3 transcript path.

Three conversations in three languages, built to the same shape so one
architecture can be proved to handle all of them: speaker turns, a confirmed
requirement, a QA suggestion that must *not* become a product rule, an explicit
ambiguity, an API behaviour, a UI behaviour, and a concurrency/recovery rule.

The English one reproduces the ShopSphere findings that the previous
single-call reconstruction lost, so the regression is pinned on the content
that actually went missing rather than on a segment-count ratio.

Everything here is data. No provider is called, no key is read, and the
segments go through the real transcript adapter and segmenter so a drift
between ingestion and M3 fails a test instead of quietly changing behaviour.
"""

import uuid
from typing import Any

from app.core.ids import make_segment_id
from app.flow.transcript import TranscriptEvidenceBatch
from app.ingestion.adapters.transcript import TranscriptAdapter
from app.ingestion.base import RawInput
from app.ingestion.segmentation import segment_document
from app.schemas.source import SourceSegment

#: One document per language, so segment IDs never collide across fixtures.
ENGLISH_DOCUMENT_ID = uuid.UUID("a8915866-f6e2-44fe-97ab-319f87ccba4e")
HINGLISH_DOCUMENT_ID = uuid.UUID("b1c2d3e4-f5a6-4b7c-8d9e-0f1a2b3c4d5e")
TAMIL_DOCUMENT_ID = uuid.UUID("c2d3e4f5-a6b7-4c8d-9e0f-1a2b3c4d5e6f")


def _segments(text: str, document_id: uuid.UUID) -> list[SourceSegment]:
    """Run a transcript through the real adapter and segmenter."""
    document = TranscriptAdapter().normalize(
        RawInput(name="meeting.transcript", content=text.encode("utf-8"))
    )
    return [
        SourceSegment.model_validate(
            {
                "segment_id": make_segment_id(document_id, draft.ordinal),
                "text": draft.text,
                "source_type": draft.source_type.value,
                "ordinal": draft.ordinal,
                "page": draft.page,
                "start_time": draft.start_time,
                "end_time": draft.end_time,
                "metadata": draft.metadata,
            }
        )
        for draft in segment_document(document)
    ]


# --- the three conversations ---------------------------------------------------
#
# Each turn is one line, `Speaker: text`, which is what the transcript adapter
# reads. The shapes are deliberately parallel: whatever the language, the same
# seven kinds of content are present in the same order.

ENGLISH_TRANSCRIPT = """\
Priya: Morning everyone, can you all hear me? Let's get started.
Arjun: Yes, all good here.
Priya: First question. An unverified user logs in — what can they actually do?
Arjun: They can log in and browse, and they can add to cart and save an address. But checkout and payment stay blocked until they verify their email.
Priya: Good, that is clear. On registration, is phone mandatory now?
Arjun: Phone is mandatory, yes. We store it in E.164 format, there is a country selector, and we validate the country code against the local number.
Priya: And the email field?
Arjun: Email is normalised to lowercase, and we trim whitespace before validating and before storing.
Priya: Search next. Is it case sensitive?
Arjun: Search is case-insensitive and does partial token matching against the searchable keywords. If nothing matches we show the zero-result state.
Priya: What about stock on the results page?
Arjun: Availability is recalculated by the server on every request. The client must never trust the stock number it already has.
Priya: If a product is out of stock, can you still open it?
Arjun: Yes, an out-of-stock product stays viewable. Add to Cart is disabled at zero stock, and the API rejects any quantity greater than available stock. The API is the actual enforcement point, not the button.
Priya: I will test posting a quantity straight to the API with the button disabled.
Arjun: Please do.
Priya: Cart persistence — registered versus guest?
Arjun: A registered user's cart is persisted server-side. A guest cart lives in the browser. When a guest logs in the two merge, same-SKU quantities are combined, and the total is capped at current available stock.
Priya: Does the user find out if we reduce their quantity?
Arjun: Yes, the UI tells them the quantity was reduced because of stock.
Priya: Checkout sequence?
Arjun: Address, then shipping method, then payment, in that order. We validate the address, and shipping availability is a separate check from address validity — a valid address with no shipping option blocks checkout. Changing the address recalculates tax, shipping and the delivery estimate.
Priya: Coupons. How many at a time?
Arjun: Only one coupon per order. Applying a valid one replaces the previous. Applying an invalid one leaves the previous valid coupon active.
Priya: And the conditions?
Arjun: Expiry, minimum order amount, eligible category, per-account usage limit, and some are first-order-only.
Priya: What happens at exactly the minimum? Say the minimum is 1000 and the order is 999.99.
Arjun: 999.99 does not qualify. We compare with decimal arithmetic, not floats.
Priya: Payment. Walk me through it.
Arjun: The server creates an order draft, the order sits in pending-payment, and the server calculates the payment amount. The verified webhook is authoritative for the outcome.
Priya: What if the same webhook arrives twice?
Arjun: Duplicate webhook event IDs are idempotent. The payment transaction ID is unique, and a duplicate finalization attempt is rejected.
Priya: And a failed payment?
Arjun: A failed payment returns the order to payment-required. Inventory is reserved for fifteen minutes, and there is concurrency protection around payment finalization and reservation release.
Priya: Is a pending gateway state the same as a failure?
Arjun: No. Pending is distinct from failure, and a timeout does not mean the payment failed. The user should not blindly retry — we disable the Pay button after the first click and the backend uses an idempotency key. We do not retry automatically on the customer's behalf.
Priya: What if the reservation expires while payment is still pending?
Arjun: Then payment and inventory have to be reconciled. That path needs more thought.
Priya: So that one is not settled?
Arjun: Correct, leave it open for now. I need to confirm the exact behaviour with the payments team.
Priya: Orders. Can a user edit after confirmation?
Arjun: No edit after confirmation. Cancellation is allowed until the order is packed. Order state is shared server-side, so it is the same across devices, and cancellation checks both authorization and the current state.
Priya: Returns?
Arjun: There is a return window, and some categories are excluded. The exclusion list lives in the backend catalogue configuration, and if the UI and backend disagree the backend wins.
Priya: Per seller?
Arjun: It is a marketplace model, so returns are processed per item and per seller. The return reason and the seller's policy can change the refund and who pays return shipping.
Priya: Refund timing?
Arjun: The refund is initiated first and the provider confirms completion later. If a refund fails we move it to action-required and raise an internal alert. The customer sees a delayed refund, not our internal state.
Priya: API errors — what is the format?
Arjun: A JSON error body with field-level errors. 400 for validation, 401 unauthenticated, 403 forbidden, 404 not found, 409 conflict, 500 internal. No internal exception ever leaks to the client.
Priya: Rate limits?
Arjun: 429 with Retry-After where applicable. Login and coupon endpoints are rate-limited more strictly than search.
Priya: Can I fetch someone else's order by guessing an ID?
Arjun: No. Authorization checks ownership, and we return 404 rather than 403 so we do not reveal that another user's order exists.
Priya: Admin access?
Arjun: An admin can view orders and refund status but never raw card data. Support sees what they need for fulfilment, payment fields are masked, and passwords, card data and secrets are never logged. Email can appear in operational logs where it is required.
Priya: Sessions?
Arjun: The access token expires after thirty minutes of inactivity. There is a refresh-token flow with a silent refresh, and if the refresh fails we preserve safe checkout form state. Sensitive payment data is never stored locally.
Priya: Browsers?
Arjun: Current Android Chrome and iOS Safari, and the supported desktop versions. It is responsive web, not a separate app.
Priya: Accessibility?
Arjun: Keyboard navigation throughout, a visible focus indicator, proper labels, sufficient contrast, and accessible error messages. An error must never be communicated by colour alone.
Priya: Refresh during a payment redirect?
Arjun: A refresh on the payment redirect must not blindly create another session. If the user presses Back from the provider, the order stays pending until it resolves.
Priya: Last area. Two users buying the last unit at the same time.
Arjun: One of them wins. The second customer must not be charged if the reservation fails, and the coupon usage counter is transactional.
Priya: What if the coupon expires between review and payment?
Arjun: Then we recalculate and tell them. Same if stock changes between review and payment.
Priya: And if the price changed while the item sat in the cart?
Arjun: The current product price is authoritative at checkout, unless there is a documented price-lock promotion.
Priya: There was something about the return timestamp rule as well.
Arjun: Yes, the exact cut-off for the return window is ambiguous — whether it is the delivery timestamp or the end of that day. That is still pending confirmation.
Priya: Noted. Thanks, that was useful.
Arjun: Thanks everyone.
"""

HINGLISH_TRANSCRIPT = """\
Priya: Hello sab log, shuru karein? Awaaz aa rahi hai?
Arjun: Haan bilkul, aa rahi hai.
Priya: Pehla sawaal. Unverified user login karke kya kar sakta hai?
Arjun: Login aur browse kar sakta hai, cart mein add bhi kar sakta hai, lekin checkout aur payment verification tak blocked rehta hai. Yeh confirmed hai.
Priya: Registration mein phone mandatory hai?
Arjun: Haan, phone mandatory hai aur hum E.164 format mein store karte hain.
Priya: Search case sensitive hai?
Arjun: Nahi, search case-insensitive hai aur partial token matching karta hai.
Priya: Main ek test karungi — button disabled hone par API ko seedha quantity bhejungi.
Arjun: Theek hai, kar lo.
Priya: Stock se zyada quantity bhejne par API kya karta hai?
Arjun: API reject kar deta hai. Enforcement API par hai, button par nahi.
Priya: Out of stock product khulta hai ya nahi?
Arjun: Khulta hai, lekin Add to Cart button disabled rehta hai.
Priya: Do users ek hi last unit kharidein to?
Arjun: Ek jeetega. Doosre customer se charge nahi hona chahiye agar reservation fail ho jaaye.
Priya: Refund fail ho jaaye to?
Arjun: Action-required state mein chala jaata hai aur internal alert jaata hai.
Priya: Return window ka exact cut-off kya hai?
Arjun: Yeh ambiguous hai, abhi confirm nahi hua. Payments team se poochna padega.
Priya: Theek hai, open rakhte hain. Dhanyavaad.
Arjun: Thanks.
"""

TAMIL_TRANSCRIPT = """\
Priya: வணக்கம் அனைவருக்கும், ஆரம்பிக்கலாமா?
Arjun: ஆம், கேட்கிறது.
Priya: சரிபார்க்கப்படாத பயனர் உள்நுழைந்த பின் என்ன செய்ய முடியும்?
Arjun: உள்நுழைந்து உலாவ முடியும், கூடையில் சேர்க்க முடியும், ஆனால் சரிபார்ப்பு வரை செலுத்துதல் தடுக்கப்படும். இது உறுதி.
Priya: பதிவில் தொலைபேசி எண் கட்டாயமா?
Arjun: ஆம், கட்டாயம். E.164 வடிவத்தில் சேமிக்கிறோம்.
Priya: தேடல் எழுத்து வேறுபாடு பார்க்குமா?
Arjun: இல்லை, தேடல் எழுத்து வேறுபாடு பார்க்காது, பகுதி பொருத்தமும் செய்யும்.
Priya: நான் ஒரு சோதனை செய்வேன் — பொத்தான் முடக்கப்பட்ட நிலையில் API க்கு நேரடியாக அளவை அனுப்புவேன்.
Arjun: சரி, செய்யுங்கள்.
Priya: கையிருப்பை விட அதிக அளவு அனுப்பினால் API என்ன செய்யும்?
Arjun: API நிராகரிக்கும். அமலாக்கம் API இல் உள்ளது, பொத்தானில் இல்லை.
Priya: கையிருப்பு இல்லாத பொருளை திறக்க முடியுமா?
Arjun: முடியும், ஆனால் கூடையில் சேர் பொத்தான் முடக்கப்படும்.
Priya: இரு பயனர்கள் கடைசி ஒன்றை ஒரே நேரத்தில் வாங்கினால்?
Arjun: ஒருவர் வெல்வார். ஒதுக்கீடு தோல்வியடைந்தால் இரண்டாவது வாடிக்கையாளரிடம் கட்டணம் வசூலிக்கக் கூடாது.
Priya: பணத்திரும்பல் தோல்வியடைந்தால்?
Arjun: நடவடிக்கை தேவை நிலைக்கு மாறும், உள் எச்சரிக்கை அனுப்பப்படும்.
Priya: திரும்ப அளிக்கும் காலத்தின் சரியான எல்லை என்ன?
Arjun: இது தெளிவாக இல்லை, இன்னும் உறுதி செய்யப்படவில்லை.
Priya: சரி, திறந்தே வைக்கிறோம். நன்றி.
Arjun: நன்றி.
"""


def english_segments() -> list[SourceSegment]:
    """The ShopSphere QA conversation."""
    return _segments(ENGLISH_TRANSCRIPT, ENGLISH_DOCUMENT_ID)


def hinglish_segments() -> list[SourceSegment]:
    """The same shape of conversation in Hindi-English code-switched prose."""
    return _segments(HINGLISH_TRANSCRIPT, HINGLISH_DOCUMENT_ID)


def tamil_segments() -> list[SourceSegment]:
    """The same shape of conversation in Tamil."""
    return _segments(TAMIL_TRANSCRIPT, TAMIL_DOCUMENT_ID)


#: A conversation circulated as a PDF, whose segments are paragraphs rather
#: than utterances. Its own document so segment IDs never collide.
PARAGRAPH_DOCUMENT_ID = uuid.UUID("d4e5f6a7-b8c9-4d0e-8f1a-2b3c4d5e6f70")


def paragraph_segments(
    paragraphs: list[str], *, document_id: uuid.UUID = PARAGRAPH_DOCUMENT_ID
) -> list[SourceSegment]:
    """One segment per paragraph, each able to hold several speaker turns.

    The shape the real document has: a conversation circulated as a PDF is
    segmented by paragraph, so one segment carries a question, its answer and
    the acknowledgement after it. A segment is therefore not one utterance,
    which is exactly why a subordinate clause inside one can be passed over
    while the paragraph's other statements are extracted.
    """
    return [
        SourceSegment.model_validate(
            {
                "segment_id": make_segment_id(document_id, ordinal),
                "text": text,
                "source_type": "pdf",
                "ordinal": ordinal,
                "page": 1,
            }
        )
        for ordinal, text in enumerate(paragraphs)
    ]


#: The two clauses the real English document lost, each with the neighbouring
#: paragraph whose already-covered topic is what made it look redundant.
#:
#: Reproduced from the stored segments verbatim in shape: a dense paragraph of
#: several turns whose *subordinate* clause ("X can still be chosen, but Y
#: decides") or trailing detail is a requirement in its own right. Each entry is
#: (neighbour paragraph, clause-bearing paragraph, the clause that went missing).
LOST_CLAUSES: tuple[tuple[str, str, str], ...] = (
    (
        (
            "Arun - Backend Developer Name, address line one, city, state, postal "
            "code, country, and phone are required. Postal code validation is "
            "country-specific where supported. Neha - QA Tester What happens with "
            "an unsupported country?"
        ),
        (
            "Arun - Backend Developer The country can be selected, but shipping "
            "availability determines whether delivery is possible. Ravi - QA Lead "
            "So address validity and shipping availability are separate concepts. "
            "Arun - Backend Developer Correct."
        ),
        (
            "An unsupported country can still be selected, and shipping "
            "availability decides whether delivery is possible"
        ),
    ),
    (
        (
            "Now payment. Priya, take us through it. Priya - Payment Developer We "
            "create an order draft on the server."
        ),
        (
            "Then the payment provider session is created using the "
            "server-calculated amount. The client receives a payment session "
            "identifier. Ravi - QA Lead Does the database create the final order "
            "before payment succeeds?"
        ),
        (
            "The client receives a payment session identifier from the created "
            "payment provider session"
        ),
    ),
)


#: The same structure in three languages: a paragraph that produces findings,
#: then a paragraph whose second clause is a requirement of its own. The
#: recovery is set arithmetic over segment IDs, so this must behave identically
#: in every script — these fixtures are what proves it does.
PARAGRAPH_PAIRS: dict[str, tuple[str, str]] = {
    "en": (
        (
            "Ravi - QA Lead Is the phone number mandatory? Maya - Frontend "
            "Developer Yes, it is required on registration."
        ),
        (
            "Arun - Backend Developer The number can be entered in any local "
            "format, but the stored value decides what the API accepts. "
            "Ravi - QA Lead Understood."
        ),
    ),
    "hi-en": (
        (
            "Ravi - QA Lead Phone number mandatory hai? Maya - Frontend Developer "
            "Haan, registration par required hai."
        ),
        (
            "Arun - Backend Developer Number kisi bhi local format mein daal sakte "
            "hain, lekin stored value decide karti hai ki API kya accept karega. "
            "Ravi - QA Lead Samajh gaya."
        ),
    ),
    "ta": (
        ("Ravi - QA Lead தொலைபேசி எண் கட்டாயமா? Maya - Frontend Developer ஆம், பதிவின் போது அது கட்டாயம்."),
        (
            "Arun - Backend Developer எண்ணை எந்த உள்ளூர் வடிவத்திலும் உள்ளிடலாம், "
            "ஆனால் சேமிக்கப்பட்ட மதிப்பே API ஏற்றுக்கொள்வதை தீர்மானிக்கிறது. "
            "Ravi - QA Lead புரிந்தது."
        ),
    ),
}


def long_transcript_segments(turns: int = 900) -> list[SourceSegment]:
    """A conversation far longer than one extraction call should accept.

    Built by repeating a parallel structure so the content is deterministic and
    every turn carries its own identifier: a chunking bug shows up as a missing
    or duplicated number rather than as prose that happens to look similar.
    """
    lines = [
        f"Priya: Point {index}, what does the API do for case {index}?"
        if index % 2
        else f"Arjun: For case {index} the API rejects it and returns 409, confirmed."
        for index in range(turns)
    ]
    return _segments("\n".join(lines) + "\n", ENGLISH_DOCUMENT_ID)


# --- evidence and flow responses, for FakeProvider ------------------------------


def ref(segment_id: str, confidence: str = "explicit", **extra: Any) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": confidence, **extra}


def evidence_item(
    evidence_id: str,
    category: str,
    standing: str,
    statement: str,
    segment_ids: list[str],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "category": category,
        "standing": standing,
        "normalized_statement": statement,
        "source_refs": [ref(segment_id) for segment_id in segment_ids],
        **extra,
    }


#: The requirement categories the English conversation establishes, as
#: (category, standing, statement-stub). Used to build an extraction response
#: that a correct model would return, and to assert on the flow afterwards.
ENGLISH_FINDINGS: tuple[tuple[str, str, str], ...] = (
    (
        "authorization",
        "confirmed",
        "Unverified users may browse and add to cart but checkout and payment are blocked until verification",
    ),
    (
        "validation",
        "confirmed",
        "Phone is mandatory and stored in E.164 with country/local-number validation",
    ),
    (
        "data_behavior",
        "confirmed",
        "Email is normalised to lowercase and trimmed before validation and storage",
    ),
    (
        "business_rule",
        "confirmed",
        "Search is case-insensitive with partial token matching and a zero-result state",
    ),
    (
        "data_behavior",
        "confirmed",
        "Availability is recalculated server-side and the client must not trust stale stock",
    ),
    (
        "api_contract",
        "confirmed",
        "The API rejects a quantity greater than available stock and is the enforcement point",
    ),
    (
        "element",
        "confirmed",
        "Add to Cart is disabled at zero stock while the product stays viewable",
    ),
    (
        "user_action",
        "suggested",
        "Post a quantity directly to the API while the button is disabled",
    ),
    (
        "business_rule",
        "confirmed",
        "Guest and account carts merge, same-SKU quantities combine, capped at available stock",
    ),
    (
        "business_rule",
        "confirmed",
        "Checkout runs address, then shipping method, then payment, recalculating tax and shipping on address change",
    ),
    (
        "boundary",
        "confirmed",
        "A 999.99 order does not meet a 1000 minimum and amounts use decimal arithmetic",
    ),
    (
        "payment_behavior",
        "confirmed",
        "The server creates an order draft in pending-payment and the verified webhook is authoritative",
    ),
    (
        "payment_behavior",
        "confirmed",
        "Duplicate webhook event IDs are idempotent and duplicate finalization is rejected",
    ),
    (
        "payment_behavior",
        "confirmed",
        "A pending gateway state is distinct from failure and a timeout does not imply payment failure",
    ),
    (
        "concurrency",
        "confirmed",
        "Inventory is reserved for fifteen minutes with concurrency protection around finalization",
    ),
    (
        "recovery_behavior",
        "unresolved",
        "Reconciliation when the reservation expires during a pending payment is not settled",
    ),
    (
        "state_transition",
        "confirmed",
        "No edit after confirmation and cancellation is allowed until the order is packed",
    ),
    (
        "business_rule",
        "confirmed",
        "Returns are per item and per seller, and the backend exclusion list wins over the UI",
    ),
    (
        "recovery_behavior",
        "confirmed",
        "A failed refund moves to action-required with an internal alert and the customer sees a delay",
    ),
    (
        "api_contract",
        "confirmed",
        "429 is returned with Retry-After and login and coupon limits are stricter than search",
    ),
    (
        "authorization",
        "confirmed",
        "Ownership is enforced and 404 is returned so another user's order is not revealed",
    ),
    (
        "security",
        "confirmed",
        "Payment fields are masked and passwords, card data and secrets are never logged",
    ),
    (
        "accessibility",
        "confirmed",
        "Keyboard navigation, visible focus, labels, contrast, and errors not conveyed by colour alone",
    ),
    (
        "browser_support",
        "confirmed",
        "Current Android Chrome and iOS Safari are supported on responsive web",
    ),
    (
        "boundary",
        "confirmed",
        "The current product price is authoritative at checkout unless a documented price lock applies",
    ),
    (
        "ambiguity",
        "unresolved",
        "The exact return-window cut-off is undecided between delivery timestamp and end of day",
    ),
)


def spread_citations(segment_ids: list[str], count: int) -> list[list[str]]:
    """Deal `segment_ids` round-robin onto `count` findings.

    Two properties the service now depends on, and neither hard-codes which
    turn said what:

    * **every** segment is cited by exactly one finding, so a scripted answer
      accounts for its whole chunk and `segments_for_second_look` finds nothing
      to re-read — a fixture that left holes would make every service test
      consume an extra, unscripted call;
    * every finding carries at least one citation even when there are more
      findings than segments, which the short Hinglish and Tamil fixtures hit.
    """
    if not segment_ids or count < 1:
        return [[] for _ in range(max(count, 0))]
    dealt: list[list[str]] = [[] for _ in range(count)]
    for position, segment_id in enumerate(segment_ids):
        dealt[position % count].append(segment_id)
    # More findings than segments: the leftovers reuse one, so none is uncited.
    for index, refs in enumerate(dealt):
        if not refs:
            refs.append(segment_ids[index % len(segment_ids)])
    return dealt


def english_evidence_batch(segment_ids: list[str]) -> dict[str, Any]:
    """An extraction response covering `ENGLISH_FINDINGS`.

    Citations are spread deterministically across the chunk's segments, so
    every finding carries a real reference without the fixture hard-coding
    which turn said what.
    """
    dealt = spread_citations(segment_ids, len(ENGLISH_FINDINGS))
    return {
        "evidence": [
            evidence_item(
                f"ev_{index}",
                category,
                standing,
                statement,
                dealt[index],
                **({"open_question": "pending confirmation"} if standing == "unresolved" else {}),
            )
            for index, (category, standing, statement) in enumerate(ENGLISH_FINDINGS)
        ]
    }


def batch_for(segment_ids: list[str], findings: tuple[tuple[str, str, str], ...]) -> dict[str, Any]:
    """An extraction response for an arbitrary finding list."""
    dealt = spread_citations(segment_ids, len(findings))
    return {
        "evidence": [
            evidence_item(
                f"ev_{index}",
                category,
                standing,
                statement,
                dealt[index],
                **({"open_question": "pending confirmation"} if standing == "unresolved" else {}),
            )
            for index, (category, standing, statement) in enumerate(findings)
        ]
    }


def empty_batch() -> dict[str, Any]:
    """What a chunk of pure greetings should return."""
    return {"evidence": []}


#: The ids the real run's chunk-1 extraction got wrong, kept verbatim from the
#: capture file so the regression is pinned to what actually happened:
#:
#:   EV-054:   cites a segment as inferred without an `inference_reason`
#:   EV-062:   cites a segment as inferred without an `inference_reason`
#:   EV-064-1: cites a segment as inferred without an `inference_reason`
#:
#: Note the model's own id style — not the fixtures' `ev_N` — which is why the
#: splice matches on whatever id the extractor minted rather than on a format.
REAL_DEFECTIVE_EVIDENCE_IDS: tuple[str, ...] = ("EV-054", "EV-062", "EV-064-1")


#: A segment that belongs to no chunk, so a citation naming it is schema-legal
#: but rejected by `_check_evidence_citations`. Segment IDs are deliberately not
#: enumerated in the extraction schema — closing them over a chunk would make
#: the schema grow with the evidence, which the provider has rejected twice — so
#: this is the defect class the targeted repair still exists for.
FOREIGN_SEGMENT_ID = "seg_zzzzzz_0001"


def foreign_citation_defect(
    segment_ids: list[str], *, correct: int = 12
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...], tuple[str, ...]]:
    """A usable batch spoiled by three citations pointing outside the chunk.

    Same shape and the same contract as `inference_reason_defect` — `(rejected,
    corrected, defective_ids, intact_ids)` — but a defect the *schema* cannot
    catch, which is what the targeted repair is for. Unjustified inference used
    to be in this category and no longer is: `build_evidence_model` makes it
    unrepresentable, so a fixture built on it never reaches the citation check.
    """
    findings = ENGLISH_FINDINGS[:correct]
    dealt = spread_citations(segment_ids, len(findings))
    intact = [
        evidence_item(f"EV-{index:03d}", category, standing, statement, dealt[index])
        for index, (category, standing, statement) in enumerate(findings)
    ]

    def broken(evidence_id: str) -> dict[str, Any]:
        return evidence_item(
            evidence_id,
            "business_rule",
            "confirmed",
            f"A requirement attributed to {FOREIGN_SEGMENT_ID}.",
            [FOREIGN_SEGMENT_ID],
        )

    def fixed(evidence_id: str) -> dict[str, Any]:
        item = broken(evidence_id)
        item["source_refs"] = [ref(segment_ids[0])]
        return item

    rejected = {"evidence": [*intact, *(broken(i) for i in REAL_DEFECTIVE_EVIDENCE_IDS)]}
    corrected = {"evidence": [fixed(i) for i in REAL_DEFECTIVE_EVIDENCE_IDS]}
    return (
        rejected,
        corrected,
        REAL_DEFECTIVE_EVIDENCE_IDS,
        tuple(item["evidence_id"] for item in intact),
    )


def inference_reason_defect(
    segment_ids: list[str], *, correct: int = 12
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...], tuple[str, ...]]:
    """The old unjustified-inference shape, now unrepresentable.

    Kept to *prove* that: `build_evidence_model` rejects this batch before the
    citation check ever sees it. A test that wants a citation defect the schema
    cannot catch uses `foreign_citation_defect` instead.

    Returns `(rejected, corrected, defective_ids, intact_ids)`:

    * `rejected` — one chunk's extraction response: `correct` perfectly good
      findings plus the three that cite a segment as `inferred` with no
      `inference_reason`. The usable-apart-from-a-few shape is the whole point;
      regenerating all of it to fix three strings is what hit MAX_TOKENS.
    * `corrected` — what a targeted repair should return: those three findings
      and nothing else, same ids, now carrying a reason.
    * `defective_ids` / `intact_ids` — so a test can assert which ids the repair
      prompt names and which it must leave alone.
    """
    findings = ENGLISH_FINDINGS[:correct]
    dealt = spread_citations(segment_ids, len(findings))
    intact = [
        evidence_item(f"EV-{index:03d}", category, standing, statement, dealt[index])
        for index, (category, standing, statement) in enumerate(findings)
    ]
    cited = segment_ids[0]

    def broken(evidence_id: str) -> dict[str, Any]:
        item = evidence_item(
            evidence_id,
            "business_rule",
            "confirmed",
            f"A requirement established in {cited}.",
            [],
        )
        # An inferred citation with no `inference_reason`: valid against the
        # schema, rejected by the service's citation rule.
        item["source_refs"] = [ref(cited, "inferred")]
        return item

    def fixed(evidence_id: str) -> dict[str, Any]:
        item = broken(evidence_id)
        item["inference_reason"] = "follows from the statement in the cited segment"
        return item

    rejected = {"evidence": [*intact, *(broken(i) for i in REAL_DEFECTIVE_EVIDENCE_IDS)]}
    corrected = {"evidence": [fixed(i) for i in REAL_DEFECTIVE_EVIDENCE_IDS]}
    return (
        rejected,
        corrected,
        REAL_DEFECTIVE_EVIDENCE_IDS,
        tuple(item["evidence_id"] for item in intact),
    )


def flow_for(evidence: list[Any], *, name: str = "Reconstructed flow") -> dict[str, Any]:
    """A flow that represents every finding in `evidence`, by category.

    Stands in for a model that read the findings properly: each one becomes a
    claim of a shape the audit accepts, citing that finding's own segments. Not
    a fixed artifact — it is derived from the evidence, so a changed fixture
    cannot leave a stale flow silently passing.
    """
    from app.flow.transcript import CATEGORY_PRIMARY_CLAIM, ClaimKind

    screens: dict[str, dict[str, Any]] = {}
    rules: list[dict[str, Any]] = []

    def screen_of(screen_id: str) -> dict[str, Any]:
        if screen_id not in screens:
            screens[screen_id] = {
                "screen_id": screen_id,
                "name": screen_id.replace("-", " ").title(),
                "elements": [],
                "actions": [],
                "rules": [],
                "source_refs": [],
            }
        return screens[screen_id]

    main = screen_of("main")
    for item in evidence:
        refs = [ref(segment_id) for segment_id in sorted(item.segment_ids)]
        # Routed on the kind this category *names*, not on the set of kinds the
        # audit will accept. Those are no longer the same thing: the four
        # structural categories are now mutually satisfiable, so the accepted
        # set is not a discriminator and using it put every structural finding
        # in the same bucket — which silently emptied `actions`.
        primary = CATEGORY_PRIMARY_CLAIM.get(item.category)
        if primary is ClaimKind.SCREEN:
            target = screen_of(f"screen-{item.evidence_id}")
            target["source_refs"] = refs
        elif primary in (ClaimKind.ELEMENT, ClaimKind.VALIDATION):
            main["elements"].append(
                {
                    "element_id": f"el-{item.evidence_id}",
                    "label": item.normalized_statement[:60],
                    "element_type": "control",
                    "source_refs": refs,
                }
            )
        elif primary in (ClaimKind.ACTION, ClaimKind.NAVIGATION):
            main["actions"].append(
                {
                    "action_id": f"act-{item.evidence_id}",
                    "description": item.normalized_statement,
                    "source_refs": refs,
                }
            )
        else:
            rules.append(
                {
                    "rule_id": f"rule-{item.evidence_id}",
                    "description": item.normalized_statement,
                    "source_refs": refs,
                }
            )

    first = min(evidence[0].segment_ids)
    if not main["source_refs"]:
        main["source_refs"] = [ref(first)]
    for screen in screens.values():
        if not screen["source_refs"]:
            screen["source_refs"] = [ref(first)]

    return {
        "schema_version": 1,
        "name": name,
        "entry_screen_id": "main",
        "screens": list(screens.values()),
        "navigation": [],
        "rules": rules,
        "source_refs": [ref(first)],
    }


def draft_for(evidence: list[Any], **kwargs: Any) -> dict[str, Any]:
    """`flow_for` as the *first* synthesis stage returns it: no navigation.

    The transcript path asks for screens, elements, actions and rules first, then
    for navigation against a schema narrowed to the IDs this stage declared. A
    `FlowDraft` has no `navigation` field at all — omitting it is what stops the
    model volunteering edges before those IDs exist.
    """
    draft = flow_for(evidence, **kwargs)
    draft.pop("navigation", None)
    return draft


def navigation_for(edges: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """What the navigation stage returns. Empty is the common honest answer.

    The fixtures' flows declare no multi-screen journey, so there is usually
    nothing to connect; `transcript_navigation` builds a real edge where a test
    needs one.
    """
    return {"navigation": list(edges or [])}


def transcript_navigation(
    from_screen: str, to_screen: str, segment_id: str, *, action_id: str | None = None
) -> dict[str, Any]:
    """One navigation edge, cited, for the navigation stage's response."""
    edge: dict[str, Any] = {
        "from_screen_id": from_screen,
        "to_screen_id": to_screen,
        "action_id": action_id,
        "source_refs": [ref(segment_id)],
    }
    return edge


def synthesis_script(evidence: list[Any], *, drop: int = 0, **kwargs: Any) -> list[Any]:
    """The two responses one transcript synthesis consumes, in order.

    `drop` leaves the last `drop` findings unrepresented, as `flow_missing` did,
    so a coverage-repair test still has a gap to repair.
    """
    body = flow_missing(evidence, drop=drop, **kwargs) if drop else flow_for(evidence, **kwargs)
    body.pop("navigation", None)
    return [body, navigation_for()]


def flow_missing(evidence: list[Any], *, drop: int = 1, **kwargs: Any) -> dict[str, Any]:
    """A flow that leaves the last `drop` findings unrepresented."""
    return flow_for(evidence[:-drop], **kwargs)


def no_additions() -> dict[str, Any]:
    """An additions response that adds nothing.

    What the representation stage receives when the model has nothing further to
    offer for a batch. The stage stops rather than re-asking an identical
    question, and the completeness gate then reports the gap.
    """
    return {"rules": [], "screen_patches": [], "new_screens": []}


def additions_for(evidence: list[Any]) -> dict[str, Any]:
    """A targeted-repair response representing `evidence` as rules."""
    return {
        "rules": [
            {
                "rule_id": f"rule-{item.evidence_id}",
                "description": item.normalized_statement,
                "source_refs": [ref(s) for s in sorted(item.segment_ids)],
            }
            for item in evidence
        ],
        "screen_patches": [],
        "new_screens": [],
    }


def merged_evidence(batches: list[dict[str, Any]]) -> list[Any]:
    """Run fixture batches through the real merge, as the service would."""
    from app.flow.transcript import merge_evidence

    return merge_evidence(TranscriptEvidenceBatch.model_validate(b) for b in batches)


def transcript_script(segments: list[Any]) -> list[Any]:
    """Every response one transcript run consumes: evidence per chunk, then the flow.

    Derived from the segments so a harness can drive the transcript path without
    knowing the conversation's content: each chunk reports a small, fixed set of
    findings against its own segments, and the flow is generated from the merge.
    """
    from app.flow.transcript import chunk_segments

    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    return [*batches, *synthesis_script(merged_evidence(batches))]
