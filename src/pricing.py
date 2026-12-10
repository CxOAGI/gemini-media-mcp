"""Embedded pricing and cost accounting for every model this server can call.

The point of this module is that a caller can ask "what will this cost?"
*before* spending money (``estimate_image_cost`` / ``estimate_video_cost``),
and "what did that cost?" *after* the call returns
(``actual_image_cost`` / ``actual_video_cost``), without the server ever
touching the network. Prices are embedded as constants, verified against
Google's published pricing pages on ``PRICING_AS_OF``.

Sourcing and accuracy
---------------------
Every number below comes from an official Google pricing page; the URL is
recorded on each pricing record's ``source`` field and collected in
``PRICING_SOURCES``. Nothing is inferred from third-party summaries. A model
with no confirmed price is simply absent from the tables, and every public
entry point returns ``None`` for it rather than guessing.

That provenance travels with the money: every ``CostEstimate`` carries the
``source`` URL it was priced from, plus a ``source_note`` for the rates whose
sourcing needs a sentence of explanation (see the Vertex assumption below).
``cost_to_dict`` publishes both, so a caller who is quoted a figure over MCP
can open the page it came from instead of taking the number on trust.

Documented assumptions (each one is a place where the sources are thinner
than we would like):

* **Vertex AI vs Gemini Developer API.** The image-model token rates are
  published identically on both the Gemini Developer API pricing page and the
  Vertex AI generative-AI pricing page, so one table covers both. Veo runs on
  Vertex AI only (Google switched it off on the Gemini Developer API on
  2026-10-22 and removed it from that pricing page), so its rates are sourced
  to the Vertex AI page. That page lists them in a unit it labels "count";
  the figures equal the per-second rates the Gemini Developer API page
  published until the removal, and they are applied per second here.
* **Tier.** Everything here is the *Standard* paid tier. Google's Batch tier
  is exactly half price for these models (``BATCH_PRICE_MULTIPLIER``), but
  this server never issues batch requests, so batch rates are not applied
  automatically.
* **Free tier.** There is none for any model in this module: the Gemini
  Developer API pricing page lists "Not available" in the free-tier column
  for every image model and the omni models, and Veo runs only on
  Vertex AI, which has no free tier. So a paid-tier price is
  always the right price here, and there is no free-tier branch to model.
* **Audio.** The Veo rates here are the "Video + Audio generation" rows.
  The Vertex AI page also lists lower "Video generation" rates without
  audio, which this module does not apply: ``include_audio=False`` does not
  reduce the estimate, so a silent render is quoted above what it bills —
  the direction a quote may err in. It only changes the wording of
  ``CostEstimate.detail``.
* **Input tokens.** A pre-flight estimate cannot know how long the prompt
  will be, so ``estimate_image_cost`` prices output only unless the caller
  passes ``reference_images``/``input_text_tokens``. The post-hoc
  ``actual_image_cost`` prices reported input tokens exactly.

Money handling
--------------
All arithmetic is done in full float precision and rounding happens only in
``format_cost``, at the presentation boundary. Summing many small beats
(``sum_costs``) therefore does not accumulate rounding error.

Superseded model IDs
--------------------
``src.image`` reroutes retired/sunset image IDs to a live replacement before
calling the API, which means the *replacement* is what actually gets billed.
This module imports that same table (``_MODEL_SHUTDOWNS``) instead of
duplicating it, so a price quoted for
``imagen-4.0-generate-001`` is the price of the model that really runs. The
same applies to the Veo ID translation in ``src.video``: the Gemini Developer
API serves Veo under ``-preview`` IDs, and ``generate_video`` reports the
translated ID back to the caller, so both spellings resolve to one price. And
the retired ``gemini-omni-1.1-flash``, in either backend's spelling, runs on
``gemini-omni-1.2-flash`` (``src.omni.canonical_omni_model``), so it prices as
1.2 and has no table of its own.
"""

import datetime
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, get_args

from .image import (
    _MODEL_SHUTDOWNS,
    _SUPERSEDED_DEFAULT_TARGET,
    NANO_BANANA_3_OUTPUT_TOKENS,
    ImageModel,
    RetiredImageModel,
    svg_layer_size,
)
from .omni import (
    OMNI_1_2_MODEL,
    OMNI_MODEL,
    OMNI_MODEL_ALIASES,
    canonical_omni_model,
    is_omni_model,
    omni_spec,
)
from .video import _CANONICAL_VIDEO_MODEL_IDS, VideoModel

# Date on which every price in this module was verified against the sources
# below. Bump it (and re-check the tables) whenever these are refreshed —
# callers surface it so a stale figure is visible rather than silent.
#
# Re-read in full on 2026-10-26, when the understanding-model rows were added
# for the virtual director: the three image rows on both pricing pages, the two
# Veo tiers on the Vertex AI page (Google removed Veo from the Gemini Developer
# API page after switching it off there on 2026-10-22), gemini-omni-1.1-flash
# (retired here since; its ID prices as 1.2), and the understanding rows on
# both pages. The omni preview's row is gone now that its endpoint is off; its
# record keeps the figures last published, which were the same row as 1.1's.
# Anything automated reads the as-of date a cost REPORTS, so prose
# alone can never move it: a per-record note claiming a later verification
# than the date that record reports is a contradiction, not a refinement.
#
# This is the date of the last FULL re-read. A record verified on its own
# afterwards (a model that launched since) carries that date in its own
# `as_of`, and costs priced from it report that date instead. Bumping this
# field for one new table would claim every other table was re-checked that
# day too, which nobody did.
PRICING_AS_OF = "2026-10-26"

# gemini-omni-1.2-flash's generation and upscale rates, read on the Gemini
# Developer API pricing page when the model launched (the record's
# source_note: "Omni 1.2 rates verified November 6, 2026").
_OMNI_1_2_PRICING_AS_OF = "2026-11-06"

# gemini-nano-banana-3's rates, read on both pricing pages the day it
# launched, and gemini-nano-banana-2.1's, read beside them. (2.1 launched on
# 2026-10-06, before the last full re-read, but its rows were not added
# then.)
_NANO_BANANA_PRICING_AS_OF = "2026-12-08"

# Upscaling runs on Vertex AI only, yet its rates were read on the Gemini
# Developer API page, so the source alone does not say whether they hold
# where the upscale runs.
_OMNI_UPSCALE_SOURCE_NOTE = (
    "Omni 1.2's upscale token rates, read on the Gemini Developer API pricing "
    "page; upscaling runs on Vertex AI only, and these rates have not been "
    "confirmed against the Vertex AI pricing page."
)

PRICING_SOURCES: dict[str, str] = {
    "gemini_api": "https://ai.google.dev/gemini-api/docs/pricing",
    "vertex_ai": "https://cloud.google.com/vertex-ai/generative-ai/pricing",
}

# Every embedded rate below was read from the Gemini Developer API pricing
# page; the image rates were additionally cross-checked against the Vertex AI
# page (PRICING_SOURCES["vertex_ai"]), which publishes the same numbers.
_SRC_GEMINI_API = PRICING_SOURCES["gemini_api"]
_SRC_VERTEX_AI = PRICING_SOURCES["vertex_ai"]

# Per-rate provenance notes. ``source`` answers "where did this number come
# from?"; these answer the follow-up question a caller on the *other* backend
# has to ask — "does it hold for me too?" — using only what the pages
# themselves say. A rate whose source page tells the whole story carries no
# note, so a note always means "read this before you trust the figure".
_IMAGE_SOURCE_NOTE = (
    "The same token rates are published on the Vertex AI pricing page "
    f"({_SRC_VERTEX_AI}), so this rate applies on either backend."
)
_VEO_SOURCE_NOTE = (
    "Confirmed on the Vertex AI pricing page, the only backend Veo runs on, as "
    'its "Video + Audio generation" rate in a unit the page labels '
    '"count"; the figure equals the per-second rate the Gemini Developer '
    "API pricing page published before Google removed Veo from it. The "
    "page's lower video-only rate is not applied, so a render with "
    "include_audio=False is quoted above its bill."
)

# Google's Batch tier is half the Standard tier for every model priced here.
# Exposed for callers that batch on their own; this server does not.
BATCH_PRICE_MULTIPLIER = 0.5

# Tokens are quoted per million everywhere in Google's tables.
_TOKENS_PER_MILLION = 1_000_000.0


@dataclass(frozen=True)
class CostEstimate:
    """A priced media operation.

    Attributes:
        usd: Total cost in US dollars, unrounded.
        is_estimate: True for a pre-flight estimate, False when the figure was
            derived from usage the API actually reported (token counts, or the
            effective duration of a rendered clip).
        unit: The billing unit the figure is built from — "image",
            "second-of-video", "token", or "mixed" for an aggregate.
        detail: Human-readable one-liner, e.g.
            "2 images @ 2K on gemini-nano-banana-3".
        breakdown: Component values. Keys ending in ``_usd`` are dollars, keys
            ending in ``_tokens`` are token counts, and ``seconds`` /
            ``images`` are plain quantities. Never rounded.
        source: URL of the pricing page the rate behind ``usd`` was read from.
            ``None`` means "no single honest answer": an aggregate whose
            components were priced from different pages, or a cost assembled
            outside this module. Never guessed — an unpriced model yields
            ``None`` for the whole estimate, not a sourceless one.
        source_note: One-line qualifier a reader needs before checking the
            figure against ``source`` (e.g. that the other backend's rate is
            assumed rather than confirmed). ``None`` when the source page
            stands on its own, or when components disagree.
        as_of: ISO date the rates behind ``usd`` were last verified, when
            that is later than ``PRICING_AS_OF`` (a table verified on its
            own, after the last full re-read). ``None`` means
            ``PRICING_AS_OF``; ``cost_to_dict`` reports whichever applies.
    """

    usd: float
    is_estimate: bool
    unit: str
    detail: str
    breakdown: dict[str, float]
    # Defaulted so callers that build a CostEstimate positionally or by
    # keyword (src.routing assembles multi-render plan quotes itself) keep
    # working; they simply report no provenance rather than a borrowed one.
    source: str | None = None
    source_note: str | None = None
    as_of: str | None = None


@dataclass(frozen=True)
class ImageModelPricing:
    """Token rates and per-image token counts for one image model.

    Google bills image models purely per token; the familiar "$0.067 per 1K
    image" figures are derived from a fixed output-token count per resolution.
    Storing the token counts rather than the rounded dollar figures keeps this
    table exactly consistent with what the API meters.

    Attributes:
        input_usd_per_mtok: USD per 1M input tokens (text and image).
        output_text_usd_per_mtok: USD per 1M text/thinking output tokens.
        output_image_usd_per_mtok: USD per 1M image output tokens.
        tokens_per_input_image: Tokens charged for each input/reference image.
        output_tokens_by_size: Output image tokens per supported size.
        default_size: Size the model falls back to when asked for one it
            cannot produce (``src.image`` warns and sends at the default).
        source: URL the numbers were read from.
        source_note: Optional one-liner about how far ``source`` can be
            trusted for a caller on the other backend; travels onto every
            ``CostEstimate`` priced from this record.
        as_of: ISO date this record was verified, when it was verified on its
            own after ``PRICING_AS_OF`` (a model that launched after the last
            full re-read). ``None`` means ``PRICING_AS_OF``. Travels onto every
            ``CostEstimate`` priced from this record.
    """

    input_usd_per_mtok: float
    output_text_usd_per_mtok: float
    output_image_usd_per_mtok: float
    tokens_per_input_image: int
    output_tokens_by_size: Mapping[str, int]
    default_size: str
    source: str
    source_note: str | None = None
    as_of: str | None = None

    def usd_per_image(self, image_size: str) -> float | None:
        """Return the output cost of one image at ``image_size``, or None."""
        tokens = self.output_tokens_by_size.get(image_size)
        if tokens is None:
            return None
        return tokens * self.output_image_usd_per_mtok / _TOKENS_PER_MILLION


@dataclass(frozen=True)
class VideoModelPricing:
    """Per-second (and, where published, per-token) rates for one video model.

    Attributes:
        usd_per_second_by_resolution: USD per second of output video, keyed by
            normalized resolution. A resolution the model cannot produce is
            absent rather than priced.
        audio_included: True when the published rate already covers natively
            generated audio and no audio-free rate exists.
        output_video_usd_per_mtok: USD per 1M video output tokens, when Google
            publishes token-level billing for the model (Omni does; Veo does
            not).
        tokens_per_second: Video output tokens metered per second, when
            published. Google publishes exactly one such figure per omni model
            and pins it to 720p ("5,792 tokens per second of 720p video"), so
            on a model with a real resolution parameter this is the 720p rate
            specifically, NOT a constant across resolutions — see
            ``tokens_per_second_by_resolution`` on the published record.
        output_text_usd_per_mtok: USD per 1M text output tokens, when the
            model can also emit text.
        input_usd_per_mtok: USD per 1M input tokens, when published.
        fixed_resolution: Set when the model only ever emits one resolution,
            so a differing request is priced at what is actually rendered.
        source: URL the numbers were read from.
        source_note: Optional one-liner about how far ``source`` can be
            trusted for a caller on the other backend; travels onto every
            ``CostEstimate`` priced from this record.
        as_of: ISO date this record was verified, when it was verified on its
            own after ``PRICING_AS_OF`` (a model that launched after the last
            full re-read). ``None`` means ``PRICING_AS_OF``. Travels onto every
            ``CostEstimate`` priced from this record.
    """

    usd_per_second_by_resolution: Mapping[str, float]
    audio_included: bool
    source: str
    source_note: str | None = None
    output_video_usd_per_mtok: float | None = None
    tokens_per_second: int | None = None
    output_text_usd_per_mtok: float | None = None
    input_usd_per_mtok: float | None = None
    fixed_resolution: str | None = None
    as_of: str | None = None


# ---------------------------------------------------------------------------
# Image pricing
# ---------------------------------------------------------------------------
#
# Source: https://ai.google.dev/gemini-api/docs/pricing (image models) and the
# matching rows + footnotes on
# https://cloud.google.com/vertex-ai/generative-ai/pricing, verified
# 2026-08-03. Both pages quote the same token rates. The footnotes give the
# per-resolution output token counts reproduced below, e.g.: "Gemini 3.1 Flash
# Image charges 1120 tokens per input image, with output image costs scaling
# by resolution: 747 tokens ($0.045) for 512 ..., 1120 tokens ($0.067) for
# 1K ..., 1680 tokens ($0.101) for 2K ..., and 2,520 tokens ($0.15) for 4K".
#
# gemini-nano-banana-3 and gemini-nano-banana-2.1 were read on 2026-12-08 from
# both pages, which agree: $1.50 input, $7.50 text and thinking output and
# $30.00 image output per 1M tokens, 1120 tokens per input image, and output
# images of 1120 tokens ($0.0336) at 1K, 1680 ($0.0504) at 2K and 3780
# ($0.113) at 4K. Nano Banana 3 alone adds 8K at 11340 tokens ($0.3402). The
# Vertex AI footnote adds: "Each layer in Layer decomposition and SVG Layering
# features count as separate images."
_NANO_BANANA_OUTPUT_TOKENS = {
    size: tokens for size, tokens in NANO_BANANA_3_OUTPUT_TOKENS.items() if size != "8K"
}

_IMAGE_PRICING: dict[str, ImageModelPricing] = {
    "gemini-nano-banana-3": ImageModelPricing(
        input_usd_per_mtok=1.50,
        output_text_usd_per_mtok=7.50,
        output_image_usd_per_mtok=30.00,
        tokens_per_input_image=1120,
        output_tokens_by_size=NANO_BANANA_3_OUTPUT_TOKENS,
        default_size="1K",
        source=_SRC_GEMINI_API,
        source_note=_IMAGE_SOURCE_NOTE,
        as_of=_NANO_BANANA_PRICING_AS_OF,
    ),
    "gemini-nano-banana-2.1": ImageModelPricing(
        input_usd_per_mtok=1.50,
        output_text_usd_per_mtok=7.50,
        output_image_usd_per_mtok=30.00,
        tokens_per_input_image=1120,
        output_tokens_by_size=_NANO_BANANA_OUTPUT_TOKENS,
        default_size="1K",
        source=_SRC_GEMINI_API,
        source_note=_IMAGE_SOURCE_NOTE,
        as_of=_NANO_BANANA_PRICING_AS_OF,
    ),
    "gemini-3.1-flash-image": ImageModelPricing(
        input_usd_per_mtok=0.50,
        output_text_usd_per_mtok=3.00,
        output_image_usd_per_mtok=60.00,
        tokens_per_input_image=1120,
        # 747/1120/1680/2520 tokens -> $0.0448/$0.0672/$0.1008/$0.1512.
        output_tokens_by_size={"512": 747, "1K": 1120, "2K": 1680, "4K": 2520},
        default_size="1K",
        source=_SRC_GEMINI_API,
        source_note=_IMAGE_SOURCE_NOTE,
    ),
    "gemini-3.1-flash-lite-image": ImageModelPricing(
        input_usd_per_mtok=0.25,
        output_text_usd_per_mtok=1.50,
        output_image_usd_per_mtok=30.00,
        tokens_per_input_image=1120,
        # 1K-only model (mirrors _IMAGE_SIZE_SUPPORT in src/image.py):
        # 1120 tokens -> $0.0336.
        output_tokens_by_size={"1K": 1120},
        default_size="1K",
        source=_SRC_GEMINI_API,
        source_note=_IMAGE_SOURCE_NOTE,
    ),
    "gemini-3-pro-image": ImageModelPricing(
        input_usd_per_mtok=2.00,
        output_text_usd_per_mtok=12.00,
        output_image_usd_per_mtok=120.00,
        tokens_per_input_image=560,
        # 1K and 2K bill identically (1120 tokens -> $0.1344); 4K is 2000
        # tokens -> $0.24.
        output_tokens_by_size={"1K": 1120, "2K": 1120, "4K": 2000},
        default_size="1K",
        source=_SRC_GEMINI_API,
        source_note=_IMAGE_SOURCE_NOTE,
    ),
}

# ---------------------------------------------------------------------------
# Video pricing
# ---------------------------------------------------------------------------
#
# Source: https://cloud.google.com/vertex-ai/generative-ai/pricing (Veo
# table, "Video + Audio generation" rows), read 2026-10-26: 720p/1080p/4K at
# $0.40/$0.40/$0.60 for Veo 3.1 and $0.10/$0.12/$0.30 for Veo 3.1 Fast. The
# same figures were last confirmed per second on the Gemini Developer API
# pricing page on 2026-10-20, before Google removed Veo from it (see the
# module docstring).
_OMNI_VIDEO_TOKENS_PER_SECOND = 5792
_OMNI_VIDEO_USD_PER_MTOK = 17.50
# Omni 1.2's video output rate, per 1M tokens: one figure for its render
# table and its upscale prices alike.
_OMNI_1_2_VIDEO_USD_PER_MTOK = 12.0

# The preview model's row on the pricing page, before its switch-off removed
# it: input $1.50 / 1M tokens, text output $9.00, video output $17.50, and the footnote
# "Billing is based on total output token consumption, calculated at a rate of
# 5,792 tokens per second of 720p video."
_OMNI_INPUT_USD_PER_MTOK = 1.50
_OMNI_OUTPUT_TEXT_USD_PER_MTOK = 9.00


def _omni_usd_per_second(tokens_per_second: float) -> float:
    """USD per second of omni output video at a given token rate.

    Derived rather than hard-coded so the per-second and per-token paths can
    never disagree.
    """
    return tokens_per_second * _OMNI_VIDEO_USD_PER_MTOK / _TOKENS_PER_MILLION


_VIDEO_PRICING: dict[str, VideoModelPricing] = {
    "veo-3.1-generate-001": VideoModelPricing(
        usd_per_second_by_resolution={"720p": 0.40, "1080p": 0.40, "4K": 0.60},
        audio_included=True,
        source=_SRC_VERTEX_AI,
        source_note=_VEO_SOURCE_NOTE,
    ),
    "veo-3.1-fast-generate-001": VideoModelPricing(
        usd_per_second_by_resolution={"720p": 0.10, "1080p": 0.12, "4K": 0.30},
        audio_included=True,
        source=_SRC_VERTEX_AI,
        source_note=_VEO_SOURCE_NOTE,
    ),
    OMNI_MODEL: VideoModelPricing(
        # Omni is billed per output token: "5,792 tokens per second of 720p
        # video" at $17.50 per 1M video output tokens, i.e. ~$0.10/second.
        # Derived rather than hard-coded so the per-second and per-token
        # paths can never disagree.
        usd_per_second_by_resolution={
            "720p": _omni_usd_per_second(_OMNI_VIDEO_TOKENS_PER_SECOND)
        },
        audio_included=True,
        output_video_usd_per_mtok=_OMNI_VIDEO_USD_PER_MTOK,
        tokens_per_second=_OMNI_VIDEO_TOKENS_PER_SECOND,
        output_text_usd_per_mtok=_OMNI_OUTPUT_TEXT_USD_PER_MTOK,
        input_usd_per_mtok=_OMNI_INPUT_USD_PER_MTOK,
        # Omni always renders 720p (see src/omni.py), so any other request is
        # still billed at the 720p rate.
        fixed_resolution="720p",
        source=_SRC_GEMINI_API,
        # Stated explicitly rather than left null: the other rates carry a
        # cross-backend note, and a silent gap here reads as an oversight.
        # Neither pricing page says how omni's token rates apply on the other
        # backend, so no such claim is made.
        source_note=(
            "Rates confirmed on the Gemini Developer API pricing page. Neither "
            "page states how omni's token rates apply on the other backend, so "
            "no cross-backend equivalence is claimed."
        ),
    ),
    OMNI_1_2_MODEL: VideoModelPricing(
        usd_per_second_by_resolution={
            resolution: tokens * _OMNI_1_2_VIDEO_USD_PER_MTOK / _TOKENS_PER_MILLION
            for resolution, tokens in {
                "360p": 1931,
                "720p": 5792,
                "1080p": 8688,
                "4K": 17376,
            }.items()
        },
        audio_included=True,
        output_video_usd_per_mtok=_OMNI_1_2_VIDEO_USD_PER_MTOK,
        tokens_per_second=5792,
        output_text_usd_per_mtok=9.0,
        input_usd_per_mtok=1.5,
        source=_SRC_GEMINI_API,
        source_note="Omni 1.2 rates verified November 6, 2026; 1080p and 4K include upsampling.",
        # Verified on its own, after the last full re-read (PRICING_AS_OF):
        # 1.2 had not launched on that date, so reporting PRICING_AS_OF for
        # these rates would date them before they existed.
        as_of=_OMNI_1_2_PRICING_AS_OF,
    ),
}

# The `-preview` spellings older Gemini-API Veo renders reported, which the
# tools still accept, price as the `-001` model they name instead of looking
# like an unknown model.
_VIDEO_MODEL_ALIASES: dict[str, str] = dict(_CANONICAL_VIDEO_MODEL_IDS)

# A retired omni ID, in either backend's spelling, runs on its replacement, so
# it prices as the replacement too -- the quote must match what is billed.
_VIDEO_MODEL_ALIASES.update(
    {
        alias: canonical_omni_model(alias)
        for alias in OMNI_MODEL_ALIASES
        if canonical_omni_model(alias) != alias
    }
)

# Durations Veo actually accepts, mirroring src/video.py. Anything else is
# snapped to the nearest of these, so an estimate matches the clip that is
# really billed.
_VEO_ALLOWED_DURATIONS = (4, 6, 8)
_VEO_REFERENCE_DURATION = 8  # reference_to_video is 8s only
_VEO_EXTEND_DURATION = 7  # extend_video outputs exactly 7s

# Omni's shortest render; the longest is each model's own
# (omni_spec(...).max_duration_seconds), 15s on 1.2 and 10s on the preview.
_OMNI_MIN_DURATION = 3

# Image sizes with a published price somewhere in the table. A size outside
# this set is not "unpriced for this model", it is meaningless — so it yields
# None rather than a fallback.
_KNOWN_IMAGE_SIZES = frozenset({"512", "1K", "2K", "4K", "8K"})

# Spellings callers plausibly use for the 512px tier, plus the tolerated
# lowercase 'k' that the API itself rejects.
_IMAGE_SIZE_ALIASES: dict[str, str] = {
    "0.5K": "512",
    "512PX": "512",
    "512P": "512",
}

# Resolution spellings seen across src/video.py ("4K"), the Veo docs ("4k")
# and casual callers.
_RESOLUTION_ALIASES: dict[str, str] = {
    # 360p is the Omni draft tier.
    "360P": "360p",
    "720P": "720p",
    "1080P": "1080p",
    "4K": "4K",
    "2160P": "4K",
}


# ---------------------------------------------------------------------------
# Normalization and model resolution
# ---------------------------------------------------------------------------


def resolve_model_id(model: str) -> str:
    """Return the model ID that will actually be billed for ``model``.

    ``src.image`` reroutes retired and sunset image IDs to a live replacement
    before issuing the call, and ``src.video`` translates Veo IDs per backend.
    Pricing has to follow those rewrites, otherwise a caller pinned to
    ``imagen-4.0-generate-001`` would be quoted nothing at all while their
    account is charged for ``gemini-nano-banana-3``.

    Args:
        model: Any model ID the server accepts, current or superseded.

    Returns:
        The canonical ID whose price applies. Unrecognized IDs are returned
        unchanged so the caller-facing lookup can report them as unpriced.
    """
    model_id = str(model)

    # Same three-way test src/image.py uses, including the imagen-* catch-all
    # for regional or newly-surfaced variants that never made the table.
    if model_id in _MODEL_SHUTDOWNS:
        return _MODEL_SHUTDOWNS[model_id][0]
    if model_id.startswith("imagen"):
        return _SUPERSEDED_DEFAULT_TARGET

    resolved = _VIDEO_MODEL_ALIASES.get(model_id, model_id)
    return canonical_omni_model(resolved) if is_omni_model(resolved) else resolved


def _normalize_image_size(image_size: str | None) -> str | None:
    """Normalize an image-size spelling to a table key, or None if unknown."""
    if image_size is None:
        return None
    key = str(image_size).strip().upper()
    key = _IMAGE_SIZE_ALIASES.get(key, key)
    return key if key in _KNOWN_IMAGE_SIZES else None


def estimate_omni_upscale_cost(
    duration_seconds: float,
    source_resolution: str,
    resolution: str,
    *,
    actual: bool = False,
    measured: bool | None = None,
) -> CostEstimate:
    """Standalone upscaling bills only output tokens for the resolution pair.

    Args:
        duration_seconds: Length of the upscaled video.
        source_resolution: Resolution of the source being upscaled.
        resolution: Resolution the upscale renders at.
        actual: True when ``duration_seconds`` was measured from the rendered
            file. A metered length needs no encoder allowance and is not an
            estimate, the same rule ``actual_video_cost`` follows; anything
            else (a source's length, an upper bound) is flagged as an
            estimate.
        measured: True when ``duration_seconds`` is a measured length, the
            rendered file's or the source's, which upscaling preserves; it
            is priced as measured, with no encoder allowance. Defaults to
            ``actual``. A source measured at 3.03s was quoted at 3.0717s.

    Raises:
        ValueError: The resolution pair is not one Google publishes a rate for.
    """
    source = _normalize_resolution(source_resolution)
    target = _normalize_resolution(resolution)
    rates = {
        ("360p", "720p"): 2896,
        ("360p", "1080p"): 5792,
        ("720p", "1080p"): 2896,
        ("720p", "4K"): 11584,
    }
    tokens = rates.get((source, target)) if source and target else None
    if tokens is None:
        raise ValueError("Upscaling supports 360p to 720p/1080p or 720p to 1080p/4K.")
    if measured is None:
        measured = actual
    seconds = float(duration_seconds)
    allowance = 0.0 if measured else OMNI_ENCODER_ALLOWANCE_SECONDS
    seconds += allowance
    usd_per_second = tokens * _OMNI_1_2_VIDEO_USD_PER_MTOK / _TOKENS_PER_MILLION
    usd = seconds * usd_per_second
    breakdown = {
        "seconds": seconds,
        "usd_per_second": usd_per_second,
        "video_usd": usd,
        "input_usd": 0.0,
        # Tokens are whole; a fractional count (8895.546667) is a projection
        # artefact, not something the bill will show.
        "video_output_tokens": float(round(seconds * tokens)),
    }
    if allowance:
        breakdown["encoder_allowance_seconds"] = allowance
    return CostEstimate(
        usd=usd,
        is_estimate=not actual,
        unit="second-of-video",
        detail=f"{seconds:g}s upscale {source} to {target} on {OMNI_1_2_MODEL}",
        breakdown=breakdown,
        source=_SRC_GEMINI_API,
        source_note=_OMNI_UPSCALE_SOURCE_NOTE,
        # The upscale rates were published with 1.2 and read with its table.
        as_of=_VIDEO_PRICING[OMNI_1_2_MODEL].as_of,
    )


def _normalize_resolution(resolution: str | None) -> str | None:
    """Normalize a video-resolution spelling to a table key, or None."""
    if resolution is None:
        return None
    key = str(resolution).strip().upper()
    return _RESOLUTION_ALIASES.get(key)


# Omni's container duration lands a fraction over the nominal length: a 3s
# request measured 3.01s and a 10s edit measured 10.01s, so every omni quote
# came in just under the metered cost. Tiny per call, but the tools state the
# invariant that a pre-flight may over-state and must never under-state, and a
# 20-beat animatic accrues the shortfall twenty times. One frame at omni's
# 24fps is the smallest principled allowance that clears the observed
# overhang. Veo measured exactly on nominal, so it gets no allowance.
_OMNI_FPS = 24
OMNI_ENCODER_ALLOWANCE_SECONDS = 1.0 / _OMNI_FPS


def quote_duration_for(model: str, duration_seconds: float) -> float:
    """Duration to price a quote at, allowing for encoder overhang.

    Estimates only. A metered cost uses the duration actually measured from
    the rendered file and needs no allowance.

    Args:
        model: Model the quote is for; only the Omni models carry one.
        duration_seconds: Nominal duration being quoted.

    Returns:
        The duration to price, at or above ``duration_seconds``.
    """
    if is_omni_model(resolve_model_id(model)):
        return duration_seconds + OMNI_ENCODER_ALLOWANCE_SECONDS
    return duration_seconds


def snap_video_duration(
    model: str,
    duration_seconds: float,
    generation_mode: str = "text_to_video",
) -> int:
    """Return the duration that will really be rendered (and billed).

    Veo does not honor arbitrary lengths: ``src.video`` snaps the request to
    the nearest of 4/6/8 seconds, forces 8s for reference-to-video and 7s for
    extensions. Omni clamps to [3, the model's maximum]: 15s on 1.2, 10s on
    the preview. Estimating against the *requested*
    duration would therefore quote a price nobody is ever charged, so this
    mirrors that logic exactly.

    Args:
        model: Model ID (superseded/aliased spellings are resolved first).
        duration_seconds: Requested duration.
        generation_mode: One of ``src.video``'s modes.
            ``reference_to_video`` and ``extend_video`` override the Veo snap,
            and ``extend_video`` also lifts Omni's per-render clamp, since an
            extension's output is the assembled clip rather than one render.

    Returns:
        The effective duration in whole seconds.
    """
    model_id = resolve_model_id(model)

    if is_omni_model(model_id):
        if generation_mode == "extend_video":
            # An extension renders the ASSEMBLED clip, which legitimately runs
            # past the per-render maximum — measured: a 3.01s source came back
            # 13.01s, and a chain reaches 40s. Clamping it to 10 here reported
            # $0.3393 for a render that billed $0.4396, a silent 30%
            # under-quote on the one path that exceeds the range.
            return max(_OMNI_MIN_DURATION, round(duration_seconds))
        # src/omni.py rounds then clamps into the documented range.
        clamped = round(duration_seconds)
        return max(
            _OMNI_MIN_DURATION, min(omni_spec(model_id).max_duration_seconds, clamped)
        )

    if generation_mode == "reference_to_video":
        return _VEO_REFERENCE_DURATION
    if generation_mode == "extend_video":
        return _VEO_EXTEND_DURATION

    # Identical expression to src/video.py, ties included: min() keeps the
    # first candidate, so 5.0s snaps down to 4s exactly as the real call does.
    return min(_VEO_ALLOWED_DURATIONS, key=lambda x: abs(x - duration_seconds))


# ---------------------------------------------------------------------------
# Pre-flight estimates
# ---------------------------------------------------------------------------


def estimate_image_cost(
    model: str,
    image_size: str = "1K",
    n: int = 1,
    *,
    reference_images: int = 0,
    input_text_tokens: int = 0,
) -> CostEstimate | None:
    """Estimate the cost of generating ``n`` images before making the call.

    Output image tokens are fully determined by model and resolution, so the
    output half of this estimate is exact. Input tokens are not knowable
    up front, so they are only included when the caller declares them.

    Args:
        model: Image model ID; retired/sunset IDs are priced as the
            replacement that ``src.image`` actually calls.
        image_size: "512", "1K", "2K", "4K" or "8K" (case-insensitive). A size
            the model cannot produce is priced at the model's default size,
            because ``src.image`` drops the unsupported request and lets the
            model render its default.
        n: Number of images.
        reference_images: Input/reference images that will be sent, priced at
            the model's per-input-image token count.
        input_text_tokens: Prompt tokens the caller expects to send.

    Returns:
        A ``CostEstimate`` with ``is_estimate=True``, or None when the model
        or the size is unknown — never a guessed figure.
    """
    model_id = resolve_model_id(model)
    pricing = _IMAGE_PRICING.get(model_id)
    if pricing is None or n < 0 or reference_images < 0 or input_text_tokens < 0:
        return None

    size = _normalize_image_size(image_size)
    if size is None:
        return None

    # A size the model cannot render is not an error here: src/image.py warns
    # and sends the request anyway, so the model's default size is what gets
    # billed. Say so in the detail rather than silently repricing.
    substituted = size not in pricing.output_tokens_by_size
    effective_size = pricing.default_size if substituted else size

    per_image = pricing.usd_per_image(effective_size)
    if per_image is None:
        return None

    output_usd = per_image * n
    input_image_tokens = reference_images * pricing.tokens_per_input_image
    input_usd = (
        (input_image_tokens + input_text_tokens)
        * pricing.input_usd_per_mtok
        / _TOKENS_PER_MILLION
    )

    breakdown: dict[str, float] = {
        "images": float(n),
        "output_image_tokens": float(pricing.output_tokens_by_size[effective_size] * n),
        "output_image_usd": output_usd,
    }
    if input_image_tokens or input_text_tokens:
        breakdown["input_tokens"] = float(input_image_tokens + input_text_tokens)
        breakdown["input_usd"] = input_usd

    detail = f"{n} image{'s' if n != 1 else ''} @ {effective_size} on {model_id}"
    if substituted:
        detail += f" ({image_size} unsupported; priced at the model default)"
    if reference_images:
        detail += f", {reference_images} reference image(s)"

    return CostEstimate(
        usd=output_usd + input_usd,
        is_estimate=True,
        unit="image",
        detail=detail,
        breakdown=breakdown,
        source=pricing.source,
        source_note=pricing.source_note,
        as_of=pricing.as_of,
    )


def output_image_tokens(model: str, image_size: str) -> int | None:
    """Output tokens one image at ``image_size`` bills on ``model``, or None."""
    pricing = _IMAGE_PRICING.get(resolve_model_id(model))
    size = _normalize_image_size(image_size)
    if pricing is None or size is None:
        return None
    return pricing.output_tokens_by_size.get(size)


def estimate_svg_cost(
    model: str, image_size: str | None, *, source_images: int = 0
) -> CostEstimate | None:
    """What a layered SVG is known to cost before the call: a floor.

    The PNG preview is free (0 output image tokens). Each raster layer the
    model generates into the SVG bills as an output image at the size asked
    for, up to 2K; a pure-vector SVG has none. The markup and the model's
    reasoning bill as text. None of those is known before the call, so the
    figure is the image sent to be redrawn, at the per-input-image rate,
    and nothing else. The price of one raster layer is in the breakdown as
    ``usd_per_raster_layer``.

    Args:
        model: The model; only gemini-nano-banana-3 draws SVG.
        image_size: The size asked for; None is the 2K SVG default.
        source_images: Images sent to be redrawn (0 or 1).

    Returns:
        A ``CostEstimate`` with ``is_estimate=True``, or None when the model
        or the size is unpriced.
    """
    model_id = resolve_model_id(model)
    pricing = _IMAGE_PRICING.get(model_id)
    if pricing is None or source_images < 0:
        return None
    layer_size = svg_layer_size(image_size)
    per_layer = pricing.usd_per_image(layer_size)
    if per_layer is None:
        return None
    input_tokens = source_images * pricing.tokens_per_input_image
    input_usd = input_tokens * pricing.input_usd_per_mtok / _TOKENS_PER_MILLION
    breakdown: dict[str, float] = {
        "images": 0.0,
        "output_image_tokens": 0.0,
        "output_image_usd": 0.0,
        "usd_per_raster_layer": per_layer,
    }
    if input_tokens:
        breakdown["input_tokens"] = float(input_tokens)
        breakdown["input_usd"] = input_usd
    return CostEstimate(
        usd=input_usd,
        is_estimate=True,
        unit="image",
        detail=(
            f"layered SVG on {model_id}: the preview is free; each raster layer "
            f"(${per_layer:.4f} at {layer_size}), the markup and the reasoning "
            "are billed on top and are not in this figure"
        ),
        breakdown=breakdown,
        source=pricing.source,
        source_note=pricing.source_note,
        as_of=pricing.as_of,
    )


def estimate_video_cost(
    model: str,
    duration_seconds: float,
    resolution: str = "720p",
    include_audio: bool = True,
    *,
    generation_mode: str = "text_to_video",
) -> CostEstimate | None:
    """Estimate the cost of a video generation before making the call.

    The duration is snapped exactly as ``src.video``/``src.omni`` snap it, so
    the estimate reflects the clip that will really be rendered — asking for
    5 seconds of Veo is quoted (and billed) as 4.

    Args:
        model: Veo or Omni model ID; per-backend Veo spellings both work.
        duration_seconds: Requested duration; snapped before pricing.
        resolution: "360p" (gemini-omni-1.2-flash only), "720p", "1080p" or
            "4K" (case-insensitive).
        include_audio: Kept for interface symmetry and reporting. Veo 3.1 and
            Omni publish a single rate that already includes audio, so this
            does not change the price — only the detail string, so a caller
            can see that disabling Veo's audio saves nothing. Omni has no
            audio switch, so it is ignored there.
        generation_mode: One of ``src.video``'s modes; affects only the
            duration snap (reference-to-video is 8s, extensions are 7s).

    Returns:
        A ``CostEstimate`` with ``is_estimate=True``, or None when the model
        is unknown, the duration is negative, or the model has no published
        rate for that resolution (e.g. 360p on Veo).
    """
    # A negative duration is not a short clip, it is a bad call. Snapping it
    # to the 4s floor would quote a real price for an impossible request, so
    # decline it the same way an unknown model is declined.
    try:
        value = float(duration_seconds)
    except (TypeError, ValueError):
        return None
    # NaN passes a bare < 0 check and would be quoted at the 4s floor.
    if not math.isfinite(value) or value < 0:
        return None

    model_id = resolve_model_id(model)
    pricing = _VIDEO_PRICING.get(model_id)
    if pricing is None:
        return None

    requested = _normalize_resolution(resolution)
    if requested is None:
        return None

    # A model with a fixed resolution (the Omni preview renders 720p whatever
    # it is asked) bills at that; 1.2 bills the resolution it renders.
    effective_resolution = pricing.fixed_resolution or requested
    usd_per_second = pricing.usd_per_second_by_resolution.get(effective_resolution)
    if usd_per_second is None:
        # No published rate for this pairing (Veo at 360p). Refusing to
        # answer beats inventing a rate for a combination that would be
        # rejected anyway.
        return None

    # Quote at or above what will be billed: omni renders a fraction over
    # nominal, so a bare snapped duration under-quotes every omni call.
    snapped = snap_video_duration(model_id, duration_seconds, generation_mode)
    seconds = quote_duration_for(model_id, snapped)
    return _build_video_estimate(
        model_id=model_id,
        pricing=pricing,
        seconds=float(seconds),
        requested_resolution=requested,
        effective_resolution=effective_resolution,
        usd_per_second=usd_per_second,
        include_audio=include_audio,
        is_estimate=True,
        allowance_seconds=float(seconds) - float(snapped),
    )


def _build_video_estimate(
    *,
    model_id: str,
    pricing: VideoModelPricing,
    seconds: float,
    requested_resolution: str,
    effective_resolution: str,
    usd_per_second: float,
    include_audio: bool,
    is_estimate: bool,
    allowance_seconds: float = 0.0,
) -> CostEstimate:
    """Assemble a per-second video ``CostEstimate`` (shared by both paths).

    ``allowance_seconds`` is the encoder allowance already inside
    ``seconds``, reported in the breakdown so a quote's priced seconds can be
    reconciled with the nominal length beside it.
    """
    usd = seconds * usd_per_second

    detail = (
        f"{seconds:g}s of video @ {effective_resolution} on {model_id} "
        f"(${usd_per_second:g}/s)"
    )
    if effective_resolution != requested_resolution:
        detail += f"; {requested_resolution} was requested but {model_id} renders "
        detail += f"{effective_resolution}"
    # Omni has no audio switch: every render carries its native audio, so
    # "audio disabled" would describe something that never happened. Only Veo,
    # whose audio a caller can turn off, gets the note.
    if pricing.audio_included and not include_audio and not is_omni_model(model_id):
        detail += "; audio disabled but the published rate bundles audio, so "
        detail += "there is no discount"

    source_note = pricing.source_note

    return CostEstimate(
        usd=usd,
        is_estimate=is_estimate,
        unit="second-of-video",
        detail=detail,
        breakdown={
            "seconds": seconds,
            "usd_per_second": usd_per_second,
            "video_usd": usd,
            **(
                {"encoder_allowance_seconds": allowance_seconds}
                if allowance_seconds
                else {}
            ),
        },
        source=pricing.source,
        source_note=source_note,
        as_of=pricing.as_of,
    )


# ---------------------------------------------------------------------------
# Usage-metadata extraction
# ---------------------------------------------------------------------------


def _get_field(obj: Any, *names: str) -> Any:
    """Read the first present field from an SDK object or a plain dict.

    Deliberately duck-typed: the caller may hand us a
    ``GenerateContentResponseUsageMetadata``, a REST-shaped dict with
    camelCase keys, or a hand-rolled test double. Hard-depending on an SDK
    class would make this module break whenever google-genai reshuffles its
    types, and a missing field must never raise.
    """
    if obj is None:
        return None
    for name in names:
        if isinstance(obj, Mapping):
            value = obj.get(name)
        else:
            value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _as_token_count(value: Any) -> float | None:
    """Coerce a reported token count to a float, or None if it is not one."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        # NaN/inf would poison every downstream sum; treat them as unreported.
        return number if math.isfinite(number) and number >= 0 else None
    return None


def _modality_tokens(details: Any) -> dict[str, float]:
    """Sum reported token counts per modality from a *_tokens_details list.

    Modality is matched on its string form (``MediaModality.IMAGE``, "IMAGE",
    "MODALITY_IMAGE" have all appeared) so no enum import is needed.
    """
    totals: dict[str, float] = {}
    if not isinstance(details, Sequence) or isinstance(details, (str, bytes)):
        return totals
    for entry in details:
        modality = _get_field(entry, "modality")
        tokens = _as_token_count(_get_field(entry, "token_count", "tokenCount"))
        if modality is None or tokens is None:
            continue
        name = str(getattr(modality, "value", modality)).upper()
        for known in ("IMAGE", "VIDEO", "AUDIO", "TEXT", "DOCUMENT"):
            if known in name:
                totals[known] = totals.get(known, 0.0) + tokens
                break
    return totals


@dataclass(frozen=True)
class _Usage:
    """Normalized view of a response's usage metadata."""

    prompt_tokens: float | None
    candidates_tokens: float | None
    thoughts_tokens: float | None
    total_tokens: float | None
    prompt_modalities: dict[str, float]
    candidate_modalities: dict[str, float]

    @property
    def is_empty(self) -> bool:
        """True when nothing usable was reported."""
        return (
            self.prompt_tokens is None
            and self.candidates_tokens is None
            and self.thoughts_tokens is None
            and self.total_tokens is None
            and not self.prompt_modalities
            and not self.candidate_modalities
        )


def _extract_usage(usage_metadata: Any) -> _Usage:
    """Normalize an SDK usage object, a dict, or None into a ``_Usage``."""
    return _Usage(
        prompt_tokens=_as_token_count(
            _get_field(usage_metadata, "prompt_token_count", "promptTokenCount")
        ),
        candidates_tokens=_as_token_count(
            _get_field(usage_metadata, "candidates_token_count", "candidatesTokenCount")
        ),
        thoughts_tokens=_as_token_count(
            _get_field(usage_metadata, "thoughts_token_count", "thoughtsTokenCount")
        ),
        total_tokens=_as_token_count(
            _get_field(usage_metadata, "total_token_count", "totalTokenCount")
        ),
        prompt_modalities=_modality_tokens(
            _get_field(usage_metadata, "prompt_tokens_details", "promptTokensDetails")
        ),
        candidate_modalities=_modality_tokens(
            _get_field(
                usage_metadata, "candidates_tokens_details", "candidatesTokensDetails"
            )
        ),
    )


# ---------------------------------------------------------------------------
# Post-hoc actual costs
# ---------------------------------------------------------------------------


def actual_image_cost(
    model: str,
    usage_metadata: Any = None,
    image_size: str = "1K",
    n: int = 1,
) -> CostEstimate | None:
    """Derive the real cost of a completed image call from reported usage.

    Args:
        model: Model ID from the response (already rerouted by ``src.image``,
            but superseded IDs are resolved again here for safety).
        usage_metadata: The response's ``usage_metadata`` — an SDK object, a
            dict, or None. Missing or partial fields degrade gracefully.
        image_size: Size that was requested, used to price the output when
            the API did not break usage down by modality.
        n: Number of images returned.

    Returns:
        A ``CostEstimate``, or None for an unknown model/size.
        ``is_estimate`` is False when output tokens were actually reported and
        True when the figure fell back to unit pricing.
    """
    model_id = resolve_model_id(model)
    pricing = _IMAGE_PRICING.get(model_id)
    if pricing is None or n < 0:
        return None

    size = _normalize_image_size(image_size)
    if size is None:
        return None
    if size not in pricing.output_tokens_by_size:
        size = pricing.default_size

    usage = _extract_usage(usage_metadata)
    if usage.is_empty:
        # Nothing was reported: fall back to the pre-flight table so the
        # caller still gets a number, honestly flagged as an estimate.
        return estimate_image_cost(model_id, size, n)

    expected_image_tokens = float(pricing.output_tokens_by_size[size] * n)

    reported_image = usage.candidate_modalities.get("IMAGE")
    reported_text = usage.candidate_modalities.get("TEXT")
    if reported_image is not None:
        # Best case: the API told us exactly how the output split. The list
        # can name IMAGE alone while candidates_token_count runs a few hundred
        # higher: that surplus is text the model emitted beside the image,
        # billed at the text rate, so it is counted rather than dropped.
        image_tokens = reported_image
        text_tokens = reported_text or 0.0
        if usage.candidates_tokens is not None:
            text_tokens = max(text_tokens, usage.candidates_tokens - image_tokens)
        output_reported = True
    elif usage.candidate_modalities:
        # The split was reported and names no image: none was billed. A
        # pure-vector SVG answers like this, and pricing its markup at the
        # image rate overstated it twentyfold.
        image_tokens = 0.0
        text_tokens = sum(usage.candidate_modalities.values())
        if usage.candidates_tokens is not None:
            text_tokens = max(text_tokens, usage.candidates_tokens)
        output_reported = True
    elif usage.candidates_tokens is not None:
        # Only a total. Image models emit a fixed, documented number of image
        # tokens per rendered image, so attribute those first and treat the
        # remainder as text/thinking rather than over-billing the whole total
        # at the (20x higher) image rate.
        image_tokens = min(expected_image_tokens, usage.candidates_tokens)
        text_tokens = usage.candidates_tokens - image_tokens
        output_reported = True
    else:
        image_tokens = expected_image_tokens
        text_tokens = 0.0
        output_reported = False

    # Thinking tokens are billed at the text output rate and are reported
    # separately from candidates_token_count.
    text_tokens += usage.thoughts_tokens or 0.0

    prompt_tokens = usage.prompt_tokens or 0.0
    input_usd = prompt_tokens * pricing.input_usd_per_mtok / _TOKENS_PER_MILLION
    image_usd = image_tokens * pricing.output_image_usd_per_mtok / _TOKENS_PER_MILLION
    text_usd = text_tokens * pricing.output_text_usd_per_mtok / _TOKENS_PER_MILLION

    breakdown: dict[str, float] = {
        "images": float(n),
        "input_tokens": prompt_tokens,
        "input_usd": input_usd,
        "output_image_tokens": image_tokens,
        "output_image_usd": image_usd,
    }
    if text_tokens:
        breakdown["output_text_tokens"] = text_tokens
        breakdown["output_text_usd"] = text_usd

    # An upscale's usage has come back with no input count at all, which is
    # not the same as zero: say so rather than report "0 input tokens".
    input_note = (
        f"{prompt_tokens:g} input tokens"
        if usage.prompt_tokens is not None
        else "input tokens not reported, so none are counted"
    )
    if output_reported:
        detail = (
            f"{n} image{'s' if n != 1 else ''} @ {size} on {model_id} — "
            f"{image_tokens:g} image + {text_tokens:g} text output tokens, "
            f"{input_note}"
        )
    else:
        detail = (
            f"{n} image{'s' if n != 1 else ''} @ {size} on {model_id} — "
            f"output tokens not reported, priced from the per-image table"
        )

    return CostEstimate(
        usd=input_usd + image_usd + text_usd,
        is_estimate=not output_reported,
        unit="token" if output_reported else "image",
        detail=detail,
        breakdown=breakdown,
        source=pricing.source,
        source_note=pricing.source_note,
        as_of=pricing.as_of,
    )


def actual_video_cost(
    model: str,
    duration_seconds: float | None = None,
    resolution: str = "720p",
    include_audio: bool = True,
    usage_metadata: Any = None,
    *,
    snap_duration: bool = False,
) -> CostEstimate | None:
    """Derive the real cost of a completed video generation.

    Seconds of video are Veo's billing unit and ``generate_video`` reports the
    duration that was actually rendered, so the per-second path here is an
    actual cost, not an estimate — hence ``snap_duration`` defaults to False:
    the caller is expected to pass the effective duration straight from the
    response (re-snapping a 7s extension would corrupt it).

    Args:
        model: Model ID from the response; both Veo spellings resolve.
        duration_seconds: Effective duration reported by the response. May be
            omitted when ``usage_metadata`` carries video output tokens.
        resolution: Resolution that was rendered.
        include_audio: Whether audio was generated; reporting only, since the
            published rate bundles audio.
        usage_metadata: Optional usage object/dict. Used when the model bills
            per token (both Omni models do; Veo does not).
        snap_duration: Set True to snap ``duration_seconds`` to what the model
            would really render — only useful if the caller has a *requested*
            rather than an effective duration.

    Returns:
        A ``CostEstimate`` with ``is_estimate=False`` when a real duration or
        real token counts were available, or None if the model is unknown, the
        resolution has no published rate, or no usage information was given.
    """
    model_id = resolve_model_id(model)
    pricing = _VIDEO_PRICING.get(model_id)
    if pricing is None:
        return None

    requested = _normalize_resolution(resolution)
    if requested is None:
        return None
    effective_resolution = pricing.fixed_resolution or requested

    usage = _extract_usage(usage_metadata)

    # Token-billed models (Omni) report video output tokens directly; that is
    # strictly more accurate than multiplying a rounded duration.
    video_tokens = usage.candidate_modalities.get("VIDEO")
    if video_tokens is not None and pricing.output_video_usd_per_mtok is not None:
        text_tokens = (usage.candidate_modalities.get("TEXT") or 0.0) + (
            usage.thoughts_tokens or 0.0
        )
        prompt_tokens = usage.prompt_tokens or 0.0
        video_usd = (
            video_tokens * pricing.output_video_usd_per_mtok / _TOKENS_PER_MILLION
        )
        text_usd = (
            text_tokens * (pricing.output_text_usd_per_mtok or 0.0)
        ) / _TOKENS_PER_MILLION
        input_usd = (
            prompt_tokens * (pricing.input_usd_per_mtok or 0.0)
        ) / _TOKENS_PER_MILLION
        breakdown: dict[str, float] = {
            "input_tokens": prompt_tokens,
            "input_usd": input_usd,
            "output_video_tokens": video_tokens,
            "output_video_usd": video_usd,
        }
        if text_tokens:
            breakdown["output_text_tokens"] = text_tokens
            breakdown["output_text_usd"] = text_usd
        return CostEstimate(
            usd=input_usd + video_usd + text_usd,
            is_estimate=False,
            unit="token",
            detail=(
                f"{video_tokens:g} video output tokens on {model_id} "
                f"(${pricing.output_video_usd_per_mtok:g}/1M)"
            ),
            breakdown=breakdown,
            source=pricing.source,
            source_note=pricing.source_note,
            as_of=pricing.as_of,
        )

    if duration_seconds is None:
        # No duration and no token counts: there is nothing to price from.
        return None

    # Same guard estimate_video_cost applies: a negative duration would bill a
    # negative dollar amount, and NaN survives a bare < 0 check and serializes
    # as invalid-JSON `NaN`. Current callers snap to finite ints upstream, so
    # this hardens the public entry point rather than fixing a live path.
    try:
        duration_seconds = float(duration_seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        return None

    usd_per_second = pricing.usd_per_second_by_resolution.get(effective_resolution)
    if usd_per_second is None:
        return None

    seconds = (
        float(snap_video_duration(model_id, duration_seconds))
        if snap_duration
        else float(duration_seconds)
    )
    return _build_video_estimate(
        model_id=model_id,
        pricing=pricing,
        seconds=seconds,
        requested_resolution=requested,
        effective_resolution=effective_resolution,
        usd_per_second=usd_per_second,
        include_audio=include_audio,
        is_estimate=False,
    )


# ---------------------------------------------------------------------------
# Aggregation and presentation
# ---------------------------------------------------------------------------


# Breakdown entries that are rates, not quantities: adding them across
# components produces a number that means nothing.
_RATE_BREAKDOWN_KEYS = frozenset({"usd_per_second", "usd_per_raster_layer"})


def sum_costs(
    estimates: Iterable[CostEstimate | None],
    label: str = "total",
) -> CostEstimate:
    """Add up many costs, e.g. every beat of a multi-shot ``generate_clip``.

    Components are summed at full precision (no intermediate rounding), and a
    ``None`` component — an unpriced model — is counted rather than silently
    dropped, so a reel total can never look complete when part of it is
    unknown.

    Args:
        estimates: Costs to combine; ``None`` entries mean "unpriced".
        label: Name for the aggregate, used in ``detail``.

    Returns:
        A ``CostEstimate`` whose ``unit`` is the shared unit of the components
        or "mixed", and whose ``is_estimate`` is True if any component was an
        estimate or could not be priced. ``source``/``source_note`` are carried
        only when every priced component agrees on them; ``as_of`` is the
        OLDEST verification date among them. Where the notes or the dates
        differ, ``source_note`` says so instead.
    """
    total = 0.0
    breakdown: dict[str, float] = {}
    units: set[str] = set()
    sources: set[str | None] = set()
    source_notes: set[str | None] = set()
    as_of_dates: set[str] = set()
    counted = 0
    unpriced = 0
    any_estimate = False

    for estimate in estimates:
        if estimate is None:
            unpriced += 1
            continue
        counted += 1
        total += estimate.usd
        units.add(estimate.unit)
        sources.add(estimate.source)
        source_notes.add(estimate.source_note)
        as_of_dates.add(estimate.as_of or PRICING_AS_OF)
        any_estimate = any_estimate or estimate.is_estimate
        for key, value in estimate.breakdown.items():
            if key in _RATE_BREAKDOWN_KEYS:
                # A rate is not additive. Summing $0.40/s across 39 components
                # reported usd_per_second: 15.6 — a nonsense figure for any
                # client that renders it. Carry it through when every
                # component agrees, and drop it when they differ.
                if breakdown.get(key, value) != value:
                    breakdown[key] = float("nan")
                else:
                    breakdown[key] = value
            else:
                breakdown[key] = breakdown.get(key, 0.0) + value

    # A mixed-rate aggregate has no single rate to report; omit it rather
    # than emit NaN, which is not valid JSON.
    for key in _RATE_BREAKDOWN_KEYS:
        if key in breakdown and breakdown[key] != breakdown[key]:
            del breakdown[key]

    # Summed seconds pick up float noise (27.215000000000003); seconds and
    # tokens are reported to the microsecond and the token, which is all the
    # inputs carry.
    for key in ("seconds", "encoder_allowance_seconds"):
        if key in breakdown:
            breakdown[key] = round(breakdown[key], 6)
    for key in [k for k in breakdown if k.endswith("_tokens")]:
        breakdown[key] = float(round(breakdown[key]))

    breakdown["components"] = float(counted)
    if unpriced:
        breakdown["unpriced_components"] = float(unpriced)

    unit = units.pop() if len(units) == 1 else "mixed"

    # Provenance obeys the same rule as usd_per_second above: an aggregate may
    # claim only what every one of its components actually shares. Picking one
    # component's page would point a caller at a table that does not contain
    # part of the total, and there is no "mixed" URL to fall back on — so the
    # honest answer for a disagreement is no answer. A component with no
    # source of its own (one built outside this module) is a disagreement too,
    # which is why None participates in the set. Unpriced components add no
    # dollars and so cannot contradict a source; `unpriced_components` already
    # tells the caller the total is incomplete.
    source = sources.pop() if len(sources) == 1 else None
    source_note = source_notes.pop() if len(source_notes) == 1 else None
    # A total is only as fresh as its stalest rate, so a mix reports the
    # oldest date: every component was verified on or after it, which is the
    # one claim true of all of them. ISO dates order as strings.
    as_of = min(as_of_dates) if as_of_dates else None
    # Said rather than left null. A directed render's total read
    # pricing_source_note: null and a pricing_as_of older than its render's,
    # which looked like missing data; it is the rule above. No component's
    # caveat is lent to the total, only that they differ.
    mixed: list[str] = []
    if len(source_notes) > 1:
        mixed.append(
            "Its components were priced from tables with different notes, so "
            "no one note applies to the total."
        )
    if len(as_of_dates) > 1:
        mixed.append(
            "pricing_as_of is the oldest of its components' verification dates."
        )
    if mixed:
        source_note = " ".join(filter(None, (source_note, *mixed)))

    detail = f"{label}: {counted} priced component{'s' if counted != 1 else ''}"
    if unpriced:
        detail += f", {unpriced} unpriced (total is a lower bound)"

    return CostEstimate(
        usd=total,
        is_estimate=any_estimate or bool(unpriced),
        unit=unit,
        detail=detail,
        breakdown=breakdown,
        source=source,
        source_note=source_note,
        as_of=as_of,
    )


def format_cost(estimate: CostEstimate | float | None) -> str:
    """Render a cost as a dollar string with enough precision to be useful.

    Two decimal places would print "$0.00" for a real charge of $0.0043, which
    reads as free. Precision therefore scales with magnitude, and trailing
    zeros beyond cents are trimmed so common figures still look like money.

    Args:
        estimate: A ``CostEstimate``, a bare USD float, or None.

    Returns:
        e.g. "$1.20", "$0.0672", "$0.00056", or "unpriced" for None.
    """
    if estimate is None:
        return "unpriced"

    usd = estimate.usd if isinstance(estimate, CostEstimate) else float(estimate)
    if not math.isfinite(usd):
        return "unpriced"

    sign = "-" if usd < 0 else ""
    value = abs(usd)

    if value == 0:
        return f"{sign}$0.00"
    if value >= 1:
        decimals = 2
    elif value >= 0.01:
        decimals = 4
    elif value >= 0.0001:
        decimals = 6
    else:
        decimals = 8

    text = f"{value:,.{decimals}f}"
    if "." in text:
        # Trim trailing zeros, but never below cents: "$0.10", not "$0.1".
        integer, _, fraction = text.partition(".")
        fraction = fraction.rstrip("0")
        fraction = fraction.ljust(2, "0")
        text = f"{integer}.{fraction}"
    return f"{sign}${text}"


def format_cost_line(estimate: CostEstimate | None) -> str:
    """Render a cost as "<amount> (<detail>)" for logs and tool responses."""
    if estimate is None:
        return "unpriced"
    prefix = "~" if estimate.is_estimate else ""
    return f"{prefix}{format_cost(estimate)} ({estimate.detail})"


def cost_to_dict(estimate: CostEstimate | None) -> dict[str, Any] | None:
    """Convert a cost to a JSON-safe dict for an MCP tool response.

    Args:
        estimate: The cost to serialize, or None for an unpriced operation.

    Returns:
        A dict of JSON primitives, or None when ``estimate`` is None.
        ``pricing_as_of`` plus ``pricing_source``/``pricing_source_note`` make
        the figure checkable: a caller can open the page the rate came from
        rather than trusting a bare number. Both provenance keys are always
        present, and are ``None`` when the cost has no single honest source.
    """
    if estimate is None:
        return None
    # The tool response is a presentation boundary: intermediate arithmetic
    # stays full-precision, but 3 * $0.80 must not reach a caller as
    # $2.4000000000000004. Six decimals keeps sub-cent precision for the
    # smallest real charges (a 512px image is ~$0.045).
    return {
        "usd": round(estimate.usd, 6),
        "usd_display": format_cost(estimate),
        "is_estimate": estimate.is_estimate,
        "unit": estimate.unit,
        "detail": estimate.detail,
        "breakdown": {k: round(v, 6) for k, v in estimate.breakdown.items()},
        # The date the rates behind THIS figure were verified: a table read
        # on its own after the last full re-read reports its own date, so a
        # 1.2 quote is not dated before 1.2 existed.
        "pricing_as_of": estimate.as_of or PRICING_AS_OF,
        # The date alone is unfalsifiable: it says when someone checked, not
        # what they checked against. The URL is what lets a caller who doubts
        # a quote go and verify it, and the note is what stops them checking
        # a Veo figure against a Vertex page that never published one.
        "pricing_source": estimate.source,
        "pricing_source_note": estimate.source_note,
    }


# ---------------------------------------------------------------------------
# Coverage reporting
# ---------------------------------------------------------------------------


def is_priced(model: str) -> bool:
    """Whether ``model`` (or the model it reroutes to) has an embedded price."""
    model_id = resolve_model_id(model)
    return model_id in _IMAGE_PRICING or model_id in _VIDEO_PRICING


def priced_models() -> tuple[str, ...]:
    """Canonical model IDs with an embedded price, sorted."""
    return tuple(sorted({*_IMAGE_PRICING, *_VIDEO_PRICING}))


def known_models() -> tuple[str, ...]:
    """Every model ID this server accepts, current and superseded.

    Read from the sibling modules' own type annotations so a model added there
    shows up here (as unpriced) instead of quietly escaping coverage checks.
    """
    models: set[str] = {
        *get_args(ImageModel),
        *get_args(RetiredImageModel),
        *get_args(VideoModel),
        *_CANONICAL_VIDEO_MODEL_IDS,
        *OMNI_MODEL_ALIASES,
    }
    return tuple(sorted(models))


def unpriced_models(models: Iterable[str] | None = None) -> tuple[str, ...]:
    """Model IDs with no embedded price, sorted.

    Args:
        models: IDs to check; defaults to the server's full catalog.

    Returns:
        The subset that ``estimate_*``/``actual_*`` would answer None for.
    """
    candidates = known_models() if models is None else models
    return tuple(sorted({m for m in candidates if not is_priced(m)}))


def describe_model_pricing(model: str) -> dict[str, Any] | None:
    """Return the embedded pricing record for ``model``, or None.

    Useful for a "why does it cost that?" tool response: it exposes the rates,
    the resolution tiers, the resolved model ID, the source URL and any caveat
    attached to that source, so a user can check the figure against Google's
    page themselves.
    """
    model_id = resolve_model_id(model)

    image = _IMAGE_PRICING.get(model_id)
    if image is not None:
        return {
            "model": model_id,
            "requested_model": str(model),
            "kind": "image",
            "pricing_as_of": image.as_of or PRICING_AS_OF,
            "source": image.source,
            "source_note": image.source_note,
            "input_usd_per_mtok": image.input_usd_per_mtok,
            "output_text_usd_per_mtok": image.output_text_usd_per_mtok,
            "output_image_usd_per_mtok": image.output_image_usd_per_mtok,
            "tokens_per_input_image": image.tokens_per_input_image,
            "usd_per_image": {
                size: image.usd_per_image(size)
                for size in sorted(image.output_tokens_by_size)
            },
        }

    video = _VIDEO_PRICING.get(model_id)
    if video is not None:
        return {
            "model": model_id,
            "requested_model": str(model),
            "kind": "video",
            "pricing_as_of": video.as_of or PRICING_AS_OF,
            "source": video.source,
            "source_note": video.source_note,
            "usd_per_second": dict(video.usd_per_second_by_resolution),
            "audio_included_in_price": video.audio_included,
            "output_video_usd_per_mtok": video.output_video_usd_per_mtok,
            # The published scalar is the 720p figure. Emitting it beside
            # per-resolution dollar rates derived from a different token count
            # let a caller multiply it out and get 3x what the same dict's own
            # 360p rate says, so the per-resolution counts are published too
            # and the two can be reconciled.
            "tokens_per_second": video.tokens_per_second,
            **(
                {
                    "tokens_per_second_by_resolution": {
                        resolution: usd
                        * _TOKENS_PER_MILLION
                        / video.output_video_usd_per_mtok
                        for resolution, usd in sorted(
                            video.usd_per_second_by_resolution.items()
                        )
                    }
                }
                if video.tokens_per_second is not None
                and video.output_video_usd_per_mtok
                else {}
            ),
            "fixed_resolution": video.fixed_resolution,
        }

    return None


def pricing_coverage() -> dict[str, Any]:
    """Summarize what this module can and cannot price.

    Returns:
        A dict with the as-of date, source URLs, the priced canonical models,
        and any accepted model ID left unpriced — intended to be surfaced
        verbatim so stale or missing coverage is visible to users.
    """
    unpriced = unpriced_models()
    return {
        "pricing_as_of": PRICING_AS_OF,
        "sources": dict(PRICING_SOURCES),
        "priced_models": priced_models(),
        "known_models": known_models(),
        "unpriced_models": unpriced,
        "fully_covered": not unpriced,
        "tier": "standard-paid",
        "batch_price_multiplier": BATCH_PRICE_MULTIPLIER,
        "notes": (
            "Standard paid-tier prices; no free tier exists for these media "
            "models. Batch requests bill at half these rates. Veo runs on "
            "Vertex AI only, and its rates are the Vertex AI page's video-with-"
            "audio rates."
        ),
    }


# ---------------------------------------------------------------------------
# Understanding models (the virtual director)
# ---------------------------------------------------------------------------
#
# The text-output models src.director calls to turn director notes into checks
# and to review renders against them. Billed per token: input (text, image,
# video and audio at one rate), output with thinking tokens included, and input
# served from the implicit cache at a cached rate. Both models launched on
# introductory rates that step up on a published date, so each record is a
# list of dated steps. Read from the Gemini Developer API pricing page on
# PRICING_AS_OF, except Carbon, which replaced Argon afterwards and carries
# its own date (_CARBON_PRICING_AS_OF):
#
#   gemini-4-carbon   input $2.00 through November 30, 2026, then $4.00
#                     output (including thinking tokens) $10.00 / $20.00
#                     context caching $0.10 / $0.20, "Implicit caching only"
#                     Google's Argon deprecation notice gives Carbon Argon's
#                     rates and the same December 1, 2026 step, and the
#                     pricing page lists $4.00 / $20.00 / $0.20. The
#                     introductory step starts on 2026-11-10, the day Google
#                     posted Carbon's developer guide; only its end changes
#                     a price.
#   gemini-3.8-flash  input $0.75 / $1.50, output $3.75 / $7.50,
#                     caching $0.075 / $0.15; the step is January 1, 2027.
#
# Kept apart from the image and video tables on purpose: these models produce
# no media, so none of the per-image or per-second machinery applies, and an
# estimate here is tokens times rate, no more.


@dataclass(frozen=True)
class UnderstandingRateStep:
    """The rates in force from ``effective_from`` (an ISO date) onward."""

    effective_from: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cached_input_usd_per_mtok: float


@dataclass(frozen=True)
class UnderstandingModelPricing:
    """Dated per-token rates for one understanding model, oldest step first."""

    steps: tuple[UnderstandingRateStep, ...]
    source: str
    source_note: str | None = None
    # ISO date this record was verified, when that was after PRICING_AS_OF.
    as_of: str | None = None
    # Added to source_note only while an introductory step (any but the
    # last) is in force, so a caveat about launch pricing ends with it.
    intro_note: str | None = None

    def rates_on(self, day: datetime.date) -> UnderstandingRateStep:
        """The step in force on ``day``."""
        current = self.steps[0]
        for step in self.steps:
            if day >= datetime.date.fromisoformat(step.effective_from):
                current = step
        return current

    def note_on(self, day: datetime.date) -> str | None:
        """The source note for a cost priced on ``day``."""
        if self.intro_note and self.rates_on(day) is not self.steps[-1]:
            return " ".join(filter(None, (self.source_note, self.intro_note)))
        return self.source_note


_UNDERSTANDING_SOURCE_NOTE = (
    "Read from the Gemini Developer API pricing page. The Vertex AI page lists "
    "the same rates for the global endpoint, which is the one the director "
    "calls (other Vertex locations cost 10% more)."
)
_UNDERSTANDING_INTRO_NOTE = (
    "On Vertex the introductory rate is paid as 50% credits back on net spend, "
    "so an invoice may show the standard rate and a credit."
)

# gemini-4-carbon's rates, read on the Gemini Developer API pricing page the
# day the director moved to it from the deprecated gemini-4-argon.
_CARBON_PRICING_AS_OF = "2026-12-01"

_UNDERSTANDING_PRICING: dict[str, UnderstandingModelPricing] = {
    "gemini-4-carbon": UnderstandingModelPricing(
        steps=(
            UnderstandingRateStep("2026-11-10", 2.00, 10.00, 0.10),
            UnderstandingRateStep("2026-12-01", 4.00, 20.00, 0.20),
        ),
        source=_SRC_GEMINI_API,
        source_note=_UNDERSTANDING_SOURCE_NOTE,
        as_of=_CARBON_PRICING_AS_OF,
        intro_note=_UNDERSTANDING_INTRO_NOTE,
    ),
    "gemini-3.8-flash": UnderstandingModelPricing(
        steps=(
            UnderstandingRateStep("2026-09-02", 0.75, 3.75, 0.075),
            UnderstandingRateStep("2027-01-01", 1.50, 7.50, 0.15),
        ),
        source=_SRC_GEMINI_API,
        source_note=_UNDERSTANDING_SOURCE_NOTE,
        intro_note=_UNDERSTANDING_INTRO_NOTE,
    ),
}


def _today() -> datetime.date:
    """Today — a function so a test can pin the calendar."""
    return datetime.date.today()


def estimate_understanding_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    calls: int = 1,
    label: str = "director call",
) -> CostEstimate | None:
    """Pre-flight price of ``calls`` understanding calls of this size.

    Priced at today's rates with no cache hits, so with ``output_tokens`` set
    to the call's output cap the figure is an upper bound: the implicit cache
    only ever lowers a bill, and a call cannot bill past its cap.

    Returns:
        A ``CostEstimate``, or None for a model with no published rate.
    """
    pricing = _UNDERSTANDING_PRICING.get(model)
    if pricing is None or calls < 0:
        return None
    day = _today()
    rates = pricing.rates_on(day)
    input_usd = calls * input_tokens * rates.input_usd_per_mtok / _TOKENS_PER_MILLION
    output_usd = calls * output_tokens * rates.output_usd_per_mtok / _TOKENS_PER_MILLION
    return CostEstimate(
        usd=input_usd + output_usd,
        is_estimate=True,
        unit="token",
        detail=f"{calls} {label}{'s' if calls != 1 else ''} on {model}, at most",
        breakdown={
            "calls": float(calls),
            "input_tokens": float(calls * input_tokens),
            "output_tokens": float(calls * output_tokens),
            "input_usd": input_usd,
            "output_usd": output_usd,
        },
        source=pricing.source,
        source_note=pricing.note_on(day),
        as_of=pricing.as_of,
    )


def actual_understanding_cost(
    model: str, usage: Mapping[str, int] | None, *, label: str = "director call"
) -> CostEstimate | None:
    """The cost of one completed understanding call, from metered usage.

    ``usage`` carries ``prompt_tokens`` (cached ones included),
    ``cached_tokens``, ``output_tokens`` and ``thought_tokens``. Thinking is
    billed as output, and cached prompt tokens at the cached rate.

    Returns:
        A ``CostEstimate``, or None for an unpriced model or missing usage.
    """
    pricing = _UNDERSTANDING_PRICING.get(model)
    if pricing is None or usage is None:
        return None
    day = _today()
    rates = pricing.rates_on(day)
    prompt = int(usage.get("prompt_tokens", 0))
    cached = min(int(usage.get("cached_tokens", 0)), prompt)
    output = int(usage.get("output_tokens", 0))
    thoughts = int(usage.get("thought_tokens", 0))
    input_usd = (
        (prompt - cached) * rates.input_usd_per_mtok
        + cached * rates.cached_input_usd_per_mtok
    ) / _TOKENS_PER_MILLION
    output_usd = (output + thoughts) * rates.output_usd_per_mtok / _TOKENS_PER_MILLION
    return CostEstimate(
        usd=input_usd + output_usd,
        is_estimate=False,
        unit="token",
        detail=f"{label} on {model}",
        breakdown={
            "calls": 1.0,
            "input_tokens": float(prompt),
            "cached_tokens": float(cached),
            "output_tokens": float(output),
            "thought_tokens": float(thoughts),
            "input_usd": input_usd,
            "output_usd": output_usd,
        },
        source=pricing.source,
        source_note=pricing.note_on(day),
        as_of=pricing.as_of,
    )
