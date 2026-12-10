"""Tests for pricing.py cost estimation and accounting."""

from typing import Any

import pytest

from src.image import _MODEL_SHUTDOWNS
from src.omni import OMNI_1_1_MODEL, OMNI_1_2_MODEL, OMNI_MODEL, OMNI_PREVIEW_MODEL
from src.pricing import (
    _IMAGE_PRICING,
    _VIDEO_PRICING,
    PRICING_AS_OF,
    PRICING_SOURCES,
    CostEstimate,
    actual_image_cost,
    actual_video_cost,
    cost_to_dict,
    describe_model_pricing,
    estimate_image_cost,
    estimate_video_cost,
    format_cost,
    format_cost_line,
    is_priced,
    known_models,
    priced_models,
    pricing_coverage,
    resolve_model_id,
    snap_video_duration,
    sum_costs,
    unpriced_models,
)

# ============================================================================
# Test Doubles
# ============================================================================


class FakeModalityTokenCount:
    """Test double for google.genai types.ModalityTokenCount."""

    def __init__(self, modality: Any, token_count: int) -> None:
        self.modality = modality
        self.token_count = token_count


class FakeMediaModality:
    """Test double for the MediaModality enum (has a .value like the real one)."""

    def __init__(self, value: str) -> None:
        self.value = value


class FakeUsageMetadata:
    """Test double for GenerateContentResponseUsageMetadata.

    Only the attributes a real response carries are set, so tests can also
    exercise the "field missing entirely" path by omitting arguments.
    """

    def __init__(
        self,
        prompt_token_count: int | None = None,
        candidates_token_count: int | None = None,
        total_token_count: int | None = None,
        thoughts_token_count: int | None = None,
        prompt_tokens_details: list[FakeModalityTokenCount] | None = None,
        candidates_tokens_details: list[FakeModalityTokenCount] | None = None,
    ) -> None:
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count
        self.total_token_count = total_token_count
        self.thoughts_token_count = thoughts_token_count
        self.prompt_tokens_details = prompt_tokens_details
        self.candidates_tokens_details = candidates_tokens_details


class BareObject:
    """An object with no usage fields at all (worst-case duck typing)."""


# ============================================================================
# Table sanity
# ============================================================================


def test_pricing_as_of_is_an_iso_date() -> None:
    assert len(PRICING_AS_OF) == 10
    year, month, day = PRICING_AS_OF.split("-")
    assert year.isdigit() and month.isdigit() and day.isdigit()


def test_every_source_is_an_official_google_url() -> None:
    for url in PRICING_SOURCES.values():
        assert url.startswith("https://")
        # The point of the check is that no rate is sourced to a third-party
        # summary. (The Omni 1.1 launch post on blog.google left with 1.1's
        # derived 360p rate: every Omni rate now is a published pricing-page
        # figure.)
        assert "google.dev" in url or "cloud.google.com" in url

    for pricing in (*_IMAGE_PRICING.values(), *_VIDEO_PRICING.values()):
        assert pricing.source in PRICING_SOURCES.values()


def test_every_priced_model_has_positive_rates() -> None:
    for pricing in _IMAGE_PRICING.values():
        assert pricing.input_usd_per_mtok > 0
        assert pricing.output_image_usd_per_mtok > 0
        assert pricing.output_tokens_by_size
        assert all(t > 0 for t in pricing.output_tokens_by_size.values())

    for pricing in _VIDEO_PRICING.values():
        assert pricing.usd_per_second_by_resolution
        assert all(v > 0 for v in pricing.usd_per_second_by_resolution.values())


# ============================================================================
# Coverage
# ============================================================================


def test_every_model_the_server_accepts_is_priced() -> None:
    assert unpriced_models() == ()
    assert pricing_coverage()["fully_covered"] is True


def test_known_models_includes_current_retired_and_video_ids() -> None:
    models = known_models()
    assert "gemini-nano-banana-3" in models
    assert "gemini-nano-banana-2.1" in models
    assert "gemini-3.1-flash-image" in models
    assert "imagen-4.0-generate-001" in models
    assert "veo-3.1-generate-001" in models
    # Gemini-API Veo spelling, which generate_video reports back to callers.
    assert "veo-3.1-generate-preview" in models
    assert OMNI_PREVIEW_MODEL in models
    # Retired, but still accepted: a request naming it runs on 1.2.
    assert OMNI_1_1_MODEL in models


def test_priced_models_are_the_canonical_ids_only() -> None:
    assert priced_models() == (
        "gemini-3-pro-image",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-nano-banana-2.1",
        "gemini-nano-banana-3",
        "gemini-omni-1.2-flash",
        OMNI_PREVIEW_MODEL,
        "veo-3.1-fast-generate-001",
        "veo-3.1-generate-001",
    )


def test_unpriced_models_reports_unknown_ids() -> None:
    assert unpriced_models(["totally-made-up-model"]) == ("totally-made-up-model",)
    assert is_priced("totally-made-up-model") is False


def test_pricing_coverage_reports_date_and_sources() -> None:
    coverage = pricing_coverage()
    assert coverage["pricing_as_of"] == PRICING_AS_OF
    assert coverage["sources"] == PRICING_SOURCES
    assert coverage["tier"] == "standard-paid"


# ============================================================================
# estimate_image_cost
# ============================================================================


@pytest.mark.parametrize("model", list(_IMAGE_PRICING))
def test_every_image_model_returns_a_positive_estimate(model: str) -> None:
    estimate = estimate_image_cost(model)
    assert estimate is not None
    assert estimate.usd > 0
    assert estimate.is_estimate is True
    assert estimate.unit == "image"
    assert model in estimate.detail


def test_image_estimate_matches_googles_published_per_image_figures() -> None:
    # From the Gemini API pricing footnotes: 1120 tokens @ $60/1M for 1K,
    # 1680 @ $60/1M for 2K, 2520 @ $60/1M for 4K.
    flash = "gemini-3.1-flash-image"
    for size, expected in (("1K", 0.0672), ("2K", 0.1008), ("4K", 0.1512)):
        estimate = estimate_image_cost(flash, size)
        assert estimate is not None
        assert estimate.usd == pytest.approx(expected)

    lite = estimate_image_cost("gemini-3.1-flash-lite-image", "1K")
    assert lite is not None
    assert lite.usd == pytest.approx(0.0336)

    pro_1k = estimate_image_cost("gemini-3-pro-image", "1K")
    pro_2k = estimate_image_cost("gemini-3-pro-image", "2K")
    pro_4k = estimate_image_cost("gemini-3-pro-image", "4K")
    assert pro_1k is not None and pro_2k is not None and pro_4k is not None
    assert pro_1k.usd == pytest.approx(0.1344)
    # 1K and 2K bill identically on Pro.
    assert pro_2k.usd == pytest.approx(pro_1k.usd)
    assert pro_4k.usd == pytest.approx(0.24)


def test_image_resolution_tiers_are_monotonic() -> None:
    sizes = ["512", "1K", "2K", "4K"]
    costs: list[float] = []
    for size in sizes:
        estimate = estimate_image_cost("gemini-3.1-flash-image", size)
        assert estimate is not None
        costs.append(estimate.usd)
    assert costs == sorted(costs)
    assert costs[0] < costs[-1]


def test_image_size_is_case_insensitive_and_aliased() -> None:
    canonical = estimate_image_cost("gemini-3.1-flash-image", "2K")
    lowercase = estimate_image_cost("gemini-3.1-flash-image", "2k")
    assert canonical is not None and lowercase is not None
    assert canonical.usd == lowercase.usd

    half_k = estimate_image_cost("gemini-3.1-flash-image", "0.5K")
    explicit = estimate_image_cost("gemini-3.1-flash-image", "512")
    assert half_k is not None and explicit is not None
    assert half_k.usd == explicit.usd


def test_multi_image_scaling_is_linear() -> None:
    one = estimate_image_cost("gemini-3.1-flash-image", "1K", 1)
    five = estimate_image_cost("gemini-3.1-flash-image", "1K", 5)
    assert one is not None and five is not None
    assert five.usd == pytest.approx(one.usd * 5)
    assert five.breakdown["images"] == 5.0
    assert "5 images" in five.detail
    assert "1 image " in one.detail


def test_zero_images_costs_nothing() -> None:
    estimate = estimate_image_cost("gemini-3.1-flash-image", "1K", 0)
    assert estimate is not None
    assert estimate.usd == 0.0


def test_negative_image_count_is_rejected() -> None:
    assert estimate_image_cost("gemini-3.1-flash-image", "1K", -1) is None


def test_reference_images_and_prompt_tokens_add_input_cost() -> None:
    plain = estimate_image_cost("gemini-3.1-flash-image", "1K")
    with_refs = estimate_image_cost(
        "gemini-3.1-flash-image", "1K", reference_images=3, input_text_tokens=200
    )
    assert plain is not None and with_refs is not None
    # 3 * 1120 + 200 tokens @ $0.50/1M.
    assert with_refs.usd == pytest.approx(plain.usd + (3 * 1120 + 200) * 0.5 / 1e6)
    assert with_refs.breakdown["input_tokens"] == pytest.approx(3560.0)
    assert "reference image" in with_refs.detail


def test_unsupported_size_prices_at_the_model_default() -> None:
    # gemini-3.1-flash-lite-image is 1K-only; src/image.py drops the request
    # and the model renders its default, which is what gets billed.
    at_4k = estimate_image_cost("gemini-3.1-flash-lite-image", "4K")
    at_1k = estimate_image_cost("gemini-3.1-flash-lite-image", "1K")
    assert at_4k is not None and at_1k is not None
    assert at_4k.usd == at_1k.usd
    assert "unsupported" in at_4k.detail


def test_unknown_image_size_returns_none() -> None:
    assert estimate_image_cost("gemini-3.1-flash-image", "16K") is None
    assert estimate_image_cost("gemini-3.1-flash-image", "huge") is None


@pytest.mark.parametrize(
    ("size", "tokens", "usd"),
    [
        ("1K", 1120, 0.0336),
        ("2K", 1680, 0.0504),
        ("4K", 3780, 0.1134),
        ("8K", 11340, 0.3402),
    ],
)
def test_nano_banana_3_prices_follow_the_published_token_counts(
    size: str, tokens: int, usd: float
) -> None:
    """$30 per 1M image output tokens, at the count Google publishes per size."""
    estimate = estimate_image_cost("gemini-nano-banana-3", size)
    assert estimate is not None
    assert estimate.breakdown["output_image_tokens"] == tokens
    assert estimate.usd == pytest.approx(usd)
    assert estimate.source in PRICING_SOURCES.values()


def test_nano_banana_2_1_is_priced_as_nano_banana_3_through_4k() -> None:
    for size in ("1K", "2K", "4K"):
        newer = estimate_image_cost("gemini-nano-banana-3", size)
        older = estimate_image_cost("gemini-nano-banana-2.1", size)
        assert newer is not None and older is not None
        assert older.usd == newer.usd


def test_8k_is_priced_only_where_it_renders() -> None:
    """8K is Nano Banana 3's alone. Asked of another model, src/image.py drops
    the size and the model renders its default, so that is what is priced."""
    for model in (
        "gemini-nano-banana-2.1",
        "gemini-3.1-flash-image",
        "gemini-3-pro-image",
        "gemini-3.1-flash-lite-image",
    ):
        at_8k = estimate_image_cost(model, "8K")
        at_1k = estimate_image_cost(model, "1K")
        assert at_8k is not None and at_1k is not None
        assert at_8k.usd == at_1k.usd, model
        assert "unsupported" in at_8k.detail


def test_the_nano_banana_rows_report_the_day_they_were_read() -> None:
    """Read on 2026-12-08, after the last full re-read, so their costs say so
    and the older rows keep the date of that re-read."""
    newer = cost_to_dict(estimate_image_cost("gemini-nano-banana-3"))
    older = cost_to_dict(estimate_image_cost("gemini-3-pro-image"))
    assert newer is not None and older is not None
    assert newer["pricing_as_of"] == "2026-12-08"
    assert older["pricing_as_of"] == PRICING_AS_OF
    usage = FakeUsageMetadata(prompt_token_count=10, candidates_token_count=1120)
    metered = cost_to_dict(actual_image_cost("gemini-nano-banana-3", usage, "1K", 1))
    assert metered is not None
    assert metered["pricing_as_of"] == "2026-12-08"


def test_a_layer_stack_is_metered_at_the_image_rate_for_every_layer() -> None:
    """MEASURED 2026-12-08: a three-layer decomposition reported 3360 image
    tokens, 2849 thinking tokens and 1217 input tokens, and billed $0.124."""
    usage = {
        "prompt_token_count": 1217,
        "candidates_token_count": 3360,
        "thoughts_token_count": 2849,
        "candidates_tokens_details": [{"modality": "IMAGE", "token_count": 3360}],
    }
    cost = actual_image_cost("gemini-nano-banana-3", usage, "1K", 3)
    assert cost is not None and cost.is_estimate is False
    assert cost.breakdown["output_image_usd"] == pytest.approx(3 * 0.0336)
    assert cost.usd == pytest.approx(0.1240, abs=5e-5)


def test_unknown_image_model_returns_none_and_never_raises() -> None:
    assert estimate_image_cost("dall-e-9") is None
    assert estimate_image_cost("") is None
    assert actual_image_cost("dall-e-9", FakeUsageMetadata(1, 2)) is None


# ============================================================================
# Superseded model IDs
# ============================================================================


@pytest.mark.parametrize("retired,replacement", sorted(_MODEL_SHUTDOWNS.items()))
def test_retired_ids_price_as_their_replacement(
    retired: str, replacement: tuple[str, str]
) -> None:
    target = replacement[0]
    assert resolve_model_id(retired) == target
    superseded = estimate_image_cost(retired, "1K")
    current = estimate_image_cost(target, "1K")
    assert superseded is not None and current is not None
    assert superseded.usd == current.usd
    # The detail names the model that actually runs, not the dead one.
    assert target in superseded.detail


@pytest.mark.parametrize("sunset,replacement", sorted(_MODEL_SHUTDOWNS.items()))
def test_sunset_ids_price_as_their_replacement(
    sunset: str, replacement: tuple[str, str]
) -> None:
    target = replacement[0]
    superseded = estimate_image_cost(sunset, "2K")
    current = estimate_image_cost(target, "2K")
    assert superseded is not None and current is not None
    assert superseded.usd == current.usd


def test_unlisted_imagen_id_falls_back_like_src_image_does() -> None:
    # src/image.py reroutes any imagen-* ID it does not recognize.
    assert resolve_model_id("imagen-5.0-hypothetical-001") == "gemini-nano-banana-3"
    estimate = estimate_image_cost("imagen-5.0-hypothetical-001")
    reference = estimate_image_cost("gemini-nano-banana-3")
    assert estimate is not None and reference is not None
    assert estimate.usd == reference.usd


def test_gemini_api_veo_spelling_prices_like_the_vertex_spelling() -> None:
    assert resolve_model_id("veo-3.1-generate-preview") == "veo-3.1-generate-001"
    preview = estimate_video_cost("veo-3.1-generate-preview", 8)
    vertex = estimate_video_cost("veo-3.1-generate-001", 8)
    assert preview is not None and vertex is not None
    assert preview.usd == vertex.usd


# ============================================================================
# estimate_video_cost
# ============================================================================


@pytest.mark.parametrize("model", list(_VIDEO_PRICING))
def test_every_video_model_returns_a_positive_estimate(model: str) -> None:
    estimate = estimate_video_cost(model, 8)
    assert estimate is not None
    assert estimate.usd > 0
    assert estimate.is_estimate is True
    assert estimate.unit == "second-of-video"


def test_video_estimate_matches_published_per_second_rates() -> None:
    cases = [
        ("veo-3.1-generate-001", "720p", 0.40),
        ("veo-3.1-generate-001", "1080p", 0.40),
        ("veo-3.1-generate-001", "4K", 0.60),
        ("veo-3.1-fast-generate-001", "720p", 0.10),
        ("veo-3.1-fast-generate-001", "1080p", 0.12),
        ("veo-3.1-fast-generate-001", "4K", 0.30),
    ]
    for model, resolution, per_second in cases:
        estimate = estimate_video_cost(model, 8, resolution)
        assert estimate is not None, f"{model} @ {resolution}"
        assert estimate.usd == pytest.approx(8 * per_second)
        assert estimate.breakdown["usd_per_second"] == pytest.approx(per_second)


def test_omni_per_second_derives_from_its_token_rate() -> None:
    # 5,792 tokens per second of 720p video @ $17.50 per 1M tokens. The quote
    # covers one frame of encoder overhang (omni renders a fraction over
    # nominal), so the total is priced on 6s + one frame while the rate itself
    # is unchanged.
    from src.pricing import OMNI_ENCODER_ALLOWANCE_SECONDS

    estimate = estimate_video_cost(OMNI_MODEL, 6)
    assert estimate is not None
    quoted_seconds = 6 + OMNI_ENCODER_ALLOWANCE_SECONDS
    assert estimate.usd == pytest.approx(quoted_seconds * 5792 * 17.50 / 1e6)
    assert estimate.breakdown["usd_per_second"] == pytest.approx(0.10136)


def test_omni_quotes_never_undershoot_the_rendered_cost() -> None:
    """A pre-flight may over-state but must never under-state — the tools say
    so explicitly. Omni's container lands a fraction over nominal (3s measured
    3.01s, a 10s edit measured 10.01s), so every omni quote came in just under
    the metered cost until an allowance was added. Veo measured exactly on
    nominal and gets none."""
    from src.pricing import quote_duration_for

    for nominal, measured in ((3.0, 3.01), (8.0, 8.01), (10.0, 10.01)):
        quote = estimate_video_cost(OMNI_MODEL, nominal)
        metered = actual_video_cost(
            OMNI_MODEL, measured, "720p", True, snap_duration=False
        )
        assert quote is not None and metered is not None
        assert quote.usd >= metered.usd, f"{nominal}s quote undershot {measured}s"

    # Veo is unaffected: no allowance, so a quote matches to the cent.
    assert quote_duration_for("veo-3.1-fast-generate-001", 4.0) == 4.0
    veo = estimate_video_cost("veo-3.1-fast-generate-001", 4)
    assert veo is not None and veo.usd == pytest.approx(4 * 0.10)


def test_video_resolution_tiers_increase_with_resolution() -> None:
    fast_720 = estimate_video_cost("veo-3.1-fast-generate-001", 8, "720p")
    fast_1080 = estimate_video_cost("veo-3.1-fast-generate-001", 8, "1080p")
    fast_4k = estimate_video_cost("veo-3.1-fast-generate-001", 8, "4K")
    assert fast_720 is not None and fast_1080 is not None and fast_4k is not None
    assert fast_720.usd < fast_1080.usd < fast_4k.usd


def test_resolution_spelling_is_normalized() -> None:
    upper = estimate_video_cost("veo-3.1-generate-001", 8, "4K")
    lower = estimate_video_cost("veo-3.1-generate-001", 8, "4k")
    assert upper is not None and lower is not None
    assert upper.usd == lower.usd


def test_veo_has_no_published_360p_rate_so_returns_none() -> None:
    # 360p is omni's draft tier; Veo publishes no rate for it.
    assert estimate_video_cost("veo-3.1-generate-001", 8, "360p") is None


def test_unknown_resolution_returns_none() -> None:
    assert estimate_video_cost("veo-3.1-generate-001", 8, "480p") is None


def test_unknown_video_model_returns_none() -> None:
    assert estimate_video_cost("sora-99", 8) is None
    assert actual_video_cost("sora-99", 8) is None


def test_audio_flag_does_not_change_the_price_but_is_explained() -> None:
    with_audio = estimate_video_cost("veo-3.1-generate-001", 8, include_audio=True)
    without_audio = estimate_video_cost("veo-3.1-generate-001", 8, include_audio=False)
    assert with_audio is not None and without_audio is not None
    # Google publishes one Veo 3.1 rate that already bundles audio.
    assert with_audio.usd == without_audio.usd
    assert "no discount" in without_audio.detail
    assert "no discount" not in with_audio.detail


@pytest.mark.parametrize("model", [OMNI_1_2_MODEL, OMNI_PREVIEW_MODEL])
def test_an_omni_cost_never_says_its_audio_was_disabled(model: str) -> None:
    # Omni has no audio switch, yet every omni call site prices with
    # include_audio=False; a live L8 cost read "audio disabled" for a render
    # that carried its native audio.
    quoted = estimate_video_cost(model, 3, "720p", include_audio=False)
    metered = actual_video_cost(model, 3.03, "720p", include_audio=False)
    assert quoted is not None and metered is not None
    for cost in (quoted, metered):
        assert "audio" not in cost.detail, cost.detail


def test_omni_prices_a_non_720p_request_at_what_it_actually_renders() -> None:
    at_1080 = estimate_video_cost(OMNI_MODEL, 6, "1080p")
    at_720 = estimate_video_cost(OMNI_MODEL, 6, "720p")
    assert at_1080 is not None and at_720 is not None
    assert at_1080.usd == at_720.usd
    assert "720p" in at_1080.detail


# ============================================================================
# Duration snapping
# ============================================================================


@pytest.mark.parametrize(
    "requested,expected",
    [
        (0, 4),
        (3, 4),
        (4, 4),
        (5, 4),
        (5.4, 6),
        (5.6, 6),
        (6, 6),
        (7, 6),
        (8, 8),
        (30, 8),
    ],
)
def test_veo_durations_snap_to_the_allowed_set(requested: float, expected: int) -> None:
    # Mirrors src/video.py exactly, ties included (5s snaps down to 4s).
    assert snap_video_duration("veo-3.1-generate-001", requested) == expected
    estimate = estimate_video_cost("veo-3.1-generate-001", requested)
    assert estimate is not None
    assert estimate.breakdown["seconds"] == float(expected)
    assert estimate.usd == pytest.approx(expected * 0.40)


def test_reference_and_extend_modes_use_their_forced_durations() -> None:
    assert snap_video_duration("veo-3.1-generate-001", 4, "reference_to_video") == 8
    assert snap_video_duration("veo-3.1-generate-001", 4, "extend_video") == 7

    extend = estimate_video_cost(
        "veo-3.1-generate-001", 4, generation_mode="extend_video"
    )
    assert extend is not None
    assert extend.breakdown["seconds"] == 7.0
    assert extend.usd == pytest.approx(7 * 0.40)


@pytest.mark.parametrize(
    "requested,expected", [(0, 3), (2, 3), (3, 3), (6.4, 6), (10, 10), (99, 10)]
)
def test_omni_durations_clamp_to_the_documented_range(
    requested: float, expected: int
) -> None:
    assert snap_video_duration(OMNI_MODEL, requested) == expected


# ============================================================================
# actual_image_cost
# ============================================================================


def test_actual_image_cost_with_modality_breakdown_is_exact() -> None:
    usage = FakeUsageMetadata(
        prompt_token_count=1500,
        candidates_token_count=1180,
        total_token_count=2680,
        candidates_tokens_details=[
            FakeModalityTokenCount(FakeMediaModality("IMAGE"), 1120),
            FakeModalityTokenCount(FakeMediaModality("TEXT"), 60),
        ],
    )
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    assert cost.is_estimate is False
    assert cost.unit == "token"
    expected = (1500 * 0.5 + 1120 * 60 + 60 * 3) / 1e6
    assert cost.usd == pytest.approx(expected)
    assert cost.breakdown["output_image_tokens"] == 1120.0
    assert cost.breakdown["output_text_tokens"] == 60.0


def test_actual_image_cost_accepts_a_plain_dict() -> None:
    usage: dict[str, Any] = {
        "prompt_token_count": 1500,
        "candidates_token_count": 1180,
        "candidates_tokens_details": [
            {"modality": "IMAGE", "token_count": 1120},
            {"modality": "TEXT", "token_count": 60},
        ],
    }
    from_dict = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    from_object = actual_image_cost(
        "gemini-3.1-flash-image",
        FakeUsageMetadata(
            prompt_token_count=1500,
            candidates_token_count=1180,
            candidates_tokens_details=[
                FakeModalityTokenCount("IMAGE", 1120),
                FakeModalityTokenCount("TEXT", 60),
            ],
        ),
        "1K",
        1,
    )
    assert from_dict is not None and from_object is not None
    assert from_dict.usd == pytest.approx(from_object.usd)


def test_actual_image_cost_accepts_camel_case_rest_keys() -> None:
    usage = {
        "promptTokenCount": 1500,
        "candidatesTokenCount": 1180,
        "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
    }
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    assert cost.breakdown["input_tokens"] == 1500.0
    assert cost.breakdown["output_image_tokens"] == 1120.0


def test_actual_image_cost_splits_a_bare_total_using_the_documented_counts() -> None:
    # No modality detail: the documented 1120 image tokens are attributed at
    # the image rate and the remainder at the (much cheaper) text rate.
    usage = FakeUsageMetadata(prompt_token_count=100, candidates_token_count=1200)
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    assert cost.is_estimate is False
    expected = (100 * 0.5 + 1120 * 60 + 80 * 3) / 1e6
    assert cost.usd == pytest.approx(expected)


def test_actual_image_cost_never_over_attributes_image_tokens() -> None:
    # Fewer output tokens than a full image: everything is image, none text.
    usage = FakeUsageMetadata(prompt_token_count=0, candidates_token_count=500)
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    assert cost.breakdown["output_image_tokens"] == 500.0
    assert "output_text_tokens" not in cost.breakdown


def test_actual_image_cost_bills_thinking_tokens_at_the_text_rate() -> None:
    usage = FakeUsageMetadata(
        prompt_token_count=0,
        candidates_token_count=1120,
        thoughts_token_count=800,
        candidates_tokens_details=[FakeModalityTokenCount("IMAGE", 1120)],
    )
    cost = actual_image_cost("gemini-3-pro-image", usage, "1K", 1)
    assert cost is not None
    expected = (1120 * 120 + 800 * 12) / 1e6
    assert cost.usd == pytest.approx(expected)


def test_actual_image_cost_falls_back_to_unit_pricing_without_usage() -> None:
    for usage in (None, BareObject(), {}, FakeUsageMetadata()):
        cost = actual_image_cost("gemini-3.1-flash-image", usage, "2K", 2)
        assert cost is not None
        assert cost.is_estimate is True
        assert cost.unit == "image"
        assert cost.usd == pytest.approx(2 * 0.1008)


def test_actual_image_cost_tolerates_none_and_garbage_fields() -> None:
    usage = FakeUsageMetadata(
        prompt_token_count=None,
        candidates_token_count=1120,
        candidates_tokens_details=[
            FakeModalityTokenCount(None, 5),
            FakeModalityTokenCount("IMAGE", None),  # type: ignore[arg-type]
            FakeModalityTokenCount("UNRECOGNIZED_MODALITY", 42),
        ],
    )
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    # No usable modality rows, so it fell back to the reported total.
    assert cost.breakdown["input_tokens"] == 0.0
    assert cost.breakdown["output_image_tokens"] == 1120.0


def test_actual_image_cost_ignores_nonsense_token_counts() -> None:
    usage = {"prompt_token_count": float("nan"), "candidates_token_count": -5}
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    # Both fields are unusable, so this degrades to the unit-priced fallback.
    assert cost.is_estimate is True
    assert cost.usd == pytest.approx(0.0672)


def test_actual_image_cost_resolves_superseded_ids() -> None:
    usage = FakeUsageMetadata(prompt_token_count=0, candidates_token_count=1120)
    superseded = actual_image_cost("gemini-2.5-flash-image", usage, "1K", 1)
    current = actual_image_cost("gemini-3.1-flash-lite-image", usage, "1K", 1)
    assert superseded is not None and current is not None
    assert superseded.usd == current.usd


# ============================================================================
# actual_video_cost
# ============================================================================


def test_actual_video_cost_uses_the_reported_duration_verbatim() -> None:
    # 7s is a real extend_video output; re-snapping it would corrupt the cost.
    cost = actual_video_cost("veo-3.1-generate-001", 7, "1080p")
    assert cost is not None
    assert cost.is_estimate is False
    assert cost.breakdown["seconds"] == 7.0
    assert cost.usd == pytest.approx(7 * 0.40)


def test_actual_video_cost_can_snap_a_requested_duration_on_demand() -> None:
    cost = actual_video_cost("veo-3.1-generate-001", 5, snap_duration=True)
    assert cost is not None
    assert cost.breakdown["seconds"] == 4.0


def test_actual_video_cost_prefers_reported_video_tokens_for_omni() -> None:
    usage = FakeUsageMetadata(
        prompt_token_count=2000,
        candidates_token_count=34752,
        candidates_tokens_details=[
            FakeModalityTokenCount(FakeMediaModality("VIDEO"), 34752),
        ],
    )
    cost = actual_video_cost(OMNI_MODEL, 6, usage_metadata=usage)
    assert cost is not None
    assert cost.is_estimate is False
    assert cost.unit == "token"
    expected = (2000 * 1.50 + 34752 * 17.50) / 1e6
    assert cost.usd == pytest.approx(expected)


def test_actual_video_cost_ignores_video_tokens_for_veo_which_bills_per_second() -> (
    None
):
    usage = {"candidates_tokens_details": [{"modality": "VIDEO", "token_count": 99999}]}
    cost = actual_video_cost("veo-3.1-generate-001", 8, usage_metadata=usage)
    assert cost is not None
    assert cost.unit == "second-of-video"
    assert cost.usd == pytest.approx(8 * 0.40)


def test_actual_video_cost_without_duration_or_usage_returns_none() -> None:
    assert actual_video_cost("veo-3.1-generate-001") is None
    assert actual_video_cost("veo-3.1-generate-001", None, usage_metadata=None) is None
    assert actual_video_cost(OMNI_MODEL, None, usage_metadata=BareObject()) is None


def test_actual_video_cost_returns_none_for_an_unpriced_resolution() -> None:
    assert actual_video_cost("veo-3.1-generate-001", 8, "360p") is None


# ============================================================================
# sum_costs
# ============================================================================


def test_sum_costs_totals_a_multi_beat_clip() -> None:
    beats = [
        estimate_video_cost("veo-3.1-generate-001", 8, "720p"),
        estimate_video_cost("veo-3.1-generate-001", 6, "720p"),
        estimate_video_cost("veo-3.1-fast-generate-001", 4, "720p"),
    ]
    total = sum_costs(beats, label="reel")
    assert total.usd == pytest.approx(8 * 0.40 + 6 * 0.40 + 4 * 0.10)
    assert total.unit == "second-of-video"
    assert total.is_estimate is True
    assert total.breakdown["seconds"] == 18.0
    assert total.breakdown["components"] == 3.0
    assert "reel" in total.detail


def test_sum_costs_does_not_accumulate_rounding_error() -> None:
    beats = [estimate_image_cost("gemini-3.1-flash-image", "1K") for _ in range(1000)]
    total = sum_costs(beats)
    assert total.usd == pytest.approx(1000 * 0.0672, rel=1e-12)


def test_sum_costs_marks_units_mixed_when_components_differ() -> None:
    total = sum_costs(
        [
            estimate_image_cost("gemini-3.1-flash-image", "1K"),
            estimate_video_cost("veo-3.1-generate-001", 8),
        ]
    )
    assert total.unit == "mixed"


def test_sum_costs_flags_unpriced_components_rather_than_hiding_them() -> None:
    total = sum_costs(
        [
            estimate_video_cost("veo-3.1-generate-001", 8),
            estimate_video_cost("sora-9", 8),
        ]
    )
    assert total.usd == pytest.approx(8 * 0.40)
    assert total.is_estimate is True
    assert total.breakdown["unpriced_components"] == 1.0
    assert "lower bound" in total.detail


def test_sum_costs_of_nothing_is_zero() -> None:
    total = sum_costs([])
    assert total.usd == 0.0
    assert total.breakdown["components"] == 0.0


def test_sum_costs_of_actual_costs_stays_actual() -> None:
    total = sum_costs(
        [
            actual_video_cost("veo-3.1-generate-001", 8),
            actual_video_cost("veo-3.1-generate-001", 6),
        ]
    )
    assert total.is_estimate is False


# ============================================================================
# format_cost
# ============================================================================


@pytest.mark.parametrize(
    "usd,expected",
    [
        (0.0, "$0.00"),
        (12.5, "$12.50"),
        (1234.567, "$1,234.57"),
        (0.40, "$0.40"),
        (0.0672, "$0.0672"),
        # The case that must never render as "$0.00".
        (0.0043, "$0.0043"),
        (0.00056, "$0.00056"),
        (0.000001, "$0.000001"),
        (-0.0043, "-$0.0043"),
    ],
)
def test_format_cost_keeps_enough_precision(usd: float, expected: str) -> None:
    assert format_cost(usd) == expected


def test_format_cost_never_renders_a_real_charge_as_free() -> None:
    for usd in (0.004, 0.0001, 0.00001):
        assert format_cost(usd) != "$0.00"


def test_format_cost_accepts_a_cost_estimate_and_none() -> None:
    estimate = estimate_image_cost("gemini-3.1-flash-image", "1K")
    assert estimate is not None
    assert format_cost(estimate) == "$0.0672"
    assert format_cost(None) == "unpriced"
    assert format_cost(float("inf")) == "unpriced"


def test_format_cost_line_marks_estimates_with_a_tilde() -> None:
    estimate = estimate_video_cost("veo-3.1-generate-001", 8)
    actual = actual_video_cost("veo-3.1-generate-001", 8)
    assert estimate is not None and actual is not None
    assert format_cost_line(estimate).startswith("~$3.20")
    assert format_cost_line(actual).startswith("$3.20")
    assert format_cost_line(None) == "unpriced"


# ============================================================================
# Reporting helpers
# ============================================================================


def test_cost_to_dict_is_json_shaped_and_carries_the_as_of_date() -> None:
    estimate = estimate_image_cost("gemini-3.1-flash-image", "2K", 2)
    payload = cost_to_dict(estimate)
    assert payload is not None
    assert payload["usd"] == pytest.approx(0.2016)
    assert payload["usd_display"] == "$0.2016"
    assert payload["is_estimate"] is True
    assert payload["pricing_as_of"] == PRICING_AS_OF
    assert isinstance(payload["breakdown"], dict)
    assert cost_to_dict(None) is None


def test_describe_model_pricing_exposes_rates_and_source() -> None:
    image = describe_model_pricing("imagen-4.0-generate-001")
    assert image is not None
    assert image["kind"] == "image"
    # Reports the model that will really be billed, plus what was asked for.
    assert image["model"] == "gemini-nano-banana-3"
    assert image["requested_model"] == "imagen-4.0-generate-001"
    assert image["usd_per_image"]["1K"] == pytest.approx(0.0336)
    assert image["usd_per_image"]["8K"] == pytest.approx(0.3402)
    assert image["source"] in PRICING_SOURCES.values()

    video = describe_model_pricing("veo-3.1-fast-generate-001")
    assert video is not None
    assert video["kind"] == "video"
    assert video["usd_per_second"]["1080p"] == pytest.approx(0.12)
    assert video["audio_included_in_price"] is True

    assert describe_model_pricing("nope") is None


def test_cost_estimate_is_immutable() -> None:
    estimate = estimate_image_cost("gemini-3.1-flash-image")
    assert isinstance(estimate, CostEstimate)
    with pytest.raises(Exception):
        estimate.usd = 1.0  # type: ignore[misc]


def test_module_is_deterministic() -> None:
    first = estimate_image_cost("gemini-3.1-flash-image", "4K", 3)
    second = estimate_image_cost("gemini-3.1-flash-image", "4K", 3)
    assert first == second


# ============================================================================
# Superseded IDs price as the model that actually runs
# ============================================================================


@pytest.mark.parametrize("image_size", ["1K", "2K", "4K"])
def test_every_superseded_id_prices_as_its_own_replacement(image_size: str) -> None:
    """Each superseded ID must price as ITS replacement, not a shared default.

    The reroute targets are not uniform: the Imagen family and
    gemini-2.5-flash-image go to gemini-3.1-flash-image, but
    gemini-3-pro-image-preview goes to gemini-3-pro-image, which costs
    substantially more. Collapsing these onto one fallback target would quote
    roughly half the real price for anything pinned to the pro preview.

    Driven off the reroute tables so a future retirement is covered the moment
    it is added to src.image.
    """
    from src.image import _MODEL_SHUTDOWNS
    from src.pricing import estimate_image_cost

    superseded = _MODEL_SHUTDOWNS
    assert superseded, "expected at least one superseded model to check"

    for requested, (replacement, _shutdown) in superseded.items():
        got = estimate_image_cost(requested, image_size, 1)
        expected = estimate_image_cost(replacement, image_size, 1)
        assert got is not None, f"{requested} is unpriced"
        assert expected is not None, f"{replacement} is unpriced"
        assert got.usd == expected.usd, (
            f"{requested} priced as ${got.usd} but its replacement "
            f"{replacement} costs ${expected.usd}"
        )
        # The description must name the model that will really run, so a
        # reader is not told they are buying the alias they asked for.
        assert replacement in got.detail


def test_the_two_preview_aliases_do_not_collapse_onto_one_price() -> None:
    """A regression guard with teeth: the pro and flash previews must stay
    distinct. If a refactor routed both through one fallback target this is
    the assertion that fails. Google's table sends the flash preview to
    gemini-nano-banana-3 and the pro preview to gemini-3-pro-image."""
    from src.pricing import estimate_image_cost

    pro = estimate_image_cost("gemini-3-pro-image-preview", "4K", 1)
    flash = estimate_image_cost("gemini-3.1-flash-image-preview", "4K", 1)
    assert pro is not None and flash is not None
    assert pro.usd > flash.usd, "pro preview must not be priced at flash rates"
    assert pro.usd == estimate_image_cost("gemini-3-pro-image", "4K", 1).usd
    assert flash.usd == estimate_image_cost("gemini-nano-banana-3", "4K", 1).usd


def test_a_negative_duration_is_declined_not_snapped_to_the_floor() -> None:
    """A negative duration is a bad call, not a short clip.

    Snapping it to Veo's 4s floor quoted a real price for an impossible
    request — and disagreed with estimate_image_cost, which already declines
    a negative count.
    """
    from src.pricing import estimate_image_cost, estimate_video_cost

    assert estimate_video_cost("veo-3.1-generate-001", -5) is None
    assert estimate_video_cost("veo-3.1-fast-generate-001", -0.1) is None
    assert estimate_video_cost("gemini-omni-flash-preview", -1) is None
    assert estimate_image_cost("gemini-3.1-flash-image", "1K", -1) is None

    # Zero is a genuine request that snaps to the model's minimum, so it keeps
    # its price; only negatives are refused.
    zero = estimate_video_cost("veo-3.1-generate-001", 0)
    assert zero is not None and zero.usd > 0


def test_a_non_numeric_duration_is_declined() -> None:
    """Bad input must not raise out of a pricing lookup."""
    from src.pricing import estimate_video_cost

    assert estimate_video_cost("veo-3.1-generate-001", "soon") is None  # type: ignore[arg-type]


def test_actual_cost_prices_an_unsupported_size_at_the_real_tier() -> None:
    """flash-lite asked for 4K renders at its 1K default (the size is dropped
    upstream), so the metered bill must be the 1K figure — quoting the 4K
    tier would charge for pixels that were never produced."""
    from src.pricing import actual_image_cost

    usage = {
        "prompt_token_count": 9,
        "candidates_token_count": 1120,
        "total_token_count": 1129,
    }
    at_4k = actual_image_cost("gemini-3.1-flash-lite-image", usage, "4K", 1)
    at_1k = actual_image_cost("gemini-3.1-flash-lite-image", usage, "1K", 1)
    assert at_4k is not None and at_1k is not None
    assert at_4k.usd == at_1k.usd


def test_actual_cost_splits_text_tokens_out_at_the_text_rate() -> None:
    """Image models can emit text alongside the image. Those tokens bill at
    the text rate, not the 20x image rate; over-billing them would overstate
    every metered cost that includes commentary."""
    from src.pricing import actual_image_cost

    image_only = actual_image_cost(
        "gemini-3.1-flash-image",
        {"prompt_token_count": 0, "candidates_token_count": 1120},
        "1K",
        1,
    )
    with_text = actual_image_cost(
        "gemini-3.1-flash-image",
        {"prompt_token_count": 0, "candidates_token_count": 1120 + 200},
        "1K",
        1,
    )
    assert image_only is not None and with_text is not None
    assert with_text.breakdown.get("output_text_tokens") == 200
    # 200 tokens at $3/1M is $0.0006 — far below the $12/1M image rate.
    assert with_text.usd - image_only.usd == pytest.approx(200 * 3.00 / 1_000_000)


# ============================================================================
# Rate provenance
# ============================================================================
#
# A cost that carries only `pricing_as_of` says when someone checked a number,
# not what they checked it against — so a caller who doubts a quote has nowhere
# to go. These tests pin the URL (and the one caveat that URL does not cover)
# to the payload that actually crosses the MCP boundary.


def _image_note() -> str:
    """The shared image-rate note, read from the table rather than retyped."""
    note = _IMAGE_PRICING["gemini-3.1-flash-image"].source_note
    assert note is not None
    return note


def test_cost_to_dict_carries_the_source_url_not_just_a_date() -> None:
    """The published page behind the figure must reach the caller."""
    payload = cost_to_dict(estimate_image_cost("gemini-3.1-flash-image", "2K", 2))
    assert payload is not None
    assert payload["pricing_source"] == PRICING_SOURCES["gemini_api"]
    # Unchanged neighbours: this is additive, not a reshuffle.
    assert payload["pricing_as_of"] == PRICING_AS_OF
    assert payload["usd"] == pytest.approx(0.2016)


def test_an_image_quote_says_the_rate_holds_on_both_backends() -> None:
    """Image token rates are published on both pages, so the note points at
    the Vertex page too — a Vertex caller can check the figure where they
    actually bill."""
    payload = cost_to_dict(estimate_image_cost("gemini-3-pro-image", "4K"))
    assert payload is not None
    note = payload["pricing_source_note"]
    assert note is not None
    assert PRICING_SOURCES["vertex_ai"] in note


def test_a_veo_quote_is_sourced_to_the_vertex_page() -> None:
    """Veo runs on Vertex AI only, and Google removed it from the Gemini
    Developer API pricing page, so its rates are sourced to the Vertex page.
    That page labels the unit "count" and also lists a cheaper video-only
    rate this module does not apply; a caller checking the figure needs both
    facts, in the payload rather than a source-file docstring."""
    payload = cost_to_dict(estimate_video_cost("veo-3.1-generate-001", 8, "720p"))
    assert payload is not None
    assert payload["pricing_source"] == PRICING_SOURCES["vertex_ai"]
    note = payload["pricing_source_note"]
    assert note is not None
    assert "Vertex AI pricing page" in note
    assert '"count"' in note
    assert "Gemini Developer API" in note
    assert "include_audio=False" in note
    # The Veo caveat must not be confused with the image cross-check note.
    assert note != _image_note()


def test_omni_states_that_no_backend_claim_is_made() -> None:
    """Neither page says how Omni's token rates apply on the other backend.

    This note was originally left empty on the reasoning that silence beats a
    guess — right about not guessing, wrong about silence: every other rate
    carries a note, so a null here read as an oversight rather than a
    decision, and a reviewer flagged it as exactly that. Saying "no
    cross-backend equivalence is claimed" invents nothing and distinguishes
    "we looked and there is nothing to say" from "nobody checked".
    """
    payload = cost_to_dict(estimate_video_cost(OMNI_MODEL, 5))
    assert payload is not None
    assert payload["pricing_source"] == PRICING_SOURCES["gemini_api"]
    note = payload["pricing_source_note"]
    assert note is not None
    # States the absence of a claim; does not make one.
    assert "no cross-backend equivalence is claimed" in note
    assert "same" not in note.lower().split("cross-backend")[0]


@pytest.mark.parametrize("model", sorted(_IMAGE_PRICING))
def test_every_image_estimate_quotes_a_real_source_url(model: str) -> None:
    estimate = estimate_image_cost(model, "1K")
    assert estimate is not None
    assert estimate.source in PRICING_SOURCES.values()


@pytest.mark.parametrize("model", sorted(_VIDEO_PRICING))
def test_every_video_estimate_quotes_a_real_source_url(model: str) -> None:
    estimate = estimate_video_cost(model, 8, "720p")
    assert estimate is not None
    assert estimate.source in PRICING_SOURCES.values()


def test_actual_costs_carry_provenance_too() -> None:
    """Every path that can hand a caller a number: metered image tokens, the
    no-usage fallback, per-second video, and Omni's token billing."""
    metered = actual_image_cost(
        "gemini-3.1-flash-image",
        {"prompt_token_count": 12, "candidates_token_count": 1120},
        "1K",
        1,
    )
    fallback = actual_image_cost("gemini-3.1-flash-image", None, "1K", 1)
    per_second = actual_video_cost("veo-3.1-fast-generate-001", 8, "720p")
    omni_tokens = actual_video_cost(
        OMNI_MODEL,
        usage_metadata=FakeUsageMetadata(
            prompt_token_count=10,
            candidates_tokens_details=[
                FakeModalityTokenCount(FakeMediaModality("VIDEO"), 5792)
            ],
        ),
    )
    for cost in (metered, fallback, omni_tokens):
        assert cost is not None
        assert cost.source == PRICING_SOURCES["gemini_api"]
    # Veo is sourced to the Vertex page, the only backend it runs on.
    assert per_second is not None
    assert per_second.source == PRICING_SOURCES["vertex_ai"]
    assert per_second.source_note is not None


def test_superseded_ids_inherit_the_replacement_models_provenance() -> None:
    """The quote is for the model that really runs, so the URL must be too."""
    retired = estimate_image_cost("imagen-4.0-generate-001", "1K")
    replacement = estimate_image_cost("gemini-3.1-flash-image", "1K")
    assert retired is not None and replacement is not None
    assert retired.source == replacement.source
    assert retired.source_note == replacement.source_note


def test_sum_costs_keeps_a_source_every_component_shares() -> None:
    total = sum_costs(
        [
            estimate_video_cost("veo-3.1-generate-001", 8),
            estimate_video_cost("veo-3.1-fast-generate-001", 4),
        ]
    )
    assert total.source == PRICING_SOURCES["vertex_ai"]
    # Both are Veo, so the Veo caveat survives the aggregation.
    assert total.source_note is not None
    assert "Vertex AI pricing page" in total.source_note


def test_sum_costs_drops_a_source_its_components_do_not_share() -> None:
    """There is no "mixed" URL. Naming one page for a total that was priced
    from two would send a caller to a table missing half the money."""
    elsewhere = CostEstimate(
        usd=1.0,
        is_estimate=True,
        unit="image",
        detail="priced from the other page",
        breakdown={"images": 1.0},
        source=PRICING_SOURCES["gemini_api"],
    )
    total = sum_costs([estimate_video_cost("veo-3.1-generate-001", 8), elsewhere])
    assert total.usd == pytest.approx(8 * 0.40 + 1.0)
    assert total.source is None
    payload = cost_to_dict(total)
    assert payload is not None
    assert payload["pricing_source"] is None


def test_sum_costs_drops_a_note_the_components_do_not_share() -> None:
    """Image and omni rates come off the same page but carry different
    caveats, so the aggregate keeps the URL and drops the note rather than
    applying one kind of rate's caveat to the other's."""
    total = sum_costs(
        [
            estimate_image_cost("gemini-3.1-flash-image", "1K"),
            estimate_video_cost(OMNI_MODEL, 8),
        ]
    )
    assert total.unit == "mixed"
    assert total.source == PRICING_SOURCES["gemini_api"]
    # Neither component's caveat; only that they differ.
    assert total.source_note is not None
    assert total.source_note.startswith(
        "Its components were priced from tables with different notes"
    )


def test_sum_costs_does_not_lend_provenance_to_a_sourceless_component() -> None:
    """src.routing assembles plan quotes itself, with no source of its own.
    Summing one with a priced beat must not stamp this module's URL onto it."""
    assembled_elsewhere = CostEstimate(
        usd=2.5,
        is_estimate=True,
        unit="second-of-video",
        detail="plan quote built outside this module",
        breakdown={"seconds": 6.0},
    )
    assert assembled_elsewhere.source is None
    beat = estimate_video_cost("veo-3.1-generate-001", 8)
    # Both orderings, so the answer cannot depend on which component happened
    # to be seen first.
    for components in ([beat, assembled_elsewhere], [assembled_elsewhere, beat]):
        total = sum_costs(components)
        assert total.source is None
        assert beat.source_note is not None
        assert beat.source_note not in str(total.source_note)


def test_an_unpriced_component_does_not_erase_the_shared_source() -> None:
    """An unpriced beat adds no dollars, so it cannot contradict a source; the
    total is already flagged as a lower bound by unpriced_components."""
    total = sum_costs(
        [
            estimate_video_cost("veo-3.1-generate-001", 8),
            estimate_video_cost("sora-9", 8),
        ]
    )
    assert total.breakdown["unpriced_components"] == 1.0
    assert total.source == PRICING_SOURCES["vertex_ai"]


def test_a_cost_with_no_source_still_reports_the_key() -> None:
    """The payload shape is stable: provenance is null, never missing, so a
    client can render "source unknown" instead of crashing on a lookup."""
    payload = cost_to_dict(
        CostEstimate(
            usd=1.0,
            is_estimate=True,
            unit="image",
            detail="no provenance",
            breakdown={},
        )
    )
    assert payload is not None
    assert payload["pricing_source"] is None
    assert payload["pricing_source_note"] is None


def test_describe_model_pricing_exposes_the_source_caveat() -> None:
    video = describe_model_pricing("veo-3.1-generate-001")
    image = describe_model_pricing("gemini-3.1-flash-image")
    assert video is not None and image is not None
    assert '"count"' in video["source_note"]
    assert PRICING_SOURCES["vertex_ai"] in image["source_note"]


def test_source_notes_only_point_at_pages_the_module_actually_used() -> None:
    """A note is provenance, not prose: any URL inside one must be a page
    this module records, so nothing invents a per-model link."""
    notes = [
        pricing.source_note
        for pricing in (*_IMAGE_PRICING.values(), *_VIDEO_PRICING.values())
        if pricing.source_note is not None
    ]
    assert notes, "expected at least one sourcing caveat to be surfaced"
    for note in notes:
        for word in note.split():
            if word.startswith("http"):
                assert word.strip("()., ") in PRICING_SOURCES.values()


# ---------------------------------------------------------------------------
# Understanding models (the virtual director)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "input_rate", "output_rate"),
    [
        ("2026-11-30", 2.00, 10.00),
        ("2026-12-01", 4.00, 20.00),
    ],
)
def test_carbon_rates_step_up_on_their_published_day(
    day: str, input_rate: float, output_rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """$2.00 input through November 30, 2026, $4.00 from December 1, and
    $10 / $20 output, thinking included: Argon's rates and step."""
    import datetime

    import src.pricing as pricing

    monkeypatch.setattr(pricing, "_today", lambda: datetime.date.fromisoformat(day))
    estimate = pricing.estimate_understanding_cost(
        "gemini-4-carbon", 1_000_000, 1_000_000
    )
    assert estimate is not None
    assert estimate.usd == pytest.approx(input_rate + output_rate)
    assert estimate.source == pricing.PRICING_SOURCES["gemini_api"]


def test_flash_rates_step_up_on_new_years_day(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime

    import src.pricing as pricing

    monkeypatch.setattr(pricing, "_today", lambda: datetime.date(2026, 12, 31))
    before = pricing.estimate_understanding_cost("gemini-3.8-flash", 1_000_000, 0)
    monkeypatch.setattr(pricing, "_today", lambda: datetime.date(2027, 1, 1))
    after = pricing.estimate_understanding_cost("gemini-3.8-flash", 1_000_000, 0)
    assert before is not None and after is not None
    assert (before.usd, after.usd) == pytest.approx((0.75, 1.50))


def test_a_metered_call_bills_thinking_as_output_and_cache_hits_at_the_cached_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datetime

    import src.pricing as pricing

    monkeypatch.setattr(pricing, "_today", lambda: datetime.date(2026, 12, 2))
    cost = pricing.actual_understanding_cost(
        "gemini-4-carbon",
        {
            "prompt_tokens": 10_000,
            "cached_tokens": 4_000,
            "output_tokens": 500,
            "thought_tokens": 1_500,
        },
    )
    assert cost is not None and cost.is_estimate is False
    # 6,000 uncached at $4 + 4,000 cached at $0.20 + 2,000 output at $20.
    assert cost.usd == pytest.approx((6_000 * 4 + 4_000 * 0.20 + 2_000 * 20) / 1e6)


def test_the_quote_bounds_any_bill_at_the_output_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same day, same size: a call cannot bill past its cap, and the cache
    only lowers the bill, so the quote at the cap is a ceiling."""
    import src.pricing as pricing

    quote = pricing.estimate_understanding_cost("gemini-4-carbon", 5_000, 8_192)
    worst = pricing.actual_understanding_cost(
        "gemini-4-carbon",
        {
            "prompt_tokens": 5_000,
            "cached_tokens": 0,
            "output_tokens": 2_000,
            "thought_tokens": 6_192,
        },
    )
    cached = pricing.actual_understanding_cost(
        "gemini-4-carbon",
        {
            "prompt_tokens": 5_000,
            "cached_tokens": 5_000,
            "output_tokens": 100,
            "thought_tokens": 0,
        },
    )
    assert quote is not None and worst is not None and cached is not None
    assert quote.usd >= worst.usd >= cached.usd


def test_unknown_understanding_models_and_missing_usage_are_unpriced() -> None:
    import src.pricing as pricing

    assert pricing.estimate_understanding_cost("gemini-2.5-flash", 1, 1) is None
    assert pricing.actual_understanding_cost("gemini-4-carbon", None) is None
    # The director never calls Argon now, so it has no rate to fall back on.
    assert pricing.estimate_understanding_cost("gemini-4-argon", 1, 1) is None


@pytest.mark.parametrize(
    ("model", "last_intro_day", "first_standard_day"),
    [
        ("gemini-4-carbon", "2026-11-30", "2026-12-01"),
        ("gemini-3.8-flash", "2026-12-31", "2027-01-01"),
    ],
)
def test_the_vertex_credit_caveat_ends_with_the_introductory_rate(
    model: str,
    last_intro_day: str,
    first_standard_day: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 50% credit is how Vertex pays the introductory rate; a cost at the
    standard rate that still mentioned it would misdescribe the invoice."""
    import datetime

    import src.pricing as pricing

    usage = {"prompt_tokens": 1_000, "output_tokens": 200}
    for day, mentioned in ((last_intro_day, True), (first_standard_day, False)):
        monkeypatch.setattr(
            pricing, "_today", lambda d=day: datetime.date.fromisoformat(d)
        )
        for cost in (
            pricing.estimate_understanding_cost(model, 1_000, 200),
            pricing.actual_understanding_cost(model, usage),
        ):
            assert cost is not None and cost.source_note is not None
            assert ("50% credits" in cost.source_note) is mentioned, (day, cost)
            assert "global endpoint" in cost.source_note


def test_carbon_costs_report_the_day_its_rates_were_read() -> None:
    """Carbon replaced Argon after the last full re-read, so its costs carry
    their own date; 3.8 Flash was read on PRICING_AS_OF and reports that."""
    import src.pricing as pricing

    usage = {"prompt_tokens": 1_000, "output_tokens": 200}
    for cost in (
        pricing.estimate_understanding_cost("gemini-4-carbon", 1_000, 200),
        pricing.actual_understanding_cost("gemini-4-carbon", usage),
    ):
        assert pricing.cost_to_dict(cost)["pricing_as_of"] == "2026-12-01"
    for cost in (
        pricing.estimate_understanding_cost("gemini-3.8-flash", 1_000, 200),
        pricing.actual_understanding_cost("gemini-3.8-flash", usage),
    ):
        assert pricing.cost_to_dict(cost)["pricing_as_of"] == pricing.PRICING_AS_OF


def test_actual_image_cost_bills_text_the_modality_list_left_out() -> None:
    """The Gemini API can list IMAGE alone while candidates_token_count runs
    a few hundred higher; that surplus is text and bills at the text rate."""
    usage = FakeUsageMetadata(
        prompt_token_count=0,
        candidates_token_count=1500,
        candidates_tokens_details=[FakeModalityTokenCount("IMAGE", 1120)],
    )
    cost = actual_image_cost("gemini-3.1-flash-image", usage, "1K", 1)
    assert cost is not None
    assert cost.breakdown["output_image_tokens"] == 1120.0
    assert cost.breakdown["output_text_tokens"] == 380.0
    assert cost.usd == pytest.approx((1120 * 60 + 380 * 3) / 1e6)


# ============================================================================
# Per-table verification dates
# ============================================================================
#
# PRICING_AS_OF is the date of the last FULL re-read. A table verified on its
# own after that (Omni 1.2, which launched later) reports its own date, so its
# quotes are not dated before the rates existed, and nothing else is claimed
# to have been re-checked that day.


def test_a_table_verified_after_the_full_reread_reports_its_own_date() -> None:
    from src.omni import OMNI_1_2_MODEL
    from src.pricing import estimate_omni_upscale_cost

    later = _VIDEO_PRICING[OMNI_1_2_MODEL].as_of
    assert later is not None and later > PRICING_AS_OF
    # The record's own prose names the date; the field must agree with it.
    assert "November 6, 2026" in (_VIDEO_PRICING[OMNI_1_2_MODEL].source_note or "")
    assert later == "2026-11-06"

    for estimate in (
        estimate_video_cost(OMNI_1_2_MODEL, 10, "720p"),
        actual_video_cost(OMNI_1_2_MODEL, 10.0, "720p", False),
        estimate_omni_upscale_cost(10, "720p", "4K"),
    ):
        payload = cost_to_dict(estimate)
        assert payload is not None
        assert payload["pricing_as_of"] == later
    described = describe_model_pricing(OMNI_1_2_MODEL)
    assert described is not None and described["pricing_as_of"] == later


def test_tables_not_reverified_keep_the_full_reread_date() -> None:
    for estimate in (
        estimate_video_cost(OMNI_PREVIEW_MODEL, 10, "720p"),
        estimate_video_cost("veo-3.1-generate-001", 8, "720p"),
        estimate_image_cost("gemini-3.1-flash-image", "2K", 1),
    ):
        payload = cost_to_dict(estimate)
        assert payload is not None
        assert payload["pricing_as_of"] == PRICING_AS_OF
    assert pricing_coverage()["pricing_as_of"] == PRICING_AS_OF


def test_every_record_date_is_iso_and_not_before_the_full_reread() -> None:
    for model, record in _VIDEO_PRICING.items():
        if record.as_of is None:
            continue
        year, month, day = record.as_of.split("-")
        assert (len(year), len(month), len(day)) == (4, 2, 2), model
        assert record.as_of >= PRICING_AS_OF, model


def test_a_total_is_dated_by_its_stalest_rate() -> None:
    from src.omni import OMNI_1_2_MODEL

    newer = estimate_video_cost(OMNI_1_2_MODEL, 10, "720p")
    older = estimate_video_cost(OMNI_PREVIEW_MODEL, 10, "720p")
    assert newer is not None and older is not None
    same = cost_to_dict(sum_costs([newer, newer]))
    mixed = cost_to_dict(sum_costs([newer, older]))
    assert same is not None and mixed is not None
    assert same["pricing_as_of"] == newer.as_of
    assert mixed["pricing_as_of"] == PRICING_AS_OF


# ============================================================================
# Standalone upscaling: metered versus estimated
# ============================================================================


def test_a_measured_upscale_is_metered_without_the_encoder_allowance() -> None:
    """The convention every other omni cost follows: a length measured from
    the rendered file is what billed, so it gets no one-frame allowance and
    is not labelled an estimate."""
    from src.pricing import OMNI_ENCODER_ALLOWANCE_SECONDS, estimate_omni_upscale_cost

    quoted = estimate_omni_upscale_cost(6.0, "720p", "1080p")
    metered = estimate_omni_upscale_cost(6.0, "720p", "1080p", actual=True)
    assert quoted.is_estimate is True
    assert quoted.breakdown["seconds"] == pytest.approx(
        6.0 + OMNI_ENCODER_ALLOWANCE_SECONDS
    )
    assert metered.is_estimate is False
    assert metered.breakdown["seconds"] == 6.0
    assert metered.usd == pytest.approx(6.0 * 2896 * 12.0 / 1_000_000)


def test_a_reported_split_that_names_no_image_bills_no_image() -> None:
    """A pure-vector SVG reports TEXT alone. The fallback that attributes a
    rendered image's tokens first billed its 600 text tokens at the image
    rate, $0.018 for $0.0045."""
    usage = {
        "prompt_token_count": 0,
        "candidates_token_count": 600,
        "candidates_tokens_details": [{"modality": "TEXT", "token_count": 600}],
    }
    cost = actual_image_cost("gemini-nano-banana-3", usage, "2K", n=1)
    assert cost is not None and not cost.is_estimate
    assert cost.usd == pytest.approx(600 * 7.50 / 1_000_000)
    assert cost.breakdown["output_image_tokens"] == 0.0


def test_an_input_count_left_out_is_not_reported_as_zero() -> None:
    """A live 2K upscale came back with no prompt_token_count at all. The
    cost said "0 input tokens", which reads as Google billing none."""
    output = {
        "candidates_token_count": 1680,
        "candidates_tokens_details": [{"modality": "IMAGE", "token_count": 1680}],
    }
    missing = actual_image_cost("gemini-nano-banana-3", output, "2K", n=1)
    assert missing is not None
    assert missing.usd == pytest.approx(0.0504)
    assert "input tokens not reported" in missing.detail
    assert "0 input tokens" not in missing.detail
    zero = actual_image_cost(
        "gemini-nano-banana-3", {**output, "prompt_token_count": 0}, "2K", n=1
    )
    assert zero is not None and "0 input tokens" in zero.detail


def test_an_svg_quote_is_its_floor_and_names_the_price_of_a_layer() -> None:
    from src.pricing import estimate_svg_cost

    floor = estimate_svg_cost("gemini-nano-banana-3", None)
    assert floor is not None and floor.usd == 0.0 and floor.is_estimate
    assert floor.breakdown["usd_per_raster_layer"] == pytest.approx(0.0504)
    redrawn = estimate_svg_cost("gemini-nano-banana-3", "4K", source_images=1)
    assert redrawn is not None and redrawn.usd == pytest.approx(1120 * 1.5 / 1e6)
    assert redrawn.breakdown["usd_per_raster_layer"] == pytest.approx(0.0504)
    small = estimate_svg_cost("gemini-nano-banana-3", "1K")
    assert small is not None
    assert small.breakdown["usd_per_raster_layer"] == pytest.approx(0.0336)
