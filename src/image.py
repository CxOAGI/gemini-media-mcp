"""Image generation helpers."""

import asyncio
import base64
import dataclasses
import logging
import math
import re
import uuid
import warnings as warnings_module
from collections.abc import Mapping, Sequence
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, get_args

from google import genai
from google.auth import exceptions as google_auth_exceptions
from google.genai import types
from PIL import Image, ImageOps

from .storyboard import _sniff_mime

logger = logging.getLogger(__name__)

ImageModel = Literal[
    # Nano Banana 3 (the default) and Nano Banana 2.1
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    # Gemini 3.x image models, GA under suffix-less IDs
    "gemini-3-pro-image",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image",
]

# The model a tool uses when the caller names none, and the one an unlisted
# superseded ID is sent to. Defined once, here: src/routing.py and
# src/__main__.py read it rather than repeating the string.
NANO_BANANA_3 = "gemini-nano-banana-3"
DEFAULT_IMAGE_MODEL = NANO_BANANA_3

# IDs whose endpoints are gone (or imminently going). Calls to these fail with
# 404, so generate_image() reroutes them rather than letting the request die —
# see _MODEL_SHUTDOWNS. They are deliberately split out of ImageModel, the live
# catalog, but MUST stay in the MCP tool annotation: pydantic validates the
# model argument against it, so dropping them from the schema would reject a
# pinned caller's request with a validation error before the shim could run.
RetiredImageModel = Literal[
    # Imagen — every image endpoint discontinued 2026-08-17
    "imagen-3.0-capability-001",
    "imagen-3.0-capability-002",
    "imagen-3.0-fast-generate-001",
    "imagen-3.0-generate-001",
    "imagen-3.0-generate-002",
    "imagen-4.0-fast-generate-001",
    "imagen-4.0-generate-001",
    "imagen-4.0-ultra-generate-001",
    # Nano Banana 2 / Pro preview aliases — retired 2026-06-25, already dead
    "gemini-3-pro-image-preview",
    "gemini-3.1-flash-image-preview",
    # Nano Banana 1 — still served, shutdown scheduled 2027-03-15
    "gemini-2.5-flash-image",
]

# Superseded ID -> (replacement, shutdown date). One table, because whether a
# shutdown is past or future is a function of today's date, not a property to
# hard-code: classifying imagen-4.0-* as "retired" was correct on 2026-08-18
# and wrong on 2026-08-07, when it still had ten days of service left. Dates
# and replacements come from Google's published deprecation table, read
# 2026-12-08, the day gemini-nano-banana-3 launched and became the replacement
# it names for every Imagen ID and for the 3.1 Flash Image preview alias.
_MODEL_SHUTDOWNS: dict[str, tuple[str, str]] = {
    # Imagen — every image endpoint discontinued 2026-08-17...
    "imagen-3.0-capability-001": (NANO_BANANA_3, "2026-08-17"),
    "imagen-3.0-capability-002": (NANO_BANANA_3, "2026-08-17"),
    "imagen-3.0-fast-generate-001": (NANO_BANANA_3, "2026-08-17"),
    "imagen-3.0-generate-001": (NANO_BANANA_3, "2026-08-17"),
    # ...except this one, which Google shut down early.
    "imagen-3.0-generate-002": (NANO_BANANA_3, "2025-11-10"),
    "imagen-4.0-fast-generate-001": (NANO_BANANA_3, "2026-08-17"),
    "imagen-4.0-generate-001": (NANO_BANANA_3, "2026-08-17"),
    # Ultra went to gemini-3-pro-image while the table permitted either; it
    # names gemini-nano-banana-3 alone now, at about a quarter of the price.
    "imagen-4.0-ultra-generate-001": (NANO_BANANA_3, "2026-08-17"),
    # Nano Banana 2 / Pro preview aliases
    "gemini-3-pro-image-preview": ("gemini-3-pro-image", "2026-06-25"),
    "gemini-3.1-flash-image-preview": (NANO_BANANA_3, "2026-06-25"),
    # Nano Banana 1. Google moved its shutdown from 2026-10-02 to 2027-03-15
    # and names the Lite model as its replacement: both render 1K only.
    "gemini-2.5-flash-image": ("gemini-3.1-flash-lite-image", "2027-03-15"),
}

# Fallback for a superseded-looking ID absent from the table (e.g. a regional
# or newly-surfaced Imagen variant) — better than a guaranteed 404.
_SUPERSEDED_DEFAULT_TARGET = DEFAULT_IMAGE_MODEL
_SUPERSEDED_DEFAULT_SHUTDOWN = "2026-08-17"

# Served, but deprecated: ID -> (replacement Google recommends, the day it
# announced the deprecation). Google has published no shutdown date for these,
# so a request runs on the model it named and carries a notice, where an ID in
# _MODEL_SHUTDOWNS is sent to its replacement. Moving an entry there is the
# whole change once a date is published.
_DEPRECATED_IMAGE_MODELS: dict[str, tuple[str, str]] = {
    "gemini-3.1-flash-image": (NANO_BANANA_3, "2026-10-06"),
}


def _shutdown_phrase(shutdown: str, today: date | None = None) -> str:
    """Describe a shutdown in the right tense for today.

    A model with a future shutdown date still serves; saying it "was retired
    and no longer exists" is wrong, and would tell a Provisioned Throughput
    holder their model is already dead when they still have time to migrate.
    """
    now = today or date.today()
    try:
        when = date.fromisoformat(shutdown)
    except ValueError:  # pragma: no cover - table is hand-maintained
        return f"is superseded (shutdown {shutdown})"
    if when <= now:
        return f"was retired on {shutdown} and no longer exists"
    return f"is scheduled for shutdown on {shutdown}"


# Output sizes a model can actually produce. Only models with a restriction are
# listed; anything absent accepts the full ImageSize range, which today is
# gemini-nano-banana-3 alone, the one model that renders 8K. gemini-3.1-flash-
# lite-image is 1K-only — 2K and 4K are documented as unsupported.
_UP_TO_4K = frozenset({"1K", "2K", "4K"})
_IMAGE_SIZE_SUPPORT: dict[str, frozenset[str]] = {
    "gemini-nano-banana-2.1": _UP_TO_4K,
    "gemini-3-pro-image": _UP_TO_4K,
    "gemini-3.1-flash-image": _UP_TO_4K,
    "gemini-3.1-flash-lite-image": frozenset({"1K"}),
}

# Thinking levels a request may choose, per model. gemini-3-pro-image is
# absent: it thinks at a level of its own that the API does not expose.
_THINKING_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-nano-banana-3": ("minimal", "medium", "high"),
    "gemini-nano-banana-2.1": ("minimal", "medium", "high"),
    "gemini-3.1-flash-image": ("minimal", "high"),
    "gemini-3.1-flash-lite-image": ("minimal", "high"),
}


def _field(obj: Any, *names: str) -> Any:
    """Read the first present field from an SDK object or a plain mapping.

    Duck-typed on purpose: the SDK returns objects, but a REST-shaped dict and
    a hand-rolled double must read the same way, and a missing field must never
    raise.
    """
    for name in names:
        value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _modality_details(details: Any) -> list[dict[str, Any]]:
    """Flatten a ``*_tokens_details`` list into plain, JSON-safe entries.

    ``src.pricing`` prices an image call exactly when the response says how the
    output split across modalities. Dropping these lists forced every live call
    onto the fallback heuristic, which attributes only the table's image-token
    count and bills every remaining candidate token at the TEXT rate — a 20x
    understatement whenever a response carries more than one image part (a
    thinking model's interim renders do exactly that). The shape emitted here
    (``modality`` as a string, ``token_count`` as an int) is what
    ``pricing._modality_tokens`` reads.
    """
    if not isinstance(details, Sequence) or isinstance(details, (str, bytes)):
        return []
    entries: list[dict[str, Any]] = []
    for entry in details:
        modality = _field(entry, "modality")
        tokens = _field(entry, "token_count", "tokenCount")
        if modality is None or not isinstance(tokens, int) or isinstance(tokens, bool):
            continue
        # Modality arrives as an enum on the SDK path; str(enum) would serialize
        # as "MediaModality.IMAGE", which pricing matches but reads badly in the
        # response payload, so unwrap .value when it has one.
        entries.append(
            {
                "modality": str(getattr(modality, "value", modality)),
                "token_count": tokens,
            }
        )
    return entries


def _usage_dict(response: Any) -> dict[str, Any] | None:
    """Extract token counts from a response's usage_metadata as a plain dict.

    Returned to the caller so cost can be computed from what the API actually
    metered rather than from a pre-flight estimate. Kept as plain data (ints
    and lists of small dicts) because the result travels through
    ``json.dumps`` in the MCP layer, which cannot serialize the SDK's usage
    object.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    fields = (
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
    )
    out: dict[str, Any] = {}
    for field in fields:
        value = getattr(usage, field, None)
        if isinstance(value, int):
            out[field] = value
    # The per-modality breakdown is the only thing that lets pricing bill image
    # output at the image rate instead of guessing, so it has to survive the
    # trip to plain data.
    for field, alias in (
        ("prompt_tokens_details", "promptTokensDetails"),
        ("candidates_tokens_details", "candidatesTokensDetails"),
    ):
        entries = _modality_details(_field(usage, field, alias))
        if entries:
            out[field] = entries
    return out or None


def _supports_image_size(model_id: str, image_size: str) -> bool:
    """Whether ``model_id`` can produce ``image_size``.

    Models absent from ``_IMAGE_SIZE_SUPPORT`` have no documented restriction
    and are assumed to accept the full range.
    """
    supported = _IMAGE_SIZE_SUPPORT.get(model_id)
    return supported is None or image_size in supported


# Image models that share enhanced capabilities (image_config, up to 14
# reference images, global-location Vertex): the Gemini 3.x ones and the Nano
# Banana models named after them. The retired -preview aliases are absent by
# design: reroute rewrites them to these GA IDs before any lookup.
_GEMINI3_IMAGE_MODELS = {
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image",
}

# Decompression-bomb guards for input images. The byte caps upstream bound what
# arrives on the wire, which says nothing about what it costs to DECODE: a solid
# 9999x9999 PNG is 316KB encoded and ~500MB in memory, and fourteen references
# like that took the server to 2.8GB RSS because every decoded frame stays alive
# until generate_content returns. Pillow's own MAX_IMAGE_PIXELS does not bound
# this either — it only warns until twice its limit.
#
# Ceiling on the SOURCE pixel count, checked from the header before any pixels
# are decoded. Roughly 6300x6300, and deliberately under the 50MP Pillow limit
# the server installs so a permitted image never trips the bomb warning.
_MAX_SOURCE_PIXELS = 40_000_000
# What is RETAINED per image. Gemini downsamples image input to a few hundred
# thousand pixels before tokenizing it, so shrinking a larger source costs
# nothing the model can see while capping each held frame at ~12MB.
_MAX_DECODED_PIXELS = 4_000_000
# Ceiling on the retained pixels of a whole request. An edit input plus the
# fourteen references Gemini 3.x allows, each at the full per-image budget,
# stay under this — the documented workflow cannot trip it. It is here so that
# raising the per-image budget cannot silently reintroduce the batch blow-up.
_MAX_TOTAL_DECODED_PIXELS = 64_000_000


# File extension per image MIME type, for the formats the Gemini image models
# are known to return plus the one more the shared sniffer recognises.
_IMAGE_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _image_extension(data: bytes, declared_mime: str | None) -> str:
    """Return the file extension that matches the rendered image's bytes.

    Every render used to be written as ``.png``. The models do not always
    return PNG: renders from gemini-3.1-flash-lite-image were found on disk as
    JPEG bytes behind a ``.png`` name, which breaks any consumer that checks a
    file's extension against its content (Google Merchant Center requires the
    two to match). The bytes decide. The declared MIME type is the fallback
    for a format the sniff does not know, and PNG remains the last resort.
    """
    sniffed = _sniff_mime(data)
    if sniffed != "image/png" or data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _IMAGE_EXTENSIONS[sniffed]
    return _IMAGE_EXTENSIONS.get((declared_mime or "").lower(), ".png")


def _megapixels(pixels: float) -> str:
    """Format a pixel count for an error message."""
    return f"{pixels / 1_000_000:.1f}MP"


def _refuse_oversized_source(label: str, width: int, height: int) -> None:
    """Refuse an input over the source pixel limit, from its header's size."""
    pixels = width * height
    if pixels > _MAX_SOURCE_PIXELS:
        raise ValueError(
            f"{label} is {width}x{height} ({_megapixels(pixels)}), above the "
            f"{_megapixels(_MAX_SOURCE_PIXELS)} limit for input images. "
            "Downscale it before sending."
        )


def _open_input_image(data: bytes, label: str, budget: int) -> Image.Image:
    """Decode one input image within the decompression-bomb budget.

    Args:
        data: Encoded image bytes.
        label: How this image is named in an error, e.g. "Reference image 3".
        budget: Retained-pixel allowance left for the rest of the request.

    Returns:
        A decoded image, downscaled when the source exceeds the per-image
        budget. The caller owns it and must close it.

    Raises:
        ValueError: If the source is too large to decode, or the request's
            total decoded budget is exhausted.
    """
    if not data:
        raise ValueError(f"{label} is empty (0 bytes).")
    try:
        image = Image.open(BytesIO(data))
    except Exception as exc:
        raise ValueError(f"{label} is not a readable image ({exc}).") from exc
    try:
        width, height = image.size
        pixels = width * height
        # Checked before .load(): the point is to never materialize the bitmap.
        _refuse_oversized_source(label, width, height)
        if pixels > _MAX_DECODED_PIXELS:
            scale = math.sqrt(_MAX_DECODED_PIXELS / pixels)
            target = (max(1, int(width * scale)), max(1, int(height * scale)))
            # thumbnail() drafts JPEG decoding down inside the decoder and
            # replaces the bitmap in place, so the oversized copy never sits
            # alongside the small one.
            image.thumbnail(target, Image.Resampling.LANCZOS)
        else:
            image.load()
        # Upright, as the image is displayed. The SDK re-encodes a decoded
        # image as PNG and the EXIF orientation does not go with it, so a
        # phone portrait (stored 640x480, tagged to turn) reached the model
        # on its side. Same pixel count, so the budgets below still hold.
        ImageOps.exif_transpose(image, in_place=True)
        retained = image.width * image.height
        if retained > budget:
            raise ValueError(
                f"{label} ({image.width}x{image.height}) does not fit this "
                f"request's remaining decoded-image budget of "
                f"{_megapixels(budget)} (total "
                f"{_megapixels(_MAX_TOTAL_DECODED_PIXELS)}). Send fewer or "
                "smaller reference images."
            )
    except BaseException:
        image.close()
        raise
    return image


def _prepare_input_images(
    image_bytes: bytes | None,
    reference_images: list[bytes] | None,
    max_refs: int,
) -> list[Image.Image]:
    """Decode the edit input and reference images under the pixel budgets.

    Raises:
        ValueError: If any image blows a budget. Everything already decoded is
            closed first, so a rejected batch does not leak the frames that
            preceded it.
    """
    sources: list[tuple[str, bytes]] = []
    if image_bytes:
        sources.append(("The input image", image_bytes))
    if reference_images:
        for position, ref_bytes in enumerate(reference_images[:max_refs], start=1):
            sources.append((f"Reference image {position}", ref_bytes))

    images: list[Image.Image] = []
    remaining = _MAX_TOTAL_DECODED_PIXELS
    try:
        for label, data in sources:
            image = _open_input_image(data, label, remaining)
            images.append(image)
            remaining -= image.width * image.height
    except BaseException:
        for image in images:
            image.close()
        raise
    return images


# Lazily-created, module-level cached Vertex AI client pinned to the "global"
# location. Gemini 3.x image models require the global location on Vertex; this
# avoids re-creating a brand-new client on every call.
_vertex_global_client: genai.Client | None = None


def _get_vertex_global_client() -> genai.Client:
    """Return a memoized Vertex AI client pinned to the global location.

    Gemini 3.x image models require ``location="global"`` on Vertex AI. The
    client is created lazily on first use and reused on subsequent calls.
    """
    global _vertex_global_client
    if _vertex_global_client is None:
        # Built the way every other Vertex client is, credentials included.
        # This one was missed when credentials became an in-process object,
        # so on an inline-JSON deployment it fell into Application Default
        # Credentials, found nothing, and every default-model image render
        # failed with DefaultCredentialsError.
        from .credentials import vertex_client_kwargs

        _vertex_global_client = genai.Client(**vertex_client_kwargs(location="global"))
    return _vertex_global_client


# Output image size options. Must use uppercase K (1K, 2K, 4K, 8K). 8K is
# gemini-nano-banana-3 only: see _IMAGE_SIZE_SUPPORT.
ImageSize = Literal["1K", "2K", "4K", "8K"]

# Sizes an upscale can target. There is no 1K upscaler.
UpscaleSize = Literal["2K", "4K", "8K"]

# Media resolution options for input processing
# Valid values are the enum values from google.genai.types.MediaResolution
MediaResolution = Literal[
    "MEDIA_RESOLUTION_LOW",
    "MEDIA_RESOLUTION_MEDIUM",
    "MEDIA_RESOLUTION_HIGH",
]

# How much the model reasons before it renders. Which of these a model takes
# is in _THINKING_LEVELS.
ThinkingLevel = Literal["minimal", "medium", "high"]

# Background of the rendered image, gemini-nano-banana-3 only. "transparent"
# returns an RGBA PNG; "auto" lets the model decide from the prompt and from
# the alpha channel of the input.
Background = Literal["auto", "transparent", "opaque"]

# Transport deadline for one image request. google-genai hands timeout=None
# straight to its HTTP client when HttpOptions.timeout is unset, which
# disables transport timeouts entirely, so a stalled connection held its
# worker thread for the life of the process. Google asks for 300 s or more on
# layer decomposition, SVG layering and 4K or 8K output; this is twice that.
_IMAGE_REQUEST_TIMEOUT_SECONDS = 600.0
_IMAGE_REQUEST_TIMEOUT_MS = int(_IMAGE_REQUEST_TIMEOUT_SECONDS * 1000)

# What gemini-nano-banana-3 documents for one upscale request.
MAX_UPSCALE_IMAGES = 14
# What to do about an upscale whose results do not fit one response.
UPSCALE_SPLIT_ADVICE = "split the images across several calls."
_UPSCALE_MIN_SIDE = 16
_UPSCALE_MAX_SIDE = 16_384
_UPSCALE_MAX_PIXELS = 8192 * 8192
_UPSCALE_MAX_ASPECT = 8.0
# An 8K upscale needs "at least a 2K-tier input (more than 2,048 patches of
# 32x32 px or a long side of at least 4,096 px)"; there is no 1K-to-8K
# upscaler. 2,048 patches is about 2.1 megapixels, a square of about 1450 px.
_UPSCALE_8K_MIN_PIXELS = 2048 * 32 * 32
_UPSCALE_8K_MIN_LONG_SIDE = 4096

# Bytes of input one request may carry inline. The Gemini API documents a
# total request size of 20MB for inline image data. That is counted here on
# the raw bytes, not on their base64 form in the request body: on 2026-12-09
# the API took an upscale of a 17.0 MB PNG, 22.7 MB once encoded. Vertex AI
# documents 500 MiB; this server stops at 100 MB there, because every input
# is held raw and again base64-encoded in the request body, and a request
# that size already holds a quarter of a gigabyte.
_GEMINI_API_INLINE_BYTES = 20_000_000
_VERTEX_INLINE_BYTES = 100_000_000

# The image a masked edit works on: "BASE_IMAGE must fall between 512x512 and
# the 2K patch budget, with at most an 8:1 aspect ratio". Read as an area, the
# more lenient reading: a long, thin image of that area is not refused here.
_MASK_BASE_MIN_PIXELS = 512 * 512
_MASK_BASE_MAX_PIXELS = 2048 * 2048
_MASK_BASE_MAX_ASPECT = 8.0
# A masked edit comes back the size of its base image: "Setting imageSize to
# 4K or 8K returns HTTP 400", and 1K, 2K and an aspect ratio are ignored. It
# bills at the tier that size falls in. An image up to 1024x1024 in area is
# priced at 1K and anything larger at 2K, the most a base image can be.
_MASKED_EDIT_REFUSED_SIZES = ("4K", "8K")
_MASKED_EDIT_1K_PIXELS = 1024 * 1024

# What one response can carry: "Maximum number of output images per prompt:
# Limited to 65,536 output tokens." Automatic continuation is off (see
# _request_images), so a request whose images alone come to more is cut
# short and the partial result still bills.
MAX_OUTPUT_TOKENS = 65_536

# The output tokens one gemini-nano-banana-3 image is at each size, from
# Google's pricing pages (read 2026-12-08). Kept here, not in pricing.py,
# because what fits in one response is a rule of the model: pricing.py
# prices from this table, and this module does not import pricing.py.
NANO_BANANA_3_OUTPUT_TOKENS: dict[str, int] = {
    "1K": 1120,
    "2K": 1680,
    "4K": 3780,
    "8K": 11340,
}

# The raster layers an SVG embeds as data: URIs. The PNG preview beside an
# SVG is free and so is a pure-vector drawing; what bills as images is each
# raster layer the model generated, at most 2K each. An unchanged copy of
# the caller's own image embedded as-is is free too, so this count is an
# upper bound, used only when a response does not say how its output split.
_SVG_EMBEDDED_RASTER = re.compile(
    rb"""<\s*image\b[^>]*?\bhref\s*=\s*["']\s*data:image/""", re.IGNORECASE
)
# The tier an SVG's raster layers bill at: the size asked for, up to 2K. A
# 4K or 8K request upsamples only the free preview.
SVG_DEFAULT_SIZE = "2K"
_SVG_LAYER_SIZES = ("1K", "2K")

# Above this a recomposited layer stack is not built: each RGBA layer held for
# compositing costs four bytes a pixel, so an 8K stack (about 67 MP a layer)
# would hold over half a gigabyte for a review image. 4K is about 17 MP.
_MAX_COMPOSITE_PIXELS = 20_000_000

_SVG_MIME_PREFIX = "image/svg"

# Aspect ratios gemini-nano-banana-3 renders.
ASPECT_RATIOS = (
    "1:1",
    "1:4",
    "1:8",
    "2:3",
    "3:2",
    "3:4",
    "4:1",
    "4:3",
    "4:5",
    "5:4",
    "8:1",
    "9:16",
    "16:9",
    "21:9",
)

# A layer decomposition returns 3 to 6 layers: the background, then 2 to 5
# foreground layers.
MIN_LAYERS = 3
MAX_LAYERS = 6
DEFAULT_LAYER_COUNT = 4


def nearest_aspect_ratio(width: int, height: int) -> tuple[str, float]:
    """The ratio the model renders that is closest to ``width``:``height``.

    Returns:
        ``(ratio, error)``, where ``error`` is how far the image's own shape
        is from that ratio: 0.0 for an exact match, 0.05 for five percent.
    """

    def distance(ratio: str) -> float:
        across, down = ratio.split(":")
        return abs(math.log((width / height) / (int(across) / int(down))))

    best = min(ASPECT_RATIOS, key=distance)
    return best, math.exp(distance(best)) - 1.0


def resolve_layer_count(layers: Sequence[str] | None, layer_count: int | None) -> int:
    """How many layers a decomposition asks for, background included.

    Raises:
        ValueError: If the named layers and the count disagree, a name is
            blank, or the total is outside 3 to 6.
    """
    if layers is not None:
        if any(not isinstance(name, str) or not name.strip() for name in layers):
            raise ValueError("Every entry in layers must describe a layer in words.")
        total = len(layers) + 1
        if layer_count is not None and layer_count != total:
            raise ValueError(
                f"layers names {len(layers)} foreground layers, which with the "
                f"background makes {total}, but layer_count is {layer_count}. "
                "Give one of them, or make them agree."
            )
        if not MIN_LAYERS <= total <= MAX_LAYERS:
            raise ValueError(
                f"layers must name {MIN_LAYERS - 1} to {MAX_LAYERS - 1} "
                f"foreground layers (the background is added), got {len(layers)}. "
                "To lift a single object out, call generate_image with "
                "background='transparent'."
            )
        return total
    total = DEFAULT_LAYER_COUNT if layer_count is None else layer_count
    if not MIN_LAYERS <= total <= MAX_LAYERS:
        raise ValueError(
            f"layer_count must be {MIN_LAYERS} to {MAX_LAYERS}, background "
            f"included, got {total}."
        )
    return total


def layer_prompt(layers: Sequence[str] | None, layer_count: int) -> str:
    """The instruction a layer decomposition is sent.

    Layer decomposition has no request field of its own: the model does it
    when the prompt asks, and how the prompt asks decides whether the layers
    line up. This follows the wording Google documents: say how many layers,
    forbid moving or scaling anything, ask for the background first and
    filled in, and name each foreground layer when the caller did.
    """
    head = (
        f"Decompose this image into {layer_count} separate full-canvas "
        "registered layers, keeping every element at its exact original pixel "
        "coordinates and scale (do not re-center, enlarge, or crop any layer): "
        "(1) the clean, fully inpainted background with every foreground "
        "element removed"
    )
    isolated = (
        "isolated at its exact original position and size on a transparent background"
    )
    if not layers:
        return (
            f"{head}, and (2) to ({layer_count}) the main foreground elements, "
            f"one per layer from back to front, each {isolated}."
        )
    named = [
        f"({number}) {name.strip().rstrip('.')} {isolated}"
        for number, name in enumerate(layers, start=2)
    ]
    return f"{head}, {', '.join(named[:-1])}, and {named[-1]}."


def _models_rendering(image_size: str) -> list[str]:
    """Live, non-deprecated models that produce ``image_size``, catalog order."""
    return [
        model
        for model in get_args(ImageModel)
        if model not in _DEPRECATED_IMAGE_MODELS
        and _supports_image_size(model, image_size)
    ]


def _one_of(names: Sequence[str]) -> str:
    """Join names as prose: "a", "a or b", "a, b or c"."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"


def resolve_image_model(
    model: str,
    image_size: ImageSize | None = None,
) -> tuple[str, list[str], ImageSize | None]:
    """Resolve a requested model to the one that will actually be called.

    Single source of truth for model substitution, shared by the real
    generation path, the ``dry_run`` estimate and the intent router, so a
    quoted price always describes the call that would really be issued.

    Pure: it reports substitutions through the returned warnings and does not
    log, because most callers never issue a request.

    Args:
        model: The requested model ID, which may be retired or superseded.
        image_size: Requested output size, if any.

    Returns:
        ``(model_id, warnings, effective_image_size)``. ``effective_image_size``
        is None when the requested size cannot be produced by the resolved
        model, in which case a warning explains the drop.
    """
    model_id = str(model)
    warnings: list[str] = []

    # Reroute retired endpoints to their replacement. These IDs 404, so issuing
    # the call as-is is never the right behaviour; the substitution is reported
    # so callers can update their own configuration. An unlisted imagen-* ID
    # falls back to the GA replacement rather than a guaranteed failure.
    if model_id in _MODEL_SHUTDOWNS or model_id.startswith("imagen"):
        target, shutdown = _MODEL_SHUTDOWNS.get(
            model_id, (_SUPERSEDED_DEFAULT_TARGET, _SUPERSEDED_DEFAULT_SHUTDOWN)
        )
        state = _shutdown_phrase(shutdown)
        warnings.append(
            f"Model {model_id} {state}; {target} served this request instead. "
            f"Update your configuration to request {target} directly."
        )
        model_id = target

    # A deprecated model with no shutdown date is still the model the caller
    # chose, and it differs from its replacement in price and in what it
    # renders, so it is named, not replaced.
    deprecation = _DEPRECATED_IMAGE_MODELS.get(model_id)
    if deprecation is not None:
        replacement, announced = deprecation
        warnings.append(
            f"{model_id} is deprecated: Google announced it on {announced} "
            f"with no shutdown date, and recommends {replacement}. The request "
            f"is unchanged and runs on {model_id}."
        )

    # Drop an output size the resolved model cannot produce. Warn rather than
    # fail: the caller picked this model explicitly, so substituting a
    # different one would be the bigger surprise.
    if image_size and not _supports_image_size(model_id, image_size):
        supported_sizes = _IMAGE_SIZE_SUPPORT[model_id]
        warnings.append(
            f"{model_id} does not support image_size={image_size} "
            f"(supported: {', '.join(sorted(supported_sizes))}); the "
            "request was sent at the model's default size. Use "
            f"{_one_of(_models_rendering(image_size))} for {image_size} output."
        )
        image_size = None

    return model_id, warnings, image_size


def resolve_image_options(
    model_id: str,
    *,
    background: str | None = None,
    thinking_level: str | None = None,
    masked: bool = False,
) -> tuple[str | None, str | None, list[str]]:
    """Settle the per-request options for the model that will run.

    Pure, like ``resolve_image_model``, and shared with the ``dry_run`` path so
    a quote refuses exactly what the render would.

    An option that changes what is delivered is refused on a model without it:
    a transparent background or a masked edit asked of another model would
    come back opaque, or repainted edge to edge, and be billed all the same.
    A thinking level only tunes how the model works, so one the model does not
    take is left out with a warning, as an unsupported image_size is.

    Args:
        model_id: The resolved model, as ``resolve_image_model`` returns it.
        background: "auto", "transparent" or "opaque", or None.
        thinking_level: "minimal", "medium" or "high", or None.
        masked: Whether the request carries a mask.

    Returns:
        ``(background, thinking_level, warnings)``: the values to send, each
        None when nothing is sent for it.

    Raises:
        ValueError: For an unknown value, or a transparent background or a
            mask on a model other than gemini-nano-banana-3.
    """
    warnings: list[str] = []

    if background is not None:
        background = str(background).lower()
        if background not in get_args(Background):
            raise ValueError(
                f"background must be one of {_one_of(get_args(Background))}, "
                f"got {background!r}."
            )
    if thinking_level is not None:
        thinking_level = str(thinking_level).lower()
        if thinking_level not in get_args(ThinkingLevel):
            raise ValueError(
                f"thinking_level must be one of {_one_of(get_args(ThinkingLevel))}, "
                f"got {thinking_level!r}."
            )

    if masked and model_id != NANO_BANANA_3:
        raise ValueError(
            f"mask_uri needs {NANO_BANANA_3}: {model_id} has no mask-based "
            "editing, so it would repaint the whole image. Nothing was sent."
        )
    if background == "transparent" and model_id != NANO_BANANA_3:
        raise ValueError(
            f"background='transparent' needs {NANO_BANANA_3}: {model_id} "
            "renders opaque images only. Nothing was sent."
        )
    # "auto" is the service's default and "opaque" is all another model
    # renders, so neither is sent where it would change nothing.
    if background == "auto" or model_id != NANO_BANANA_3:
        background = None

    if thinking_level is not None:
        levels = _THINKING_LEVELS.get(model_id)
        if levels is None:
            warnings.append(
                f"{model_id} does not take a thinking level; "
                f"thinking_level={thinking_level} was not sent."
            )
            thinking_level = None
        elif thinking_level not in levels:
            warnings.append(
                f"{model_id} takes thinking_level {_one_of(levels)}; "
                f"{thinking_level} was not sent and the model's default applies."
            )
            thinking_level = None

    return background, thinking_level, warnings


def _client_for(client: genai.Client, model_id: str) -> genai.Client:
    """The client ``model_id`` runs on: global-location on Vertex AI."""
    # Gemini 3.x and Nano Banana image models require the global location when
    # using Vertex AI. Reuse a memoized global-location client instead of
    # recreating one on every call.
    if model_id in _GEMINI3_IMAGE_MODELS and getattr(
        client._api_client, "vertexai", False
    ):
        return _get_vertex_global_client()
    return client


# ============================================================================
# Inputs sent byte for byte
# ============================================================================
#
# _prepare_input_images decodes every input, caps it at 4 MP and lets the SDK
# re-encode it, which is right for a reference the model only looks at. An
# upscale and a masked edit are different: the pixels are the request. An
# upscale would be handed a copy already shrunk, and a mask has to match its
# base image pixel for pixel. Those inputs are read from the header only and
# sent as the caller supplied them.


def sendable_mime(data: bytes, label: str) -> str:
    """The MIME type to send an image under, read from its bytes.

    Only for inputs sent byte for byte. Read from the signature, not from
    Pillow's format name: Pillow names a phone's multi-picture JPEG "MPO",
    and image/mpo is not a type Gemini takes, though the bytes are a JPEG it
    reads. A format Gemini does not take (GIF, TIFF, BMP, AVIF) is refused
    rather than re-encoded, because these inputs are sent as they are.

    Raises:
        ValueError: For a format other than PNG, JPEG or WEBP.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError(
        f"{label} is not a PNG, JPEG or WEBP file, the formats this tool sends "
        "as they are. Convert it to PNG (lossless) and send that."
    )


def check_inline_bytes(
    total: int,
    *,
    vertexai: bool,
    what: str,
    advice: str = "Send fewer images per call, or re-encode large PNGs as JPEG.",
) -> None:
    """Refuse a request whose inline inputs are over what one call may carry.

    Callers that gather several inputs call this on the running total after
    each one, so a job far over the limit stops at the input that crosses it
    and does not read or download the rest first.

    Raises:
        ValueError: Saying the limit, and ``advice`` on getting under it.
    """
    limit = _VERTEX_INLINE_BYTES if vertexai else _GEMINI_API_INLINE_BYTES
    if total > limit:
        where = (
            "this server's per-request limit on Vertex AI"
            if vertexai
            else "the Gemini API's documented limit for inline images"
        )
        # Rounded up, so a total just over the limit does not read as the
        # limit itself ("total 20.0 MB, over the 20 MB").
        shown = math.ceil(total / 100_000) / 10
        raise ValueError(
            f"{what} total {shown:.1f} MB, over the "
            f"{limit / 1_000_000:.0f} MB that is {where}. {advice}"
        )


# What to do about a masked edit that is over the limit: there is one image,
# and its mask has to stay a PNG.
MASKED_EDIT_SIZE_ADVICE = (
    "Re-encode the image or its references as JPEG, send fewer references, or "
    "resize the image and its mask; the mask itself must stay a PNG."
)


def masked_edit_inputs_label(references: int) -> str:
    """How an over-limit error names a masked edit's inputs."""
    if not references:
        return "The image and its mask"
    return f"The image, its mask and {references} reference image(s)"


def image_header(data: bytes, label: str) -> tuple[int, int, str]:
    """``(width, height, mime_type)`` from an image's header, undecoded.

    The MIME type is Pillow's name for the format, which can differ from
    what the bytes should be sent as: see ``sendable_mime``.

    Raises:
        ValueError: If the bytes are not an image Pillow recognises.
    """
    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            mime = Image.MIME.get(image.format or "")
    except Exception as exc:
        raise ValueError(f"{label} is not a readable image ({exc}).") from exc
    if not mime:
        raise ValueError(f"{label} is in a format this server cannot name.")
    return width, height, mime


def check_input_image(data: bytes) -> tuple[int, int]:
    """The size of an edit input, refused from its header as a render would.

    For a dry run whose input is already here: a file that is not an image,
    or one over the source limit, is refused before the render is quoted.
    Blocking (reads the header).

    Returns:
        The size as displayed, which is the size the model is shown: inputs
        are turned upright before they are sent (see _open_input_image).

    Raises:
        ValueError: In the words the render uses for the same fault.
    """
    width, height, _ = _oriented_size(data, "The input image")
    _refuse_oversized_source("The input image", width, height)
    return width, height


def _oriented_size(data: bytes, label: str) -> tuple[int, int, str]:
    """An image's size as displayed: EXIF orientations 5 to 8 swap the sides."""
    if not data:
        raise ValueError(f"{label} is empty (0 bytes).")
    width, height, mime = image_header(data, label)
    try:
        with Image.open(BytesIO(data)) as image:
            orientation = image.getexif().get(0x0112)
    except Exception:  # pragma: no cover - header already read once above
        orientation = None
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return width, height, mime


def upscale_input_label(position: int, total: int) -> str:
    """How an error names one of ``total`` upscale inputs, counted from 1."""
    return f"Image {position}" if total > 1 else "The image"


def check_upscale_inputs(
    images: Sequence[bytes], image_size: str, *, labels: Sequence[str] | None = None
) -> list[str]:
    """Validate upscale inputs against what the service documents.

    Every rule here is one the service answers with a 400, so checking first
    costs nothing and names the image at fault. Blocking (reads headers).

    Args:
        images: The inputs, in order.
        image_size: The size the upscale targets.
        labels: What an error calls each input, when ``images`` is only some
            of a request's inputs and their places in it are not their
            places here. Default: counted within ``images``.

    Returns:
        The MIME type to send each input under, in order.

    Raises:
        ValueError: Naming the first input that breaks a rule.
    """
    if image_size not in get_args(UpscaleSize):
        raise ValueError(
            f"An upscale targets {_one_of(get_args(UpscaleSize))}, got {image_size!r}."
        )
    if not 1 <= len(images) <= MAX_UPSCALE_IMAGES:
        raise ValueError(
            f"An upscale takes 1 to {MAX_UPSCALE_IMAGES} images, got {len(images)}."
        )
    mimes: list[str] = []
    for position, data in enumerate(images, start=1):
        label = (
            labels[position - 1]
            if labels is not None
            else upscale_input_label(position, len(images))
        )
        width, height, _ = image_header(data, label)
        mime = sendable_mime(data, label)
        short, long = sorted((width, height))
        if short < _UPSCALE_MIN_SIDE or long > _UPSCALE_MAX_SIDE:
            raise ValueError(
                f"{label} is {width}x{height}; each side must be "
                f"{_UPSCALE_MIN_SIDE} to {_UPSCALE_MAX_SIDE} px to upscale."
            )
        if width * height > _UPSCALE_MAX_PIXELS:
            raise ValueError(
                f"{label} is {width}x{height} ({_megapixels(width * height)}), "
                f"above the {_megapixels(_UPSCALE_MAX_PIXELS)} an upscale accepts."
            )
        if long / short > _UPSCALE_MAX_ASPECT:
            raise ValueError(
                f"{label} is {width}x{height}; an upscale accepts aspect "
                "ratios from 1:8 to 8:1."
            )
        if (
            image_size == "8K"
            and width * height <= _UPSCALE_8K_MIN_PIXELS
            and long < _UPSCALE_8K_MIN_LONG_SIDE
        ):
            raise ValueError(
                f"{label} is {width}x{height}, too small to upscale to 8K in "
                "one step: 8K needs a 2K-tier input, more than about 2.1 "
                "megapixels (over about 1450x1450) or a long side of 4096 px. "
                "Upscale it to 2K first, then upscale that result to 8K."
            )
        mimes.append(mime)
    return mimes


# Maps a grey level to white where the service reads it as editable (above
# 127) and to black elsewhere.
_MASK_WHITE_TABLE = [255 if level > 127 else 0 for level in range(256)]
# The same line on a 16-bit sample.
_MASK_WHITE_16_BIT = 32767


def _check_mask_is_png(mask_bytes: bytes) -> None:
    if not mask_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(
            "The mask must be a PNG: white where the edit may paint, black "
            "where the image is kept. A JPEG mask is refused because "
            "compression blurs its edge."
        )


def _check_mask_marks_something(mask_bytes: bytes) -> None:
    """Refuse a mask with no white pixel. Decodes it, so size it first."""
    try:
        with Image.open(BytesIO(mask_bytes)) as mask:
            if mask.mode.startswith("I"):
                # 16-bit grey. Pillow clips these samples to 8 bits when it
                # converts them, so a mask that is dark grey throughout
                # would pass for white; read the brightest sample instead.
                brightest = mask.getextrema()[1]
                marked = (
                    isinstance(brightest, (int, float))
                    and brightest > _MASK_WHITE_16_BIT
                )
            else:
                # The box around every pixel the service would read as white.
                marked = (
                    mask.convert("L").point(_MASK_WHITE_TABLE).getbbox() is not None
                )
    except Exception as exc:
        # A mask cut short or with a damaged data stream reads its header
        # and fails here, with an error that does not say what it was reading.
        raise ValueError(f"The mask is not a readable image ({exc}).") from exc
    if not marked:
        raise ValueError(
            "The mask has no white pixel, so it marks nothing to edit. Paint "
            "the area to change white (above 127) and leave the rest black."
        )


def check_mask_base(image_bytes: bytes) -> tuple[int, int, str]:
    """Validate the image a masked edit works on, without its mask.

    Blocking (reads the header). A quote that has the image to hand and not
    the mask runs this alone.

    Returns:
        The image's width and height as displayed, and the MIME type to send
        it under.

    Raises:
        ValueError: For a format that is not sent as it is, or a size the
            service refuses.
    """
    width, height, _ = _oriented_size(image_bytes, "The image to edit")
    mime = sendable_mime(image_bytes, "The image to edit")
    pixels = width * height
    if not _MASK_BASE_MIN_PIXELS <= pixels <= _MASK_BASE_MAX_PIXELS:
        raise ValueError(
            f"The image to edit is {width}x{height}; a masked edit takes an "
            "image of 512x512 to 2048x2048 pixels in area. Resize it, and its "
            "mask, into that range first."
        )
    if max(width, height) / min(width, height) > _MASK_BASE_MAX_ASPECT:
        raise ValueError(
            f"The image to edit is {width}x{height}; a masked edit takes an "
            "aspect ratio of at most 8:1."
        )
    # Decoded only now, when it is known to be at most about 4 MP.
    _check_base_is_opaque(image_bytes)
    return width, height, mime


def _check_base_is_opaque(image_bytes: bytes) -> None:
    """Refuse a base image with any pixel that is not fully opaque.

    "The base image must be fully opaque. Any transparent pixel gets it
    rejected": the service answers such an image with a 400.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if not _has_alpha(image):
                return
            with image.convert("RGBA") as rgba:
                lowest = rgba.getchannel("A").getextrema()[0]
    except Exception as exc:
        raise ValueError(f"The image to edit is not a readable image ({exc}).") from exc
    if isinstance(lowest, (int, float)) and lowest < 255:
        raise ValueError(
            "The image to edit has transparent pixels, and a masked edit takes "
            "a fully opaque image. Flatten it onto a background first. To cut "
            "something out instead, edit without a mask and with "
            "background='transparent'."
        )


def masked_edit_size(image_bytes: bytes) -> str:
    """The size a masked edit of this image bills at. Blocking (reads the header).

    The edit comes back the size of the image it edits, as displayed.
    """
    width, height, _ = _oriented_size(image_bytes, "The image to edit")
    return "1K" if width * height <= _MASKED_EDIT_1K_PIXELS else "2K"


def check_masked_edit_size(image_size: str | None) -> None:
    """Refuse an output size the service refuses beside a mask.

    Raises:
        ValueError: For 4K or 8K.
    """
    if image_size in _MASKED_EDIT_REFUSED_SIZES:
        raise ValueError(
            f"A masked edit cannot be asked for at {image_size}: it comes back "
            "the size of the image it edits, at most 2048x2048, and the "
            f"service refuses image_size='{image_size}' beside a mask. Leave "
            "image_size unset, then call upscale_image on the result."
        )


def check_output_fits(images: int, image_size: str, what: str, advice: str) -> None:
    """Refuse a request whose images alone are more than one response carries.

    Args:
        images: How many images the response would hold at ``image_size``.
        image_size: Their size.
        what: How the error names them, e.g. "6 layers".
        advice: How to get under the limit.

    Raises:
        ValueError: When ``images`` at ``image_size`` exceed MAX_OUTPUT_TOKENS.
    """
    per_image = NANO_BANANA_3_OUTPUT_TOKENS.get(str(image_size).upper())
    if per_image is None or images * per_image <= MAX_OUTPUT_TOKENS:
        return
    raise ValueError(
        f"{what} at {image_size} are {images * per_image:,} output tokens of "
        f"image alone, more than the {MAX_OUTPUT_TOKENS:,} one response can "
        "hold. This server does not continue a response that runs out, so "
        "the call would bill for a partial result. At most "
        f"{MAX_OUTPUT_TOKENS // per_image} fit in one call at {image_size}; "
        f"{advice}"
    )


def svg_layer_size(image_size: str | None) -> str:
    """The size an SVG's raster layers bill at: the size asked for, up to 2K."""
    size = image_size or SVG_DEFAULT_SIZE
    return size if size in _SVG_LAYER_SIZES else SVG_DEFAULT_SIZE


def svg_raster_layers(svg: bytes) -> int:
    """How many raster images an SVG embeds, at most what it bills as images."""
    return len(_SVG_EMBEDDED_RASTER.findall(svg))


def check_mask_alone(mask_bytes: bytes) -> None:
    """Validate a mask without the image it edits. Blocking (decodes the mask).

    For a quote that has the mask to hand and not the image. The mask has to
    be the image's size, so one outside the sizes an image may be is refused
    before it is decoded.

    Raises:
        ValueError: For a mask that is not a PNG, cannot be the size of any
            image a masked edit takes, or has no white pixel.
    """
    _check_mask_is_png(mask_bytes)
    width, height, _ = image_header(mask_bytes, "The mask")
    if not _MASK_BASE_MIN_PIXELS <= width * height <= _MASK_BASE_MAX_PIXELS:
        raise ValueError(
            f"The mask is {width}x{height}. It must be the size of the image "
            "it edits, and a masked edit takes an image of 512x512 to "
            "2048x2048 pixels in area."
        )
    if max(width, height) / min(width, height) > _MASK_BASE_MAX_ASPECT:
        raise ValueError(
            f"The mask is {width}x{height}. It must be the size of the image "
            "it edits, and a masked edit takes an aspect ratio of at most 8:1."
        )
    _check_mask_marks_something(mask_bytes)


def check_mask(image_bytes: bytes, mask_bytes: bytes) -> str:
    """Validate a mask against the image it edits. Blocking (decodes the mask).

    The service edits where the mask is white and keeps the rest, and refuses
    an image outside 512x512 to 2048x2048 in area, and a mask that is not a
    PNG, is a different size from the image, or has no white pixel. Each is
    checked here first, where it costs nothing. The mask is decoded only once
    it is known to be the image's size, which is at most about 4 MP.

    Returns:
        The MIME type to send the image being edited under.

    Raises:
        ValueError: Saying which rule the image or the mask breaks.
    """
    _check_mask_is_png(mask_bytes)
    width, height, mime = check_mask_base(image_bytes)
    mask_width, mask_height, _ = image_header(mask_bytes, "The mask")
    if (mask_width, mask_height) != (width, height):
        raise ValueError(
            f"The mask is {mask_width}x{mask_height} and the image it edits is "
            f"{width}x{height} as displayed; they must be the same size."
        )
    _check_mask_marks_something(mask_bytes)
    return mime


# ============================================================================
# Outputs
# ============================================================================


@dataclasses.dataclass
class _ResponseContent:
    """What one response carried, in the order it carried it."""

    # Rendered images, thought (interim) images excluded.
    images: list[tuple[bytes, str | None]] = dataclasses.field(default_factory=list)
    # The last interim image, kept for a response that holds nothing else.
    thought_image: tuple[bytes, str | None] | None = None
    # Layered SVG documents (image/svg+xml), which are text, not pixels.
    svgs: list[bytes] = dataclasses.field(default_factory=list)
    text_parts: list[str] = dataclasses.field(default_factory=list)
    thought_signature: str | None = None


def _read_response(response: Any) -> _ResponseContent:
    """Sort a response's parts into images, SVG documents and text."""
    found = _ResponseContent()
    candidates = response.candidates if response else None
    if not candidates:
        return found
    content = candidates[0].content
    parts = content.parts if content else None
    for part in parts or []:
        inline = part.inline_data
        mime = inline.mime_type if inline else None
        if part.text:
            found.text_parts.append(part.text)
        elif inline and inline.data and mime and mime.startswith(_SVG_MIME_PREFIX):
            found.svgs.append(inline.data)
        elif inline and inline.data and mime and mime.startswith("image/"):
            # Thinking image models can emit interim sketch images
            # (thought=True) before the final render; those are not output.
            # The last one is kept all the same, so a response containing
            # only thought images (e.g. truncated before the final render)
            # still returns the image the API produced rather than "no
            # image".
            if getattr(part, "thought", False):
                found.thought_image = (inline.data, mime)
            else:
                found.images.append((inline.data, mime))
        # Capture thought signature for multi-turn editing
        if hasattr(part, "thought_signature") and part.thought_signature:
            sig = part.thought_signature
            # Convert bytes to string if needed for JSON serialization
            if isinstance(sig, bytes):
                sig = base64.b64encode(sig).decode("utf-8")
            found.thought_signature = sig
    # Fall back to a thought/interim image if that was the only image the
    # model returned — better than discarding real image bytes.
    if not found.images and found.thought_image:
        found.images.append(found.thought_image)
    return found


_MIME_BY_EXTENSION = {ext: mime for mime, ext in _IMAGE_EXTENSIONS.items()}

# The checkerboard a preview of a transparent image is laid over. A preview
# is a JPEG, which has no alpha: dropping the channel showed whatever colour
# the model left under the transparent pixels, usually black, and a cutout on
# black cannot be told from an opaque render with a black background.
_CHECKER_TILE = 16
_CHECKER_LIGHT = (255, 255, 255)
_CHECKER_DARK = (204, 204, 204)


# Pillow warns when an image has more pixels than its limit and raises at
# twice that. The warning tells this server nothing: an input is held to the
# 40 MP source limit from its header, which is under the point where Pillow
# warns, and an 8K render (60 to 67 MP) is the service's own output. So the
# warning is turned off for the process and the hard limit is left to raise.
#
# It is one filter, added and never taken away. Turning it off around each
# open with warnings.catch_warnings() would swap the process-wide filter list
# and put it back, which two threads cannot do at once without restoring each
# other's state, and a lock here does not cover the catch_warnings that the
# MCP library itself holds around every request.
_BOMB_WARNING_FILTER = ("ignore", None, Image.DecompressionBombWarning, None, 0)


def _silence_bomb_warning() -> None:
    """Put the filter first in line, where no later filter overrides it.

    Called before each open as well as on import: a filter list swapped in
    since (by a test, or by code that resets warnings) may not have it.
    """
    filters = warnings_module.filters
    if not filters or filters[0] != _BOMB_WARNING_FILTER:
        warnings_module.filterwarnings(
            "ignore", category=Image.DecompressionBombWarning
        )


_silence_bomb_warning()


def _open_output(source: bytes | str | Path) -> Image.Image:
    """Open a rendered image, lazily, without the decompression-bomb warning.

    A file is opened by path, so only its header is read until a caller
    decodes it: a layer too large to composite is turned away on its size.
    """
    _silence_bomb_warning()
    return Image.open(BytesIO(source) if isinstance(source, bytes) else source)


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info


def _flatten(image: Image.Image) -> Image.Image:
    """An RGB copy, with any transparency shown as a checkerboard."""
    if not _has_alpha(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    board = Image.new("RGB", rgba.size, _CHECKER_LIGHT)
    dark = Image.new("RGB", (_CHECKER_TILE, _CHECKER_TILE), _CHECKER_DARK)
    for top in range(0, rgba.height, _CHECKER_TILE):
        offset = _CHECKER_TILE if (top // _CHECKER_TILE) % 2 else 0
        for left in range(offset, rgba.width, _CHECKER_TILE * 2):
            board.paste(dark, (left, top))
    board.paste(rgba, mask=rgba.getchannel("A"))
    return board


def _preview_data_uri(image: Image.Image) -> str:
    """A 256px JPEG preview of ``image`` as a data URI. Shrinks it in place."""
    image.thumbnail((256, 256))
    buffer = BytesIO()
    _flatten(image).save(buffer, format="JPEG", quality=70)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _describe_image(data: bytes) -> dict[str, Any]:
    """Size, transparency and an inline preview of a rendered image.

    Never raises: the file is already on disk and already billed, so a
    preview that cannot be made must not cost the caller the image.
    """
    facts: dict[str, Any] = {}
    try:
        with _open_output(data) as image:
            facts["width"], facts["height"] = image.size
            facts["has_alpha"] = _has_alpha(image)
            facts["image_preview"] = _preview_data_uri(image)
    except Exception as exc:
        logger.warning("Could not preview a rendered image: %s", exc)
    return facts


def _save_images(
    images: Sequence[tuple[bytes, str | None]], images_dir: Path, stem: str
) -> list[dict[str, Any]]:
    """Write every rendered image and describe each. Blocking.

    One image keeps the bare ``<stem>`` name every render has had; several are
    numbered ``<stem>_0``, ``<stem>_1`` in the order the model returned them,
    which for a layer stack is back to front.
    """
    saved: list[dict[str, Any]] = []
    for index, (data, declared_mime) in enumerate(images):
        extension = _image_extension(data, declared_mime)
        name = (
            f"{stem}{extension}" if len(images) == 1 else f"{stem}_{index}{extension}"
        )
        path = images_dir / name
        path.write_bytes(data)
        saved.append(
            {
                "image_url": f"file://{path}",
                "mime_type": _MIME_BY_EXTENSION[extension],
                **_describe_image(data),
            }
        )
    return saved


# What an SVG can carry that runs when the file is opened in a browser. The
# document is the model's output and is written as it arrived; these are
# reported, not removed, because rewriting markup this server did not author
# could break the drawing it describes.
_SVG_ACTIVE_CONTENT = (
    (re.compile(rb"<\s*script\b", re.IGNORECASE), "a <script> element"),
    (re.compile(rb"\son[a-z]+\s*=", re.IGNORECASE), "an event-handler attribute"),
    (re.compile(rb"javascript\s*:", re.IGNORECASE), "a javascript: URL"),
    (re.compile(rb"<\s*foreignObject\b", re.IGNORECASE), "a <foreignObject> element"),
)

# Where an SVG reaches outside itself: url(...), href/src attributes and CSS
# @import. The xmlns declarations also hold URLs, but they name a vocabulary
# and are never fetched, so they are not matched. MEASURED: a poster from
# gemini-nano-banana-3 opened with
# @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@800'),
# so its editable text is set in a font that is only there with a network.
_SVG_EXTERNAL_HOST = re.compile(
    rb"""(?:url\(\s*['"]?|(?:href|src)\s*=\s*["']|@import\s+['"])\s*"""
    rb"""(?:https?:)?//([a-z0-9.-]+)""",
    re.IGNORECASE,
)


def svg_active_content(svg: bytes) -> list[str]:
    """Name anything in an SVG that would run when it is opened in a browser."""
    return [label for pattern, label in _SVG_ACTIVE_CONTENT if pattern.search(svg)]


def svg_external_hosts(svg: bytes) -> list[str]:
    """The hosts an SVG loads from when it is opened, sorted."""
    return sorted(
        {host.decode("ascii").lower() for host in _SVG_EXTERNAL_HOST.findall(svg)}
    )


def composite_layers(
    layer_urls: Sequence[str], images_dir: Path, stem: str
) -> dict[str, Any] | None:
    """Stack saved layers back to front into one image. Blocking.

    The result is what the layers add up to, so it can be laid beside the
    source to see what the decomposition moved or lost. A layer of another
    size is resized to the first layer's: the model returns full-canvas
    layers, and one a pixel off would otherwise fail the whole stack.

    Returns:
        ``image_url``, size and preview of the composite, or None when the
        stack is too large to build (see ``_MAX_COMPOSITE_PIXELS``) or a
        layer cannot be read.
    """
    try:
        canvas: Image.Image | None = None
        for url in layer_urls:
            with _open_output(url.removeprefix("file://")) as opened:
                if canvas is None:
                    if opened.width * opened.height > _MAX_COMPOSITE_PIXELS:
                        return None
                    canvas = opened.convert("RGBA")
                    continue
                layer = opened.convert("RGBA")
            if layer.size != canvas.size:
                layer = layer.resize(canvas.size, Image.Resampling.LANCZOS)
            canvas = Image.alpha_composite(canvas, layer)
        if canvas is None:
            return None
        path = images_dir / f"{stem}_composite.png"
        canvas.save(path, format="PNG")
        return {
            "image_url": f"file://{path}",
            "width": canvas.width,
            "height": canvas.height,
            "image_preview": _preview_data_uri(canvas),
        }
    except Exception as exc:
        logger.warning("Could not composite the layers: %s", exc)
        return None


async def _request_images(
    client: genai.Client,
    model_id: str,
    contents: list[Any],
    config_kwargs: dict[str, Any],
    images_dir: Path,
    *,
    prompt: str | None,
    image_size: str | None,
    warnings: list[str],
    release: Sequence[Image.Image] = (),
) -> dict[str, Any]:
    """Send one image request and save everything it returns.

    The shared tail of every image tool. Every rendered image is saved, in the
    order the model returned it, because every one of them is billed: a layer
    decomposition returns three to six, an upscale one per input, and an
    ordinary prompt occasionally more than the one it asked for.

    Args:
        client: The client to call, already on the right location.
        model_id: The resolved model.
        contents: The request contents.
        config_kwargs: GenerateContentConfig fields specific to this request.
        images_dir: Where outputs are written.
        prompt: Echoed in the result when the request had one.
        image_size: The size requested of the API, echoed in the result.
        warnings: Warnings gathered before the call; returned with the result.
        release: Decoded inputs to close as soon as the call returns.

    Returns:
        ``images`` (every image, each with image_url, mime_type, width,
        height, has_alpha and image_preview), ``image_url`` and
        ``image_preview`` of the last of them, and ``svg_url`` when the
        response carried an SVG document. A response with neither returns
        ``generated_text`` instead.

    Raises:
        ValueError: If the response carried no image, no SVG and no text.
    """
    config = types.GenerateContentConfig(
        # The SDK defaults this on from 2.31.0: a response ending in
        # finish_reason CONTINUATION is re-sent until the model finishes,
        # and every hop bills. The quote prices one request, so one
        # request is all a render may make.
        automatic_continuation=False,
        http_options=types.HttpOptions(timeout=_IMAGE_REQUEST_TIMEOUT_MS),
        **config_kwargs,
    )
    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=model_id,
            contents=contents,
            config=config,
        )
    except google_auth_exceptions.RefreshError:
        raise ValueError("Authentication error - check API key or credentials")
    finally:
        # The decoded inputs are dead once the request has been serialized and
        # answered; holding them any longer kept every reference frame alive
        # through the file write and thumbnailing too.
        for pil_img in release:
            pil_img.close()

    found = _read_response(response)
    usage = _usage_dict(response)
    stem = str(uuid.uuid4())

    result: dict[str, Any] = {"model": model_id}
    if not found.images and not found.svgs:
        if not found.text_parts:
            raise ValueError("Gemini returned no image")
        result["message"] = "Model returned text only"
        result["generated_text"] = " ".join(found.text_parts)
    else:
        # Off the event loop: writing and thumbnailing a 4K or 8K render is
        # seconds of disk and decode, and one blocked coroutine blocks every
        # request the server is handling.
        saved = await asyncio.to_thread(_save_images, found.images, images_dir, stem)
        result["message"] = "Image generated successfully"
        if saved:
            # The last image is the one a single-image caller is handed: a
            # thinking model's final render follows anything else it emitted.
            result["image_url"] = saved[-1]["image_url"]
            if "image_preview" in saved[-1]:
                result["image_preview"] = saved[-1]["image_preview"]
        result["images"] = saved
        if found.svgs:
            svg_path = images_dir / f"{stem}.svg"
            await asyncio.to_thread(svg_path.write_bytes, found.svgs[0])
            result["svg_url"] = f"file://{svg_path}"
            result["svg_raster_layers"] = svg_raster_layers(found.svgs[0])
            active = svg_active_content(found.svgs[0])
            if active:
                warnings = warnings + [
                    f"The SVG contains {_one_of(active)}, which a browser runs "
                    "when the file is opened. It was written as the model "
                    "returned it; read it before opening it outside an editor."
                ]
            hosts = svg_external_hosts(found.svgs[0])
            if hosts:
                warnings = warnings + [
                    f"The SVG loads from {_one_of(hosts)} when it is opened, "
                    "typically a web font for its text. Offline, or in an "
                    "editor that does not fetch, the text falls back to "
                    "another font."
                ]
        if prompt is not None:
            result["prompt"] = prompt
        # The size actually requested of the API, which is None when the
        # resolved model could not honour what the caller asked for.
        result["image_size"] = image_size
        if found.text_parts:
            result["generated_text"] = " ".join(found.text_parts)

    # Save thought signature to file for multi-turn editing workflows
    # (can be 1MB+, too large for MCP response)
    if found.thought_signature:
        sig_path = images_dir / f"{stem}_thought.txt"
        await asyncio.to_thread(sig_path.write_text, found.thought_signature)
        result["thought_signature_url"] = f"file://{sig_path}"

    # Token counts the API actually metered, so the MCP layer can report
    # real cost instead of a pre-flight estimate.
    if usage:
        result["usage"] = usage

    # Include warnings only when non-empty, matching video/omni.
    if warnings:
        result["warnings"] = warnings

    return result


async def generate_image(
    client: genai.Client,
    prompt: str,
    images_dir: Path,
    model: ImageModel | RetiredImageModel | str = DEFAULT_IMAGE_MODEL,
    image_bytes: bytes | None = None,
    reference_images: list[bytes] | None = None,
    image_size: ImageSize | None = None,
    media_resolution: MediaResolution | None = None,
    aspect_ratio: str | None = None,
    person_generation: str | None = None,
    thought_signature: str | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
    background: Background | None = None,
    thinking_level: ThinkingLevel | None = None,
    mask_bytes: bytes | None = None,
    svg_layering: bool = False,
) -> dict[str, Any]:
    """Generate an image using Gemini image models.

    Supported models (``ImageModel``):
      - gemini-nano-banana-3 (default), gemini-nano-banana-2.1,
        gemini-3-pro-image, gemini-3.1-flash-lite-image
      - gemini-3.1-flash-image — deprecated with no shutdown date; it still
        runs, with a notice (see ``_DEPRECATED_IMAGE_MODELS``)

    Superseded IDs (``RetiredImageModel``) are still accepted so pinned callers
    keep working, and are rerouted to the replacement Google published:
      - the Imagen family — endpoints discontinued 2026-08-17
      - the -preview image aliases — gone 2026-06-25
      - gemini-2.5-flash-image — still served, shutdown 2027-03-15
        (see ``_MODEL_SHUTDOWNS``)

    Every substitution is reported in the returned ``warnings`` list and
    logged at WARNING.

    Args:
        client: Google GenAI client
        prompt: Text description of the image to generate
        images_dir: Directory to save generated images
        model: Model to use for generation. Typed to include ``str`` because
            an unrecognised ``imagen-*`` variant is deliberately rerouted
            rather than rejected; the MCP tool keeps the strict union so the
            published schema still advertises only real models.
        image_bytes: Input image bytes for editing
        reference_images: List of reference image bytes (up to 14 for Gemini 3.x image models)
        image_size: Output image size (1K, 2K, 4K, 8K) - must use uppercase K
        media_resolution: Input image resolution processing (low/medium/high)
        aspect_ratio: Desired output aspect ratio (e.g. "1:1", "16:9", "9:16").
            Applied via ImageConfig. Passed through as-is; the API validates it.
        person_generation: Policy for generating people. Valid values:
            "dont_allow", "allow_adult", "allow_all". Applied via ImageConfig.
            Passed through as-is; the API validates it.
        thought_signature: Thought signature from previous turn for multi-turn editing
        conversation_history: Previous conversation history for multi-turn editing
        background: "transparent" for an RGBA PNG, "opaque", or "auto"
            (gemini-nano-banana-3 only).
        thinking_level: "minimal", "medium" or "high", where the model takes
            one.
        mask_bytes: A PNG the size of ``image_bytes``, white where the edit
            may paint. The image and the mask are sent byte for byte
            (gemini-nano-banana-3 only).
        svg_layering: Ask for an editable layered SVG and a PNG preview of it
            in place of a raster image (gemini-nano-banana-3 only).

    Returns:
        Dictionary with image_url and image_preview of the last image the
        model returned, ``images`` describing every one of them, and
        generation metadata. ``svg_url`` when the response carried an SVG.
    """
    model_id, warnings, image_size = resolve_image_model(model, image_size)
    sent_background, sent_thinking_level, option_warnings = resolve_image_options(
        model_id,
        background=background,
        thinking_level=thinking_level,
        masked=mask_bytes is not None,
    )
    warnings = warnings + option_warnings
    if mask_bytes is not None and image_bytes is None:
        raise ValueError("A mask needs the image it edits: give both.")
    # Empty bytes are falsy, and would have been sent as no image at all: a
    # prompt-only render the caller never asked for, billed all the same.
    if image_bytes is not None and not image_bytes:
        raise ValueError("The input image is empty (0 bytes). Nothing was sent.")
    if mask_bytes is not None:
        check_masked_edit_size(image_size)
    if svg_layering and model_id != NANO_BANANA_3:
        raise ValueError(
            f"Layered SVG output needs {NANO_BANANA_3}; {model_id} renders "
            "raster images only. Nothing was sent."
        )

    # Log here rather than inside the resolver. Dry-run estimates and the
    # intent router resolve models too, and a WARNING saying a request "was
    # rerouted" is untrue when nothing was ever sent. A caller that never
    # inspects the returned warnings still needs to learn it is pinned to a
    # dying model, so this fires on the path that really issues the call.
    for warning in warnings:
        logger.warning("%s", warning)

    client = _client_for(client, model_id)
    max_refs = 14 if model_id in _GEMINI3_IMAGE_MODELS else 1

    # A masked edit sends the image and its mask as they are: see "Inputs sent
    # byte for byte". The mask is checked first, off the event loop.
    masked_parts: list[Any] = []
    if mask_bytes is not None and image_bytes is not None:
        image_mime = await asyncio.to_thread(check_mask, image_bytes, mask_bytes)
        # The references travel in the same request, so they count too.
        sent_references = (reference_images or [])[:max_refs]
        check_inline_bytes(
            len(image_bytes)
            + len(mask_bytes)
            + sum(len(data) for data in sent_references),
            vertexai=bool(getattr(client._api_client, "vertexai", False)),
            what=masked_edit_inputs_label(len(sent_references)),
            advice=MASKED_EDIT_SIZE_ADVICE,
        )
        masked_parts = [
            types.Part(
                inline_data=types.Blob(mime_type=image_mime, data=image_bytes),
                image_metadata=types.ImageMetadata(
                    reference_type=types.ImageReferenceType.BASE_IMAGE
                ),
            ),
            types.Part(
                inline_data=types.Blob(mime_type="image/png", data=mask_bytes),
                image_metadata=types.ImageMetadata(
                    reference_type=types.ImageReferenceType.MASK
                ),
            ),
        ]
        image_bytes = None

    # Prepare input images (up to 14 references for Gemini 3.x image models).
    # Decoding is budgeted: see _open_input_image.
    #
    # Off the event loop, like the generate_content call below. The guards here
    # cap PIXELS, not CPU: 14 references plus one edit input just under
    # _MAX_SOURCE_PIXELS is ~128 KB encoded each -- under any byte cap -- and
    # measured 8.7s of straight-line decode and LANCZOS resampling. Run inline
    # that froze the whole server for those 8.7s: no other render, no Veo LRO
    # polling, no ctx.info progress, since one blocked coroutine blocks every
    # request. Unlike the filesystem probes, this is CPU-bound work that always
    # terminates, so the shared to_thread pool is the right place for it.
    pil_images = await asyncio.to_thread(
        _prepare_input_images, image_bytes, reference_images, max_refs
    )

    try:
        # Build contents for Gemini models
        contents: list[Any] = []

        # Handle conversation history for multi-turn editing
        if conversation_history:
            contents.extend(conversation_history)

        # Add current turn content
        current_turn: list[Any] = [*masked_parts, prompt]
        for pil_img in pil_images:
            current_turn.append(pil_img)
        contents.extend(current_turn)

        # Build config with new Gemini 3 parameters
        config_kwargs: dict[str, Any] = {
            "response_modalities": ["TEXT", "IMAGE"],
        }

        # Build ImageConfig for Gemini image models. aspect_ratio and
        # person_generation are accepted by all of them (including
        # gemini-2.5-flash-image); image_size (1K/2K/4K/8K) is Gemini
        # 3.x-only, so it is gated separately.
        image_config_kwargs: dict[str, Any] = {}
        # resolve_image_model() already cleared image_size if the resolved
        # model cannot produce it, so reaching here means the size is valid.
        if image_size and model_id in _GEMINI3_IMAGE_MODELS:
            image_config_kwargs["image_size"] = image_size
        if aspect_ratio:
            image_config_kwargs["aspect_ratio"] = aspect_ratio
        if person_generation:
            image_config_kwargs["person_generation"] = person_generation
        # resolve_image_options() likewise left these None unless the
        # resolved model takes them.
        if sent_background:
            image_config_kwargs["background"] = types.Background(
                sent_background.upper()
            )
        if svg_layering:
            image_config_kwargs["task"] = types.ImageTask.SVG_LAYERING
        if image_config_kwargs:
            config_kwargs["image_config"] = types.ImageConfig(**image_config_kwargs)
        if sent_thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(sent_thinking_level.upper())
            )

        # Add media_resolution for input processing
        if media_resolution:
            config_kwargs["media_resolution"] = media_resolution

        # Add thought_signature for multi-turn editing continuity
        # It's a Part field expecting bytes, decode from base64 string
        if thought_signature:
            sig_bytes = base64.b64decode(thought_signature)
            contents.insert(0, types.Part(thought_signature=sig_bytes))
    except BaseException:
        for pil_img in pil_images:
            pil_img.close()
        raise

    return await _request_images(
        client,
        model_id,
        contents,
        config_kwargs,
        images_dir,
        prompt=prompt,
        image_size=image_size,
        warnings=warnings,
        release=pil_images,
    )


async def upscale_images(
    client: genai.Client,
    images: Sequence[bytes],
    images_dir: Path,
    image_size: UpscaleSize = "2K",
) -> dict[str, Any]:
    """Upscale 1 to 14 images on gemini-nano-banana-3, keeping what they show.

    The request is the images alone. The service refuses a text prompt and an
    aspect ratio here: it writes its own detail prompt and keeps each input's
    shape. Thinking and tools do not apply. The inputs are sent byte for byte;
    see "Inputs sent byte for byte".

    Args:
        client: Google GenAI client.
        images: The encoded images to upscale, in order.
        images_dir: Directory to save the results.
        image_size: "2K", "4K" or "8K". 8K needs a 2K-tier input, more than
            about 2.1 megapixels or a long side of 4096 px.

    Returns:
        ``images`` with one entry per image the service returned, in input
        order, plus usage and any warnings.

    Raises:
        ValueError: If an input breaks a documented rule (checked before the
            call), or the service returns no image.
    """
    mimes = await asyncio.to_thread(check_upscale_inputs, images, image_size)
    check_output_fits(
        len(images), image_size, f"{len(images)} images", UPSCALE_SPLIT_ADVICE
    )
    client = _client_for(client, NANO_BANANA_3)
    check_inline_bytes(
        sum(len(data) for data in images),
        vertexai=bool(getattr(client._api_client, "vertexai", False)),
        what=f"The {len(images)} image(s) to upscale",
    )
    contents: list[Any] = [
        types.Part.from_bytes(data=data, mime_type=mime)
        for data, mime in zip(images, mimes)
    ]
    result = await _request_images(
        client,
        NANO_BANANA_3,
        contents,
        {
            "response_modalities": ["IMAGE"],
            "image_config": types.ImageConfig(
                task=types.ImageTask.UPSCALE, image_size=image_size
            ),
        },
        images_dir,
        prompt=None,
        image_size=image_size,
        warnings=[],
    )
    returned = len(result.get("images") or [])
    if "images" in result and returned != len(images):
        result.setdefault("warnings", []).append(
            f"{len(images)} images were sent and {returned} came back; the "
            "service returns them in input order, so match them by size, not "
            "by position."
        )
    return result
