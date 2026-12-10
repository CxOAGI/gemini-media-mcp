"""gemini-nano-banana-3: the default image model and what only it does.

Three layers are covered here, none of them on the network:

* the pure rules in src/image.py that decide what a request may ask of which
  model, and that check a mask or an upscale input before anything is sent;
* what is done with a response: every image saved, transparent ones previewed
  so the transparency can be seen, an SVG kept as the document it is;
* the MCP tools: generate_image's new parameters, and upscale_image,
  decompose_image and generate_svg, each driven through its real code with
  the model call replaced.

What the SDK serializes for each request is asserted against a local HTTP
stub in tests/test_wire_contract.py.
"""

import base64
import json
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from src import image as image_mod
from src.__main__ import AppContext
from src.image import (
    DEFAULT_IMAGE_MODEL,
    MASKED_EDIT_SIZE_ADVICE,
    check_inline_bytes,
    check_mask,
    check_mask_alone,
    check_mask_base,
    check_upscale_inputs,
    composite_layers,
    layer_prompt,
    nearest_aspect_ratio,
    resolve_image_model,
    resolve_image_options,
    resolve_layer_count,
    sendable_mime,
    svg_active_content,
    svg_external_hosts,
)

NB3 = "gemini-nano-banana-3"
NB21 = "gemini-nano-banana-2.1"
FLASH = "gemini-3.1-flash-image"
LITE = "gemini-3.1-flash-lite-image"
PRO = "gemini-3-pro-image"


def _encode(image: Image.Image, fmt: str = "PNG", **save: Any) -> bytes:
    buffer = BytesIO()
    image.save(buffer, fmt, **save)
    return buffer.getvalue()


def _picture(size: tuple[int, int] = (640, 480), fmt: str = "PNG") -> bytes:
    return _encode(Image.new("RGB", size, "#336699"), fmt)


def _mask(
    size: tuple[int, int] = (640, 480), box: tuple[int, ...] | None = None
) -> bytes:
    """Black, with ``box`` painted white (a centred quarter by default)."""
    mask = Image.new("L", size, 0)
    width, height = size
    mask.paste(255, box or (width // 4, height // 4, width // 2, height // 2))
    return _encode(mask)


# ============================================================================
# The catalog and its default
# ============================================================================


def test_the_default_image_model_is_nano_banana_3_everywhere() -> None:
    """One definition, read by the impl, the router and the storyboard tool."""
    import inspect

    from src import routing
    from src.__main__ import generate_storyboard
    from src.image import generate_image

    assert DEFAULT_IMAGE_MODEL == NB3
    assert routing.DEFAULT_IMAGE_MODEL is DEFAULT_IMAGE_MODEL
    assert inspect.signature(generate_image).parameters["model"].default == NB3
    assert inspect.signature(generate_storyboard).parameters["model"].default == NB3


def test_a_deprecated_model_runs_as_itself_and_says_it_is_deprecated() -> None:
    """gemini-3.1-flash-image has no shutdown date, so it is not rerouted: it
    costs twice what its replacement does and is the caller's choice. The
    notice names the replacement and does not claim anything was changed."""
    model, notices, size = resolve_image_model(FLASH, "4K")
    assert (model, size) == (FLASH, "4K")
    [notice] = notices
    assert "deprecated" in notice and "2026-10-06" in notice
    assert NB3 in notice and "no shutdown date" in notice
    assert f"runs on {FLASH}" in notice
    assert "instead" not in notice


@pytest.mark.parametrize("model", [NB3, NB21, PRO, LITE])
def test_a_live_model_carries_no_notice(model: str) -> None:
    assert resolve_image_model(model) == (model, [], None)


@pytest.mark.parametrize("model", [NB21, PRO, FLASH, LITE])
def test_8k_is_dropped_with_advice_on_every_model_but_nano_banana_3(model: str) -> None:
    _, notices, size = resolve_image_model(model, "8K")
    assert size is None
    dropped = next(n for n in notices if "image_size=8K" in n)
    assert dropped.endswith(f"Use {NB3} for 8K output.")


def test_8k_is_kept_on_nano_banana_3() -> None:
    assert resolve_image_model(NB3, "8K") == (NB3, [], "8K")


# ============================================================================
# Per-request options
# ============================================================================


def test_options_pass_through_on_nano_banana_3() -> None:
    assert resolve_image_options(
        NB3, background="transparent", thinking_level="high", masked=True
    ) == ("transparent", "high", [])
    assert resolve_image_options(
        NB3, background="OPAQUE", thinking_level="Minimal"
    ) == (
        "opaque",
        "minimal",
        [],
    )


def test_auto_is_the_services_default_and_is_not_sent() -> None:
    assert resolve_image_options(NB3, background="auto") == (None, None, [])


@pytest.mark.parametrize("model", [NB21, PRO, FLASH, LITE])
def test_a_transparent_background_is_refused_on_a_model_that_renders_opaque(
    model: str,
) -> None:
    """Dropping it would return, and bill, an opaque image for a brief whose
    whole point was the alpha channel."""
    with pytest.raises(ValueError, match="renders opaque images only") as caught:
        resolve_image_options(model, background="transparent")
    assert NB3 in str(caught.value) and "Nothing was sent" in str(caught.value)


@pytest.mark.parametrize("model", [NB21, PRO, FLASH, LITE])
def test_a_mask_is_refused_on_a_model_without_masked_editing(model: str) -> None:
    with pytest.raises(ValueError, match="repaint the whole image"):
        resolve_image_options(model, masked=True)


@pytest.mark.parametrize("background", ["auto", "opaque"])
def test_an_opaque_request_needs_nothing_from_a_model_that_only_renders_opaque(
    background: str,
) -> None:
    assert resolve_image_options(PRO, background=background) == (None, None, [])


@pytest.mark.parametrize(
    ("model", "level", "kept"),
    [
        (NB3, "minimal", True),
        (NB3, "medium", True),
        (NB3, "high", True),
        (NB21, "medium", True),
        (FLASH, "minimal", True),
        (FLASH, "high", True),
        (FLASH, "medium", False),
        (LITE, "medium", False),
        (PRO, "high", False),
    ],
)
def test_a_thinking_level_the_model_does_not_take_is_left_out_with_a_warning(
    model: str, level: str, kept: bool
) -> None:
    """A thinking level tunes the render; it does not change what is
    delivered. So it is dropped, as an unsupported size is, not refused."""
    _, sent, notices = resolve_image_options(model, thinking_level=level)
    if kept:
        assert (sent, notices) == (level, [])
    else:
        assert sent is None
        [notice] = notices
        assert model in notice and f"{level} was not sent" in notice


@pytest.mark.parametrize(
    "kwargs",
    [{"background": "clear"}, {"thinking_level": "low"}, {"thinking_level": ""}],
)
def test_an_unknown_option_value_is_named(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        resolve_image_options(NB3, **kwargs)


# ============================================================================
# Masks
# ============================================================================


def test_a_matching_png_mask_is_accepted() -> None:
    assert check_mask(_picture(), _mask()) == "image/png"
    assert check_mask(_picture(fmt="JPEG"), _mask()) == "image/jpeg"


def test_a_jpeg_mask_is_refused() -> None:
    jpeg_mask = _encode(Image.new("L", (640, 480), 255), "JPEG")
    with pytest.raises(ValueError, match="must be a PNG"):
        check_mask(_picture(), jpeg_mask)


def test_a_mask_of_another_size_is_refused_with_both_sizes() -> None:
    with pytest.raises(ValueError, match="320x240.*640x480"):
        check_mask(_picture(), _mask((320, 240)))


def test_a_mask_is_compared_with_the_image_as_displayed() -> None:
    """A camera JPEG stored on its side carries an EXIF orientation. The
    service lays the mask over the image as displayed, so a 480x640 mask fits
    a 640x480 file whose orientation turns it upright, and the unrotated
    640x480 mask does not."""
    portrait = Image.new("RGB", (640, 480), "#336699")
    exif = portrait.getexif()
    exif[0x0112] = 6  # rotate 90 degrees to display
    turned = _encode(portrait, "JPEG", exif=exif)

    assert check_mask(turned, _mask((480, 640))) == "image/jpeg"
    with pytest.raises(ValueError, match="640x480.*480x640 as displayed"):
        check_mask(turned, _mask((640, 480)))


@pytest.mark.parametrize("level", [0, 100, 127])
def test_a_mask_with_nothing_white_is_refused(level: int) -> None:
    """The service reads above 127 as editable. A mask at or below it marks
    nothing, and would be a billed edit of no pixels."""
    dark = _encode(Image.new("L", (640, 480), level))
    with pytest.raises(ValueError, match="no white pixel"):
        check_mask(_picture(), dark)


def test_one_pixel_above_the_threshold_is_a_mask() -> None:
    mask = Image.new("L", (640, 480), 0)
    mask.putpixel((10, 10), 128)
    assert check_mask(_picture(), _encode(mask)) == "image/png"


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_mask_without_an_image_never_reaches_the_model(tmp_path: Path) -> None:
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="needs the image it edits"):
        await image_mod.generate_image(client, "x", tmp_path, mask_bytes=_mask())
    client.models.generate_content.assert_not_called()


# ============================================================================
# Upscale inputs
# ============================================================================


def test_upscale_inputs_are_named_by_their_own_format() -> None:
    assert check_upscale_inputs([_picture(), _picture(fmt="JPEG")], "2K") == [
        "image/png",
        "image/jpeg",
    ]


@pytest.mark.parametrize("count", [0, 15])
def test_an_upscale_takes_one_to_fourteen_images(count: int) -> None:
    with pytest.raises(ValueError, match="1 to 14 images"):
        check_upscale_inputs([_picture((64, 64))] * count, "2K")


def test_an_upscale_has_no_1k_target() -> None:
    with pytest.raises(ValueError, match="2K, 4K or 8K"):
        check_upscale_inputs([_picture()], "1K")


@pytest.mark.parametrize(
    ("size", "match"),
    [
        ((15, 200), "each side must be 16 to 16384 px"),
        ((16, 200), "1:8 to 8:1"),
        ((1600, 100), "1:8 to 8:1"),
    ],
)
def test_an_upscale_input_outside_the_documented_shape_is_refused(
    size: tuple[int, int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        check_upscale_inputs([_picture(size)], "2K")


def test_the_image_at_fault_is_named_by_position() -> None:
    with pytest.raises(ValueError, match="^Image 2 is 16x200"):
        check_upscale_inputs([_picture(), _picture((16, 200)), _picture()], "2K")


def test_bytes_that_are_not_an_image_are_refused_before_the_call() -> None:
    with pytest.raises(ValueError, match="not a readable image"):
        check_upscale_inputs([b"not an image at all"], "2K")


@pytest.mark.parametrize(
    ("size", "accepted"),
    [
        ((1024, 1024), False),  # a 1K render: there is no 1K-to-8K upscaler
        ((1448, 1448), False),  # exactly 2,048 patches of 32x32, and no more
        ((1450, 1450), True),  # just over: about 2.1 MP, not 2048x2048
        ((2048, 2048), True),  # a 2K render
        ((4096, 512), True),  # no more area than that, but a 4,096 px long side
    ],
)
def test_8k_needs_a_2k_tier_input(size: tuple[int, int], accepted: bool) -> None:
    source = [_picture(size)]
    if accepted:
        assert check_upscale_inputs(source, "8K") == ["image/png"]
    else:
        with pytest.raises(ValueError, match="Upscale it to 2K first"):
            check_upscale_inputs(source, "8K")
    # The same image is a fine 4K upscale: the floor is 8K's alone.
    assert check_upscale_inputs(source, "4K") == ["image/png"]


def test_an_upscale_input_is_never_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The size comes from the header. Decoding a 67 MP input to check its
    shape would hold a quarter of a gigabyte for nothing."""
    loaded: list[str] = []
    real_load = Image.Image.load

    def spy(self: Image.Image, *args: Any, **kwargs: Any) -> Any:
        loaded.append(self.format or "")
        return real_load(self, *args, **kwargs)

    source = _picture((4000, 3000), "JPEG")
    monkeypatch.setattr(Image.Image, "load", spy)
    check_upscale_inputs([source], "8K")
    assert loaded == []


# ============================================================================
# What is sent byte for byte, and how much
# ============================================================================


def _mpo(size: tuple[int, int] = (640, 480)) -> bytes:
    """A multi-picture JPEG, as phones write for depth and HDR photos."""
    first, second = Image.new("RGB", size, "red"), Image.new("RGB", size, "blue")
    buffer = BytesIO()
    first.save(buffer, "MPO", save_all=True, append_images=[second])
    return buffer.getvalue()


def test_a_multi_picture_jpeg_is_sent_as_the_jpeg_it_is() -> None:
    """Pillow names it MPO, and image/mpo is not a type Gemini takes; the
    bytes are a JPEG, and the type comes from the bytes."""
    photo = _mpo()
    assert image_mod.image_header(photo, "x")[2] == "image/mpo"
    assert sendable_mime(photo, "x") == "image/jpeg"
    assert check_upscale_inputs([photo], "2K") == ["image/jpeg"]
    assert check_mask(photo, _mask()) == "image/jpeg"


@pytest.mark.parametrize("fmt", ["GIF", "TIFF", "BMP"])
def test_a_format_gemini_does_not_take_is_refused_not_relabelled(fmt: str) -> None:
    other = _encode(Image.new("RGB", (640, 480), "green"), fmt)
    with pytest.raises(ValueError, match="not a PNG, JPEG or WEBP"):
        check_upscale_inputs([other], "2K")
    with pytest.raises(ValueError, match="not a PNG, JPEG or WEBP"):
        check_mask(other, _mask())


def test_webp_is_sent_as_webp() -> None:
    assert sendable_mime(_picture(fmt="WEBP"), "x") == "image/webp"


def test_inline_bytes_are_capped_per_backend() -> None:
    """20 MB is the Gemini API's documented limit for inline images; 100 MB
    is this server's limit on Vertex AI, which documents 500 MiB."""
    check_inline_bytes(20_000_000, vertexai=False, what="x")
    with pytest.raises(ValueError, match="20 MB that is the Gemini API's"):
        check_inline_bytes(20_000_001, vertexai=False, what="The images")
    check_inline_bytes(100_000_000, vertexai=True, what="x")
    with pytest.raises(ValueError, match="100 MB that is this server's"):
        check_inline_bytes(100_000_001, vertexai=True, what="The images")


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_over_the_inline_limit_never_reaches_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 1000)
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="Send fewer images per call"):
        await image_mod.upscale_images(client, [_picture(), _picture()], tmp_path, "2K")
    client.models.generate_content.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_edit_over_the_inline_limit_never_reaches_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 1000)
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="The image and its mask total") as refused:
        await image_mod.generate_image(
            client, "x", tmp_path, image_bytes=_picture(), mask_bytes=_mask()
        )
    # One image and a mask that must stay a PNG: not "send fewer images".
    assert MASKED_EDIT_SIZE_ADVICE in str(refused.value)
    assert "fewer images" not in str(refused.value)
    client.models.generate_content.assert_not_called()

    # Vertex AI has its own, higher limit, and this is under it.
    vertex = MagicMock()
    vertex._api_client.vertexai = True
    monkeypatch.setattr(image_mod, "_request_images", AsyncMock(return_value={}))
    monkeypatch.setattr(image_mod, "_client_for", lambda client, model_id: client)
    await image_mod.generate_image(
        vertex, "x", tmp_path, image_bytes=_picture(), mask_bytes=_mask()
    )
    image_mod._request_images.assert_awaited_once()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("size", "match"),
    [
        ((500, 500), "512x512 to 2048x2048 pixels in area"),
        ((2100, 2100), "512x512 to 2048x2048 pixels in area"),
        ((2048, 200), "aspect ratio of at most 8:1"),
    ],
)
def test_a_masked_edit_takes_the_image_sizes_the_service_does(
    size: tuple[int, int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        check_mask(_picture(size), _mask(size))


def test_a_long_image_of_enough_area_is_not_refused_for_a_short_side() -> None:
    """The documented floor is read as an area: 1024x300 is under 512 on one
    side and over 512x512 in all."""
    assert check_mask(_picture((1024, 300)), _mask((1024, 300))) == "image/png"


# ============================================================================
# Layers
# ============================================================================


def test_named_layers_count_the_background() -> None:
    assert resolve_layer_count(["the gate", "the cat"], None) == 3
    assert resolve_layer_count(["a", "b", "c", "d", "e"], 6) == 6
    assert resolve_layer_count(None, None) == 4
    assert resolve_layer_count(None, 6) == 6


@pytest.mark.parametrize(
    ("layers", "count", "match"),
    [
        (["the mug"], None, "background='transparent'"),
        (["a", "b", "c", "d", "e", "f"], None, "2 to 5 foreground layers"),
        (["the gate", "the cat"], 5, "makes 3, but layer_count is 5"),
        (["the gate", "  "], None, "describe a layer in words"),
        (None, 2, "layer_count must be 3 to 6"),
        (None, 7, "layer_count must be 3 to 6"),
    ],
)
def test_a_layer_request_outside_three_to_six_is_refused(
    layers: list[str] | None, count: int | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_layer_count(layers, count)


def test_the_layer_prompt_names_every_layer_in_order() -> None:
    prompt = layer_prompt(["the torii gate", "the cat and the lantern."], 3)
    assert prompt.startswith("Decompose this image into 3 separate full-canvas")
    assert "do not re-center, enlarge, or crop any layer" in prompt
    background = prompt.index("(1) the clean, fully inpainted background")
    gate = prompt.index("(2) the torii gate isolated at its exact original position")
    cat = prompt.index("and (3) the cat and the lantern isolated at its exact")
    assert background < gate < cat
    assert prompt.endswith("on a transparent background.")
    assert "lantern. isolated" not in prompt


def test_an_unnamed_layer_prompt_asks_for_the_count_back_to_front() -> None:
    prompt = layer_prompt(None, 5)
    assert "into 5 separate full-canvas registered layers" in prompt
    assert "(2) to (5) the main foreground elements" in prompt
    assert "from back to front" in prompt


@pytest.mark.parametrize(
    ("size", "ratio", "error"),
    [
        ((1920, 1080), "16:9", 0.0),
        ((1152, 864), "4:3", 0.0),
        ((1024, 1024), "1:1", 0.0),
        ((900, 1200), "3:4", 0.0),
        ((1000, 700), "3:2", 0.05),
        ((4000, 500), "8:1", 0.0),
    ],
)
def test_the_nearest_renderable_aspect_ratio(
    size: tuple[int, int], ratio: str, error: float
) -> None:
    found, off = nearest_aspect_ratio(*size)
    assert found == ratio
    assert off == pytest.approx(error, abs=1e-9)


def _save_layers(tmp_path: Path, sizes: list[tuple[int, int]]) -> list[str]:
    """A grey background and red squares on transparent canvases, on disk."""
    urls: list[str] = []
    for index, size in enumerate(sizes):
        if index == 0:
            layer = Image.new("RGB", size, (128, 128, 128))
            path = tmp_path / "stack_0.jpg"
            layer.save(path, "JPEG", quality=100)
        else:
            layer = Image.new("RGBA", size, (0, 0, 0, 0))
            layer.paste((255, 0, 0, 255), (0, 0, size[0] // 2, size[1] // 2))
            path = tmp_path / f"stack_{index}.png"
            layer.save(path, "PNG")
        urls.append(f"file://{path}")
    return urls


def test_layers_stack_back_to_front(tmp_path: Path) -> None:
    urls = _save_layers(tmp_path, [(64, 64), (64, 64)])
    composite = composite_layers(urls, tmp_path, "stack")
    assert composite is not None
    assert (composite["width"], composite["height"]) == (64, 64)
    assert composite["image_preview"].startswith("data:image/jpeg;base64,")
    with Image.open(composite["image_url"][7:]) as stacked:
        assert Path(composite["image_url"][7:]).name == "stack_composite.png"
        red, _, _ = stacked.convert("RGB").getpixel((10, 10))
        grey = stacked.convert("RGB").getpixel((50, 50))
    assert red > 250, "the foreground layer covers the background where it is opaque"
    assert all(abs(channel - 128) < 4 for channel in grey), "and nowhere else"


def test_a_layer_of_another_size_is_fitted_not_fatal(tmp_path: Path) -> None:
    urls = _save_layers(tmp_path, [(64, 64), (32, 32)])
    composite = composite_layers(urls, tmp_path, "stack")
    assert composite is not None
    assert (composite["width"], composite["height"]) == (64, 64)


def test_a_stack_too_large_to_hold_is_not_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each RGBA layer costs four bytes a pixel while it is composited. Above
    the cap (an 8K stack) the layers are returned without a composite."""
    urls = _save_layers(tmp_path, [(64, 64), (64, 64)])
    monkeypatch.setattr(image_mod, "_MAX_COMPOSITE_PIXELS", 64 * 64 - 1)
    assert composite_layers(urls, tmp_path, "stack") is None
    assert not (tmp_path / "stack_composite.png").exists()


def test_an_unreadable_layer_costs_the_composite_not_the_call(tmp_path: Path) -> None:
    urls = _save_layers(tmp_path, [(64, 64), (64, 64)])
    Path(urls[1][7:]).write_bytes(b"truncated")
    assert composite_layers(urls, tmp_path, "stack") is None


# ============================================================================
# Outputs
# ============================================================================


def test_a_transparent_preview_shows_a_checkerboard_not_black() -> None:
    """A preview is a JPEG and has no alpha. Dropping the channel showed the
    colour the model left under the transparent pixels, usually black, and a
    cutout on black reads as an opaque picture with a black background."""
    cutout = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    cutout.paste((200, 30, 30, 255), (24, 24, 40, 40))
    flat = image_mod._flatten(cutout)
    assert flat.mode == "RGB"
    assert flat.getpixel((30, 30)) == (200, 30, 30), "the subject is untouched"
    tiles = {flat.getpixel((4, 4)), flat.getpixel((20, 4))}
    assert tiles == {(255, 255, 255), (204, 204, 204)}


def test_an_opaque_preview_is_not_altered() -> None:
    opaque = Image.new("RGB", (64, 64), (10, 20, 30))
    assert image_mod._flatten(opaque).getpixel((4, 4)) == (10, 20, 30)


def test_a_rendered_image_is_described_with_its_alpha() -> None:
    facts = image_mod._describe_image(
        _encode(Image.new("RGBA", (300, 200), (0, 0, 0, 0)))
    )
    assert (facts["width"], facts["height"], facts["has_alpha"]) == (300, 200, True)
    preview = base64.b64decode(facts["image_preview"].split(",")[1])
    with Image.open(BytesIO(preview)) as thumb:
        assert thumb.format == "JPEG" and max(thumb.size) <= 256


def test_an_8k_render_is_previewed_without_a_decompression_bomb_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An 8K render is about 67 MP, above the 50 MP at which the server's
    Pillow limit warns. It is the service's output, not an input."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 3000)
    render = _picture((64, 64))  # 4096 px: over the limit, under twice it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        facts = image_mod._describe_image(render)
    assert facts["width"] == 64 and "image_preview" in facts


def test_concurrent_previews_never_meet_the_bomb_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Previews are made in worker threads, several at a time. The warning is
    off by one process-wide filter that is added and never taken away, so
    there is no swap of the filter list for two threads to get wrong."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 3000)
    renders = [_picture((64 + n, 64)) for n in range(24)]  # over it, under twice
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with ThreadPoolExecutor(max_workers=8) as pool:
            facts = list(pool.map(image_mod._describe_image, renders))
        installed = warnings.filters.count(image_mod._BOMB_WARNING_FILTER)
    assert all("image_preview" in f for f in facts)
    # Asked for 24 times from 8 threads, and still one filter.
    assert installed == 1


def test_a_filter_list_swapped_back_elsewhere_does_not_bring_the_warning_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP library holds a warnings.catch_warnings() around every request
    and restores the filter list when it leaves, whatever a worker thread did
    meanwhile. An open after that still goes without the warning."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 3000)
    render = _picture((64, 64))
    with warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.simplefilter("error")
        # What a restore to a list saved before this module loaded leaves.
        assert image_mod._BOMB_WARNING_FILTER not in warnings.filters
        with image_mod._open_output(render) as image:
            assert image.size == (64, 64)
        assert warnings.filters[0] == image_mod._BOMB_WARNING_FILTER


def test_the_hard_pixel_limit_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the warning is off. Twice the limit is still an error."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(Image.DecompressionBombError):
        image_mod._open_output(_picture((64, 64)))


def test_a_rendered_file_is_opened_without_reading_it_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A layer too large to stack is turned away on its header. Reading the
    file first took in 40 MB of an 8K layer to learn its size."""
    layer = tmp_path / "layer.png"
    layer.write_bytes(_picture())
    monkeypatch.setattr(Path, "read_bytes", _never_called)
    with image_mod._open_output(str(layer)) as image:
        assert image.size == (640, 480)


def test_a_render_that_cannot_be_previewed_is_still_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past twice the limit Pillow refuses to open the file at all. The image
    is already billed, so it is written and reported without a preview."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    render = _picture((64, 64))
    [saved] = image_mod._save_images([(render, "image/png")], tmp_path, "render")
    assert Path(saved["image_url"][7:]).read_bytes() == render
    assert saved["mime_type"] == "image/png"
    assert "image_preview" not in saved and "width" not in saved


def test_one_image_keeps_the_bare_name_and_several_are_numbered(tmp_path: Path) -> None:
    jpeg, png = _picture(fmt="JPEG"), _picture()
    [single] = image_mod._save_images([(png, "image/png")], tmp_path, "one")
    assert Path(single["image_url"][7:]).name == "one.png"
    several = image_mod._save_images(
        [(jpeg, "image/jpeg"), (png, "image/png")], tmp_path, "many"
    )
    assert [Path(s["image_url"][7:]).name for s in several] == [
        "many_0.jpg",
        "many_1.png",
    ]
    # The extension follows the bytes, not the declared type.
    [mislabelled] = image_mod._save_images([(jpeg, "image/png")], tmp_path, "odd")
    assert mislabelled["mime_type"] == "image/jpeg"
    assert Path(mislabelled["image_url"][7:]).suffix == ".jpg"


def test_what_would_run_in_an_svg_is_named() -> None:
    assert svg_active_content(b"<svg><g><text>hello</text></g></svg>") == []
    assert svg_active_content(b"<svg><script>alert(1)</script></svg>") == [
        "a <script> element"
    ]
    found = svg_active_content(
        b'<svg onload="x()"><a href="javascript:x()">y</a><foreignObject/></svg>'
    )
    assert found == [
        "an event-handler attribute",
        "a javascript: URL",
        "a <foreignObject> element",
    ]


def test_the_hosts_an_svg_loads_from_are_found_and_namespaces_are_not() -> None:
    """MEASURED: a poster from the model began with a Google Fonts @import.
    The xmlns declarations are URLs too, and are never fetched."""
    namespaces = (
        b'<svg xmlns="http://www.w3.org/2000/svg" '
        b'xmlns:xlink="http://www.w3.org/1999/xlink">'
    )
    embedded = namespaces + b'<image href="data:image/png;base64,AAAA"/></svg>'
    assert svg_external_hosts(embedded) == []
    fonts = (
        namespaces
        + b"<style>@import url('https://fonts.googleapis.com/css2?family=Outfit');"
        + b"</style></svg>"
    )
    assert svg_external_hosts(fonts) == ["fonts.googleapis.com"]
    mixed = (
        b'<svg><image href="https://Example.com/a.png"/>'
        b'<style>@import "//cdn.example.net/x.css";'
        b"a{fill:url(http://img.example.org/y)}</style></svg>"
    )
    assert svg_external_hosts(mixed) == [
        "cdn.example.net",
        "example.com",
        "img.example.org",
    ]


# ============================================================================
# The tools
# ============================================================================


def _ctx(tmp_path: Path) -> MagicMock:
    images_dir = tmp_path / "images"
    images_dir.mkdir(exist_ok=True)
    client = MagicMock()
    client._api_client.vertexai = False
    ctx = MagicMock()
    ctx.info = AsyncMock()
    ctx.error = AsyncMock()
    ctx.warning = AsyncMock()
    ctx.request_context.lifespan_context = AppContext(
        data_folder=tmp_path,
        images_dir=images_dir,
        videos_dir=tmp_path / "videos",
        client=client,
    )
    return ctx


def _payload(result: Any) -> dict[str, Any]:
    """The JSON block of a tool result, wherever its previews put it."""
    return json.loads(result[-1].text)


def _previews(result: Any) -> list[Any]:
    return list(result[:-1])


def _rendered(
    tmp_path: Path, name: str, picture: Image.Image, fmt: str
) -> dict[str, Any]:
    """One saved output, shaped as src/image.py reports it."""
    suffix = {"PNG": ".png", "JPEG": ".jpg"}[fmt]
    path = tmp_path / "images" / f"{name}{suffix}"
    data = _encode(picture.convert("RGB") if fmt == "JPEG" else picture, fmt)
    path.write_bytes(data)
    return {
        "image_url": f"file://{path}",
        "mime_type": {"PNG": "image/png", "JPEG": "image/jpeg"}[fmt],
        **image_mod._describe_image(data),
    }


def _usage(image_tokens: int, thoughts: int = 0, prompt: int = 0) -> dict[str, Any]:
    return {
        "prompt_token_count": prompt,
        "candidates_token_count": image_tokens,
        "thoughts_token_count": thoughts,
        "candidates_tokens_details": [
            {"modality": "IMAGE", "token_count": image_tokens}
        ],
    }


def _never_called(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("the model must not be called")


# ---------------------------------------------------------------- generate_image


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_the_image_tool_hands_the_new_options_to_the_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    ctx = _ctx(tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(_picture())
    mask = tmp_path / "mask.png"
    mask.write_bytes(_mask())
    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        saved = _rendered(tmp_path, "edit", Image.new("RGB", (640, 480)), "JPEG")
        return {
            "message": "Image generated successfully",
            "image_url": saved["image_url"],
            "image_preview": saved["image_preview"],
            "images": [saved],
            "prompt": kwargs["prompt"],
            "model": NB3,
            "image_size": None,
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    result = await generate_image(
        ctx=ctx,
        prompt="a teapot where the mug was",
        model=NB3,
        image_uri=f"file://{source}",
        mask_uri=f"file://{mask}",
        background="opaque",
        thinking_level="high",
    )

    payload = _payload(result)
    assert "error" not in payload, payload
    assert seen["mask_bytes"] == mask.read_bytes()
    assert seen["image_bytes"] == source.read_bytes()
    assert (seen["background"], seen["thinking_level"]) == ("opaque", "high")
    assert len(_previews(result)) == 1
    assert "images" not in payload, "one image needs no list"
    manifest = json.loads(Path(payload["sidecar_url"][7:]).read_text())
    assert manifest["mask_uri"] == f"file://{mask}"
    assert (manifest["background"], manifest["thinking_level"]) == ("opaque", "high")


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_every_image_a_render_returns_is_listed_previewed_and_priced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three cutouts asked for in one prompt come back as three images and
    three images' worth of tokens. Only the last used to be reported."""
    from src.__main__ import generate_image

    ctx = _ctx(tmp_path)

    async def impl(**kwargs: Any) -> dict[str, Any]:
        saved = [
            _rendered(
                tmp_path, f"cut_{n}", Image.new("RGBA", (320, 320), (0, 0, 0, 0)), "PNG"
            )
            for n in range(3)
        ]
        return {
            "message": "Image generated successfully",
            "image_url": saved[-1]["image_url"],
            "image_preview": saved[-1]["image_preview"],
            "images": saved,
            "prompt": kwargs["prompt"],
            "model": NB3,
            "image_size": None,
            "usage": _usage(3 * 1120),
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    result = await generate_image(
        ctx=ctx, prompt="three cutouts", model=NB3, background="transparent"
    )

    payload = _payload(result)
    assert len(_previews(result)) == 3
    assert [entry["index"] for entry in payload["images"]] == [0, 1, 2]
    assert all(entry["has_alpha"] for entry in payload["images"])
    assert all("image_preview" not in entry for entry in payload["images"])
    assert payload["image_url"] == payload["images"][-1]["image_url"]
    assert payload["cost"]["usd"] == pytest.approx(3 * 0.0336)
    assert payload["cost"]["breakdown"]["images"] == 3
    # Each image has its own sidecar, as a downstream tool keyed on sidecars
    # expects; the top-level one is the last image's.
    urls = [entry["image_url"] for entry in payload["images"]]
    for index, entry in enumerate(payload["images"]):
        manifest = json.loads(Path(entry["sidecar_url"][7:]).read_text())
        assert manifest["image_url"] == entry["image_url"]
        assert (manifest["image_index"], manifest["images_in_call"]) == (index, 3)
        assert manifest["image_urls"] == urls
        assert manifest["background"] == "transparent"
    assert payload["sidecar_url"] == payload["images"][-1]["sidecar_url"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_one_image_reports_its_size_and_transparency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """upscale_image and decompose_image said whether each image has alpha
    and how big it is; generate_image said so only for several images."""
    from src.__main__ import generate_image

    async def impl(**kwargs: Any) -> dict[str, Any]:
        saved = _rendered(
            tmp_path, "icon", Image.new("RGBA", (300, 200), (0, 0, 0, 0)), "PNG"
        )
        return {
            "message": "Image generated successfully",
            "image_url": saved["image_url"],
            "image_preview": saved["image_preview"],
            "images": [saved],
            "prompt": kwargs["prompt"],
            "model": NB3,
            "image_size": None,
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(
        await generate_image(
            ctx=_ctx(tmp_path), prompt="an icon", model=NB3, background="transparent"
        )
    )
    assert "images" not in payload
    assert (payload["width"], payload["height"], payload["has_alpha"]) == (
        300,
        200,
        True,
    )
    assert payload["mime_type"] == "image/png"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"model": PRO, "background": "transparent"}, "renders opaque images only"),
        (
            {"model": NB21, "mask_uri": "file:///m.png", "image_base64": "AAAA"},
            "repaint",
        ),
        ({"model": NB3, "mask_uri": "file:///m.png"}, "needs the image"),
        ({"model": NB3, "thinking_level": "extreme"}, "must be one of"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_refuses_what_the_render_would(
    kwargs: dict[str, Any], match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quote for a call that would be refused is a price for nothing."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    for dry_run in (True, False):
        result = await generate_image(
            ctx=_ctx(tmp_path), prompt="x", dry_run=dry_run, **kwargs
        )
        payload = _payload(result)
        assert "estimated_cost" not in payload
        assert match in payload["error"], payload


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_reports_a_dropped_thinking_level_and_quotes_8k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    quote = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="a mountain",
            model=NB3,
            image_size="8K",
            dry_run=True,
        )
    )
    assert quote["image_size"] == "8K"
    assert quote["estimated_cost"]["usd"] == pytest.approx(0.3402)
    assert quote["estimated_cost"]["pricing_as_of"] == "2026-12-08"
    assert "warnings" not in quote

    dropped = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="a mountain",
            model=PRO,
            thinking_level="high",
            dry_run=True,
        )
    )
    assert any("does not take a thinking level" in w for w in dropped["warnings"])


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_directed_8k_render_is_refused_before_anything_is_paid_for(
    dry_run: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The director reviews a take it can open, and it opens up to 40 MP. An
    8K take is 60 to 67 MP: it would render, bill and come back unreviewed,
    once per retake."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    monkeypatch.setattr("src.__main__._directed", _never_called)
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="a mountain",
        model=NB3,
        image_size="8K",
        director_notes="The peak is snow-capped.",
        dry_run=dry_run,
    )
    error = _payload(result)["error"]
    assert "director_notes cannot be combined with image_size='8K'" in error
    assert "upscale_image" in error and "Nothing was sent" in error


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_8k_asked_of_a_model_without_it_can_still_be_directed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pro drops 8K and renders its default size, which the director can
    open, so the refusal follows the size that will really be rendered."""
    from src.__main__ import generate_image

    handed: dict[str, Any] = {}

    async def directed(ctx: Any, **kwargs: Any) -> Any:
        handed.update(kwargs)
        return ["directed"]

    monkeypatch.setattr("src.__main__._directed", directed)
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="a mountain",
        model=PRO,
        image_size="8K",
        director_notes="The peak is snow-capped.",
    )
    assert result == ["directed"]
    assert handed["notes"] == "The peak is snow-capped."


@pytest.mark.parametrize(
    ("mask", "match"),
    [
        (lambda: _encode(Image.new("L", (640, 480), 255), "JPEG"), "must be a PNG"),
        (lambda: _mask((320, 240)), "must be the same size"),
        (lambda: _encode(Image.new("L", (640, 480), 0)), "no white pixel"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_refuses_a_mask_the_render_would_refuse(
    mask: Any, match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The director's pre-flight is the dry run, so a quote that passed a bad
    mask let the director's first call be billed before the render refused."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "photo.png").write_bytes(_picture())
    (tmp_path / "mask.png").write_bytes(mask())
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_uri=f"file://{tmp_path / 'photo.png'}",
        mask_uri=f"file://{tmp_path / 'mask.png'}",
        dry_run=True,
    )
    assert match in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_with_a_good_mask_is_quoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "mask.png").write_bytes(_mask())
    quote = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="x",
            model=NB3,
            image_base64=base64.b64encode(_picture()).decode(),
            mask_uri=f"file://{tmp_path / 'mask.png'}",
            dry_run=True,
        )
    )
    assert quote["estimated_cost"]["usd"] == pytest.approx(0.0336)


def test_each_side_of_a_masked_edit_can_be_checked_alone() -> None:
    assert check_mask_base(_picture()) == (640, 480, "image/png")
    with pytest.raises(ValueError, match="512x512 to 2048x2048"):
        check_mask_base(_picture((300, 300)))
    with pytest.raises(ValueError, match="not a PNG, JPEG or WEBP"):
        check_mask_base(_encode(Image.new("RGB", (640, 480)), "GIF"))

    check_mask_alone(_mask())
    with pytest.raises(ValueError, match="must be a PNG"):
        check_mask_alone(_encode(Image.new("L", (640, 480), 255), "JPEG"))
    with pytest.raises(ValueError, match="no white pixel"):
        check_mask_alone(_encode(Image.new("L", (640, 480), 0)))
    # A mask must be the image's size and shape, so one no image can match
    # is refused, on either rule.
    with pytest.raises(ValueError, match="size of the image it edits"):
        check_mask_alone(_mask((4000, 4000)))
    with pytest.raises(ValueError, match="at most 8:1"):
        check_mask_alone(_mask((5000, 100)))


@pytest.mark.parametrize("pair", [False, True])
def test_a_mask_is_sized_before_it_is_decoded(
    pair: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decoding is what a mask of any size costs, so the size rules come
    first: an oversized mask never reaches the decode."""
    monkeypatch.setattr(image_mod, "_check_mask_marks_something", _never_called)
    with pytest.raises(ValueError, match="size"):
        if pair:
            check_mask(_picture(), _mask((4000, 4000)))
        else:
            check_mask_alone(_mask((4000, 4000)))


@pytest.mark.parametrize(
    ("size", "accepted"),
    [
        ((512, 512), True),
        ((511, 512), False),
        ((2048, 2048), True),
        ((2049, 2048), False),
        ((4096, 512), True),  # exactly 8:1
        ((4104, 512), False),
    ],
)
def test_the_size_rules_of_a_masked_edit_hold_at_their_edges(
    size: tuple[int, int], accepted: bool
) -> None:
    image = _encode(Image.new("L", size, 255))
    for check in (check_mask_base, check_mask_alone):
        if accepted:
            check(image)
        else:
            with pytest.raises(ValueError, match="512x512 to 2048x2048|at most 8:1"):
                check(image)


@pytest.mark.parametrize(
    ("level", "marks"),
    [(128, False), (300, False), (20000, False), (32768, True), (65535, True)],
)
def test_a_16_bit_mask_is_read_on_its_own_scale(level: int, marks: bool) -> None:
    """Pillow clips 16-bit grey to 8 bits when it converts it, so a mask at
    300 of 65535 throughout, nearly black, read as white everywhere."""
    mask = _encode(Image.new("I;16", (640, 480), level))
    if marks:
        check_mask_alone(mask)
        check_mask(_picture(), mask)
    else:
        with pytest.raises(ValueError, match="no white pixel"):
            check_mask_alone(mask)
        with pytest.raises(ValueError, match="no white pixel"):
            check_mask(_picture(), mask)


def test_a_damaged_mask_is_named_in_its_refusal() -> None:
    """A mask cut short reads its header and fails in the decode, with an
    error ("image file is truncated") that does not say what was being read."""
    whole = _mask((1024, 1024), (0, 0, 1024, 512))
    cut = whole[: len(whole) // 2]
    with pytest.raises(ValueError, match="The mask is not a readable image"):
        check_mask_alone(cut)
    with pytest.raises(ValueError, match="The mask is not a readable image"):
        check_mask(_picture((1024, 1024)), cut)


def _local_only_fetch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Let a dry run read local files and fail the test if it downloads."""
    import src.__main__ as server

    real_fetch = server.fetch
    fetched: list[str] = []

    async def fetch(uri: str, **kwargs: Any) -> bytes | None:
        assert not uri.startswith(("gs://", "http://", "https://")), uri
        fetched.append(uri)
        return await real_fetch(uri, **kwargs)

    monkeypatch.setattr(server, "fetch", fetch)
    return fetched


@pytest.mark.parametrize(
    ("image", "mask", "match"),
    [
        # A local image whose mask is remote.
        (lambda: _picture((300, 300)), None, "512x512 to 2048x2048"),
        (
            lambda: _encode(Image.new("RGB", (640, 480)), "GIF"),
            None,
            "not a PNG, JPEG or WEBP",
        ),
        # A remote image whose mask is local.
        (
            None,
            lambda: _encode(Image.new("L", (640, 480), 255), "JPEG"),
            "must be a PNG",
        ),
        (None, lambda: _encode(Image.new("L", (640, 480), 0)), "no white pixel"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_checks_the_one_side_of_a_masked_edit_it_has(
    image: Any,
    mask: Any,
    match: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the other side remote the quote used to check nothing, and a
    directed run paid for its first call before the render refused."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    _local_only_fetch(monkeypatch)
    image_uri = "https://example.com/photo.png"
    mask_uri = "gs://bucket/mask.png"
    if image is not None:
        (tmp_path / "photo.img").write_bytes(image())
        image_uri = f"file://{tmp_path / 'photo.img'}"
    if mask is not None:
        (tmp_path / "mask.img").write_bytes(mask())
        mask_uri = f"file://{tmp_path / 'mask.img'}"
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_uri=image_uri,
        mask_uri=mask_uri,
        dry_run=True,
    )
    assert match in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_dry_run_checks_an_image_given_as_base64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    # A mask that passes on its own, so only reading the base64 refuses.
    (tmp_path / "mask.png").write_bytes(_mask())
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_base64=base64.b64encode(_picture((300, 300))).decode(),
        mask_uri=f"file://{tmp_path / 'mask.png'}",
        dry_run=True,
    )
    assert "The image to edit is 300x300" in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_dry_run_refuses_inputs_over_the_inline_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 1000)
    (tmp_path / "photo.png").write_bytes(_picture())
    (tmp_path / "mask.png").write_bytes(_mask())
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_uri=f"file://{tmp_path / 'photo.png'}",
        mask_uri=f"file://{tmp_path / 'mask.png'}",
        dry_run=True,
    )
    error = _payload(result)["error"]
    assert "The image and its mask total" in error
    # One image and a mask that must be a PNG: "send fewer images" and
    # "re-encode PNGs as JPEG" would both be the wrong advice.
    assert MASKED_EDIT_SIZE_ADVICE in error and "fewer images" not in error


@pytest.mark.parametrize("local", ["image", "mask"])
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_one_side_of_a_masked_edit_over_the_limit_alone_is_refused_by_the_quote(
    local: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the other side remote, the one that is here can already be over
    the limit the two share, and the render would refuse it."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    # Under the size of either file: a flat mask is a few hundred bytes.
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 100)
    _local_only_fetch(monkeypatch)
    (tmp_path / "photo.png").write_bytes(_picture())
    (tmp_path / "mask.png").write_bytes(_mask())
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_uri=(
            f"file://{tmp_path / 'photo.png'}"
            if local == "image"
            else "https://example.com/photo.png"
        ),
        mask_uri=(
            f"file://{tmp_path / 'mask.png'}"
            if local == "mask"
            else "gs://bucket/mask.png"
        ),
        dry_run=True,
    )
    error = _payload(result)["error"]
    assert f"The {local}'s bytes alone total" in error
    assert MASKED_EDIT_SIZE_ADVICE in error


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_the_inline_limit_a_quote_applies_follows_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20 MB is the Gemini API's limit. The same inputs on a Vertex AI client
    are under that backend's limit, and are quoted."""
    from src.__main__ import generate_image, upscale_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 1000)
    (tmp_path / "photo.png").write_bytes(_picture())
    (tmp_path / "mask.png").write_bytes(_mask())
    photo = f"file://{tmp_path / 'photo.png'}"
    for vertexai in (False, True):
        ctx = _ctx(tmp_path)
        ctx.request_context.lifespan_context.client._api_client.vertexai = vertexai
        masked = _payload(
            await generate_image(
                ctx=ctx,
                prompt="x",
                model=NB3,
                image_uri=photo,
                mask_uri=f"file://{tmp_path / 'mask.png'}",
                dry_run=True,
            )
        )
        upscaled = _payload(
            await upscale_image(ctx=ctx, image_uris=[photo], dry_run=True)
        )
        assert ("error" in masked, "error" in upscaled) == (not vertexai, not vertexai)


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_empty_mask_uri_is_refused_by_the_quote_as_by_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "photo.png").write_bytes(_picture())
    errors = [
        _payload(
            await generate_image(
                ctx=_ctx(tmp_path),
                prompt="x",
                model=NB3,
                image_uri=f"file://{tmp_path / 'photo.png'}",
                mask_uri="",
                dry_run=dry_run,
            )
        )["error"]
        for dry_run in (True, False)
    ]
    assert "Could not fetch mask_uri" in errors[0]
    assert errors[0] == errors[1]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_mask_that_cannot_be_fetched_does_not_become_an_unmasked_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Falling back to the unmasked edit would repaint the whole image."""
    from src.__main__ import generate_image

    source = tmp_path / "photo.png"
    source.write_bytes(_picture())
    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    result = await generate_image(
        ctx=_ctx(tmp_path),
        prompt="x",
        model=NB3,
        image_uri=f"file://{source}",
        mask_uri=f"file://{tmp_path / 'missing.png'}",
    )
    assert "mask_uri" in _payload(result)["error"]


# ---------------------------------------------------------------- upscale_image


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_dry_run_quotes_every_image_at_the_size_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    for name in ("a.png", "b.png", "c.png"):
        (tmp_path / name).write_bytes(_picture())
    quote = _payload(
        await upscale_image(
            ctx=_ctx(tmp_path),
            image_uris=[f"file://{tmp_path / n}" for n in ("a.png", "b.png", "c.png")],
            image_size="4K",
            dry_run=True,
        )
    )
    assert quote["dry_run"] is True and quote["model"] == NB3
    assert (quote["images"], quote["image_size"]) == (3, "4K")
    # Each image out at 4K, and each image in at 1,120 input tokens ($1.50
    # per million): the input is billed whatever size comes back.
    assert quote["estimated_cost"]["usd"] == pytest.approx(3 * (0.1134 + 0.00168))
    assert quote["estimated_cost"]["breakdown"]["input_tokens"] == 3 * 1120
    assert any("the most each can bill" in w for w in quote["warnings"])


@pytest.mark.parametrize(
    ("source", "size", "match"),
    [
        (lambda: _picture((1024, 1024)), "8K", "Upscale it to 2K first"),
        (lambda: _encode(Image.new("RGB", (640, 480)), "GIF"), "2K", "not a PNG"),
        (lambda: _picture((16, 200)), "2K", "1:8 to 8:1"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_dry_run_refuses_a_local_input_the_render_would(
    source: Any, size: str, match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    (tmp_path / "in.img").write_bytes(source())
    result = await upscale_image(
        ctx=_ctx(tmp_path),
        image_uris=[f"file://{tmp_path / 'in.img'}"],
        image_size=size,
        dry_run=True,
    )
    assert match in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_dry_run_leaves_a_remote_input_to_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dry run downloads nothing: a remote input is priced, and checked
    when the render fetches it."""
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    monkeypatch.setattr("src.__main__.fetch", _never_called)
    quote = _payload(
        await upscale_image(
            ctx=_ctx(tmp_path),
            image_uris=["https://example.com/a.png"],
            image_size="8K",
            dry_run=True,
        )
    )
    assert quote["estimated_cost"]["usd"] == pytest.approx(0.3402 + 0.00168)


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_dry_run_names_a_bad_input_by_its_place_in_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a remote input ahead of it, the third input is still "Image 3",
    as the render would call it, and not the second of the local ones."""
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    _local_only_fetch(monkeypatch)
    (tmp_path / "ok.png").write_bytes(_picture())
    (tmp_path / "bad.gif").write_bytes(_encode(Image.new("RGB", (640, 480)), "GIF"))
    result = await upscale_image(
        ctx=_ctx(tmp_path),
        image_uris=[
            "https://example.com/remote.png",
            f"file://{tmp_path / 'ok.png'}",
            f"file://{tmp_path / 'bad.gif'}",
        ],
        dry_run=True,
    )
    error = _payload(result)["error"]
    assert "Image 3 is not a PNG" in error

    # The only local input of several is not "The image".
    result = await upscale_image(
        ctx=_ctx(tmp_path),
        image_uris=["https://example.com/remote.png", f"file://{tmp_path / 'bad.gif'}"],
        dry_run=True,
    )
    assert "Image 2 is not a PNG" in _payload(result)["error"]


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_over_the_inline_limit_stops_at_the_file_that_crosses_it(
    dry_run: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """14 inputs of 50 MB are not all read, or downloaded, to be refused
    together: the total is checked as each one arrives."""
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    monkeypatch.setattr(image_mod, "_GEMINI_API_INLINE_BYTES", 1000)
    fetched = _local_only_fetch(monkeypatch)
    names = ("a.png", "b.png", "c.png")
    for name in names:
        (tmp_path / name).write_bytes(_picture())
    result = await upscale_image(
        ctx=_ctx(tmp_path),
        image_uris=[f"file://{tmp_path / name}" for name in names],
        dry_run=dry_run,
    )
    error = _payload(result)["error"]
    assert "over the" in error and "Send fewer images per call" in error
    assert "first 1" in error
    assert fetched == [f"file://{tmp_path / 'a.png'}"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_empty_upscale_source_is_refused_by_the_quote_as_by_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    errors = [
        _payload(
            await upscale_image(ctx=_ctx(tmp_path), image_uris=[""], dry_run=dry_run)
        )["error"]
        for dry_run in (True, False)
    ]
    assert "Could not fetch image_uris" in errors[0]
    assert errors[0] == errors[1]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"image_uris": []}, "1 to 14 images, got 0"),
        ({"image_uris": ["file:///x.png"] * 15}, "1 to 14 images, got 15"),
        ({"image_uris": ["file:///x.png"], "image_size": "1K"}, "2K, 4K or 8K"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_request_is_checked_before_anything_is_fetched(
    kwargs: dict[str, Any], match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    monkeypatch.setattr("src.__main__.fetch", _never_called)
    for dry_run in (True, False):
        result = await upscale_image(ctx=_ctx(tmp_path), dry_run=dry_run, **kwargs)
        assert match in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_pairs_each_result_with_its_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    ctx = _ctx(tmp_path)
    sources = []
    for name in ("first.jpg", "second.png"):
        (tmp_path / name).write_bytes(
            _picture(fmt="JPEG" if name.endswith("jpg") else "PNG")
        )
        sources.append(f"file://{tmp_path / name}")
    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        saved = [
            _rendered(tmp_path, "up_0", Image.new("RGB", (2560, 1920)), "JPEG"),
            _rendered(tmp_path, "up_1", Image.new("RGB", (2560, 1920)), "PNG"),
        ]
        return {
            "message": "Image generated successfully",
            "model": NB3,
            "image_size": "2K",
            "image_url": saved[-1]["image_url"],
            "images": saved,
            "usage": _usage(2 * 1680, prompt=2),
        }

    monkeypatch.setattr("src.__main__.upscale_images_impl", impl)
    result = await upscale_image(ctx=ctx, image_uris=sources, image_size="2K")

    payload = _payload(result)
    assert "error" not in payload, payload
    # The inputs reach the model as the bytes on disk, in order.
    assert seen["images"] == [Path(s[7:]).read_bytes() for s in sources]
    assert seen["image_size"] == "2K"
    assert [e["source_uri"] for e in payload["images"]] == sources
    assert [(e["width"], e["height"]) for e in payload["images"]] == [(2560, 1920)] * 2
    assert len(_previews(result)) == 2
    assert payload["cost"]["usd"] == pytest.approx(2 * 0.0504, abs=1e-5)
    assert payload["cost"]["is_estimate"] is False
    for entry in payload["images"]:
        manifest = json.loads(Path(entry["sidecar_url"][7:]).read_text())
        assert manifest["task"] == "upscale"
        assert manifest["source_image_uri"] == entry["source_uri"]
        assert manifest["images_in_call"] == 2


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_that_returns_fewer_images_claims_no_pairing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    ctx = _ctx(tmp_path)
    sources = []
    for name in ("first.png", "second.png"):
        (tmp_path / name).write_bytes(_picture())
        sources.append(f"file://{tmp_path / name}")

    async def impl(**kwargs: Any) -> dict[str, Any]:
        saved = [_rendered(tmp_path, "only", Image.new("RGB", (2560, 1920)), "JPEG")]
        return {
            "message": "Image generated successfully",
            "model": NB3,
            "image_size": "2K",
            "images": saved,
            "warnings": ["2 images were sent and 1 came back"],
        }

    monkeypatch.setattr("src.__main__.upscale_images_impl", impl)
    payload = _payload(await upscale_image(ctx=ctx, image_uris=sources))
    assert "source_uri" not in payload["images"][0]
    assert payload["warnings"] == ["2 images were sent and 1 came back"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_upscale_source_that_cannot_be_fetched_fails_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upscaling the images that could be fetched would bill a partial job
    whose results no longer line up with what was asked for."""
    from src.__main__ import upscale_image

    (tmp_path / "there.png").write_bytes(_picture())
    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    result = await upscale_image(
        ctx=_ctx(tmp_path),
        image_uris=[
            f"file://{tmp_path / 'there.png'}",
            f"file://{tmp_path / 'gone.png'}",
        ],
    )
    assert "gone.png" in _payload(result)["error"]


# ---------------------------------------------------------------- decompose_image


def _layer_stack(tmp_path: Path, count: int = 3) -> list[dict[str, Any]]:
    stack = [
        _rendered(tmp_path, "stack_0", Image.new("RGB", (640, 480), "#888888"), "JPEG")
    ]
    for index in range(1, count):
        layer = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
        layer.paste((255, 0, 0, 255), (40 * index, 40, 40 * index + 80, 120))
        stack.append(_rendered(tmp_path, f"stack_{index}", layer, "PNG"))
    return stack


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_layer_dry_run_quotes_every_layer_and_shows_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import decompose_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "poster.png").write_bytes(_picture())
    quote = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path),
            image_uri=f"file://{tmp_path / 'poster.png'}",
            layers=["the gate", "the cat", "the title"],
            image_size="2K",
            dry_run=True,
        )
    )
    assert (quote["layers"], quote["model"]) == (4, NB3)
    assert quote["estimated_cost"]["usd"] == pytest.approx(4 * 0.0504)
    assert "(4) the title isolated" in quote["prompt"]

    default = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path),
            image_uri=f"file://{tmp_path / 'poster.png'}",
            dry_run=True,
        )
    )
    assert default["layers"] == 4
    assert default["estimated_cost"]["usd"] == pytest.approx(4 * 0.0336)
    # The size the layers are quoted at, not the null that was asked for.
    assert (quote["image_size"], default["image_size"]) == ("2K", "1K")


@pytest.mark.parametrize("tool", ["decompose_image", "generate_svg"])
@pytest.mark.asyncio
@pytest.mark.timeout(10.0)
async def test_a_dry_run_refuses_a_local_source_the_render_would(
    tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An 8K render is over the input limit, so a quote for splitting or
    redrawing one that is already on disk says so, in the render's words,
    and does not price a call that cannot run. A remote source is priced and
    left for the render to read."""
    import src.__main__ as server

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    _local_only_fetch(monkeypatch)
    call = getattr(server, tool)
    extra = {"prompt": "redraw it"} if tool == "generate_svg" else {}
    # One bit a pixel: 42 MP in a few kilobytes.
    (tmp_path / "huge.png").write_bytes(_encode(Image.new("1", (7000, 6000))))
    (tmp_path / "notes.png").write_bytes(b"not an image at all")

    huge = await call(
        ctx=_ctx(tmp_path),
        image_uri=f"file://{tmp_path / 'huge.png'}",
        dry_run=True,
        **extra,
    )
    assert (
        "The input image is 7000x6000 (42.0MP), above the 40.0MP limit"
        in (_payload(huge)["error"])
    )
    unreadable = await call(
        ctx=_ctx(tmp_path),
        image_uri=f"file://{tmp_path / 'notes.png'}",
        dry_run=True,
        **extra,
    )
    assert "not a readable image" in _payload(unreadable)["error"]
    encoded = base64.b64encode(_encode(Image.new("1", (7000, 6000)))).decode()
    inline = await call(ctx=_ctx(tmp_path), image_base64=encoded, dry_run=True, **extra)
    assert "above the 40.0MP limit" in _payload(inline)["error"]

    remote = _payload(
        await call(
            ctx=_ctx(tmp_path),
            image_uri="https://example.com/huge.png",
            dry_run=True,
            **extra,
        )
    )
    assert remote["dry_run"] is True and "error" not in remote


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_layer_dry_run_warns_of_a_shape_the_layers_will_not_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The render warns when the source's shape is not one the model renders;
    the quote for a source that is already here warns the same way, before
    four layers are paid for."""
    from src.__main__ import decompose_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "odd.png").write_bytes(_picture((1000, 870)))
    (tmp_path / "square.png").write_bytes(_picture((1024, 1024)))
    odd = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path), image_uri=f"file://{tmp_path / 'odd.png'}", dry_run=True
        )
    )
    [warning] = odd["warnings"]
    assert "The source is 1000x870" in warning and "will not overlay" in warning
    # A shape the caller chose is theirs to match; a source that fits has
    # nothing to warn of.
    chosen = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path),
            image_uri=f"file://{tmp_path / 'odd.png'}",
            aspect_ratio="1:1",
            dry_run=True,
        )
    )
    square = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path),
            image_uri=f"file://{tmp_path / 'square.png'}",
            dry_run=True,
        )
    )
    assert "warnings" not in chosen and "warnings" not in square


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "image_uri or image_base64"),
        ({"image_base64": "AAAA", "layers": ["the mug"]}, "background='transparent'"),
        ({"image_base64": "AAAA", "layer_count": 9}, "layer_count must be 3 to 6"),
        ({"image_base64": "AAAA", "thinking_level": "low"}, "must be one of"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_layer_request_is_refused_before_it_costs_anything(
    kwargs: dict[str, Any], match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import decompose_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    for dry_run in (True, False):
        result = await decompose_image(ctx=_ctx(tmp_path), dry_run=dry_run, **kwargs)
        assert match in _payload(result)["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(10.0)
async def test_layers_come_back_named_restacked_and_priced_per_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import decompose_image

    ctx = _ctx(tmp_path)
    source = tmp_path / "scene.jpg"
    source.write_bytes(_picture((1152, 864), "JPEG"))
    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        stack = _layer_stack(tmp_path)
        return {
            "message": "Image generated successfully",
            "model": NB3,
            "image_size": None,
            "image_url": stack[-1]["image_url"],
            "images": stack,
            "prompt": kwargs["prompt"],
            "usage": _usage(3 * 1120, thoughts=2849, prompt=1217),
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    result = await decompose_image(
        ctx=ctx, image_uri=f"file://{source}", layers=["the shadow", "the mug"]
    )

    payload = _payload(result)
    assert "error" not in payload, payload
    # The source's own shape is sent, which is what keeps layers registered.
    assert (seen["model"], seen["aspect_ratio"]) == (NB3, "4:3")
    assert seen["image_bytes"] == source.read_bytes()
    assert seen["prompt"] == payload["prompt"]
    assert "background" not in seen or seen["background"] is None

    layers = payload["layers"]
    assert [layer["role"] for layer in layers] == [
        "background",
        "foreground",
        "foreground",
    ]
    assert [layer.get("description") for layer in layers] == [
        None,
        "the shadow",
        "the mug",
    ]
    assert [layer["has_alpha"] for layer in layers] == [False, True, True]
    assert "warnings" not in payload
    # A preview per layer, then the restacked image.
    assert len(_previews(result)) == 4
    with Image.open(payload["composite_url"][7:]) as composite:
        assert composite.size == (640, 480)
    # MEASURED 2026-12-08: this usage billed $0.124 for three 1K layers.
    assert payload["cost"]["usd"] == pytest.approx(0.1240, abs=5e-5)
    manifest = json.loads(Path(layers[1]["sidecar_url"][7:]).read_text())
    assert manifest["task"] == "layer_decomposition"
    assert (manifest["layer"], manifest["role"]) == (1, "foreground")
    assert manifest["description"] == "the shadow"
    assert manifest["layer_urls"] == [layer["image_url"] for layer in layers]
    # No image_size was asked for, and the layers came back at 1K.
    assert payload["image_size"] == manifest["image_size"] == "1K"


@pytest.mark.asyncio
@pytest.mark.timeout(10.0)
async def test_a_different_layer_count_and_an_odd_shaped_source_are_both_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model does not always return the count asked for, and a source
    whose shape it cannot render comes back as layers of another shape."""
    from src.__main__ import decompose_image

    ctx = _ctx(tmp_path)
    source = tmp_path / "scan.png"
    source.write_bytes(_picture((1000, 700)))
    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        stack = _layer_stack(tmp_path, count=3)
        return {"message": "ok", "model": NB3, "image_size": None, "images": stack}

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(
        await decompose_image(ctx=ctx, image_uri=f"file://{source}", layer_count=5)
    )

    assert seen["aspect_ratio"] == "3:2"
    joined = " ".join(payload["warnings"])
    assert "1000x700" in joined and "3:2, 5% off" in joined
    assert "5 layers were asked for and 3 came back" in joined


@pytest.mark.asyncio
@pytest.mark.timeout(10.0)
async def test_a_given_aspect_ratio_is_sent_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import decompose_image

    ctx = _ctx(tmp_path)
    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "message": "ok",
            "model": NB3,
            "image_size": "2K",
            "images": _layer_stack(tmp_path, count=4),
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(
        await decompose_image(
            ctx=ctx,
            image_base64=base64.b64encode(_picture((1000, 700))).decode(),
            aspect_ratio="16:9",
            image_size="2K",
            thinking_level="high",
        )
    )
    assert (seen["aspect_ratio"], seen["image_size"], seen["thinking_level"]) == (
        "16:9",
        "2K",
        "high",
    )
    assert "warnings" not in payload


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_refusal_in_place_of_layers_is_reported_with_its_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import decompose_image

    async def impl(**kwargs: Any) -> dict[str, Any]:
        return {
            "message": "Model returned text only",
            "generated_text": "I can't split this image.",
            "model": NB3,
            "usage": {"prompt_token_count": 1200, "candidates_token_count": 40},
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    result = await decompose_image(
        ctx=_ctx(tmp_path), image_base64=base64.b64encode(_picture()).decode()
    )
    payload = _payload(result)
    assert _previews(result) == []
    assert payload["generated_text"] == "I can't split this image."
    # 1,200 input tokens at $1.50 and 40 text tokens at $7.50 per million.
    assert payload["cost"]["usd"] == pytest.approx(0.0021)


# ---------------------------------------------------------------- generate_svg


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_svg_dry_run_says_its_quote_is_a_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PNG preview is free, and an SVG is drawn at 2K when no size is
    asked for. What bills is each raster layer (at most 2K), the markup and
    the reasoning, none known before the call: the quote is the image sent
    to be redrawn and nothing else, and says what one raster layer costs.
    MEASURED: a poster with one raster layer billed $0.13."""
    from src.__main__ import generate_svg

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    quote = _payload(
        await generate_svg(ctx=_ctx(tmp_path), prompt="a jazz poster", dry_run=True)
    )
    assert quote["model"] == NB3
    assert quote["image_size"] == "2K"
    assert quote["estimated_cost"]["usd"] == 0.0
    assert quote["estimated_cost"]["breakdown"]["usd_per_raster_layer"] == (
        pytest.approx(0.0504)
    )
    [note] = quote["warnings"]
    assert "preview is free" in note and "2K image ($0.0504)" in note
    assert "$0.13" in note

    # An image sent to be redrawn bills as an input image. Layers are drawn
    # at 2K at most, so an 8K request prices a layer at 2K.
    (tmp_path / "icon.png").write_bytes(_picture((512, 512)))
    redrawn = _payload(
        await generate_svg(
            ctx=_ctx(tmp_path),
            prompt="redraw this icon",
            image_uri=f"file://{tmp_path / 'icon.png'}",
            image_size="8K",
            dry_run=True,
        )
    )
    assert redrawn["image_size"] == "8K"
    assert redrawn["estimated_cost"]["usd"] == pytest.approx(0.00168)
    assert redrawn["estimated_cost"]["breakdown"]["usd_per_raster_layer"] == (
        pytest.approx(0.0504)
    )
    one_k = _payload(
        await generate_svg(
            ctx=_ctx(tmp_path), prompt="an icon", image_size="1K", dry_run=True
        )
    )
    assert "1K image ($0.0336)" in one_k["warnings"][0]

    empty = _payload(await generate_svg(ctx=_ctx(tmp_path), prompt="  ", dry_run=True))
    assert "non-empty" in empty["error"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_svg_is_returned_as_a_file_beside_its_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_svg

    ctx = _ctx(tmp_path)
    source = tmp_path / "icon.png"
    source.write_bytes(_picture((512, 512)))
    seen: dict[str, Any] = {}
    svg_path = tmp_path / "images" / "poster.svg"
    font_note = "The SVG loads from fonts.googleapis.com when it is opened"

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        svg_path.write_bytes(b"<svg><g><text>PARIS JAZZ</text></g></svg>")
        preview = _rendered(tmp_path, "poster", Image.new("RGB", (900, 1200)), "PNG")
        return {
            "message": "Image generated successfully",
            "model": NB3,
            "image_size": None,
            "image_url": preview["image_url"],
            "images": [preview],
            "svg_url": f"file://{svg_path}",
            "prompt": kwargs["prompt"],
            "warnings": [font_note],
            # As metered for a real poster: one 2K-tier image part, 3,283
            # tokens of markup and 6,886 of reasoning.
            "usage": {
                "prompt_token_count": 41,
                "candidates_token_count": 4963,
                "thoughts_token_count": 6886,
                "candidates_tokens_details": [
                    {"modality": "IMAGE", "token_count": 1680}
                ],
            },
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    result = await generate_svg(
        ctx=ctx,
        prompt="a jazz poster titled 'PARIS JAZZ'",
        image_uri=f"file://{source}",
        aspect_ratio="3:4",
        thinking_level="minimal",
    )

    payload = _payload(result)
    assert "error" not in payload, payload
    assert seen["svg_layering"] is True and seen["model"] == NB3
    assert seen["image_bytes"] == source.read_bytes()
    assert (seen["aspect_ratio"], seen["thinking_level"]) == ("3:4", "minimal")
    assert payload["svg_url"] == f"file://{svg_path}"
    assert payload["image_url"].endswith("poster.png")
    assert payload["warnings"] == [font_note]
    assert len(_previews(result)) == 1
    assert payload["cost"]["usd"] == pytest.approx(0.1267, abs=5e-5)
    # The manifest sits beside the SVG, which is the deliverable.
    assert payload["sidecar_url"] == f"file://{svg_path.with_suffix('.json')}"
    manifest = json.loads(svg_path.with_suffix(".json").read_text())
    assert manifest["task"] == "svg_layering"
    assert manifest["svg_url"] == payload["svg_url"]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_picture_in_place_of_an_svg_is_said_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_svg

    ctx = _ctx(tmp_path)

    async def impl(**kwargs: Any) -> dict[str, Any]:
        preview = _rendered(tmp_path, "flat", Image.new("RGB", (1024, 1024)), "PNG")
        return {
            "message": "Image generated successfully",
            "model": NB3,
            "image_size": None,
            "image_url": preview["image_url"],
            "images": [preview],
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(await generate_svg(ctx=ctx, prompt="a logo"))
    assert "svg_url" not in payload
    assert payload["message"] == "The model returned no SVG"
    assert any("no SVG document" in w and "billed" in w for w in payload["warnings"])
    assert payload["image_url"].endswith("flat.png")


# ============================================================================
# What a third review found
# ============================================================================


def _transparent_base(size: tuple[int, int] = (1024, 1024), alpha: int = 0) -> bytes:
    """An RGBA image with one pixel at ``alpha`` and the rest opaque."""
    image = Image.new("RGBA", size, (10, 20, 30, 255))
    image.putpixel((size[0] // 2, size[1] // 2), (10, 20, 30, alpha))
    return _encode(image)


@pytest.mark.parametrize("alpha", [0, 254])
def test_a_base_with_a_transparent_pixel_is_refused(alpha: int) -> None:
    """ "The base image must be fully opaque. Any transparent pixel gets it
    rejected": one pixel short of opaque is a 400 from the service."""
    with pytest.raises(ValueError, match="fully opaque"):
        check_mask_base(_transparent_base(alpha=alpha))
    with pytest.raises(ValueError, match="fully opaque"):
        check_mask(_transparent_base(alpha=alpha), _mask((1024, 1024)))


def test_an_rgba_base_that_is_opaque_everywhere_is_accepted() -> None:
    assert check_mask_base(_transparent_base(alpha=255))[:2] == (1024, 1024)
    assert check_mask(_transparent_base(alpha=255), _mask((1024, 1024))) == "image/png"


@pytest.mark.parametrize("size", ["4K", "8K"])
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_edit_at_4k_or_8k_is_refused_by_the_quote_and_the_render(
    size: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edit comes back the size of its base image, and the service
    answers image_size 4K or 8K beside a mask with a 400. Both quoted as
    4K and 8K renders before."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "photo.png").write_bytes(_picture((1024, 1024)))
    (tmp_path / "mask.png").write_bytes(_mask((1024, 1024)))
    for dry_run in (True, False):
        error = _payload(
            await generate_image(
                ctx=_ctx(tmp_path),
                prompt="x",
                model=NB3,
                image_uri=f"file://{tmp_path / 'photo.png'}",
                mask_uri=f"file://{tmp_path / 'mask.png'}",
                image_size=size,
                dry_run=dry_run,
            )
        )["error"]
        assert f"cannot be asked for at {size}" in error
        assert "upscale_image" in error


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_the_impl_refuses_a_masked_edit_at_8k_before_the_call(
    tmp_path: Path,
) -> None:
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="cannot be asked for at 8K"):
        await image_mod.generate_image(
            client=client,
            prompt="x",
            images_dir=tmp_path,
            model=NB3,
            image_bytes=_picture((1024, 1024)),
            mask_bytes=_mask((1024, 1024)),
            image_size="8K",
        )
    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize(
    ("size", "tier", "usd"),
    [
        ((640, 480), "1K", 0.0336),
        ((1024, 1024), "1K", 0.0336),
        ((1500, 1500), "2K", 0.0504),
    ],
)
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_edit_is_quoted_at_the_size_of_its_base_image(
    size: tuple[int, int],
    tier: str,
    usd: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1K and 2K are ignored beside a mask: the edit is the base image's
    size and bills at its tier, whatever was asked for."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "photo.png").write_bytes(_picture(size))
    (tmp_path / "mask.png").write_bytes(_mask(size))
    quote = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="x",
            model=NB3,
            image_uri=f"file://{tmp_path / 'photo.png'}",
            mask_uri=f"file://{tmp_path / 'mask.png'}",
            image_size="1K" if tier == "2K" else "2K",
            dry_run=True,
        )
    )
    assert quote["image_size"] == tier
    assert quote["estimated_cost"]["usd"] == pytest.approx(usd)
    assert any(f"quoted at {tier}" in w for w in quote["warnings"])
    assert any(
        "image_size and aspect_ratio do not apply" in w for w in quote["warnings"]
    )


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_edit_with_a_remote_image_is_quoted_at_2k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    _local_only_fetch(monkeypatch)
    (tmp_path / "mask.png").write_bytes(_mask((1024, 1024)))
    quote = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="x",
            model=NB3,
            image_uri="https://example.com/photo.png",
            mask_uri=f"file://{tmp_path / 'mask.png'}",
            dry_run=True,
        )
    )
    assert quote["image_size"] == "2K"
    assert quote["estimated_cost"]["usd"] == pytest.approx(0.0504)
    assert any("most a masked edit can bill" in w for w in quote["warnings"])
    assert not any("do not apply" in w for w in quote["warnings"])


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_edit_render_is_priced_at_the_size_of_its_base_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a modality split, the fallback prices the base's tier."""
    from src.__main__ import generate_image

    (tmp_path / "photo.png").write_bytes(_picture((1500, 1500)))
    (tmp_path / "mask.png").write_bytes(_mask((1500, 1500)))

    async def impl(**kwargs: Any) -> dict[str, Any]:
        out = _rendered(tmp_path, "edit", Image.new("RGB", (1500, 1500)), "JPEG")
        return {"message": "ok", "model": NB3, "prompt": "x", **out, "images": [out]}

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="x",
            model=NB3,
            image_uri=f"file://{tmp_path / 'photo.png'}",
            mask_uri=f"file://{tmp_path / 'mask.png'}",
        )
    )
    assert payload["cost"]["usd"] == pytest.approx(0.0504)


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_masked_quote_counts_the_references_toward_the_inline_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The references travel in the same request as the image and mask."""
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    photo, mask = _picture(), _mask()
    reference = _encode(Image.effect_noise((256, 256), 64).convert("RGB"))
    monkeypatch.setattr(
        image_mod, "_GEMINI_API_INLINE_BYTES", len(photo) + len(mask) + 10
    )
    (tmp_path / "photo.png").write_bytes(photo)
    (tmp_path / "mask.png").write_bytes(mask)
    (tmp_path / "ref.png").write_bytes(reference)
    kwargs: dict[str, Any] = {
        "prompt": "x",
        "model": NB3,
        "image_uri": f"file://{tmp_path / 'photo.png'}",
        "mask_uri": f"file://{tmp_path / 'mask.png'}",
        "dry_run": True,
    }
    assert "error" not in _payload(await generate_image(ctx=_ctx(tmp_path), **kwargs))
    error = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            reference_image_uris=[f"file://{tmp_path / 'ref.png'}"],
            **kwargs,
        )
    )["error"]
    assert "The image, its mask and 1 reference image(s) total" in error


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_the_impl_counts_a_masked_edits_references_toward_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photo, mask = _picture(), _mask()
    reference = _encode(Image.effect_noise((256, 256), 64).convert("RGB"))
    monkeypatch.setattr(
        image_mod, "_GEMINI_API_INLINE_BYTES", len(photo) + len(mask) + 10
    )
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="1 reference image"):
        await image_mod.generate_image(
            client=client,
            prompt="x",
            images_dir=tmp_path,
            model=NB3,
            image_bytes=photo,
            mask_bytes=mask,
            reference_images=[reference],
        )
    client.models.generate_content.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_six_8k_layers_are_refused_before_anything_is_paid_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Six 8K layers are 68,040 output tokens of image alone; a response
    holds 65,536 and is not continued, so the call would bill for a part."""
    from src.__main__ import decompose_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "photo.png").write_bytes(_picture((1600, 1600)))
    for dry_run in (True, False):
        error = _payload(
            await decompose_image(
                ctx=_ctx(tmp_path),
                image_uri=f"file://{tmp_path / 'photo.png'}",
                layer_count=6,
                image_size="8K",
                dry_run=dry_run,
            )
        )["error"]
        assert "68,040 output tokens" in error and "65,536" in error
        assert "At most 5 fit" in error
    five = _payload(
        await decompose_image(
            ctx=_ctx(tmp_path),
            image_uri=f"file://{tmp_path / 'photo.png'}",
            layer_count=5,
            image_size="8K",
            dry_run=True,
        )
    )
    assert five["estimated_cost"]["usd"] == pytest.approx(5 * 0.3402)


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_six_8k_upscales_are_refused_before_anything_is_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import upscale_image

    monkeypatch.setattr("src.__main__.upscale_images_impl", _never_called)
    monkeypatch.setattr("src.__main__.fetch", _never_called)
    for dry_run in (True, False):
        error = _payload(
            await upscale_image(
                ctx=_ctx(tmp_path),
                image_uris=["https://example.com/a.png"] * 6,
                image_size="8K",
                dry_run=dry_run,
            )
        )["error"]
        assert "6 images at 8K are 68,040 output tokens" in error
        assert "split the images across several calls" in error


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_the_upscale_impl_refuses_six_8k_results(tmp_path: Path) -> None:
    client = MagicMock()
    client._api_client.vertexai = False
    with pytest.raises(ValueError, match="65,536"):
        await image_mod.upscale_images(
            client=client,
            images=[_picture((1600, 1600))] * 6,
            images_dir=tmp_path,
            image_size="8K",
        )
    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize("tool", ["decompose_image", "generate_svg"])
@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_empty_source_never_becomes_a_prompt_only_render(
    tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty bytes are falsy, and the impl read them as no image at all:
    generate_svg, and decompose_image with an aspect ratio, sent the prompt
    alone and billed it. The quote and the render refuse it in one voice."""
    import src.__main__ as server

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "empty.png").write_bytes(b"")
    kwargs: dict[str, Any] = {"image_uri": f"file://{tmp_path / 'empty.png'}"}
    if tool == "generate_svg":
        kwargs["prompt"] = "redraw this"
    else:
        kwargs["aspect_ratio"] = "1:1"
    errors = [
        _payload(
            await getattr(server, tool)(ctx=_ctx(tmp_path), dry_run=dry_run, **kwargs)
        )["error"]
        for dry_run in (True, False)
    ]
    assert "is empty (0 bytes)" in errors[0]
    assert errors[0] == errors[1]


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_an_empty_image_to_edit_is_refused_not_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.__main__ import generate_image

    monkeypatch.setattr("src.__main__.generate_image_impl", _never_called)
    (tmp_path / "empty.png").write_bytes(b"")
    error = _payload(
        await generate_image(
            ctx=_ctx(tmp_path),
            prompt="make it blue",
            model=NB3,
            image_uri=f"file://{tmp_path / 'empty.png'}",
        )
    )["error"]
    assert "image_uri" in error and "is empty (0 bytes)" in error

    client = MagicMock()
    with pytest.raises(ValueError, match="empty"):
        await image_mod.generate_image(
            client=client, prompt="x", images_dir=tmp_path, model=NB3, image_bytes=b""
        )
    client.models.generate_content.assert_not_called()


def _portrait_jpeg() -> bytes:
    """Stored 640x480 and tagged to turn: displayed 480x640, a portrait."""
    image = Image.new("RGB", (640, 480), "green")
    image.paste((255, 0, 0), (0, 0, 100, 100))
    exif = image.getexif()
    exif[0x0112] = 6
    return _encode(image, "JPEG", exif=exif.tobytes())


@pytest.mark.asyncio
@pytest.mark.timeout(10.0)
async def test_a_portrait_tagged_to_turn_is_split_as_a_portrait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was matched to 4:3 from its stored size, and sent on its side."""
    from src.__main__ import decompose_image

    seen: dict[str, Any] = {}

    async def impl(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"message": "ok", "model": NB3, "images": _layer_stack(tmp_path)}

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    (tmp_path / "portrait.jpg").write_bytes(_portrait_jpeg())
    await decompose_image(
        ctx=_ctx(tmp_path), image_uri=f"file://{tmp_path / 'portrait.jpg'}"
    )
    assert seen["aspect_ratio"] == "3:4"


def test_an_input_is_turned_upright_before_it_is_sent() -> None:
    """The SDK re-encodes a decoded input as PNG without its EXIF, so the
    turn has to be applied to the pixels first."""
    from google.genai import _transformers

    [decoded] = image_mod._prepare_input_images(_portrait_jpeg(), None, 14)
    try:
        assert decoded.size == (480, 640)
        sent = _transformers.pil_to_blob(decoded)
        with Image.open(BytesIO(sent.data)) as image:
            assert image.size == (480, 640)
            # The red corner was top left as stored; turned, it is top right.
            assert image.convert("RGB").getpixel((470, 10))[0] > 200
    finally:
        decoded.close()


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_a_pure_vector_svg_is_billed_its_text_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preview is free and a pure-vector SVG has no raster layer, so 600
    reported TEXT tokens cost $0.0045; they were billed $0.018 as image."""
    from src.__main__ import generate_svg

    svg_path = tmp_path / "images" / "icon.svg"

    async def impl(**kwargs: Any) -> dict[str, Any]:
        svg_path.write_bytes(b"<svg><path d='M0 0h10v10z'/></svg>")
        preview = _rendered(tmp_path, "icon", Image.new("RGB", (2048, 2048)), "PNG")
        return {
            "message": "ok",
            "model": NB3,
            "image_size": None,
            "image_url": preview["image_url"],
            "images": [preview],
            "svg_url": f"file://{svg_path}",
            "svg_raster_layers": 0,
            "prompt": kwargs["prompt"],
            "usage": {
                "prompt_token_count": 0,
                "candidates_token_count": 600,
                "candidates_tokens_details": [{"modality": "TEXT", "token_count": 600}],
            },
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(await generate_svg(ctx=_ctx(tmp_path), prompt="an icon"))
    assert payload["cost"]["usd"] == pytest.approx(0.0045)
    assert payload["cost"]["is_estimate"] is False
    assert payload["image_size"] == "2K"

    # With only the total reported, the preview is still not an image.
    async def total_only(**kwargs: Any) -> dict[str, Any]:
        result = await impl(**kwargs)
        result["usage"] = {"prompt_token_count": 0, "candidates_token_count": 600}
        return result

    monkeypatch.setattr("src.__main__.generate_image_impl", total_only)
    payload = _payload(await generate_svg(ctx=_ctx(tmp_path), prompt="an icon"))
    assert payload["cost"]["usd"] == pytest.approx(0.0045)


@pytest.mark.asyncio
@pytest.mark.timeout(5.0)
async def test_without_a_split_an_svg_is_priced_on_its_raster_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With only a total reported, the embedded rasters, at most 2K each,
    are the image part of it; the free preview is not one of them."""
    from src.__main__ import generate_svg

    svg_path = tmp_path / "images" / "poster.svg"

    async def impl(**kwargs: Any) -> dict[str, Any]:
        svg_path.write_bytes(b"<svg/>")
        preview = _rendered(tmp_path, "poster", Image.new("RGB", (900, 1200)), "PNG")
        return {
            "message": "ok",
            "model": NB3,
            "image_size": "8K",
            "image_url": preview["image_url"],
            "images": [preview],
            "svg_url": f"file://{svg_path}",
            "svg_raster_layers": 1,
            "prompt": kwargs["prompt"],
            "usage": {"prompt_token_count": 0, "candidates_token_count": 2680},
        }

    monkeypatch.setattr("src.__main__.generate_image_impl", impl)
    payload = _payload(
        await generate_svg(ctx=_ctx(tmp_path), prompt="a poster", image_size="8K")
    )
    # One 2K layer (1,680 tokens at $30/M) and 1,000 tokens of text at $7.50/M.
    assert payload["cost"]["usd"] == pytest.approx(0.0504 + 0.0075)


def test_the_rasters_an_svg_embeds_are_counted() -> None:
    svg = (
        b'<svg><g><image href="data:image/png;base64,AAAA"/></g>'
        b"<g><image x='0' xlink:href='data:image/jpeg;base64,BBBB'/></g>"
        b'<image href="https://example.com/a.png"/><path d="M0 0"/></svg>'
    )
    assert image_mod.svg_raster_layers(svg) == 2
    assert image_mod.svg_raster_layers(b"<svg><path d='M0 0'/></svg>") == 0
    assert [image_mod.svg_layer_size(s) for s in (None, "1K", "2K", "4K", "8K")] == [
        "2K",
        "1K",
        "2K",
        "2K",
        "2K",
    ]
