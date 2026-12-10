"""What actually goes on the wire.

Every other test asserts against a fake client object, which proves what the
code *intended* to send. These drive the real google-genai SDK against a local
HTTP stub and assert on the request it actually produced — the URL path (which
carries the model ID) and the serialized config.

This is the layer where the deprecation work lives or dies: a reroute that
updates an internal variable but still calls the dead endpoint would pass every
fake-client test and 404 in production.
"""

import asyncio
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from google import genai
from google.genai.types import HttpOptions
from PIL import Image

from src.credentials import gemini_api_client_kwargs
from src.image import generate_image, upscale_images


def _png(color: str = "#1f6feb", size: tuple[int, int] = (64, 36)) -> bytes:
    buffer = BytesIO()
    image = Image.new("RGB", size, color)
    image.save(buffer, "PNG")
    image.close()
    return buffer.getvalue()


class _Capture:
    """Requests the stub received, newest last, and what it answers with."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        # (mime type, bytes) of each part the next response carries. None
        # answers with the one PNG every test here was written against.
        self.parts: list[tuple[str, bytes]] | None = None


def _make_handler(capture: _Capture) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Silence the default stderr access log."""

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) or b"{}"
            capture.requests.append({"path": self.path, "body": json.loads(raw_body)})
            parts = capture.parts or [("image/png", _png())]
            payload = json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": mime,
                                            "data": base64.b64encode(data).decode(),
                                        }
                                    }
                                    for mime, data in parts
                                ],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 17,
                        "candidatesTokenCount": 1120,
                        "totalTokenCount": 1137,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            _ = self.wfile.write(payload)

    return Handler


@pytest.fixture
def stub() -> Any:
    """A local stand-in for the Gemini endpoint, plus a client pointed at it."""
    capture = _Capture()
    server = HTTPServer(("127.0.0.1", 0), _make_handler(capture))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    client = genai.Client(
        api_key="stub-key-not-real", http_options=HttpOptions(base_url=base_url)
    )
    try:
        yield client, capture
    finally:
        server.shutdown()
        server.server_close()


def _sent(capture: _Capture) -> tuple[str, dict[str, Any]]:
    """The model ID and imageConfig from the most recent request."""
    request = capture.requests[-1]
    model = request["path"].split("/models/")[1].split(":")[0]
    image_config = (
        request["body"].get("generationConfig", {}).get("imageConfig", {}) or {}
    )
    return model, image_config


async def _call(client: Any, images_dir: Path, **kwargs: Any) -> dict[str, Any]:
    return await generate_image(
        client=client, prompt="a test frame", images_dir=images_dir, **kwargs
    )


@pytest.mark.parametrize(
    ("requested", "expected_on_wire"),
    [
        pytest.param(
            "imagen-4.0-generate-001", "gemini-nano-banana-3", id="imagen_retired"
        ),
        pytest.param(
            "imagen-3.0-fast-generate-001",
            "gemini-nano-banana-3",
            id="imagen_fast_retired",
        ),
        pytest.param(
            "imagen-4.0-ultra-generate-001",
            "gemini-nano-banana-3",
            id="imagen_ultra_retired",
        ),
        pytest.param(
            "gemini-3.1-flash-image-preview",
            "gemini-nano-banana-3",
            id="flash_preview_retired",
        ),
        pytest.param(
            "gemini-3-pro-image-preview", "gemini-3-pro-image", id="pro_preview_retired"
        ),
        pytest.param(
            "gemini-2.5-flash-image",
            "gemini-3.1-flash-lite-image",
            id="nano_banana_sunset",
        ),
        pytest.param(
            "gemini-nano-banana-3", "gemini-nano-banana-3", id="default_unchanged"
        ),
        pytest.param(
            "gemini-nano-banana-2.1", "gemini-nano-banana-2.1", id="live_unchanged"
        ),
        # Deprecated with no shutdown date: it still runs as itself.
        pytest.param(
            "gemini-3.1-flash-image",
            "gemini-3.1-flash-image",
            id="deprecated_but_served",
        ),
    ],
)
@pytest.mark.timeout(15.0)
def test_superseded_ids_never_reach_the_network(
    requested: str, expected_on_wire: str, stub: Any, tmp_path: Path
) -> None:
    """The URL the SDK builds must name the replacement, not the dead alias.

    A reroute that only rewrote an internal variable would still 404 here.
    """
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(_call(client, images_dir, model=requested))

    model_on_wire, _ = _sent(capture)
    assert model_on_wire == expected_on_wire
    assert not model_on_wire.startswith("imagen")
    assert not model_on_wire.endswith("-preview")


@pytest.mark.parametrize("size", ["2K", "4K"])
@pytest.mark.timeout(15.0)
def test_flash_lite_never_receives_an_unsupported_size(
    size: str, stub: Any, tmp_path: Path
) -> None:
    """gemini-3.1-flash-lite-image is 1K-only, so imageSize must be absent from
    the serialized config rather than sent and rejected."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = asyncio.run(
        _call(client, images_dir, model="gemini-3.1-flash-lite-image", image_size=size)
    )

    model_on_wire, image_config = _sent(capture)
    assert model_on_wire == "gemini-3.1-flash-lite-image"
    assert "imageSize" not in image_config
    assert any(f"image_size={size}" in w for w in result["warnings"])


@pytest.mark.parametrize(
    ("model", "size"),
    [("gemini-3.1-flash-image", "4K"), ("gemini-3-pro-image", "2K")],
)
@pytest.mark.timeout(15.0)
def test_supported_sizes_do_reach_the_api(
    model: str, size: str, stub: Any, tmp_path: Path
) -> None:
    """The guard must not over-reach: a size the model supports still ships."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(_call(client, images_dir, model=model, image_size=size))

    model_on_wire, image_config = _sent(capture)
    assert model_on_wire == model
    assert image_config.get("imageSize") == size


@pytest.mark.timeout(15.0)
def test_aspect_ratio_reaches_the_api_as_image_config(
    stub: Any, tmp_path: Path
) -> None:
    """aspect_ratio belongs on ImageConfig — it moved there when the Imagen
    GenerateImagesConfig path was removed, so pin the serialized name."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(
        _call(
            client,
            images_dir,
            model="gemini-3.1-flash-image",
            aspect_ratio="16:9",
            image_size="2K",
        )
    )

    _, image_config = _sent(capture)
    assert image_config == {"aspectRatio": "16:9", "imageSize": "2K"}


@pytest.mark.timeout(15.0)
def test_usage_metadata_is_parsed_from_a_real_response(
    stub: Any, tmp_path: Path
) -> None:
    """Cost reporting depends on usage surviving SDK deserialization."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = asyncio.run(
        _call(client, images_dir, model="gemini-3.1-flash-image", image_size="1K")
    )

    assert result["usage"] == {
        "prompt_token_count": 17,
        "candidates_token_count": 1120,
        "total_token_count": 1137,
    }
    assert Path(result["image_url"][7:]).exists()


@pytest.mark.timeout(15.0)
def test_only_generate_content_is_ever_called(stub: Any, tmp_path: Path) -> None:
    """generate_images (the Imagen endpoint) is discontinued. Even a request
    that names an Imagen model must go out as generateContent."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(_call(client, images_dir, model="imagen-4.0-ultra-generate-001"))

    assert capture.requests[-1]["path"].endswith(":generateContent")
    assert ":predict" not in capture.requests[-1]["path"]


# ============================================================================
# Nano Banana 3
# ============================================================================


def _generation_config(capture: _Capture) -> dict[str, Any]:
    return capture.requests[-1]["body"].get("generationConfig", {})


def _user_parts(capture: _Capture) -> list[dict[str, Any]]:
    """The parts of the turn the request sent."""
    return capture.requests[-1]["body"]["contents"][-1]["parts"]


def _field(obj: dict[str, Any], camel: str) -> Any:
    """Read a field under either spelling the service accepts.

    The SDK writes the objects it has a converter for in lowerCamelCase
    (imageConfig.imageSize) and passes the rest through under their proto
    names (thinkingConfig.thinking_level, inlineData.mime_type). Proto JSON
    takes both, and which one a given SDK release emits is its business; what
    is asserted here is the field and its value.
    """
    snake = "".join(f"_{c.lower()}" if c.isupper() else c for c in camel)
    return obj.get(camel, obj.get(snake))


def _inline(part: dict[str, Any]) -> tuple[str, bytes]:
    """The MIME type and decoded bytes of an inline part.

    The SDK encodes bytes in the URL-safe base64 alphabet on one path and the
    standard one on another; ``urlsafe_b64decode`` reads both.
    """
    blob = part["inlineData"]
    data = blob["data"]
    return _field(blob, "mimeType"), base64.urlsafe_b64decode(
        data + "=" * (-len(data) % 4)
    )


@pytest.mark.timeout(15.0)
def test_the_servers_gemini_api_client_calls_v1beta(tmp_path: Path) -> None:
    """google-genai 3.x sends a Developer API client to /v1 unless told
    otherwise, and /v1 does not take the Nano Banana 3 request fields. The
    server's own client names v1beta; this asserts it on the URL."""
    capture = _Capture()
    server = HTTPServer(("127.0.0.1", 0), _make_handler(capture))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    try:
        client = genai.Client(
            **gemini_api_client_kwargs(
                "stub-key-not-real", http_options=HttpOptions(base_url=base_url)
            )
        )
        asyncio.run(_call(client, images_dir))
    finally:
        server.shutdown()
        server.server_close()

    path = capture.requests[-1]["path"]
    assert path.startswith("/v1beta/models/gemini-nano-banana-3:generateContent")


@pytest.mark.timeout(15.0)
def test_the_default_model_is_nano_banana_3(stub: Any, tmp_path: Path) -> None:
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = asyncio.run(_call(client, images_dir))

    model_on_wire, _ = _sent(capture)
    assert model_on_wire == "gemini-nano-banana-3"
    assert result["model"] == "gemini-nano-banana-3"
    assert "warnings" not in result


@pytest.mark.timeout(15.0)
def test_nano_banana_3_options_reach_the_api_under_their_wire_names(
    stub: Any, tmp_path: Path
) -> None:
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(
        _call(
            client,
            images_dir,
            model="gemini-nano-banana-3",
            image_size="8K",
            background="transparent",
            thinking_level="high",
        )
    )

    _, image_config = _sent(capture)
    assert image_config == {"imageSize": "8K", "background": "TRANSPARENT"}
    thinking = _generation_config(capture)["thinkingConfig"]
    assert _field(thinking, "thinkingLevel") == "HIGH"


@pytest.mark.timeout(15.0)
def test_an_unset_option_sends_nothing(stub: Any, tmp_path: Path) -> None:
    """With no option given the request is the one a plain render always
    made: no imageConfig, no thinkingConfig. "auto" is the service's own
    default background, so it is not sent either."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    asyncio.run(_call(client, images_dir, background="auto"))

    config = _generation_config(capture)
    assert "imageConfig" not in config
    assert "thinkingConfig" not in config
    assert config["responseModalities"] == ["TEXT", "IMAGE"]


@pytest.mark.parametrize(
    "model", ["gemini-3-pro-image", "gemini-nano-banana-2.1", "gemini-3.1-flash-image"]
)
@pytest.mark.timeout(15.0)
def test_a_transparent_background_is_refused_before_the_network_on_other_models(
    model: str, stub: Any, tmp_path: Path
) -> None:
    """Only gemini-nano-banana-3 renders alpha. Sent to another model the
    field would be rejected or ignored, and an ignored one is a billed opaque
    image."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    with pytest.raises(ValueError, match="gemini-nano-banana-3"):
        asyncio.run(_call(client, images_dir, model=model, background="transparent"))

    assert capture.requests == []


@pytest.mark.timeout(15.0)
def test_an_opaque_background_is_not_sent_where_it_is_all_a_model_renders(
    stub: Any, tmp_path: Path
) -> None:
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = asyncio.run(
        _call(client, images_dir, model="gemini-3-pro-image", background="opaque")
    )

    _, image_config = _sent(capture)
    assert "background" not in image_config
    assert "warnings" not in result


@pytest.mark.parametrize(
    ("model", "level", "sent"),
    [
        ("gemini-nano-banana-3", "medium", "MEDIUM"),
        ("gemini-nano-banana-2.1", "minimal", "MINIMAL"),
        ("gemini-3.1-flash-lite-image", "high", "HIGH"),
        # The 3.1 Flash models take minimal and high only.
        ("gemini-3.1-flash-lite-image", "medium", None),
        # Pro thinks at a level of its own.
        ("gemini-3-pro-image", "high", None),
    ],
)
@pytest.mark.timeout(15.0)
def test_a_thinking_level_is_sent_only_where_the_model_takes_it(
    model: str, level: str, sent: str | None, stub: Any, tmp_path: Path
) -> None:
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = asyncio.run(_call(client, images_dir, model=model, thinking_level=level))

    thinking = _generation_config(capture).get("thinkingConfig")
    if sent is None:
        assert thinking is None
        assert any(f"{level} was not sent" in w for w in result["warnings"])
    else:
        assert _field(thinking, "thinkingLevel") == sent
        assert "warnings" not in result


@pytest.mark.timeout(15.0)
def test_a_masked_edit_sends_the_image_and_the_mask_byte_for_byte(
    stub: Any, tmp_path: Path
) -> None:
    """The mask must match the image pixel for pixel, so neither may pass
    through the decode, 4 MP cap and re-encode a reference image gets. At
    2048x2048 the image is over that cap (and at the most a masked edit
    takes): the old path would have shrunk it."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    base = _png("#335577", (2048, 2048))
    mask_image = Image.new("L", (2048, 2048), 0)
    mask_image.paste(255, (800, 600, 1600, 1400))
    buffer = BytesIO()
    mask_image.save(buffer, "PNG")
    mask = buffer.getvalue()

    asyncio.run(_call(client, images_dir, image_bytes=base, mask_bytes=mask))

    first, second, third = _user_parts(capture)
    assert _inline(first) == ("image/png", base)
    assert _field(first["imageMetadata"], "referenceType") == "BASE_IMAGE"
    assert _inline(second) == ("image/png", mask)
    assert _field(second["imageMetadata"], "referenceType") == "MASK"
    assert third == {"text": "a test frame"}


@pytest.mark.timeout(15.0)
def test_an_upscale_sends_the_images_alone(stub: Any, tmp_path: Path) -> None:
    """No text and no aspect ratio (the service answers either with a 400),
    the task under its wire name, and the pixels as supplied: a 3000x2000
    JPEG is 6 MP, which generate_image's input path would have cut to 4."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    buffer = BytesIO()
    Image.new("RGB", (3000, 2000), "#884422").save(buffer, "JPEG")
    photo = buffer.getvalue()
    icon = _png("#112233", (512, 512))
    capture.parts = [("image/jpeg", photo), ("image/png", icon)]

    result = asyncio.run(upscale_images(client, [photo, icon], images_dir, "4K"))

    model_on_wire, image_config = _sent(capture)
    assert model_on_wire == "gemini-nano-banana-3"
    assert image_config == {"task": "UPSCALE", "imageSize": "4K"}
    config = _generation_config(capture)
    assert config["responseModalities"] == ["IMAGE"]
    assert "thinkingConfig" not in config
    parts = _user_parts(capture)
    assert [_inline(part) for part in parts] == [
        ("image/jpeg", photo),
        ("image/png", icon),
    ]
    assert all(set(part) == {"inlineData"} for part in parts), "images alone"
    # One result per input, in input order, each under its own name.
    first, second = result["images"]
    assert (first["mime_type"], first["width"], first["height"]) == (
        "image/jpeg",
        3000,
        2000,
    )
    assert (second["mime_type"], second["width"]) == ("image/png", 512)
    assert Path(first["image_url"][7:]).name.endswith("_0.jpg")
    assert Path(second["image_url"][7:]).name.endswith("_1.png")
    assert result["image_size"] == "4K"
    assert "prompt" not in result


@pytest.mark.timeout(15.0)
def test_layered_svg_is_asked_for_as_a_task_and_saved_as_a_file(
    stub: Any, tmp_path: Path
) -> None:
    """The response carries the SVG as inline image/svg+xml beside a PNG
    preview. The SVG is a document, not pixels: it is written as it arrived
    and never handed to the image decoder."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    svg = (
        b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg">'
        b"<style>@import url('https://fonts.googleapis.com/css2?family=Outfit');"
        b'</style><g id="title"><text>PARIS JAZZ</text></g></svg>'
    )
    capture.parts = [("image/svg+xml", svg), ("image/png", _png())]

    result = asyncio.run(
        _call(client, images_dir, aspect_ratio="3:4", svg_layering=True)
    )

    _, image_config = _sent(capture)
    assert image_config == {"aspectRatio": "3:4", "task": "SVG_LAYERING"}
    svg_path = Path(result["svg_url"][7:])
    assert svg_path.suffix == ".svg" and svg_path.read_bytes() == svg
    [preview] = result["images"]
    assert preview["mime_type"] == "image/png"
    assert result["image_url"] == preview["image_url"]
    # The xmlns URL names a vocabulary and is not fetched; the font import is.
    [warning] = result["warnings"]
    assert "fonts.googleapis.com" in warning and "w3.org" not in warning


@pytest.mark.timeout(15.0)
def test_every_image_in_a_response_is_saved_in_order(stub: Any, tmp_path: Path) -> None:
    """A layer decomposition answers with the background and then each
    foreground layer, and every one is billed. Only the last used to be
    kept."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    buffer = BytesIO()
    Image.new("RGB", (64, 36), "#aa8844").save(buffer, "JPEG")
    background = buffer.getvalue()
    buffer = BytesIO()
    Image.new("RGBA", (64, 36), (255, 0, 0, 0)).save(buffer, "PNG")
    foreground = buffer.getvalue()
    capture.parts = [
        ("image/jpeg", background),
        ("image/png", foreground),
        ("image/png", foreground),
    ]

    result = asyncio.run(_call(client, images_dir, image_bytes=_png()))

    layers = result["images"]
    assert [layer["mime_type"] for layer in layers] == [
        "image/jpeg",
        "image/png",
        "image/png",
    ]
    assert [layer["has_alpha"] for layer in layers] == [False, True, True]
    names = [Path(layer["image_url"][7:]).name for layer in layers]
    stem = names[0].rsplit("_", 1)[0]
    assert names == [f"{stem}_0.jpg", f"{stem}_1.png", f"{stem}_2.png"]
    assert Path(layers[0]["image_url"][7:]).read_bytes() == background
    # A caller that reads one image is handed the last, as before.
    assert result["image_url"] == layers[-1]["image_url"]


@pytest.mark.timeout(15.0)
def test_every_image_request_carries_a_transport_deadline(
    stub: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no HttpOptions.timeout the SDK waits on a stalled connection for
    ever, holding its worker thread. The deadline travels to the service as
    X-Server-Timeout, in seconds."""
    client, capture = stub
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    seen: list[Any] = []
    real = client.models.generate_content

    def spy(**kwargs: Any) -> Any:
        seen.append(kwargs["config"].http_options.timeout)
        return real(**kwargs)

    monkeypatch.setattr(client.models, "generate_content", spy)
    asyncio.run(_call(client, images_dir))
    asyncio.run(upscale_images(client, [_png(size=(64, 64))], images_dir, "2K"))

    assert seen == [600_000, 600_000]
