"""Runtime configuration rules shared by startup and offline diagnostics."""

import os
from pathlib import Path

OMNI_BACKENDS = ("auto", "vertex", "gemini_api")


def parse_gcs_bucket(uri: str) -> str | None:
    """Return the bucket name from a gs:// URI, or None if invalid."""
    if not uri.startswith("gs://"):
        return None
    return uri[5:].split("/", 1)[0] or None


def is_running_in_container() -> bool:
    """Check if running inside a container."""
    if os.environ.get("RUNNING_IN_CONTAINER", "").lower() == "true":
        return True
    return Path("/.dockerenv").exists()


def data_folder_from_env() -> Path:
    """DATA_FOLDER as the server uses it. A container must set it explicitly."""
    if is_running_in_container() and not os.environ.get("DATA_FOLDER"):
        raise ValueError(
            "DATA_FOLDER must be set when running in a container. "
            "Set it to the host path and mount with matching paths, e.g.: "
            "-e DATA_FOLDER=/Users/you/data -v /Users/you/data:/Users/you/data"
        )
    return Path(os.environ.get("DATA_FOLDER", "data"))


def parse_omni_backend_env(
    *, primary_is_vertex: bool, gemini_api_available: bool
) -> str:
    """Reject a backend that the configured credentials cannot serve."""
    raw = os.environ.get("OMNI_BACKEND", "auto").strip().lower() or "auto"
    if raw not in OMNI_BACKENDS:
        raise ValueError(
            f"OMNI_BACKEND={raw!r} is not one of {', '.join(OMNI_BACKENDS)}."
        )
    if raw == "vertex" and not primary_is_vertex:
        raise ValueError(
            "OMNI_BACKEND=vertex, but this server's primary client is not "
            "Vertex AI (GOOGLE_GENAI_USE_VERTEXAI is not true)."
        )
    if raw == "gemini_api" and primary_is_vertex and not gemini_api_available:
        raise ValueError(
            "OMNI_BACKEND=gemini_api, but this Vertex server has no "
            "GEMINI_API_KEY to reach the Gemini Developer API with."
        )
    return raw
