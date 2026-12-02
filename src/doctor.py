"""Local diagnostics; live authentication is explicit and never renders media."""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any

from .client_config import checked_media_folder
from .runtime_config import data_folder_from_env, parse_omni_backend_env


def _project_status(
    env_project: str | None, key_project: Any, inline: bool
) -> tuple[str, str]:
    """Status and detail for the Vertex project, as the server resolves it."""
    if env_project:
        return "ok", "Project configured."
    if isinstance(key_project, str) and key_project.strip():
        return "ok", "Project configured from the credential's project_id."
    if key_project is not None:
        return (
            "error",
            "The credential's project_id is not a usable string. Set GOOGLE_CLOUD_PROJECT.",
        )
    if inline:
        return (
            "error",
            "Set GOOGLE_CLOUD_PROJECT; inline credentials have no project_id.",
        )
    return (
        "unchecked",
        "Project may be discovered through ADC. Set GOOGLE_CLOUD_PROJECT explicitly or use --live to check discovery.",
    )


def diagnose(*, live: bool = False) -> list[dict[str, str]]:
    report: list[dict[str, str]] = []

    def add(check: str, status: str, detail: str) -> None:
        report.append({"check": check, "status": status, "detail": detail})

    add(
        "python",
        "ok" if sys.version_info >= (3, 13) else "error",
        sys.version.split()[0],
    )
    uvx = shutil.which("uvx")
    add(
        "uvx",
        "ok" if uvx else "unchecked",
        uvx
        or "uvx is optional for pip and Docker runtimes. Install uv only if your client configuration launches uvx.",
    )
    # Match the server's actual default; setup normally supplies an absolute path.
    try:
        folder = data_folder_from_env()
        explicit = bool(os.environ.get("DATA_FOLDER"))
        if os.environ.get("DATA_FOLDER", "").startswith("~"):
            raise ValueError(
                "Use an absolute DATA_FOLDER path; the server does not expand ~. Run setup to resolve it."
            )
        # Check the path as configured before resolving it. Resolving a
        # dangling link would make it look like a directory we could create.
        folder = checked_media_folder(folder)
        if folder.is_dir():
            add("output", "ok", str(folder))
        elif not explicit:
            add(
                "output",
                "unchecked",
                f"DATA_FOLDER is unset; the server would create {folder}. Set an explicit output folder. No directory was created.",
            )
        else:
            add(
                "output",
                "unchecked",
                f"{folder} does not exist yet; the server creates it on first start. Check it is the folder you meant. No directory was created.",
            )
    except OSError:
        add("output", "error", "DATA_FOLDER is not writable.")
    except ValueError as exc:
        add("output", "error", str(exc))
    vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    add("backend", "ok", "Vertex AI" if vertex else "Gemini API")
    try:
        omni = parse_omni_backend_env(
            primary_is_vertex=vertex,
            gemini_api_available=bool(os.environ.get("GEMINI_API_KEY")),
        )
        add("omni_backend", "ok", omni)
    except ValueError as exc:
        add("omni_backend", "error", str(exc))
    if vertex:
        from .credentials import (
            CredentialConfigurationError,
            load_credential_file,
            parse_service_account_json,
            service_account_credentials_from_info,
        )

        inline = None
        key_project: Any = None
        try:
            inline = parse_service_account_json()
            if inline is not None:
                key_project = inline.get("project_id")
                service_account_credentials_from_info(inline)
                add(
                    "credentials",
                    "ok",
                    "Inline service-account fields and signing key are valid locally; use --live to authenticate.",
                )
            elif path := os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
                kind, key_project = load_credential_file(path)
                local = kind in {"service_account", "authorized_user"}
                add(
                    "credentials",
                    "ok" if local else "unchecked",
                    "Credential file loads as the server will load it; use --live to authenticate."
                    if local
                    else "Federated or delegated credential file selected; its credential flow needs Google, so use --live to validate it.",
                )
            else:
                add(
                    "credentials",
                    "unchecked",
                    "ADC discovery; use --live to authenticate. For local ADC: gcloud auth application-default login.",
                )
        except CredentialConfigurationError as exc:
            add("credentials", "error", str(exc))
        except (ValueError, OSError, TypeError, KeyError):
            add(
                "credentials",
                "error",
                "The selected inline JSON or credential file is invalid or unreadable. Fix that source; the server will not fall back to a different identity.",
            )
        add(
            "project",
            *_project_status(
                os.environ.get("GOOGLE_CLOUD_PROJECT"), key_project, inline is not None
            ),
        )
    else:
        add(
            "credentials",
            "ok" if os.environ.get("GEMINI_API_KEY") else "error",
            "API key configured (not printed)."
            if os.environ.get("GEMINI_API_KEY")
            else "Set GEMINI_API_KEY or run setup.",
        )
    if live:
        from .setup_wizard import _validate_client

        ok, error = _validate_client(dict(os.environ))
        add(
            "authentication",
            "ok" if ok else "error",
            "Model listing succeeded; generation permissions and quota remain untested."
            if ok
            else error or "Authentication check failed.",
        )
    else:
        add(
            "authentication",
            "unchecked",
            "Offline checks only. Run doctor --live for a model-list check.",
        )
    return report
