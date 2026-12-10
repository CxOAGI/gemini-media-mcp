"""Vertex AI credentials, built once from inline service-account JSON.

Shared by ``__main__`` and ``image`` because both build Vertex clients and
``image`` cannot import ``__main__`` (under ``python -m src`` that would load
the server module a second time).

Why an object and not a file. The previous design wrote the JSON to
``/tmp/gcp_sa_*.json``, pointed the process-wide GOOGLE_APPLICATION_CREDENTIALS
at it, and deleted the file on lifespan teardown -- and on the sse and
streamable-http transports the MCP SDK enters the lifespan once PER SESSION.
Every connecting client wrote its own file and repointed the shared variable;
every disconnecting client deleted the file every other live session's
lazily-loaded credentials pointed at. A credentials object handed to each
client has no file to delete and mutates no environment.

Two consequences of the first cut of that redesign are handled here too:

* every Vertex client must receive the object. ``image.py``'s Gemini-3 client
  was missed, so on an inline-JSON deployment it fell into Application
  Default Credentials, found nothing, and every default-model image render
  failed;
* nothing may ever reach ``google.auth.default()`` while a path variable holds
  key text. google-auth's error for that is ``File {<the whole JSON, private
  key included>} was not found``, and the tool returned it to the caller. The
  accepted "JSON pasted into GOOGLE_APPLICATION_CREDENTIALS" spelling is moved
  into GOOGLE_SERVICE_ACCOUNT_JSON once, at startup, and the SDK is given a
  project explicitly, since google-genai 2.20.0 calls ``google.auth.default()``
  whenever ``project`` is None regardless of the credentials it was handed.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from google.oauth2 import service_account

_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)

GOOGLE_ENV_DEFAULTS = {
    "GEMINI_API_KEY": "",
    "GOOGLE_API_KEY": "",
    "GOOGLE_SERVICE_ACCOUNT_JSON": "",
    "GOOGLE_APPLICATION_CREDENTIALS": "",
    "GOOGLE_CLOUD_PROJECT": "",
    "GOOGLE_CLOUD_LOCATION": "",
    "GOOGLE_GENAI_USE_VERTEXAI": "false",
    "GOOGLE_GENAI_USE_ENTERPRISE": "false",
}


def isolated_google_env(env: dict[str, str]) -> dict[str, str]:
    """Use only the selected credentials and align both SDK backend switches."""
    result = GOOGLE_ENV_DEFAULTS | env
    result["GOOGLE_GENAI_USE_ENTERPRISE"] = result["GOOGLE_GENAI_USE_VERTEXAI"]
    return result


_creds: Any | None = None
_project: str | None = None
_lock = threading.Lock()


class CredentialConfigurationError(ValueError):
    """Operator-facing configuration error whose message contains no secrets."""


def inline_service_account_json() -> tuple[str, str] | None:
    """The inline service-account JSON the operator set, and which variable.

    Two spellings are accepted: GOOGLE_SERVICE_ACCOUNT_JSON, or the JSON pasted
    into GOOGLE_APPLICATION_CREDENTIALS in place of a path (it starts with
    "{"). A path in GOOGLE_APPLICATION_CREDENTIALS is not inline JSON and is
    left to Application Default Credentials.
    """
    sa_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if sa_json:
        return sa_json, "GOOGLE_SERVICE_ACCOUNT_JSON"
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if gac.strip().startswith("{"):
        return gac, "GOOGLE_APPLICATION_CREDENTIALS"
    return None


def normalize_environment() -> None:
    """Move key text out of the path variable, once.

    GOOGLE_APPLICATION_CREDENTIALS is read by google-auth as a FILE PATH. When
    it holds JSON instead, any code that reaches Application Default
    Credentials raises an error whose message is the variable's entire value
    -- the private key included -- and that message was being returned to the
    MCP caller. The JSON is kept, under the variable that means "inline", and
    the path variable is cleared. Idempotent; a real path is left alone.
    """
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if not gac.strip().startswith("{"):
        return
    if not os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON"):
        os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"] = gac
    del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]


def parse_service_account_json() -> dict[str, Any] | None:
    """Parse the inline service-account JSON, failing loudly if it is broken.

    A configured service-account JSON that does not parse must fail. Falling
    through to ``genai.Client(vertexai=True)`` discovered whatever ambient ADC
    happened to exist -- so a typo'd credential silently ran the server as a
    DIFFERENT identity than configured, with one log line as the only signal.
    """
    inline = inline_service_account_json()
    if inline is None:
        return None
    sa_json, source = inline
    try:
        data = json.loads(sa_json)
    except json.JSONDecodeError as e:
        raise CredentialConfigurationError(
            f"{source} is set but is not valid JSON: {e}. "
            "Refusing to fall back to ambient application-default "
            "credentials — that would run the server as a different "
            "identity than configured. Fix the JSON or unset the variable."
        ) from e
    if not isinstance(data, dict):
        raise CredentialConfigurationError(
            f"{source} must be a JSON object, got {type(data).__name__}."
        )
    return data


def service_account_credentials_from_info(
    info: dict[str, Any], *, source: str = "GOOGLE_SERVICE_ACCOUNT_JSON"
) -> Any:
    """Check a key's fields and PEM locally, without authenticating or caching."""
    required = ("client_email", "token_uri", "private_key")
    missing = [key for key in required if not info.get(key)]
    invalid = [
        key for key in required if key not in missing and not isinstance(info[key], str)
    ]
    advice = f"Fix {source}, or choose a valid credential file / Application Default Credentials."
    if missing or invalid:
        reason = (
            f"Missing required fields: {', '.join(missing)}."
            if missing
            else f"Fields must be strings: {', '.join(invalid)}."
        )
        raise CredentialConfigurationError(
            f"The JSON is not a usable service-account key. {reason} {advice}"
        )
    if info.get("project_id") is not None and not isinstance(info["project_id"], str):
        raise CredentialConfigurationError(
            f"The service-account project_id must be a string. {advice}"
        )
    try:
        return service_account.Credentials.from_service_account_info(
            info, scopes=list(_SCOPES)
        )
    except (ValueError, KeyError, TypeError) as e:
        raise CredentialConfigurationError(
            f"The JSON is not a usable service-account key. Verify private_key contains a valid PEM signing key. {advice}"
        ) from e


def load_credential_file(
    path: str, *, source: str = "GOOGLE_APPLICATION_CREDENTIALS"
) -> tuple[Any, Any]:
    """Load a credential file offline, through the loader the server's ADC uses.

    Returns the file's ``type`` and the project resolved by google-auth.
    google-auth builds these credentials without network
    access and refreshes them on first use, so this never authenticates. The
    exception is ``external_account``: google-auth looks up a federated
    identity's project while loading, which exchanges a token with Google, so
    that type is returned unloaded for the live check. google-auth's
    exceptions are not echoed: some quote file content.
    """
    import warnings

    import google.auth

    advice = f"Fix {source}, or choose another credential file or Application Default Credentials."
    try:
        with open(path, encoding="utf-8") as handle:
            info = json.load(handle)
    except OSError:
        raise CredentialConfigurationError(
            f"The credential file could not be read: {path}. {advice}"
        ) from None
    except ValueError:
        raise CredentialConfigurationError(
            f"The credential file is not valid UTF-8 JSON: {path}. {advice}"
        ) from None
    if not isinstance(info, dict):
        raise CredentialConfigurationError(
            f"The credential file must contain a JSON object: {path}. {advice}"
        )
    if info.get("type") == "external_account":
        return info["type"], None
    if info.get("type") == "authorized_user":
        # google-auth loads these with any field values; an empty or non-string
        # refresh field only fails later, when the server first refreshes.
        required = ("client_id", "client_secret", "refresh_token")
        invalid = [
            key
            for key in required
            if not isinstance(info.get(key), str) or not info[key].strip()
        ]
        if invalid:
            raise CredentialConfigurationError(
                "Authorized-user credential fields must be nonempty strings: "
                f"{', '.join(invalid)}. {advice} For local ADC, run gcloud auth application-default login."
            )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, project = google.auth.load_credentials_from_dict(
                info, scopes=list(_SCOPES)
            )
    except Exception as e:  # google-auth raises several unrelated types here.
        raise CredentialConfigurationError(
            f"google-auth could not load the credential file ({type(e).__name__}): {path}. {advice}"
        ) from e
    return info["type"], project


def _load_service_account_credentials() -> tuple[Any, str | None] | None:
    info = parse_service_account_json()
    if info is None:
        return None
    normalize_environment()
    creds = service_account_credentials_from_info(info)
    return creds, os.environ.get("GOOGLE_CLOUD_PROJECT") or info.get(
        "project_id"
    ) or None


def service_account_credentials() -> tuple[Any, str | None] | None:
    """Process-wide credentials from the inline JSON, or None for ADC.

    Returns ``(credentials, project_id)``, memoised for the life of the
    process; every lifespan and every client sees the one object.
    """
    global _creds, _project
    with _lock:
        if _creds is not None:
            return _creds, _project
        found = _load_service_account_credentials()
        if found is None:
            return None
        _creds, _project = found
        return found


# API version every Gemini Developer API client speaks. google-genai 3.0.0
# moved its default for that backend from v1beta to v1, and v1 serves neither
# the Nano Banana 3 request fields (imageConfig.background, imageConfig.task,
# Part.imageMetadata, the 8K size) nor every model this server calls. Named
# here so an SDK upgrade cannot change the wire version again. Vertex AI
# clients are unaffected: their default is still v1beta1.
GEMINI_API_VERSION = "v1beta"


def gemini_api_client_kwargs(api_key: str, **extra: Any) -> dict[str, Any]:
    """Keyword arguments for a Gemini Developer API ``genai.Client``.

    ``vertexai=False`` keeps the client on the Developer API even when
    GOOGLE_GENAI_USE_VERTEXAI=true is in the environment; without it the SDK
    treats the key as a Vertex API key. An ``http_options`` in ``extra`` keeps
    its own fields and gains the pinned API version unless it names one.
    """
    from google.genai import types

    http_options = extra.pop("http_options", None)
    if http_options is None:
        http_options = types.HttpOptions(api_version=GEMINI_API_VERSION)
    elif not http_options.api_version:
        http_options = http_options.model_copy(
            update={"api_version": GEMINI_API_VERSION}
        )
    return {
        "api_key": api_key,
        "vertexai": False,
        "http_options": http_options,
        **extra,
    }


def vertex_client_kwargs(
    *, cache_credentials: bool = True, **extra: Any
) -> dict[str, Any]:
    """Keyword arguments for a Vertex ``genai.Client`` on this deployment.

    With inline credentials the project is always passed explicitly: google-genai
    2.20.0 calls ``google.auth.default()`` whenever ``project`` is None, whatever
    ``credentials`` it was given, so a key without ``project_id`` and no
    GOOGLE_CLOUD_PROJECT tumbled into ADC discovery instead of saying what was
    missing.
    """
    kwargs: dict[str, Any] = {"vertexai": True, **extra}
    found = (
        service_account_credentials()
        if cache_credentials
        else _load_service_account_credentials()
    )
    if found is not None:
        creds, project = found
        if not project:
            raise CredentialConfigurationError(
                "The inline service-account JSON has no project_id and "
                "GOOGLE_CLOUD_PROJECT is unset, so the Vertex project is unknown. "
                "Set GOOGLE_CLOUD_PROJECT."
            )
        kwargs["credentials"] = creds
        kwargs.setdefault("project", project)
    return kwargs
