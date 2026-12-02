from src.doctor import diagnose
import json
import os
import pytest


def test_offline_diagnostics_never_authenticate_or_echo_keys(tmp_path, monkeypatch):
    (tmp_path / "media").mkdir()
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_KEY", "private-test-value")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")

    def forbidden(*args):
        raise AssertionError("Offline doctor must not authenticate")

    monkeypatch.setattr("src.setup_wizard._validate_client", forbidden)
    result = diagnose()
    checks = {row["check"]: row for row in result}
    assert checks["output"]["status"] == "ok"
    assert checks["authentication"]["status"] == "unchecked"
    assert "private-test-value" not in str(result)
    assert not list((tmp_path / "media").iterdir())


def test_doctor_reports_invalid_output_and_missing_credentials(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_text("occupied")
    monkeypatch.setenv("DATA_FOLDER", str(path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["output"]["status"] == "error"
    assert checks["credentials"]["status"] == "error"
    assert path.read_text() == "occupied"


def test_container_requires_explicit_data_folder(monkeypatch):
    from src.runtime_config import data_folder_from_env

    monkeypatch.setenv("RUNNING_IN_CONTAINER", "true")
    monkeypatch.delenv("DATA_FOLDER", raising=False)
    checks = {row["check"]: row for row in diagnose()}
    with pytest.raises(ValueError) as exc:
        data_folder_from_env()
    assert checks["output"]["status"] == "error"
    assert checks["output"]["detail"] == str(exc.value)


def test_pip_or_container_runtime_does_not_require_uvx(tmp_path, monkeypatch):
    monkeypatch.setattr("src.doctor.shutil.which", lambda _: None)
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.delenv("OMNI_BACKEND", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    assert not [r for r in diagnose() if r["status"] == "error"]


@pytest.mark.parametrize(
    "source", ["GOOGLE_SERVICE_ACCOUNT_JSON", "GOOGLE_APPLICATION_CREDENTIALS"]
)
def test_doctor_infers_inline_project_and_uses_runtime_precedence(
    tmp_path, monkeypatch, source, service_account_json
):
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/not/a/real/file")
    monkeypatch.setenv(source, service_account_json)
    before = dict(os.environ)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["project"]["status"] == "ok"
    assert checks["credentials"]["status"] == "ok"
    assert json.loads(service_account_json)["private_key"] not in str(checks)
    assert dict(os.environ) == before


@pytest.mark.parametrize("source", ["inline", "file"])
@pytest.mark.parametrize("fault", ["missing-field", "bad-pem", "wrong-project-type"])
def test_doctor_rejects_keys_the_runtime_cannot_load(
    tmp_path, monkeypatch, service_account_json, source, fault
):
    from src.credentials import service_account_credentials_from_info

    info = json.loads(service_account_json)
    if fault == "missing-field":
        del info["client_email"]
    elif fault == "bad-pem":
        info["private_key"] = "secret-invalid-pem"
    else:
        info["project_id"] = ["private-project-value"]
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("OMNI_BACKEND", "vertex")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    if source == "inline":
        monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", json.dumps(info))
    else:
        path = tmp_path / "key.json"
        path.write_text(json.dumps(info))
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    with pytest.raises(ValueError):
        service_account_credentials_from_info(info)
    checks = {row["check"]: row for row in diagnose()}
    if source == "file" and fault == "wrong-project-type":
        # google-auth loads the file as the server's ADC will; only the
        # project it names is unusable, and GOOGLE_CLOUD_PROJECT would fix it.
        assert checks["credentials"]["status"] == "ok"
    else:
        assert checks["credentials"]["status"] == "error"
    if fault == "wrong-project-type":
        # Never "Project configured." beside an unusable project_id.
        assert checks["project"]["status"] == "error"
    assert "secret-invalid-pem" not in str(checks)
    assert "private-project-value" not in str(checks)


@pytest.mark.parametrize("kind", [None, "unsupported", ["service_account"]])
def test_doctor_reports_invalid_credential_file_type(tmp_path, monkeypatch, kind):
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"type": kind, "project_id": "p"}))
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "error"


@pytest.mark.parametrize("kind", ["service_account", "authorized_user"])
def test_doctor_validates_credential_files_without_network_or_mutation(
    tmp_path, monkeypatch, service_account_json, kind
):
    info = (
        json.loads(service_account_json)
        if kind == "service_account"
        else {
            "type": kind,
            "client_id": "dummy-client",
            "client_secret": "dummy-secret",
            "refresh_token": "dummy-refresh",
        }
    )
    path = tmp_path / "credentials.json"
    original = json.dumps(info)
    path.write_text(original)
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))

    def forbidden(*args, **kwargs):
        raise AssertionError("offline checks must not authenticate")

    monkeypatch.setattr("google.auth.default", forbidden)
    monkeypatch.setattr("google.auth.transport.requests.Request.__call__", forbidden)
    before = dict(os.environ)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "ok"
    assert checks["authentication"]["status"] == "unchecked"
    assert dict(os.environ) == before and path.read_text() == original
    assert "dummy-refresh" not in str(checks)


@pytest.mark.parametrize(
    "expiry", [42, True, ["private-expiry"], {"private": "expiry"}]
)
def test_doctor_cli_reports_malformed_adc_expiry_without_traceback(
    tmp_path, monkeypatch, capsys, expiry
):
    from src.__main__ import main

    path = tmp_path / "adc.json"
    original = json.dumps(
        {
            "type": "authorized_user",
            "client_id": "dummy-client",
            "client_secret": "private-secret",
            "refresh_token": "private-refresh",
            "expiry": expiry,
        }
    )
    path.write_text(original)
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setenv("OMNI_BACKEND", "vertex")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setattr("sys.argv", ["gemini-media-mcp", "doctor"])

    def forbidden(*args, **kwargs):
        raise AssertionError("offline checks must not authenticate")

    monkeypatch.setattr("google.auth.default", forbidden)
    monkeypatch.setattr("google.auth.transport.requests.Request.__call__", forbidden)
    before = dict(os.environ)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    output = capsys.readouterr()
    checks = {row["check"]: row for row in json.loads(output.out)}
    assert checks["credentials"]["status"] == "error"
    assert "could not load the credential file" in checks["credentials"]["detail"]
    assert "private-" not in output.out + output.err
    assert "Traceback" not in output.err
    assert dict(os.environ) == before and path.read_text() == original


@pytest.mark.parametrize("field", ["client_id", "client_secret", "refresh_token"])
@pytest.mark.parametrize("value", [None, "", "  ", 42, ["private-value"]])
def test_doctor_rejects_unusable_authorized_user_fields(
    tmp_path, monkeypatch, field, value
):
    info = {
        "type": "authorized_user",
        "client_id": "dummy-client",
        "client_secret": "private-secret",
        "refresh_token": "private-refresh",
        field: value,
    }
    path = tmp_path / "adc.json"
    path.write_text(json.dumps(info))
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "error"
    assert field in checks["credentials"]["detail"]
    assert "private-" not in str(checks)


@pytest.mark.parametrize(
    "expiry", [None, "", "2026-11-17T12:00:00Z", "2026-11-17T12:00:00.123456Z"]
)
def test_doctor_accepts_supported_authorized_user_expiry(tmp_path, monkeypatch, expiry):
    path = tmp_path / "adc.json"
    path.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "dummy-client",
                "client_secret": "private-secret",
                "refresh_token": "private-refresh",
                "expiry": expiry,
            }
        )
    )
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "ok"
    assert checks["authentication"]["status"] == "unchecked"


@pytest.mark.parametrize("name", ["images", "videos"])
def test_doctor_rejects_existing_files_blocking_media_directories(
    tmp_path, monkeypatch, name
):
    (tmp_path / name).write_text("keep me")
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    checks = {row["check"]: row for row in diagnose()}
    assert checks["output"]["status"] == "error"
    assert (tmp_path / name).read_text() == "keep me"


FEDERATED = {
    "type": "external_account",
    "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/provider",
    "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
    "token_url": "https://sts.googleapis.com/v1/token",
    "credential_source": {"file": "/nonexistent/token"},
}


@pytest.mark.parametrize(
    "info", [{"type": "external_account", "project_id": "p"}, FEDERATED]
)
def test_doctor_does_not_discover_federated_credentials_offline(
    tmp_path, monkeypatch, info
):
    """google-auth looks up a federated identity's project while loading the
    file, which exchanges a token with Google, so offline checks skip it."""
    path = tmp_path / "federated.json"
    path.write_text(json.dumps(info))
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))

    def forbidden(*args, **kwargs):
        raise AssertionError("offline checks must not discover cloud credentials")

    monkeypatch.setattr("google.auth.default", forbidden)
    monkeypatch.setattr("google.auth.transport.requests.Request.__call__", forbidden)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "unchecked"


def test_doctor_cli_exits_nonzero_for_incomplete_inline_key(
    tmp_path, monkeypatch, capsys
):
    from src.__main__ import main

    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", '{"project_id":"p"}')
    monkeypatch.setenv("OMNI_BACKEND", "vertex")
    monkeypatch.setattr("sys.argv", ["gemini-media-mcp", "doctor"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    checks = {row["check"]: row for row in json.loads(capsys.readouterr().out)}
    assert checks["credentials"]["status"] == "error"
    assert "client_email" in checks["credentials"]["detail"]


def test_doctor_rejects_broken_inline_json_without_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", "{broken-secret}")
    path = tmp_path / "adc.json"
    path.write_text('{"project_id":"p"}')
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    checks = {row["check"]: row for row in diagnose()}
    assert checks["credentials"]["status"] == "error"
    assert "broken-secret" not in str(checks)


@pytest.mark.parametrize("explicit", [False, True])
def test_doctor_never_creates_missing_output_directories(
    tmp_path, monkeypatch, explicit
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RUNNING_IN_CONTAINER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    if explicit:
        monkeypatch.setenv("DATA_FOLDER", str(tmp_path / "mistyped" / "media"))
    else:
        monkeypatch.delenv("DATA_FOLDER", raising=False)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["output"]["status"] != "ok"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "vertex,key,backend",
    [(False, "dummy", "vertex"), (True, "", "gemini_api"), (False, "dummy", "unknown")],
)
def test_doctor_rejects_omni_settings_that_startup_rejects(
    tmp_path, monkeypatch, vertex, key, backend
):
    from src.runtime_config import parse_omni_backend_env

    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", str(vertex).lower())
    monkeypatch.setenv("OMNI_BACKEND", backend)
    checks = {row["check"]: row for row in diagnose()}
    with pytest.raises(ValueError) as exc:
        parse_omni_backend_env(primary_is_vertex=vertex, gemini_api_available=bool(key))
    assert checks["omni_backend"]["status"] == "error"
    assert checks["omni_backend"]["detail"] == str(exc.value)


def test_doctor_accepts_a_new_folder_that_setup_accepts(tmp_path, monkeypatch, capsys):
    """Setup leaves a new media folder for the server to create; doctor agrees."""
    from src.__main__ import main
    from src.client_config import checked_media_folder

    folder = tmp_path / "new" / "media"
    assert checked_media_folder(folder) == folder
    monkeypatch.delenv("RUNNING_IN_CONTAINER", raising=False)
    monkeypatch.setenv("DATA_FOLDER", str(folder))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.setenv("OMNI_BACKEND", "gemini_api")
    monkeypatch.setattr("sys.argv", ["gemini-media-mcp", "doctor"])
    main()  # exits nonzero only when a check reports an error
    checks = {row["check"]: row for row in json.loads(capsys.readouterr().out)}
    assert checks["output"]["status"] == "unchecked"
    assert "does not exist yet" in checks["output"]["detail"]
    assert not (tmp_path / "new").exists()


def test_doctor_still_rejects_a_new_folder_under_a_file(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("keep me")
    monkeypatch.setenv("DATA_FOLDER", str(blocker / "media"))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    checks = {row["check"]: row for row in diagnose()}
    assert checks["output"]["status"] == "error"
    assert blocker.read_text() == "keep me"


@pytest.mark.parametrize("explicit", [False, True])
def test_doctor_rejects_dangling_media_folder(tmp_path, monkeypatch, explicit):
    folder = tmp_path / "data"
    folder.symlink_to(tmp_path / "missing", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.runtime_config.is_running_in_container", lambda: False)
    if explicit:
        monkeypatch.setenv("DATA_FOLDER", str(folder))
    else:
        monkeypatch.delenv("DATA_FOLDER", raising=False)
    output = next(row for row in diagnose() if row["check"] == "output")
    assert output["status"] == "error"
    assert "dangling symlink" in output["detail"]
    assert not folder.exists()


@pytest.mark.parametrize("kind", ["authorized_user", "external_account"])
def test_doctor_only_reports_a_project_that_adc_resolves(tmp_path, monkeypatch, kind):
    path = tmp_path / "credentials.json"
    info = (
        {
            "type": kind,
            "client_id": "id",
            "client_secret": "secret",
            "refresh_token": "token",
        }
        if kind == "authorized_user"
        else FEDERATED
    )
    path.write_text(json.dumps({**info, "project_id": "ignored-by-adc"}))
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    checks = {row["check"]: row for row in diagnose()}
    assert checks["project"]["status"] == "unchecked"
