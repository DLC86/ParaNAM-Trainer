"""Desktop authentication adapters for the bundled official cloud clients.

Credentials are owned by the providers' OAuth flows. Google refresh tokens are
kept in an OS credential store; no OAuth credentials are stored with projects.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

COLAB_SERVICE = "ParaNAM Trainer Google Colab"
COLAB_USER = "oauth_token"


def verify_cloud_clients():
    from importlib.metadata import version
    from colab_cli.client import Client, Prod, Variant, Accelerator
    from colab_cli.contents import ContentsClient
    from colab_cli.runtime import ColabRuntime
    from colab_cli.state import SessionState
    from jupyter_kernel_client import JupyterSubprotocol, KernelClient
    from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest, ApiCancelKernelSessionRequest
    from kagglesdk.common.types.operations_service import GetOperationRequest
    from kaggle.api.kaggle_api_extended import KaggleApi
    import keyring
    import six
    from kaggle.cli import main as kaggle_main

    assert callable(kaggle_main)
    # Construct the actual client, not just import it. No network request.
    from requests import Session
    Client(Prod(), Session())
    assert version("google-colab-cli") == "0.8.0"
    assert version("kaggle") == "2.2.5"
    assert hasattr(JupyterSubprotocol, "DEFAULT")
    # Colab 0.8.0 pins jupyter-kernel-client 0.9.0. Its public class
    # is KernelClient and its kernel identifier is exposed as .id.
    assert version("jupyter-kernel-client") == "0.9.0"
    assert callable(KernelClient) and isinstance(KernelClient.id, property)
    assert callable(KernelClient.start) and callable(KernelClient.execute) and callable(KernelClient.stop)
    assert callable(ApiCreateKernelSessionRequest) and callable(ApiCancelKernelSessionRequest)
    assert callable(GetOperationRequest)
    assert hasattr(KaggleApi, "auth_login_cli")
    assert hasattr(KaggleApi, "kernels_logs_stream")


def http_status(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    if type(status) is not int:
        status = getattr(error, "status_code", None)
    return status if type(status) is int else None


def kaggle_conflict_reason(error):
    # Map service messages to a fixed vocabulary. Do not copy raw HTTP bodies
    # (they may contain credentials, private paths or provider identifiers).
    response = getattr(error, "response", None)
    try:
        if response is None:
            detail = ""
        else:
            # Classify the actual message, not JSON property names such as
            # new_title, slug, or unrelated request metadata.
            try:
                payload = response.json()
            except ValueError:
                detail = response.text.lower()[:20000]
            else:
                def messages(value):
                    if isinstance(value, str):
                        yield value
                    elif isinstance(value, dict):
                        for key, item in value.items():
                            if key.lower() in ("error", "errors", "message", "detail", "description", "reason"):
                                yield from messages(item)
                    elif isinstance(value, list):
                        for item in value:
                            yield from messages(item)
                detail = " ".join(messages(payload)).lower()[:20000]
    except Exception:
        detail = ""
    if any(x in detail for x in ("concurrent", "maximum batch", "session count", "too many sessions", "already running", "currently running")):
        return "Kaggle reports a concurrent-session conflict. Stop or wait for an existing session before retrying."
    if any(x in detail for x in ("quota", "weekly limit", "gpu hours")):
        return "Kaggle reports an accelerator quota limit. Check your GPU quota before retrying."
    if any(x in detail for x in ("notebook not found", "kernel not found")):
        return "Kaggle reports that the notebook could not be found."
    if any(x in detail for x in ("already exists", "already in use", "name conflict", "title conflict",
                                  "slug conflict", "duplicate title", "duplicate slug",
                                  "title is taken", "slug is taken")):
        return "Kaggle reports a notebook name or identifier conflict."
    return "Kaggle rejected notebook creation with a conflict; check existing notebooks, running sessions and GPU quota."


def diagnostic(error):
    """Report exception type, HTTP status and code location, never raw URLs,
    HTTP bodies, OAuth tokens, or arbitrary exception messages."""
    import traceback
    status = http_status(error)
    suffix = f" (HTTP {status})" if status is not None else ""
    if isinstance(error, (NameError, ModuleNotFoundError)) and error.name and all(
        part.isidentifier() for part in error.name.split(".")
    ):
        suffix += f": missing name {error.name}"
    frames = traceback.extract_tb(error.__traceback__)
    location = " > ".join(f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}" for frame in frames[-5:])
    return type(error).__name__ + suffix + (f" [{location}]" if location else "")


def _kaggle_oauth_token_expired(credentials):
    from datetime import datetime, timedelta, timezone

    expires = credentials._access_token_expiration
    return expires is None or expires <= datetime.now(timezone.utc) + timedelta(minutes=30)


def authenticated_kaggle_api():
    """Authenticate with the official client and refresh OAuth before it expires."""
    from importlib.metadata import version

    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk import KaggleCredentials

    # SDK issue #74: these releases refresh 30 minutes after expiry.
    # Limit the workaround to verified affected versions of the bundled SDK.
    if version("kagglesdk") in {"0.1.38", "0.1.39"}:
        KaggleCredentials.access_token_has_expired = _kaggle_oauth_token_expired
    api = KaggleApi()
    api.authenticate()
    return api


def _kaggle_dataset_status(api, reference, output_format=None):
    if output_format not in (None, "json"):
        return api.dataset_status(reference, format=output_format)
    try:
        if output_format is None:
            return api.dataset_status(reference)
        return api.dataset_status(reference, format=output_format)
    except Exception as error:
        if http_status(error) != 403:
            raise

    # Some private datasets can be read even when the status endpoint denies
    # access. Verify the exact private dataset and its uploaded package.
    import json
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    from .remote_training import INPUT

    owner, slug, version = api.split_dataset_string(reference)
    username = api.get_config_value("username")
    if version is not None or not username or owner.casefold() != username.casefold():
        raise ValueError("Kaggle dataset owner differs from authenticated account")
    request = ApiGetDatasetRequest()
    request.owner_slug = owner
    request.dataset_slug = slug
    status, current_version = "pending", 0
    try:
        with api.build_kaggle_client() as client:
            dataset = client.datasets.dataset_api_client.get_dataset(request)
    except Exception as error:
        if http_status(error) not in (403, 404):
            raise
        # The detail endpoint can conceal even the account's own dataset.
        listed = api.dataset_list(mine=True, search=slug)
        if listed is None:
            raise RuntimeError("Kaggle did not return the account's dataset list") from error
        dataset = next((item for item in listed if item is not None
                        and item.ref.casefold() == reference.casefold()), None)
        if dataset is None:
            status = "not_found"

    if dataset is not None:
        if dataset.ref.casefold() != reference.casefold() or dataset.is_private is not True:
            raise ValueError("Kaggle did not return the expected private dataset")
        current_version = dataset.current_version_number
        if current_version > 0:
            current = next((item for item in getattr(dataset, "versions", None) or ()
                            if item is not None and item.version_number == current_version), None)
            version_status = current.status.casefold() if current and current.status else ""
            if version_status in {"error", "failed", "cancelled", "canceled"}:
                status = version_status
            elif version_status not in {"pending", "processing", "creating", "not_yet_persisted"}:
                def has_package(files):
                    names = {item.name for item in files or () if item is not None}
                    return INPUT in names or {"spec.json", "instance-id.txt"} <= names

                if has_package(getattr(dataset, "files", None)):
                    status = "ready"
                else:
                    try:
                        files = api.dataset_list_files(f"{reference}/{current_version}")
                    except Exception as error:
                        if http_status(error) != 404:
                            raise
                    else:
                        if not files.error_message and has_package(files.dataset_files):
                            status = "ready"

    if output_format == "json":
        return json.dumps({"status": status, "current_version_number": current_version})
    return status


def _kaggle_command(api, args):
    """Use the pinned SDK directly, avoiding the CLI parser and its exit()
    handling in frozen no-console applications."""
    args = list(args)
    command = tuple(args[:2])
    if command == ("datasets", "create"):
        result = api.dataset_create_new(args[3], public=False, quiet=True, convert_to_csv=False)
        if str(result.status).lower() != "ok":
            raise RuntimeError("Kaggle rejected private dataset creation")
        return "Private dataset submitted"
    if command == ("datasets", "version"):
        result = api.dataset_create_version(
            args[3], args[args.index("-m")+1], quiet=True, convert_to_csv=False,
            delete_old_versions=False)
        if str(result.status).lower() != "ok":
            raise RuntimeError("Kaggle rejected private dataset version")
        return "Private dataset version submitted"
    if command == ("datasets", "status"):
        output_format = args[args.index("--format")+1] if "--format" in args else None
        return _kaggle_dataset_status(api, args[2], output_format)
    if command == ("kernels", "list"):
        api.kernels_list_cli(mine=True, search=args[args.index("--search")+1], csv_display=True)
        return ""
    if command == ("kernels", "pull"):
        api.kernels_pull(args[2], path=args[args.index("-p")+1], metadata=True, quiet=True)
        return ""
    if command == ("kernels", "push"):
        # Kaggle may reject a push if the title does not resolve to the slug
        # or the frozen username differs from the authenticated account.
        if hasattr(api, "get_config_value"):
            import json
            from slugify import slugify
            metadata = json.loads((Path(args[3]) / "kernel-metadata.json").read_text(encoding="utf-8"))
            owner, slug = metadata["id"].split("/", 1)
            actual = api.get_config_value("username")
            if actual and owner.casefold() != actual.casefold():
                raise ValueError("Kaggle notebook owner differs from authenticated account")
            if slugify(metadata["title"]) != slug:
                raise ValueError("Kaggle notebook title does not match slug")
        kwargs = {"acc": args[args.index("--accelerator")+1]}
        if "--no-run" in args:
            kwargs["no_run"] = True
        result = api.kernels_push(args[3], **kwargs)
        if result is None or result.error:
            # The SDK may return a failed save in a successful HTTP response.
            # Do not print arbitrary service data containing account details.
            reason = str(getattr(result, "error", "")).lower()
            if any(s in reason for s in ("already in use", "already exists", "title conflict", "slug conflict")):
                raise RuntimeError("Kaggle reports a notebook name or identifier conflict.")
            raise RuntimeError("Kaggle rejected notebook submission")
        return f"Kernel version {result.versionNumber} successfully pushed."
    if command == ("kernels", "status"):
        result = api.kernels_status(args[2])
        return f'{args[2]} has status "{result.status}"'
    if command == ("kernels", "output"):
        api.kernels_output(args[2], path=args[args.index("-p")+1],
                           file_pattern=args[args.index("--file-pattern")+1], quiet=True)
        return ""
    if command == ("kernels", "logs"):
        return api.kernels_logs(args[2])
    raise ValueError("Unsupported bundled Kaggle command")


def _write_response(path, data):
    from nam.capture.project import atomic_write_json
    atomic_write_json(Path(path), data)


def kaggle_cli_worker(path, args):
    """Invoke the official CLI in an isolated app worker, including frozen builds."""
    output, errors = io.StringIO(), io.StringIO()
    code = 1
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            if args == ["--version"]:
                from importlib.metadata import version
                value = "Kaggle CLI " + version("kaggle")
            else:
                value = _kaggle_command(authenticated_kaggle_api(), args)
        # Some SDK methods print CSV output rather than returning it.
        data = {"ok": True, "output": str(value or output.getvalue())}
        code = 0
    except (Exception, SystemExit) as error:
        command = " ".join(args[:2]) if args and args[0] in ("datasets", "kernels") else "startup"
        status = http_status(error)
        data = {"ok": False, "error": f"Kaggle {command}: {diagnostic(error)}", "http_status": status}
        if status == 401:
            data["error"] += ". Open Kaggle sign-in in ParaNAM Trainer, sign in again, then retry."
        if status == 403 and command == "datasets status":
            data["error"] += ". Kaggle denied access to the private dataset. Check the signed-in Kaggle account and dataset permissions."
        if status == 409 and command == "kernels push":
            data["error"] += ". " + kaggle_conflict_reason(error)
        code = 1
    _write_response(path, data)
    return int(bool(code))


def kaggle_login_worker(path):
    # The official SDK opens the default browser and receives the OAuth
    # callback itself. Do not collect a password or access token in the GUI.
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.auth_login_cli(force=True)
            api = authenticated_kaggle_api()
            username = api.get_config_value("username")
        if not username:
            raise ValueError("No account returned")
        _write_response(path, {"ok": True, "username": username})
        return 0
    except (Exception, SystemExit):
        _write_response(path, {"ok": False, "error": "Kaggle sign-in was not completed. Check your browser and retry."})
        return 1


def kaggle_login_dialog(parent):
    from PySide6.QtCore import QEventLoop, QProcess, QTimer, Qt
    from PySide6.QtWidgets import QMessageBox, QProgressDialog

    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder) / "account.json"
        process = QProcess(parent)
        loop = QEventLoop()
        dialog = QProgressDialog("Complete Kaggle sign-in in your browser.", "Cancel", 0, 0, parent)
        dialog.setWindowTitle("Kaggle account")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        timer = QTimer(parent)
        timer.setSingleShot(True)
        timer.setInterval(300000)
        def cancel():
            process.kill()
            loop.quit()
        timer.timeout.connect(cancel)
        dialog.canceled.connect(cancel)
        process.finished.connect(lambda *_: loop.quit())
        process.errorOccurred.connect(lambda *_: loop.quit())
        args = ["--kaggle-login", str(result)]
        if not getattr(sys, "frozen", False):
            args[:0] = ["-m", "paranam"]
        process.start(sys.executable, args)
        timer.start()
        dialog.show()
        if process.state() != QProcess.ProcessState.NotRunning:
            loop.exec()
        timer.stop()
        canceled = dialog.wasCanceled()
        dialog.close()
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(2000)
        process.deleteLater()
        timer.deleteLater()
        dialog.deleteLater()
        try:
            data = json.loads(result.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"ok": False}
        if data.get("ok") and data.get("username"):
            QMessageBox.information(parent, "Kaggle", f"Signed in as {data['username']}.\n\n"
                "Verify your phone number in Kaggle account settings before using GPUs or Internet. "
                "Signing in to ParaNAM alone does not enable these services.")
            return data["username"]
        if not canceled:
            QMessageBox.warning(parent, "Kaggle", "Sign-in did not complete. Retry or use existing Kaggle credentials.")
        return ""


def _token():
    import keyring
    return keyring.get_password(COLAB_SERVICE, COLAB_USER)


def colab_signed_in():
    try:
        return bool(_token())
    except Exception:
        return False


def google_session():
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials
    import keyring

    token = _token()
    if not token:
        raise ValueError("Sign in to Colab in Train before starting the queue.")
    creds = Credentials.from_authorized_user_info(json.loads(token))
    if not creds.valid:
        creds.refresh(Request())
        keyring.set_password(COLAB_SERVICE, COLAB_USER, creds.to_json())
    return AuthorizedSession(creds)


def colab_login_dialog(parent):
    """Reuse the official client's registered remote-consent flow.

    The browser identifies Google's official Colab CLI OAuth client; the app
    only replaces the terminal prompt with a dialog. Linux needs a working
    desktop secret service. Never fall back to plaintext credentials.
    """
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QInputDialog, QLineEdit, QMessageBox
    try:
        from importlib.resources import files
        from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
        from google_auth_oauthlib.flow import InstalledAppFlow
        import keyring
        if colab_signed_in():
            answer = QMessageBox.question(
                parent, "Google Colab", "Colab credentials are already saved. Sign in again?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.No:
                return True
        config = json.loads(files("colab_cli").joinpath("oauth_config.json").read_text(encoding="utf-8"))
        flow = InstalledAppFlow.from_client_config(config, PUBLIC_SCOPES)
        flow.redirect_uri = REMOTE_REDIRECT_URI
        url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
        if not QDesktopServices.openUrl(QUrl(url)):
            raise ValueError("Browser did not open")
        code, ok = QInputDialog.getText(
            parent, "Authorize Google Colab",
            "Approve the official Colab CLI consent page in your browser, then paste the authorization code shown by Google.",
            QLineEdit.EchoMode.Password,
        )
        if not ok or not code.strip():
            return False
        # The provider may grant a subset of the requested scopes.
        flow.oauth2session.scope = None
        response = flow.fetch_token(code=code.strip())
        flow.oauth2session.scope = response.get("scope")
        credentials = flow.credentials
        if not credentials.refresh_token:
            raise ValueError("No refresh token")
        keyring.set_password(COLAB_SERVICE, COLAB_USER, credentials.to_json())
        if not colab_signed_in():
            raise ValueError("OS credential store unavailable")
        QMessageBox.information(parent, "Google Colab", "Google authorization saved in your system credential store.")
        return True
    except Exception:
        QMessageBox.warning(parent, "Google Colab",
                            "Authorization could not be completed. Check Google account eligibility "
                            "and your system credential store. Colab (Manual) is still available.")
        return False
