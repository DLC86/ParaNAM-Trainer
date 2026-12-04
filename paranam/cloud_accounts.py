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
    from jupyter_kernel_client import JupyterSubprotocol
    from kaggle.api.kaggle_api_extended import KaggleApi
    import keyring
    import six
    from kaggle.cli import main as kaggle_main

    assert callable(kaggle_main)
    assert version("google-colab-cli") == "0.8.0"
    assert version("kaggle") == "2.2.5"
    assert hasattr(JupyterSubprotocol, "DEFAULT")
    assert hasattr(KaggleApi, "auth_login_cli")


def _write_response(path, data):
    from nam.capture.project import atomic_write_json
    atomic_write_json(Path(path), data)


def kaggle_cli_worker(path, args):
    """Invoke the official CLI in an isolated app worker, including frozen builds."""
    output, errors = io.StringIO(), io.StringIO()
    old = sys.argv
    code = 1
    try:
        sys.argv = ["kaggle", *args]
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                from kaggle.cli import main
                code = main() or 0
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
        data = {"ok": code == 0, "output": output.getvalue(),
                "error": errors.getvalue() or output.getvalue()}
    except Exception:
        data = {"ok": False, "error": "The bundled Kaggle client could not execute the command."}
        code = 1
    finally:
        sys.argv = old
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
            api = KaggleApi()
            api.authenticate()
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
            QMessageBox.information(parent, "Kaggle", f"Signed in as {data['username']}.")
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
