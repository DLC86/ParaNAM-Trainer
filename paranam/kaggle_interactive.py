"""Interactive Kaggle GPU training with durable epoch-boundary switches.

New sessions use the official SDK. Old submitted batch versions keep the
legacy monitor. A separate worker process leaves Jupyter available for control.
"""
import base64
import binascii
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit
import zipfile

from . import remote_training as remote
from .colab_backend import _checkpoint_code, _checkpoint_entries, _pause_command_code


class KaggleSessionError(RuntimeError):
    """Credential-free queue errors."""


def supported():
    if os.environ.get("PARANAM_KAGGLE_CLI") or os.environ.get("PARANAM_KAGGLE_BATCH"):
        return False
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest
        from jupyter_kernel_client import KernelClient
        return ApiCreateKernelSessionRequest is not None and KernelClient is not None
    except ImportError:
        return False


def _action(job):
    path = job / "command.json"
    return remote._read(path).get("action") if path.is_file() else None


def _sdk():
    from .cloud_accounts import authenticated_kaggle_api

    api = authenticated_kaggle_api()
    return api.build_kaggle_client()


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            return _plain(json.loads(value))
        except (ValueError, RecursionError):
            pass
    return value


def _walk(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key.replace("_", "").lower(), child
            yield from _walk(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _walk(child)


def _endpoint(url):
    if not isinstance(url, str):
        raise ValueError("Invalid Kaggle Jupyter endpoint")
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (parts.scheme != "https" or not (host == "jupyter-proxy.kaggle.net"
            or host.endswith(".jupyter-proxy.kaggle.net"))
            or parts.username or parts.password or parts.port not in (None, 443)):
        raise ValueError("Invalid Kaggle Jupyter endpoint")
    # Editor/VS Code links can point at JupyterLab rather than its API root.
    path = re.sub(r"(/proxy)/(?:lab|tree)(?:/.*)?$", r"\1", parts.path.rstrip("/"))
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")), parse_qs(parts.query).get("token", [""])[0]


def _operation_details(operation):
    payload = _plain({"response": getattr(operation, "response", None),
                      "metadata": getattr(operation, "metadata", None)})
    items = list(_walk(payload))
    def positive_id(value):
        return int(value) if str(value).isdigit() and int(value) > 0 else None
    session_id = next((positive_id(v) for k, v in items
                       if k in ("kernelsessionid", "sessionid") and positive_id(v)), None)
    # Some responses wrap a session object with a plain "id" field.
    # Do not mistake unrelated notebook IDs for an allocated session ID.
    url_keys = ("jupyterurl", "tokenizedjupyterurl", "jupyterserverurl", "jupyterproxyurl")
    for key, value in [("response", payload.get("response")), *items]:
        if not session_id and isinstance(value, dict):
            fields = {k.replace("_", "").lower(): v for k, v in value.items()}
            if key in ("kernelsession", "session") or any(k in fields for k in url_keys):
                session_id = positive_id(fields.get("id"))
    urls = []
    for key, value in items:
        # Undocumented responses can rename the URL field. Accept alternate
        # fields only when the URL passes the same strict proxy host check.
        if key in url_keys or isinstance(value, str) and value.startswith("https://"):
            try:
                urls.append(_endpoint(value))
            except (TypeError, ValueError):
                continue
    urls.sort(key=lambda pair: not bool(urlsplit(pair[0]).path))
    token = next((token for _, token in urls if token), "")
    if not token:
        token = next((v for k, v in items if k in ("jupytertoken", "jupyteraccesstoken")
                      and isinstance(v, str) and v), "")
    # Prefer the endpoint's own token, then try the unmodified proxy URL.
    candidates = list(dict.fromkeys([(url, own or token) for url, own in urls] + urls))
    return session_id, candidates


def _session_http_status(error):
    # SDK HTTP exceptions can include signed proxy URLs and access tokens in
    # their text. Only expose the numeric status and known exception class.
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(error, "status_code", None)
    return status if isinstance(status, int) and 100 <= status <= 599 else None


def _credential_path(identifier):
    # The proxy path may contain a bearer credential. Do not store it in
    # a job's project directory, worker log or portable archive.
    root = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "paranam-sessions"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root / (identifier + ".json")


def _save_secret(identifier, candidates):
    data = json.dumps(candidates)
    try:
        import keyring
        keyring.set_password("ParaNAM Kaggle Jupyter", identifier, data)
        return
    except Exception:
        pass
    path = _credential_path(identifier)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".session-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read_secret(identifier):
    try:
        import keyring
        value = keyring.get_password("ParaNAM Kaggle Jupyter", identifier)
        if value:
            return json.loads(value)
    except Exception:
        pass
    path = _credential_path(identifier)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _delete_secret(identifier):
    try:
        import keyring
        keyring.delete_password("ParaNAM Kaggle Jupyter", identifier)
    except Exception:
        pass
    _credential_path(identifier).unlink(missing_ok=True)


def _release(job, state, identifier):
    if state.get("released"):
        return
    if state.get("session_id"):
        from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
        try:
            with _sdk() as client:
                request = ApiCancelKernelSessionRequest()
                request.kernel_session_id = state["session_id"]
                response = client.kernels.kernels_api_client.cancel_kernel_session(request)
                if getattr(response, "error_message", ""):
                    raise KaggleSessionError("Kaggle did not confirm session release")
        except Exception:
            raise KaggleSessionError("Could not release the Kaggle session; retry or stop it in Kaggle.") from None
    elif state.get("session_requested"):
        raise KaggleSessionError("The session ID is unknown. Check Kaggle active sessions before retrying.")
    state["released"] = True
    remote._write(job / remote.REMOTE_METADATA, state)
    _delete_secret(identifier)


def can_reset_unlaunched_session(state):
    return bool(state.get("interactive") and state.get("session_requested")
                and not state.get("released") and not state.get("launched")
                and not state.get("launch_requested") and not state.get("checkpoint_downloaded"))


def reset_unlaunched_session(job):
    """Call only after confirming the old session has been stopped in Kaggle."""
    job = Path(job)
    metadata = job / remote.REMOTE_METADATA
    state = remote._read(metadata)
    if not can_reset_unlaunched_session(state):
        raise KaggleSessionError("Only an unlaunched Kaggle session can be reset.")
    identifier = remote._read(job / "instance.json")["id"]
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise KaggleSessionError("Invalid Kaggle training instance")
    _delete_secret(identifier)
    # Keep private data, notebook and all local/portable checkpoints.
    state["released"] = True
    remote._write(metadata, state)


def _create_session(job, state, identifier):
    from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest
    from kagglesdk.common.types.operations_service import GetOperationRequest
    metadata = job / remote.REMOTE_METADATA
    if state.get("session_id") and _read_secret(identifier):
        return
    try:
        with _sdk() as client:
            if not state.get("operation"):
                if state.get("session_requested"):
                    raise KaggleSessionError("Previous session creation is unconfirmed. Stop it in Kaggle, then use "
                                             "Reset failed Kaggle allocation in the queue before Retry.")
                request = ApiCreateKernelSessionRequest()
                request.slug = state["kernel_reference"]
                request.language = "python"
                request.kernel_type = "notebook"
                request.machine_shape = "NvidiaTeslaT4"
                request.enable_internet = True
                state["session_requested"] = True
                remote._write(metadata, state)
                operation = client.kernels.kernels_api_client.create_kernel_session(request)
                state["operation"] = operation.name
                remote._write(metadata, state)
            else:
                request = GetOperationRequest()
                request.name = state["operation"]
                operation = client.common.operations_client.get_operation(request)
            session_id, candidates = _operation_details(operation)
            deadline = time.monotonic() + 600
            while not operation.done:
                if not operation.name or time.monotonic() >= deadline:
                    raise KaggleSessionError("Kaggle session allocation is not yet confirmed; Retry will reconnect.")
                time.sleep(3)
                request = GetOperationRequest()
                request.name = operation.name
                operation = client.common.operations_client.get_operation(request)
                updated_id, updated_candidates = _operation_details(operation)
                if updated_id and session_id and updated_id != session_id:
                    raise KaggleSessionError("Kaggle returned inconsistent session identifiers; check active sessions.")
                session_id = updated_id or session_id
                candidates = list(dict.fromkeys(updated_candidates + candidates))
            error = getattr(operation, "error", None)
            code = getattr(error, "code", 0)
            if code or getattr(error, "message", ""):
                state.update(session_requested=False, released=True)
                remote._write(metadata, state)
                suffix = f" (operation code {code})" if isinstance(code, int) and code else ""
                raise KaggleSessionError("Kaggle rejected interactive session allocation" + suffix
                                         + "; check GPU quota and account.")
            if session_id:
                state["session_id"] = session_id
                remote._write(metadata, state)
            if not session_id or not candidates:
                if session_id:
                    _release(job, state, identifier)
                detail = ("session ID present" if session_id else "session ID missing")
                detail += ", valid Jupyter URL present" if candidates else ", valid Jupyter URL missing"
                raise KaggleSessionError(f"Kaggle did not return a usable interactive Jupyter session ({detail}). "
                    + ("The allocated session was released; Retry is safe." if session_id else
                       "Stop any active session in Kaggle and use Reset failed Kaggle allocation before Retry."))
            _save_secret(identifier, candidates)
    except KaggleSessionError:
        raise
    except Exception as error:
        status = _session_http_status(error)
        # A definite rejection of the create call (not a failed poll) can be
        # retried. Ambiguous network/409 failures must retain submission intent.
        if (state.get("session_requested") and not state.get("operation")
                and not state.get("session_id") and status in (400, 401, 403, 404, 422, 429)):
            state.update(session_requested=False, released=True)
            remote._write(metadata, state)
        detail = f"HTTP {status}" if status is not None else type(error).__name__
        hints = {400: "Check notebook and accelerator settings.", 401: "Sign in to Kaggle again.",
                 403: "Check account permissions, GPU quota and active sessions.",
                 404: "Check the private notebook exists.", 409: "Check active sessions before retrying.",
                 422: "Check notebook and accelerator settings.", 429: "Check quota and rate limits."}
        raise KaggleSessionError(f"Kaggle interactive session request failed ({detail}). "
                                 + hints.get(status, "Check the account and active sessions.")) from None


class Jupyter:
    def __init__(self, base, token):
        import requests
        _endpoint(base)
        self.base = base.rstrip("/")
        self.token = token
        self.http = requests.Session()
        if token:
            self.http.headers["Authorization"] = "token " + token
        self.kernel = None

    def request(self, method, path, **kwargs):
        try:
            result = self.http.request(method, self.base + path, timeout=90,
                                       allow_redirects=False, **kwargs)
            if result.status_code == 404:
                return None
            if not 200 <= result.status_code < 300:
                raise KaggleSessionError(f"Kaggle Jupyter HTTP {result.status_code}")
            return result.json() if result.content else {}
        except KaggleSessionError:
            raise
        except Exception:
            raise KaggleSessionError("Kaggle Jupyter connection failed") from None

    def get(self, path, **params):
        return self.request("GET", "/api/contents/" + quote(path, safe="/"), params=params)

    def json(self, path):
        data = self.get(path, content=1)
        if data is None:
            return None
        value = data.get("content")
        if data.get("format") == "base64":
            value = base64.b64decode(value).decode("utf-8")
        return json.loads(value) if isinstance(value, str) else value

    def put(self, path, data):
        response = self.request("PUT", "/api/contents/" + quote(path, safe="/"),
            json=dict(type="file", format="base64", content=base64.b64encode(data).decode("ascii")))
        if response is None:
            raise KaggleSessionError("Kaggle Jupyter upload failed")

    def start(self, kernel_id=None):
        from jupyter_kernel_client import KernelClient
        logger = logging.Logger("paranam.kaggle.jupyter", level=logging.CRITICAL + 1)
        try:
            self.kernel = KernelClient(server_url=self.base, token=self.token,
                                              kernel_id=kernel_id, log=logger)
            self.kernel.start(timeout=90)
            self.kernel._own_kernel = False
            identifier = self.kernel.id
            if not isinstance(identifier, str) or not identifier:
                raise KaggleSessionError("Kaggle Jupyter returned no kernel ID")
            return identifier
        except Exception:
            raise KaggleSessionError("Kaggle Jupyter kernel could not be connected") from None

    def execute(self, code, *, timeout=300):
        try:
            reply = self.kernel.execute(code, timeout=timeout, stop_on_error=True)
        except Exception as error:
            # Never include arbitrary exception messages, URLs, or tracebacks:
            # the proxy connection contains private credentials.
            name = type(error).__name__
            detail = name if name in ("TimeoutError", "TimeoutExpired", "ConnectionError",
                                      "ReadTimeout", "WebSocketTimeoutException") else "kernel connection error"
            raise KaggleSessionError(f"Kaggle Jupyter cell failed ({detail})") from None
        if not isinstance(reply, dict):
            raise KaggleSessionError("Kaggle Jupyter cell returned an invalid reply")
        if reply.get("status") != "ok":
            name = reply.get("ename")
            known = ("AssertionError", "FileNotFoundError", "PermissionError", "OSError",
                     "RuntimeError", "ValueError", "TypeError", "NameError", "ImportError",
                     "MemoryError", "KeyboardInterrupt", "JSONDecodeError")
            detail = name if name in known else "aborted" if reply.get("status") == "aborted" else "execution error"
            raise KaggleSessionError(f"Kaggle Jupyter cell failed ({detail})")

    def close(self):
        if self.kernel is not None:
            try:
                self.kernel.stop(shutdown_kernel=False)
            except Exception:
                pass
        self.http.close()


def _connect(job, state, identifier):
    for base, token in _read_secret(identifier):
        connection = None
        try:
            connection = Jupyter(base, token)
            if connection.request("GET", "/api/kernels") is None:
                raise KaggleSessionError("Kaggle Jupyter kernel API unavailable")
            kernel_id = connection.start(state.get("control_kernel"))
            state["control_kernel"] = kernel_id
            remote._write(job / remote.REMOTE_METADATA, state)
            return connection
        except KaggleSessionError:
            if connection is not None:
                connection.close()
    raise KaggleSessionError("Kaggle Jupyter proxy is unavailable; Retry or stop the session in Kaggle.")


def _send_boundary_command(connection, prefix, directory):
    # The worker is a separate process: it needs a file, not execution on
    # the potentially stale or busy Jupyter control kernel. Prefer the
    # Contents API; keep the atomic cell path for servers that reject PUT
    # or when the work directory is still being prepared.
    path = prefix + "/work/command.json"
    command = {"action": "switch_device"}
    try:
        connection.put(path, json.dumps(command, separators=(",", ":")).encode("utf-8"))
        if connection.json(path) == command:
            return
    except (KaggleSessionError, OSError, ValueError):
        pass
    try:
        connection.execute(_pause_command_code(directory, "switch_device"))
    except KaggleSessionError as error:
        # A lost execute reply does not prove that the command failed.
        try:
            if connection.json(path) == command:
                return
        except (KaggleSessionError, OSError, ValueError):
            pass
        raise KaggleSessionError(
            f"Kaggle epoch-boundary pause request failed: {error}. "
            "The remote session was retained; use Retry to reconnect."
        ) from None


def _ensure_notebook(job, state):
    if state.get("notebook_saved"):
        return True
    metadata = job / remote.REMOTE_METADATA
    def dataset_status():
        try:
            return remote._poll_status("datasets", state["reference"])
        except RuntimeError as error:
            if getattr(error, "status", None) == 404 or remote._missing_dataset(error):
                return None
            raise

    if _action(job) in ("pause", "stop", "switch_device"):
        return False

    # The upload records its intent before the first API call. A rejected
    # request can leave that flag set without a dataset on Kaggle.
    status = dataset_status() if state.get("dataset_requested") else None
    if status in (None, "not_found") and not state.get("dataset_upload_accepted"):
        remote._progress(job, status="running", message="Uploading captures to a private Kaggle dataset")
        remote._upload_kaggle_package(job, state)
        status = None
    deadline = time.monotonic() + 1800
    while True:
        if _action(job) in ("pause", "stop", "switch_device"):
            return False
        if status is None:
            status = dataset_status()
        if status in ("ready", "complete", "completed"):
            break
        if status in ("error", "failed", "cancelled", "canceled") or time.monotonic() >= deadline:
            raise KaggleSessionError(
                f"The private Kaggle dataset did not become ready: {status or 'not visible'}."
            )
        time.sleep(8)
        status = None
    with tempfile.TemporaryDirectory(dir=job / "remote") as directory:
        folder = Path(directory)
        notebook = dict(nbformat=4, nbformat_minor=5, metadata={
            "kernelspec": {"display_name":"Python 3", "language":"python", "name":"python3"}},
            cells=[{"cell_type":"markdown","id":"paranam-job","metadata":{},
                    "source":["ParaNAM Trainer interactive GPU session. Training is controlled by the desktop application."]}])
        remote._write(folder / "train.ipynb", notebook)
        remote._write(folder / "kernel-metadata.json", {
            "id":state["kernel_reference"], "title":state["kernel_title"], "code_file":"train.ipynb",
            "language":"python", "kernel_type":"notebook", "is_private":True, "enable_internet":True,
            "enable_gpu":True, "enable_tpu":False, "machine_shape":"NvidiaTeslaT4",
            "docker_image_pinning_type":"latest", "dataset_sources":[state["reference"]]})
        if state.get("notebook_requested"):
            with tempfile.TemporaryDirectory(dir=job / "remote") as verify:
                remote._cli("kernels", "pull", state["kernel_reference"], "-p", verify, "-m")
                saved = remote._read(Path(verify) / "kernel-metadata.json")
                if (saved.get("id") != state["kernel_reference"] or saved.get("is_private") is not True
                        or saved.get("dataset_sources") != [state["reference"]]):
                    raise KaggleSessionError("Could not verify the private Kaggle notebook")
        else:
            state["notebook_requested"] = True
            remote._write(metadata, state)
            remote._cli("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "--no-run")
        state["notebook_saved"] = True
        remote._write(metadata, state)
    return True


def _upload(connection, prefix, directory, source, job):
    digest = hashlib.sha256()
    names = []
    with source.open("rb") as stream:
        while data := stream.read(4*1024**2):
            if _action(job) in ("pause", "stop", "switch_device"):
                return False
            name = f"checkpoint-part-{len(names):08d}"
            connection.put(prefix + "/" + name, data)
            names.append(name)
            digest.update(data)
    connection.execute(f"""
from pathlib import Path
import hashlib
root = Path({directory!r})
temporary = root / 'incoming-checkpoint.tmp'
digest = hashlib.sha256()
with temporary.open('wb') as out:
    for name in {names!r}:
        part = root / name
        data = part.read_bytes()
        digest.update(data)
        out.write(data)
        part.unlink()
assert digest.hexdigest() == {digest.hexdigest()!r}
temporary.replace(root / 'incoming-checkpoint.zip')
""")
    return True


def _decode_file_content(model):
    """Jupyter encodes files with encodebytes(), including MIME line breaks."""
    if not isinstance(model, dict) or model.get("format") != "base64":
        raise KaggleSessionError("Kaggle Jupyter returned an unexpected file format.")
    content = model.get("content")
    if not isinstance(content, str):
        raise KaggleSessionError("Kaggle Jupyter returned no file content.")
    try:
        # Strip only ASCII whitespace, not arbitrary invalid characters.
        # Keep strict alphabet/padding validation and archive checksums.
        encoded = content.encode("ascii").translate(None, b" \t\r\n\v\f")
        return base64.b64decode(encoded, validate=True)
    except (UnicodeError, ValueError, binascii.Error):
        raise KaggleSessionError("Kaggle Jupyter returned invalid Base64 file content.") from None


def _download(connection, prefix, directory, filename, target):
    # Bound Jupyter JSON/base64 transfers. The remote idle kernel writes
    # chunks and a checksum manifest, without exposing proxy credentials.
    connection.execute(f"""
from pathlib import Path
import hashlib, json
root = Path({directory!r})
source = root / {filename!r}
digest = hashlib.sha256()
parts = []
with source.open('rb') as stream:
    while data := stream.read(4*1024**2):
        name = f'download-part-{{len(parts):08d}}'
        (root / name).write_bytes(data)
        parts.append({{'name':name,'size':len(data),'sha256':hashlib.sha256(data).hexdigest()}})
        digest.update(data)
(root / 'download-manifest.json').write_text(json.dumps({{'parts':parts,'sha256':digest.hexdigest(),'size':source.stat().st_size}}))
""")
    manifest = connection.json(prefix + "/download-manifest.json")
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("parts"), list)
            or not manifest["parts"] or not isinstance(manifest.get("size"), int)
            or not re.fullmatch(r"[a-f0-9]{64}", str(manifest.get("sha256", "")))):
        raise KaggleSessionError("Kaggle returned an invalid download manifest.")
    partial = target.with_suffix(".partial")
    try:
        digest = hashlib.sha256()
        transferred = 0
        with partial.open("wb") as stream:
            for index, part in enumerate(manifest["parts"]):
                name = f"download-part-{index:08d}"
                if (not isinstance(part, dict) or part.get("name") != name
                        or not isinstance(part.get("size"), int)
                        or not 0 < part["size"] <= 4*1024**2
                        or not re.fullmatch(r"[a-f0-9]{64}", str(part.get("sha256", "")))):
                    raise KaggleSessionError("Kaggle returned an invalid download part manifest.")
                # A malformed or truncated response can be transient. Do not
                # write the chunk until both its size and checksum are verified.
                for attempt in range(3):
                    try:
                        data = connection.get(prefix + "/" + name, content=1, format="base64")
                        raw = _decode_file_content(data)
                        if len(raw) != part["size"] or hashlib.sha256(raw).hexdigest() != part["sha256"]:
                            raise KaggleSessionError("Kaggle download part checksum mismatch.")
                        break
                    except KaggleSessionError as error:
                        if attempt == 2:
                            raise KaggleSessionError(
                                f"Kaggle download failed for part {index+1}/{len(manifest['parts'])}: "
                                f"{error} The remote session was retained; use Retry to recover the checkpoint."
                            ) from None
                        time.sleep(attempt + 1)
                digest.update(raw)
                stream.write(raw)
                transferred += len(raw)
        if transferred != manifest["size"] or digest.hexdigest() != manifest["sha256"]:
            raise KaggleSessionError("Kaggle checkpoint download checksum failed")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    # The validated local file is already durable. A failed cleanup must not
    # invalidate it; the original remote archive is kept until session release.
    try:
        connection.execute(f"from pathlib import Path; root=Path({directory!r}); [p.unlink() for p in root.glob('download-part-*')]")
    except KaggleSessionError:
        pass


def _launch(directory, identifier, epochs):
    bootstrap = remote.BOOTSTRAP + f"""
import json
root = Path({directory!r})
try:
    inputs = Path('/kaggle/input')
    bundles = list(inputs.rglob({remote.INPUT!r}))
    if not bundles:
        bundles = [p.parent for p in inputs.rglob('instance-id.txt')
                   if p.read_text().strip() == {identifier!r}]
    if len(bundles) != 1:
        raise RuntimeError('The private ParaNAM training package is missing or ambiguous')
    checkpoint = root / 'incoming-checkpoint.zip'
    run_paranam(bundles[0], root / 'work', checkpoint=checkpoint if checkpoint.is_file() else None,
                expected_id={identifier!r}, epoch_target={epochs!r})
    status = 0
except BaseException:
    import traceback
    traceback.print_exc()
    status = 1
temporary = root / 'exit.tmp'
temporary.write_text(json.dumps({{'code':status}}))
temporary.replace(root / 'exit.json')
"""
    return f"""
from pathlib import Path
import json, subprocess, sys
root = Path({directory!r})
marker = root / 'launched.json'
if not marker.exists():
    (root / 'runner.py').write_text({bootstrap!r}, encoding='utf-8')
    with marker.open('x') as out:
        out.write('{{"starting":true}}')
    try:
        with (root / 'training.log').open('ab') as log:
            process = subprocess.Popen([sys.executable,str(root/'runner.py')], cwd=str(root),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        temporary = root / 'launched.tmp'
        temporary.write_text(json.dumps({{'pid':process.pid}}))
        temporary.replace(marker)
    except BaseException:
        (root/'exit.json').write_text('{{"code":1}}')
        raise
"""


def run(job, state):
    job = Path(job)
    identifier = remote._read(job / "instance.json")["id"]
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise KaggleSessionError("Invalid Kaggle training instance")
    metadata = job / remote.REMOTE_METADATA
    local = job / "remote"
    checkpoint = local / remote.KAGGLE_CHECKPOINT
    result = local / remote.RESULT
    if not state:
        instance = remote._read(job / "instance.json")
        user = instance.get("kaggle_username") or remote.kaggle_username()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", user, re.I):
            raise KaggleSessionError("Enter your Kaggle username before adding the job")
        generation = remote._read(job / "spec.json").get("kaggle_transfer_generation", "")
        suffix = "-" + generation if re.fullmatch(r"[a-f0-9]{8}", generation) else ""
        title = "paranam-" + identifier[:16] + suffix
        kernel = "paranam-train-" + identifier[:24] + suffix
        state.update(interactive=True, title=title, reference=f"{user}/{title}",
                     kernel_title=kernel, kernel_reference=f"{user}/{kernel}")
        remote._write(metadata, state)
    if state.get("checkpoint_downloaded") and not state.get("released"):
        _release(job, state, identifier)
        if state.get("final_result_downloaded"):
            remote.import_result(job, result)
        else:
            remote._progress(job, status=state.get("boundary_status","paused"),
                             message="Kaggle checkpoint saved locally; GPU released", resume_available=True)
        return
    if state.get("released"):
        for key in ("operation","session_id","session_requested","control_kernel","contents_prefix",
                    "launched","launch_requested","checkpoint_downloaded","completed_checkpoint_downloaded","final_result_downloaded","boundary_status","pending_boundary_action"):
            state.pop(key, None)
        state["released"] = False
        remote._write(metadata, state)
        (job / "remote-output.log").unlink(missing_ok=True)
    connection = None
    try:
        if not _ensure_notebook(job, state):
            remote._progress(job, status="stopped" if _action(job) == "stop" else "paused",
                             message="Kaggle paused before session allocation")
            return
        if not state.get("session_requested") and _action(job) in ("pause", "stop", "switch_device"):
            remote._progress(job, status="stopped" if _action(job) == "stop" else "paused",
                             message="Kaggle paused before session allocation")
            return
        remote._progress(job, status="running", message="Allocating interactive Kaggle GPU")
        _create_session(job, state, identifier)
        connection = _connect(job, state, identifier)
        directory = "/kaggle/working/paranam-" + identifier
        prefix = state.get("contents_prefix")
        if not prefix:
            connection.execute(f"from pathlib import Path; p=Path({directory!r}); p.mkdir(parents=True,exist_ok=True); (p/'location.json').write_text('{{}}')")
            for possible in ("paranam-"+identifier, "working/paranam-"+identifier, "kaggle/working/paranam-"+identifier):
                if connection.json(possible + "/location.json") is not None:
                    prefix = possible
                    break
            if not prefix:
                raise KaggleSessionError("The Kaggle Jupyter file API cannot locate its working directory")
            state["contents_prefix"] = prefix
            remote._write(metadata, state)
        if not connection.json(prefix + "/launched.json"):
            if state.get("launched") or state.get("launch_requested"):
                raise KaggleSessionError("The running Kaggle session lost its launch marker; refusing to restart training.")
            if _action(job) in ("pause", "stop", "switch_device"):
                _release(job, state, identifier)
                remote._progress(job, status="stopped" if _action(job) == "stop" else "paused",
                                 message="Kaggle paused before training; GPU released")
                return
            source = checkpoint if checkpoint.is_file() else local / "colab-checkpoint.zip"
            if source.is_file():
                with zipfile.ZipFile(source) as archive:
                    _checkpoint_entries(archive, identifier)
                    if archive.testzip() is not None:
                        raise KaggleSessionError("Saved checkpoint is corrupt")
                if not _upload(connection, prefix, directory, source, job):
                    _release(job, state, identifier)
                    remote._progress(job, status="stopped" if _action(job) == "stop" else "paused",
                                     message="Kaggle paused before launch; GPU released")
                    return
            spec = remote._read(job / "spec.json")
            state["launch_requested"] = True
            remote._write(metadata, state)
            connection.execute(_launch(directory, identifier, int(spec["preferences"]["epochs"])))
        state["launched"] = True
        remote._write(metadata, state)
        sent = None
        boundary_failures = 0
        log_at = 0.
        def fetch_log():
            try:
                data = connection.get(prefix + "/training.log", content=0)
                if data and (data.get("size") or 0) <= 4*1024**2:
                    log = connection.get(prefix + "/training.log", content=1, format="base64")
                    remote.sync_remote_log(job, _decode_file_content(log).decode("utf-8", errors="replace"))
            except Exception:
                pass

        while True:
            progress = connection.json(prefix + "/work/progress.json")
            if progress:
                remote.report_remote_metrics(job, progress, "Kaggle")
            if time.monotonic() >= log_at:
                fetch_log()
                log_at = time.monotonic() + 12
            ended = connection.json(prefix + "/exit.json")
            if ended is not None:
                # The child may have finished between the progress and exit
                # requests. Re-read its final state before classifying it.
                progress = connection.json(prefix + "/work/progress.json")
                if progress:
                    remote.report_remote_metrics(job, progress, "Kaggle")
                fetch_log()
                if ended.get("code") != 0 or not progress or progress.get("status") not in ("paused","completed"):
                    raise KaggleSessionError("Kaggle training failed; the session was retained to protect its checkpoint. Inspect the worker log and Kaggle notebook.")
                remote._progress(job, status="running", message="Downloading complete Kaggle checkpoint")
                # Packaging can take longer than a normal control cell,
                # especially when retaining optimizer states for many members.
                # Reconnect once if the long-lived kernel connection failed.
                try:
                    connection.execute(_checkpoint_code(directory), timeout=900)
                except KaggleSessionError:
                    connection.close()
                    connection = None
                    try:
                        connection = _connect(job, state, identifier)
                        connection.execute(_checkpoint_code(directory), timeout=900)
                    except KaggleSessionError as error:
                        raise KaggleSessionError(
                            f"Kaggle checkpoint packaging failed: {error}. "
                            "The remote session was retained; use Retry to recover the checkpoint."
                        ) from None
                temporary = checkpoint.with_suffix(".verified.tmp")
                try:
                    try:
                        _download(connection, prefix, directory, "colab-checkpoint.zip", temporary)
                    except KaggleSessionError as error:
                        raise KaggleSessionError(
                            f"Kaggle checkpoint transfer failed: {error}. "
                            "The remote session was retained; use Retry to recover the checkpoint."
                        ) from None
                    with zipfile.ZipFile(temporary) as archive:
                        _checkpoint_entries(archive, identifier)
                        if archive.testzip() is not None:
                            raise KaggleSessionError("Kaggle checkpoint ZIP checksum failed")
                    temporary.replace(checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
                completed = progress["status"] == "completed"
                if completed:
                    _download(connection, prefix, directory, "work/" + remote.RESULT, result)
                    state["final_result_downloaded"] = True
                state.update(checkpoint_downloaded=True, completed_checkpoint_downloaded=completed,
                             boundary_status="stopped" if (state.get("pending_boundary_action") == "stop" or _action(job) == "stop") and not completed else "paused")
                remote._write(metadata, state)
                _release(job, state, identifier)
                if completed:
                    remote.import_result(job, result)
                else:
                    remote._progress(job, status=state["boundary_status"],
                                     message="Kaggle checkpoint saved locally; GPU released", resume_available=True)
                return
            action = _action(job)
            if action in ("pause","switch_device","stop") and action != sent:
                # The local worker's pause command stops at a batch boundary.
                # All Kaggle requests must wait for a complete epoch, including
                # the first epoch, so a portable checkpoint always exists.
                state["pending_boundary_action"] = action
                remote._write(metadata, state)
                try:
                    _send_boundary_command(connection, prefix, directory)
                except KaggleSessionError:
                    # Check exit/progress again before retrying. The worker may
                    # already have reached its boundary despite a lost reply.
                    boundary_failures += 1
                    if boundary_failures >= 3:
                        raise
                    remote._progress(job, status="running", message="Retrying Kaggle epoch-boundary pause request")
                else:
                    boundary_failures = 0
                    sent = action
                    remote._progress(job, status="running", message="Waiting for Kaggle checkpoint boundary")
            time.sleep(3)
    finally:
        if connection is not None:
            connection.close()
