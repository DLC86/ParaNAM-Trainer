"""Standalone Windows publisher signer. No repository checkout at runtime."""
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import webbrowser

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import sign_draft_release as core
import release_auth as auth

APP = "ParaNAM Release Signer"
KEY_DEFAULT = Path.home() / ".paranam-signing" / "private_key.pem"
REPO = "DLC86/ParaNAM-Trainer"
PUBLIC_KEY = auth.PUBLIC_KEY
AUTH = {"verify_asset": auth.verify_asset}


def gh_executable():
    if getattr(sys, "frozen", False):
        path = Path(sys._MEIPASS) / "gh.exe"
        if not path.is_file():
            raise ValueError("The bundled GitHub CLI is missing. Do not use this executable.")
        return str(path)
    path = shutil.which("gh")
    if not path:
        raise ValueError("GitHub CLI is required when running from source.")
    return path


def gh_environment(interactive=False):
    # Use an isolated local GitHub CLI profile; never use arbitrary inherited
    # credentials, alternate hosts, or a program found in the working directory.
    env = os.environ.copy()
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN",
                 "GITHUB_ENTERPRISE_TOKEN", "GH_CONFIG_DIR", "GH_DEBUG",
                 "GH_REPO", "GH_PROMPT_DISABLED", "GH_BROWSER", "BROWSER"):
        env.pop(name, None)
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ParaNAM Release Signer"
    env.update(GH_HOST="github.com", GH_CONFIG_DIR=str(root / "github"),
               GH_NO_UPDATE_NOTIFIER="1", GH_NO_EXTENSION_UPDATE_NOTIFIER="1",
               GH_NO_TELEMETRY="1")
    if not interactive:
        env["GH_PROMPT_DISABLED"] = "1"
    return env


def gh(*args, **kwargs):
    if "stdout" not in kwargs:
        kwargs["stdout"] = subprocess.PIPE
    kwargs.setdefault("stderr", subprocess.PIPE)
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.run([gh_executable(), *args], env=gh_environment(),
                              check=True, **kwargs)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or b"").decode("utf-8", errors="replace").strip()
        raise ValueError(f"GitHub operation failed ({error.returncode}): {detail[-2000:]}") from None


def login():
    # A browser/device login uses a one-time console only for the device code.
    # No shell command or private signing key is involved.
    options = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {}
    subprocess.run([gh_executable(), "auth", "login", "--hostname", "github.com",
                    "--web", "--clipboard", "--git-protocol", "https",
                    "--skip-ssh-key"], env=gh_environment(interactive=True),
                   check=True, **options)
    return account()


def account():
    return core.api("user")["login"]


def workflow_for(tag, override=""):
    if not core.TAG_PATTERN.fullmatch(tag):
        raise ValueError("Invalid version tag")
    name = override.strip() or f"release-v{tag[1:].replace('.', '')}-draft.yml"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.ya?ml", name):
        raise ValueError("Invalid release workflow filename")
    return ".github/workflows/" + name


def verify_source_key(commit):
    """Treat the remote source strictly as data; never import or execute it."""
    document = core.api(f"repos/{REPO}/contents/paranam/release_auth.py?ref={commit}")
    if document.get("encoding") != "base64" or document.get("size", 0) > 65536:
        raise ValueError("Cannot verify the pinned key in the selected source")
    tree = ast.parse(base64.b64decode(document["content"]).decode("utf-8"))
    values = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PUBLIC_KEY"
                                               for t in node.targets):
            values.append(ast.literal_eval(node.value))
    if values != [PUBLIC_KEY]:
        raise ValueError("Selected trainer source does not contain this publisher key")


def sign_manifest(key_path, password, version, records, output):
    # The PEM is opened only here, after the verified snapshot is approved.
    # It is never passed to a child process or read by the GitHub client.
    key = serialization.load_pem_private_key(Path(key_path).read_bytes(),
                                             password=password.encode("utf-8"))
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Expected an encrypted Ed25519 private key")
    public = base64.b64encode(key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    if public != PUBLIC_KEY:
        raise ValueError("Private key does not match the pinned publisher key")
    assets = {name: {"size": asset["size"], "digest": asset["digest"]}
              for name, asset in records.items()}
    payload = json.dumps({"schema": 1, "repository": REPO, "version": version,
                          "assets": assets}, sort_keys=True, separators=(",", ":")).encode()
    output.write_text(json.dumps({"payload": base64.b64encode(payload).decode(),
                                 "signature": base64.b64encode(key.sign(payload)).decode()}),
                      encoding="utf-8")
    core.verify_manifest(output, version, records, AUTH)


def process(tag, key_path, workflow_override, verify_only, log, approve, password):
    if auth.REPOSITORY != REPO or len(base64.b64decode(PUBLIC_KEY, validate=True)) != 32:
        raise ValueError("Invalid pinned publisher key")
    who = account()
    log(f"GitHub account: {who}")
    pages = core.api(f"repos/{REPO}/releases?per_page=100", "--paginate", "--slurp")
    draft = core.select_draft([r for page in pages for r in page], tag or None)
    tag = draft["tag_name"]
    release_id = draft["id"]
    commit = draft["target_commitish"]
    workflow = workflow_for(tag, workflow_override)
    records, old = core.snapshot(release_id, commit, tag)
    build = core.check_build(commit, workflow)
    branch, run_id = build
    verify_source_key(commit)
    log(f"Draft {tag} | build {run_id}")
    log(f"Source commit: {commit}")
    log(f"Source branch: {branch}")
    log("Downloading and verifying the five installers. This may take a few minutes.")
    if not verify_only and not Path(key_path).is_file():
        raise ValueError("Select your encrypted private key PEM file first.")

    def recheck(manifest):
        if (core.check_build(commit, workflow) != build
                or core.snapshot(release_id, commit, tag) != (records, manifest)):
            raise ValueError("The draft or build changed. Do not publish; verify again.")

    with tempfile.TemporaryDirectory(prefix="paranam-signer-") as directory:
        folder = Path(directory)
        for i, (name, asset) in enumerate(sorted(records.items()), 1):
            log(f"[{i}/5] {name} ({asset['size'] / 1048576:.1f} MiB)")
            path = folder / name
            core.download_asset(asset, path)
            gh("attestation", "verify", str(path), "--repo", REPO,
               "--signer-workflow", f"{REPO}/{workflow}",
               "--source-digest", commit, "--source-ref", f"refs/heads/{branch}",
               "--deny-self-hosted-runners")
            log("    SHA-256 and build attestation verified")
            # No need to keep multi-gigabyte installer files after verification:
            # the signed snapshot binds their hashes and asset IDs.
            path.unlink()
        recheck(old)
        if verify_only:
            return f"{tag}: all five installers verified. No changes made."
        if old and old["size"] <= 65536:
            previous = folder / "existing-manifest.json"
            core.download_asset(old, previous)
            try:
                core.verify_manifest(previous, tag[1:], records, AUTH)
            except (ValueError, KeyError, TypeError):
                log("The old manifest does not match this draft.")
            else:
                recheck(old)
                return f"{tag}: existing signature is valid. Nothing to upload."
        if not approve(tag, commit, run_id, records):
            return "Signing cancelled. Nothing uploaded."
        secret = password()
        if secret is None:
            return "Signing cancelled. Nothing uploaded."
        output = folder / core.MANIFEST
        try:
            sign_manifest(key_path, secret, tag[1:], records, output)
        finally:
            del secret
        recheck(old)
        log("Uploading only the signed manifest ...")
        command = ["release", "upload", tag, str(output), "--repo", REPO]
        if old:
            command.append("--clobber")
        gh(*command)
        after, uploaded = core.snapshot(release_id, commit, tag)
        if (after != records or not uploaded or uploaded["size"] != output.stat().st_size
                or uploaded["digest"] != core.local_digest(output)):
            raise ValueError("Uploaded manifest or installer set changed. Do not publish; retry.")
        received = folder / "uploaded-manifest.json"
        core.download_asset(uploaded, received)
        core.verify_manifest(received, tag[1:], records, AUTH)
        recheck(uploaded)
        return f"{tag}: signed manifest uploaded and verified. Draft is NOT published."


class Approval(simpledialog.Dialog):
    def __init__(self, parent, tag, commit, run_id, records):
        self.tag, self.commit, self.run_id, self.records = tag, commit, run_id, records
        self.result = False
        super().__init__(parent, "Approve verified release")

    def body(self, frame):
        ttk.Label(frame, text=f"Approve {self.tag}", font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(frame, text="All five installer hashes and GitHub build attestations passed.").pack(anchor="w", pady=6)
        ttk.Label(frame, text="Source commit:").pack(anchor="w")
        commit_box = ttk.Entry(frame, width=48)
        commit_box.insert(0, self.commit)
        commit_box.configure(state="readonly")
        commit_box.pack(fill="x")
        ttk.Button(frame, text="Review source on GitHub",
                   command=lambda: webbrowser.open(f"https://github.com/{REPO}/commit/{self.commit}")).pack(anchor="w", pady=4)
        ttk.Button(frame, text="Open successful build",
                   command=lambda: webbrowser.open(f"https://github.com/{REPO}/actions/runs/{self.run_id}")).pack(anchor="w")
        ttk.Label(frame, text="Confirm that this is the source you intended to release.\n"
                              "GitHub attestations prove origin, not that the source is safe.",
                  wraplength=480).pack(anchor="w", pady=10)
        self.confirm = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="I trust and approve this source commit",
                        variable=self.confirm).pack(anchor="w")
        return commit_box

    def validate(self):
        return self.confirm.get()

    def apply(self):
        self.result = True


class App:
    def __init__(self, root):
        self.root, self.events, self.busy = root, queue.Queue(), False
        root.title(APP)
        root.geometry("720x530")
        root.minsize(630, 460)
        root.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text=APP, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(panel, text="Sign verified GitHub drafts with your local Ed25519 key.").pack(anchor="w", pady=(1, 15))
        self.account_text = tk.StringVar(value="GitHub: not checked")
        account_row = ttk.Frame(panel)
        account_row.pack(fill="x")
        ttk.Label(account_row, textvariable=self.account_text).pack(side="left")
        self.login_button = ttk.Button(account_row, text="Sign in to GitHub", command=self.start_login)
        self.login_button.pack(side="right")
        fields = ttk.Frame(panel)
        fields.pack(fill="x", pady=12)
        fields.columnconfigure(1, weight=1)
        self.key = tk.StringVar(value=str(KEY_DEFAULT))
        self.tag = tk.StringVar()
        self.workflow = tk.StringVar()
        ttk.Label(fields, text="Private key").grid(row=0, column=0, sticky="w", padx=(0, 9), pady=4)
        ttk.Entry(fields, textvariable=self.key).grid(row=0, column=1, sticky="ew")
        ttk.Button(fields, text="Browse", command=self.browse).grid(row=0, column=2, padx=(8, 0))
        ttk.Label(fields, text="Draft version").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(fields, textvariable=self.tag).grid(row=1, column=1, sticky="ew")
        ttk.Label(fields, text="Blank = latest").grid(row=1, column=2, padx=(8, 0))
        ttk.Label(fields, text="Workflow override").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(fields, textvariable=self.workflow).grid(row=2, column=1, sticky="ew")
        ttk.Label(fields, text="Normally blank").grid(row=2, column=2, padx=(8, 0))
        actions = ttk.Frame(panel)
        actions.pack(fill="x")
        self.sign_button = ttk.Button(actions, text="Verify & sign draft", command=lambda: self.start(False))
        self.sign_button.pack(side="left")
        self.verify_button = ttk.Button(actions, text="Verify only", command=lambda: self.start(True))
        self.verify_button.pack(side="left", padx=8)
        ttk.Button(actions, text="Open GitHub releases",
                   command=lambda: webbrowser.open(f"https://github.com/{REPO}/releases")).pack(side="right")
        self.progress = ttk.Progressbar(panel, mode="indeterminate")
        self.progress.pack(fill="x", pady=12)
        log_frame = ttk.Frame(panel)
        log_frame.pack(fill="both", expand=True)
        self.log_box = tk.Text(log_frame, height=10, wrap="word", state="disabled", font=("Consolas", 10))
        bar = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log_box.pack(side="left", fill="both", expand=True)
        ttk.Label(panel, text="The key and passphrase stay on this PC. Drafts are never published automatically.").pack(anchor="w", pady=(9, 0))
        root.after(100, self.poll)
        self.launch(self.check_login)

    def browse(self):
        path = filedialog.askopenfilename(parent=self.root, title="Encrypted Ed25519 private key",
                                           filetypes=[("PEM files", "*.pem"), ("All files", "*.*")])
        if path:
            self.key.set(path)

    def log(self, text):
        self.events.put(("log", text))

    def ask(self, kind, *args):
        reply = queue.Queue(maxsize=1)
        self.events.put((kind, args, reply))
        return reply.get()

    def check_login(self):
        try:
            self.events.put(("account", account()))
        except Exception:
            self.events.put(("account", None))

    def start_login(self):
        def work():
            self.log("Complete the one-time GitHub browser/device login in the window that opens.")
            self.events.put(("account", login()))
        self.launch(work)

    def start(self, verify_only):
        tag, key, workflow = self.tag.get().strip(), self.key.get().strip(), self.workflow.get()
        def work():
            result = process(tag, key, workflow, verify_only, self.log,
                             lambda *a: self.ask("approval", *a),
                             lambda: self.ask("password"))
            self.events.put(("result", result))
        self.launch(work)

    def launch(self, fn):
        if self.busy:
            return
        self.busy = True
        for button in (self.sign_button, self.verify_button, self.login_button):
            button.configure(state="disabled")
        self.progress.start(12)
        def run():
            try:
                fn()
            except Exception as error:
                self.events.put(("error", str(error)))
            finally:
                self.events.put(("done",))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind in ("log", "error", "result"):
                    self.log_box.configure(state="normal")
                    self.log_box.insert("end", event[1] + "\n")
                    self.log_box.see("end")
                    self.log_box.configure(state="disabled")
                    if kind == "error":
                        messagebox.showerror(APP, event[1], parent=self.root)
                    elif kind == "result":
                        messagebox.showinfo(APP, event[1], parent=self.root)
                elif kind == "account":
                    self.account_text.set("GitHub: " + (event[1] or "sign in required"))
                elif kind == "approval":
                    event[2].put(bool(Approval(self.root, *event[1]).result))
                elif kind == "password":
                    event[2].put(simpledialog.askstring(APP, "Private key passphrase:",
                                                         show="*", parent=self.root))
                elif kind == "done":
                    self.busy = False
                    self.progress.stop()
                    for button in (self.sign_button, self.verify_button, self.login_button):
                        button.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo(APP, "An operation is running. Close it when it finishes.", parent=self.root)
        else:
            self.root.destroy()


def self_test():
    assert auth.REPOSITORY == REPO
    assert len(base64.b64decode(PUBLIC_KEY, validate=True)) == 32
    assert hashlib.sha256(base64.b64decode(PUBLIC_KEY)).hexdigest() == (
        "3149447057dd6718ff6fee054ffb8e2e471cf5da29e8da09c86917144eb19e27")
    gh("--version")
    help_text = gh("attestation", "verify", "--help").stdout.decode("utf-8")
    for option in ("--source-digest", "--source-ref", "--signer-workflow", "--deny-self-hosted-runners"):
        assert option in help_text
    # Exercise tkinter initialization in the frozen executable.
    root = tk.Tk()
    root.withdraw()
    root.update()
    root.destroy()


if __name__ == "__main__":
    core.gh = gh
    if "--self-test" in sys.argv:
        try:
            self_test()
        except Exception:
            sys.exit(1)
        sys.exit(0)
    root = tk.Tk()
    App(root)
    root.mainloop()
