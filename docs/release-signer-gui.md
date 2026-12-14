# ParaNAM Release Signer for Windows

The signer is a separate, portable Windows x64 executable. It embeds Python,
the signing implementation, the pinned publisher public key and GitHub CLI.
No local repository clone, Python installation or separate GitHub CLI
installation is required. There is no automatic self-update.

## First use

Download the ZIP artifact named **ParaNAM-Release-Signer-Windows-x64** from
the successful **ParaNAM Release Signer (Windows)** workflow, inspect its
source and provenance, and extract the EXE to a trusted local folder.
Compare its SHA-256 against the independently reviewed build output.
Keep a trusted copy; do not download and execute a fresh signer for every
release. This bootstrap is important: an untrusted signer could steal your
private key. GitHub provenance is not an independent publisher signature
for the signer itself. The executable is not Authenticode-signed.

Open the EXE. Click **Sign in to GitHub** once and complete GitHub's browser
device authorization. A temporary console displays the device code; you
do not need to type a command. The GitHub CLI retains its authentication
in a separate local profile, using the system credential store when
available. Use a trusted Windows account and do not share the profile.

The default key path is the encrypted private_key.pem under
$HOME/.paranam-signing. Use Browse if yours is elsewhere.

## Every release

1. Let the trainer's full tests and draft-release workflow finish successfully.
2. Open the signer and click **Verify & sign draft**. The highest stable draft
   is selected automatically; an explicit version is optional.
3. Review the source commit and approve it, then enter your private-key
   passphrase. If the signature is already valid, no passphrase is needed.
4. After the signer reports a verified upload, publish the draft on GitHub.

The signer downloads the five expected platform installers one at a time,
checks size and SHA-256, verifies GitHub-hosted build attestations against the
repository, exact source commit, branch and expected release workflow, and
checks the successful CI runs. The installer files are discarded after
verification. It checks the source's pinned key by parsing source as data;
it does not execute remotely fetched code. It refuses to sign a stale
draft, a changed asset set, missing attestations or an incorrect key. It
rechecks the snapshot before and after upload and never publishes a release.
No private key or passphrase is transferred to GitHub or passed to GitHub CLI.
GitHub authentication does not protect against a maliciously altered source;
the maintainer must approve the actual intended commit independently.

Use **Verify only** to check assets without signing. An optional workflow
filename accommodates future workflow naming changes (only use the trusted
release workflow). The five-platform asset naming convention and signature
protocol must remain compatible with this signer. Rebuild the signer only
when required, such as a key rotation, security update or protocol change.

Do not run a release rebuild or edit/publish the draft concurrently with
signing. Re-run signing if the assets change. A stale manifest is not valid
for changed installers. The signer requires the draft target to be the exact
successful build commit; documentation-only advances may require rebuilding.
The signer is separate from Apple Developer ID and notarization.

For the first trusted copy, inspect the source and build it in a trusted
environment if you cannot independently trust the GitHub build. A local
encrypted key on an Internet-connected PC is locally held, not a fully
air-gapped signer. For a strict offline environment, use the manual signing
procedure on an isolated machine.
