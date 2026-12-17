#!/usr/bin/env bash
set -euo pipefail
if [[ -z "${APPLE_CERTIFICATE_P12:-}" && -z "${APPLE_SIGNING_IDENTITY:-}" && -z "${APPLE_TEAM_ID:-}" && -z "${APPLE_CERTIFICATE_PASSWORD:-}" && -z "${APPLE_APP_PASSWORD:-}" && -z "${APPLE_ID:-}" ]]; then
  echo "Apple Developer ID not configured; producing ad-hoc build."
  exit 0
fi
: "${APPLE_CERTIFICATE_P12:?missing certificate}"
: "${APPLE_CERTIFICATE_PASSWORD:?missing certificate password}"
: "${APPLE_ID:?missing Apple ID}"
: "${APPLE_APP_PASSWORD:?missing app-specific password}"
: "${APPLE_TEAM_ID:?missing team ID}"
: "${APPLE_SIGNING_IDENTITY:?missing identity}"
[[ "$APPLE_TEAM_ID" =~ ^[A-Z0-9]{10}$ ]]
[[ "$APPLE_SIGNING_IDENTITY" == "Developer ID Application:"* ]]
umask 077
cert="$RUNNER_TEMP/paranam-signing.p12"
keychain="$RUNNER_TEMP/paranam-signing.keychain-db"
password="$(openssl rand -hex 32)"
echo "::add-mask::$password"
printf '%s' "$APPLE_CERTIFICATE_P12" | base64 -D > "$cert"
security create-keychain -p "$password" "$keychain"
security set-keychain-settings -lut 21600 "$keychain"
security unlock-keychain -p "$password" "$keychain"
security import "$cert" -P "$APPLE_CERTIFICATE_PASSWORD" -T /usr/bin/codesign -t cert -f pkcs12 -k "$keychain"
rm -f "$cert"
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain"
security list-keychains -d user -s "$keychain" "$HOME/Library/Keychains/login.keychain-db"
security find-identity -v -p codesigning "$keychain"
xcrun notarytool store-credentials paranam-notary --keychain "$keychain" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD"
{
  printf 'PARANAM_CODESIGN_IDENTITY=%s\n' "$APPLE_SIGNING_IDENTITY"
  printf 'PARANAM_NOTARY_PROFILE=%s\n' paranam-notary
  printf 'PARANAM_NOTARY_KEYCHAIN=%s\n' "$keychain"
} >> "$GITHUB_ENV"
