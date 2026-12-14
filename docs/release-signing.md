# Release signing

Automatic installation requires a release manifest signed by an independently
controlled Ed25519 key. Until a public key is pinned, update notifications
continue to work, but installers must be obtained manually. This does not
replace Apple Developer ID signing or notarization.

On an offline or otherwise trusted signing machine, create an encrypted key
outside the repository (for example with `openssl genpkey -algorithm ED25519
-aes-256-cbc -out /secure/location/paranam-release-key.pem`).
Keep the private key and passphrase outside GitHub and back them up securely.
Use `packaging/sign_release_manifest.py` with the final installers, the release
version, the key path, and `--output release-manifest.json`. The script prints
the corresponding raw public key in base64. Pin it in
`paranam/release_auth.py` in a trusted source/build; independently verify its
fingerprint before distribution. Upload the signed manifest only after verifying
the final release installers against the build provenance.

Do not replace installer assets after signing without generating a new manifest.
A missing or invalid signature disables automatic installation. Older installed
versions without signature verification cannot be retroactively protected; users
must obtain the first trusted build manually. Key rotation requires a separate
trusted application release or a carefully designed authenticated transition.
