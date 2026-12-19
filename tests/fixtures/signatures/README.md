# CMS signature fixtures

Small CMS (PKCS#7) SignedData blobs used by the signature verification tests.
The RSA PKCS#1 v1.5 and ECDSA blobs were generated with the `openssl cms -sign`
command line tool over short synthetic content, using throwaway key pairs created for the purpose. No
third-party documents, certificates or keys are involved.

| File | Signature | Digest | Signer certificate |
|---|---|---|---|
| `rsa_sha256_round_trip.cms` | RSA PKCS#1 v1.5 (2048-bit), content attached | SHA-256 | self-signed, subject `CN=pdf_oxide test signer` |
| `rsa_sha256_round_trip_tampered.cms` | the same blob with one content byte changed after signing | SHA-256 | same |
| `rsa_sha256_detached.cms` | RSA PKCS#1 v1.5, detached | SHA-256 | self-signed test signer |
| `rsa_sha256_detached_content.bin` | the content the detached blob signs | | |
| `ecdsa_p256_sha256_detached.cms` | ECDSA over P-256, detached | SHA-256 | self-signed, subject `CN=Synthetic EC Signer` |
| `ecdsa_p384_sha384_detached.cms` | ECDSA over P-384, detached | SHA-384 | self-signed, synthetic subject |
| `ecdsa_p256_sha384_detached.cms` | ECDSA over P-256, detached | SHA-384 | self-signed, synthetic subject |
| `ecdsa_p256_sha512_detached.cms` | ECDSA over P-256, detached | SHA-512 | self-signed, synthetic subject |
| `ecdsa_p384_sha256_detached.cms` | ECDSA over P-384, detached | SHA-256 | self-signed, synthetic subject |
| `ecdsa_p384_sha512_detached.cms` | ECDSA over P-384, detached | SHA-512 | self-signed, synthetic subject |
| `ecdsa_p521_sha512_detached.cms` | ECDSA over P-521 (a curve the verifier does not apply), detached | SHA-512 | self-signed, subject `CN=Synthetic EC P-521 Signer` |
| `ecdsa_p256_sha512_detached_tampered.cms` | the P-256 / SHA-512 blob with the last signature byte flipped | SHA-512 | same |
| `ecdsa_p384_sha256_detached_tampered.cms` | the P-384 / SHA-256 blob with the last signature byte flipped | SHA-256 | same |
| `rsa_pss_sha256_detached.cms` | RSA-PSS (2048-bit, MGF1 and salt length from the digest), detached | SHA-256 | self-signed, subject `CN=Synthetic PSS Signer` |
| `rsa_pss_sha384_detached.cms` | RSA-PSS, detached | SHA-384 | same |
| `rsa_pss_sha512_detached.cms` | RSA-PSS, detached | SHA-512 | same |
| `rsa_pss_sha256_detached_tampered.cms` | the RSA-PSS / SHA-256 blob with the last signature byte flipped | SHA-256 | same |
| `rsa_pss_detached_content.bin` | the content the RSA-PSS detached blobs sign | | |
| `rsa_pss_sha256_salt20_detached.cms` | RSA-PSS with a salt of 20 bytes (not the digest length), detached; the signature is valid | SHA-256 | same |

Each certificate is its own issuer, so these fixtures exercise the signer
signature and message-digest checks, not chain building.

The ECDSA pairings were generated with `openssl ecparam` (curves `prime256v1` and
`secp384r1`), `openssl req -x509` for the self-signed certificate, and
`openssl cms -sign -binary -md <digest> -outform DER` over the single line
`pdf_oxide synthetic content signed for the ECDSA pairing fixtures`, detached.

The RSA-PSS blobs were made with the Python `cryptography` PKCS#7 builder
(`add_signer(..., rsa_padding=padding.PSS(mgf=MGF1(hash), salt_length=hash size))`,
detached, binary) over the single line
`pdf_oxide synthetic content signed for the RSA-PSS fixtures`, with a throwaway
2048-bit RSA key and a self-signed certificate made for the purpose (`openssl
cms` signs with PKCS#1 v1.5 whatever `-keyopt` says, so it was not used). SHA-1
with RSA-PSS cannot be produced by that builder and has no fixture.

`rsa_pss_sha256_salt20_detached.cms` was made the same way with
`salt_length=20` (a valid signature whose salt is not the digest's length).
`ecdsa_p521_sha512_detached.cms` was made like the other ECDSA blobs with
`openssl ecparam -name secp521r1`, a self-signed certificate, and
`openssl cms -sign -binary -md sha512 -outform DER` over the same line of content,
detached; its curve is one the verifier does not apply.

