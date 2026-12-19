//! RFC 3161 Time Stamp Authority (TSA) client.
//!
//! Encodes a `TimeStampReq` (the message imprint over bytes the caller
//! wants timestamped) and POSTs it to a TSA HTTP endpoint with
//! `Content-Type: application/timestamp-query`. The response is
//! parsed as a `TimeStampResp`; on PKI status "granted" / "grantedWithMods"
//! the embedded `TimeStampToken` is handed back as a ready-to-use
//! [`crate::signatures::Timestamp`].
//!
//! Gated behind the `tsa-client` feature so binaries / WASM builds
//! that don't need TSA-over-HTTP don't pay the `ureq` compile cost.

#![cfg(all(feature = "signatures", feature = "tsa-client"))]

use crate::error::{Error, Result};
use crate::signatures::timestamp::HashAlgorithm;
use crate::signatures::tsp::{MessageImprint, TimeStampReq, TimeStampResp, TspVersion};
use crate::signatures::Timestamp;
use cms::cert::x509::spki::AlgorithmIdentifier;
use der::asn1::OctetString;
use der::{Any, Decode, Encode};
use std::time::Duration;

/// Largest TimeStampResp read from a TSA. A response is a signed token plus,
/// when `cert_req` is set, the TSA's certificate chain: a few kilobytes.
const MAX_RESPONSE_BYTES: u64 = 1024 * 1024;

/// Configuration for a [`TsaClient`].
#[derive(Debug, Clone)]
pub struct TsaClientConfig {
    /// TSA endpoint URL, e.g. `https://freetsa.org/tsr`.
    pub url: String,
    /// Optional HTTP Basic auth username.
    pub username: Option<String>,
    /// Optional HTTP Basic auth password.
    pub password: Option<String>,
    /// Request timeout. Defaults to 30s when omitted.
    pub timeout: Duration,
    /// Hash algorithm to use for the message imprint.
    pub hash_algorithm: HashAlgorithm,
    /// Whether to include a random 8-byte nonce — strongly recommended
    /// to prevent response replay but some TSAs require it off.
    pub use_nonce: bool,
    /// Whether to ask the TSA to include its cert in the response.
    pub cert_req: bool,
}

impl TsaClientConfig {
    /// Sensible defaults for a URL — SHA-256, nonce on, cert-req on,
    /// 30-second timeout, no auth.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            username: None,
            password: None,
            timeout: Duration::from_secs(30),
            hash_algorithm: HashAlgorithm::Sha256,
            use_nonce: true,
            cert_req: true,
        }
    }
}

/// Client that can POST RFC 3161 TimeStamp requests to a TSA.
#[derive(Debug, Clone)]
pub struct TsaClient {
    config: TsaClientConfig,
}

impl TsaClient {
    /// Build a new client.
    pub fn new(config: TsaClientConfig) -> Self {
        Self { config }
    }

    /// Hash `data` with the configured algorithm and request a
    /// timestamp for the digest.
    pub fn request_timestamp(&self, data: &[u8]) -> Result<Timestamp> {
        let digest = self.digest(data);
        self.request_timestamp_hash(&digest, self.config.hash_algorithm)
    }

    /// Request a timestamp for a pre-computed digest. `hash_algo`
    /// must describe what algorithm produced `hash`.
    pub fn request_timestamp_hash(
        &self,
        hash: &[u8],
        hash_algo: HashAlgorithm,
    ) -> Result<Timestamp> {
        let nonce = if self.config.use_nonce {
            Some(random_nonce()?)
        } else {
            None
        };
        let req_bytes = encode_request(hash, hash_algo, nonce.clone(), self.config.cert_req)?;
        let resp_bytes = self.post(&req_bytes)?;
        let resp = TimeStampResp::from_der(&resp_bytes).map_err(|e| {
            Error::InvalidPdf(format!("TSA response is not a valid TimeStampResp: {e}"))
        })?;

        use crate::signatures::tsp::PkiStatus;
        // PkiStatus = Accepted(0) | GrantedWithMods(1) | (…rejections).
        // Anything other than the two "your token is here" states is a
        // rejection — surface the failure rather than try to interpret
        // a missing timeStampToken.
        match resp.status.status {
            PkiStatus::Accepted | PkiStatus::GrantedWithMods => {},
            other => {
                let message = resp
                    .status
                    .fail_info
                    .map(|fi| format!("PKI fail-info: {fi:?}"))
                    .unwrap_or_else(|| format!("PKI status: {other:?}"));
                return Err(Error::InvalidPdf(format!("TSA rejected request ({message})")));
            },
        }
        let token = resp.time_stamp_token.ok_or_else(|| {
            Error::InvalidPdf("TSA granted request but returned no timeStampToken".into())
        })?;
        let token_bytes = token
            .to_der()
            .map_err(|e| Error::InvalidPdf(format!("failed to re-encode TSA token: {e}")))?;
        let timestamp = Timestamp::from_der(&token_bytes)?;
        check_token_answers_request(&timestamp, hash, hash_algo, nonce.as_ref())?;
        Ok(timestamp)
    }

    fn digest(&self, data: &[u8]) -> Vec<u8> {
        super::crypto::hash_with_algorithm(self.config.hash_algorithm, data)
    }

    /// The HTTP agent for this TSA. An `https` TSA is https-only, so no
    /// redirect can move the request to plain `http`, where the token
    /// could be swapped in transit.
    fn agent(&self) -> ureq::Agent {
        let https = self
            .config
            .url
            .get(..6)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https:"));
        ureq::Agent::config_builder()
            .timeout_global(Some(self.config.timeout))
            .https_only(https)
            .build()
            .new_agent()
    }

    fn post(&self, body: &[u8]) -> Result<Vec<u8>> {
        let mut req = self
            .agent()
            .post(&self.config.url)
            .header("Content-Type", "application/timestamp-query")
            .header("Accept", "application/timestamp-reply");
        if let (Some(u), Some(p)) = (&self.config.username, &self.config.password) {
            use base64::Engine as _;
            let creds =
                base64::engine::general_purpose::STANDARD.encode(format!("{u}:{p}").as_bytes());
            req = req.header("Authorization", &format!("Basic {creds}"));
        }
        let mut resp = req
            .send(body)
            .map_err(|e| Error::Io(std::io::Error::other(format!("TSA HTTP error: {e}"))))?;
        resp.body_mut()
            .with_config()
            .limit(MAX_RESPONSE_BYTES)
            .read_to_vec()
            .map_err(|e| match e {
                ureq::Error::BodyExceedsLimit(_) => Error::InvalidPdf(format!(
                    "TSA response is larger than {MAX_RESPONSE_BYTES} bytes"
                )),
                e => Error::Io(std::io::Error::other(format!("TSA read error: {e}"))),
            })
    }
}

/// Refuse a token that does not answer this request: one issued for another
/// digest, or — when the request carried a nonce — without that nonce, as a
/// replayed or substituted response would be (RFC 3161 §2.4.2).
fn check_token_answers_request(
    timestamp: &Timestamp,
    hash: &[u8],
    hash_algo: HashAlgorithm,
    nonce: Option<&der::asn1::Int>,
) -> Result<()> {
    if timestamp.hash_algorithm() != hash_algo || timestamp.message_imprint_ref() != hash {
        return Err(Error::InvalidPdf(
            "TSA token's message imprint does not match the request".into(),
        ));
    }
    if nonce.is_some() && timestamp.nonce() != nonce {
        return Err(Error::InvalidPdf("TSA token's nonce does not match the request's".into()));
    }
    Ok(())
}

/// Encode a RFC 3161 TimeStampReq as DER bytes.
fn encode_request(
    hash: &[u8],
    hash_algo: HashAlgorithm,
    nonce: Option<der::asn1::Int>,
    cert_req: bool,
) -> Result<Vec<u8>> {
    let oid = match super::crypto::oid_for_algorithm(hash_algo) {
        Some(o) => o,
        None => {
            return Err(Error::InvalidPdf(
                "cannot encode TimeStampReq with Unknown hash algorithm".into(),
            ));
        },
    };
    let hash_algorithm = AlgorithmIdentifier::<Any> {
        oid,
        parameters: None,
    };
    let hashed_message = OctetString::new(hash)
        .map_err(|e| Error::InvalidPdf(format!("invalid digest bytes: {e}")))?;
    let req = TimeStampReq {
        version: TspVersion::V1,
        message_imprint: MessageImprint {
            hash_algorithm,
            hashed_message,
        },
        req_policy: None,
        nonce,
        cert_req,
        extensions: None,
    };
    req.to_der()
        .map_err(|e| Error::InvalidPdf(format!("failed to encode TimeStampReq: {e}")))
}

/// An 8-byte cryptographically random nonce. With no secure random source
/// the request fails: a guessable nonce would not prevent replay.
fn random_nonce() -> Result<der::asn1::Int> {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).map_err(|e| {
        Error::Io(std::io::Error::other(format!(
            "no secure random source for the TSA request nonce: {e}"
        )))
    })?;
    // Make sure the high bit is 0 so we're always a positive INTEGER.
    bytes[0] &= 0x7F;
    // Strip leading zero bytes: DER canonical encoding forbids unnecessary
    // leading zeros on a positive INTEGER. The FIPS-mode der crate enforces
    // this strictly on decode; non-FIPS parsers are more lenient.
    let start = bytes
        .iter()
        .position(|&b| b != 0)
        .unwrap_or(bytes.len() - 1);
    der::asn1::Int::new(&bytes[start..])
        .map_err(|e| Error::InvalidPdf(format!("invalid TSA request nonce: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_request_roundtrips() {
        let hash = [0xAB; 32]; // dummy SHA-256 digest
        let bytes =
            encode_request(&hash, HashAlgorithm::Sha256, Some(random_nonce().unwrap()), true)
                .unwrap();
        let req = TimeStampReq::from_der(&bytes).unwrap();
        assert_eq!(req.version, TspVersion::V1);
        assert_eq!(req.message_imprint.hash_algorithm.oid, der::oid::db::rfc5912::ID_SHA_256);
        assert_eq!(req.message_imprint.hashed_message.as_bytes(), hash);
        assert!(req.nonce.is_some());
        assert!(req.cert_req);
    }

    #[test]
    fn encode_rejects_unknown_hash() {
        let err = encode_request(&[0; 32], HashAlgorithm::Unknown, None, false).unwrap_err();
        assert!(matches!(err, Error::InvalidPdf(_)), "expected InvalidPdf, got {err:?}");
    }

    use crate::signatures::timestamp::tests::BARE_TST_INFO;
    use std::io::{Read, Write};

    /// Serve one HTTP request on a local port with `body` as the response,
    /// and return the URL to request.
    fn serve_once(body: Vec<u8>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/tsr", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end = loop {
                let n = stream.read(&mut buf).unwrap();
                request.extend_from_slice(&buf[..n]);
                if let Some(i) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_lowercase();
            let length: usize = headers
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .map_or(0, |v| v.trim().parse().unwrap());
            while request.len() < header_end + length {
                let n = stream.read(&mut buf).unwrap();
                request.extend_from_slice(&buf[..n]);
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/timestamp-reply\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
        });
        url
    }

    fn client(url: String, use_nonce: bool) -> TsaClient {
        let mut config = TsaClientConfig::new(url);
        config.use_nonce = use_nonce;
        TsaClient::new(config)
    }

    /// A granted TimeStampResp whose token carries [`BARE_TST_INFO`]: an
    /// unsigned SignedData, enough for the client's request checks.
    fn granted_response() -> Vec<u8> {
        use crate::signatures::tsp::{PkiStatus, PkiStatusInfo};
        use cms::content_info::{CmsVersion, ContentInfo};
        use cms::signed_data::{EncapsulatedContentInfo, SignedData, SignerInfos};
        let signed_data = SignedData {
            version: CmsVersion::V3,
            digest_algorithms: Default::default(),
            encap_content_info: EncapsulatedContentInfo {
                econtent_type: der::oid::ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.1.4"),
                econtent: Some(Any::new(der::Tag::OctetString, BARE_TST_INFO).unwrap()),
            },
            certificates: None,
            crls: None,
            signer_infos: SignerInfos(Default::default()),
        };
        TimeStampResp {
            status: PkiStatusInfo {
                status: PkiStatus::Accepted,
                status_string: None,
                fail_info: None,
            },
            time_stamp_token: Some(ContentInfo {
                content_type: der::oid::db::rfc5911::ID_SIGNED_DATA,
                content: Any::encode_from(&signed_data).unwrap(),
            }),
        }
        .to_der()
        .unwrap()
    }

    /// The digest [`BARE_TST_INFO`] was issued for.
    fn reference_imprint() -> Vec<u8> {
        Timestamp::from_der(BARE_TST_INFO)
            .unwrap()
            .message_imprint()
    }

    #[test]
    fn test_a_token_for_another_digest_is_refused() {
        let url = serve_once(granted_response());
        let err = client(url, false)
            .request_timestamp_hash(&[0xAB; 32], HashAlgorithm::Sha256)
            .unwrap_err();
        assert!(err.to_string().contains("message imprint"), "{err}");
    }

    #[test]
    fn test_a_token_without_the_request_nonce_is_refused() {
        let url = serve_once(granted_response());
        let err = client(url, true)
            .request_timestamp_hash(&reference_imprint(), HashAlgorithm::Sha256)
            .unwrap_err();
        assert!(err.to_string().contains("nonce"), "{err}");
    }

    #[test]
    fn test_a_token_for_the_request_is_accepted() {
        let url = serve_once(granted_response());
        let imprint = reference_imprint();
        let ts = client(url, false)
            .request_timestamp_hash(&imprint, HashAlgorithm::Sha256)
            .unwrap();
        assert_eq!(ts.message_imprint(), imprint);
    }

    #[test]
    fn test_an_oversized_response_is_refused() {
        let url = serve_once(vec![0x30; 2 * 1024 * 1024]);
        let err = client(url, false)
            .request_timestamp_hash(&[0xAB; 32], HashAlgorithm::Sha256)
            .unwrap_err();
        assert!(err.to_string().contains("larger than"), "{err}");
    }

    #[test]
    fn test_an_https_tsa_never_follows_a_redirect_to_http() {
        let https = client("https://tsa.example/tsr".into(), true);
        assert!(https.agent().config().https_only());
        let http = client("http://tsa.example/tsr".into(), true);
        assert!(!http.agent().config().https_only());
    }

    #[test]
    fn config_defaults_look_sane() {
        let cfg = TsaClientConfig::new("https://freetsa.org/tsr");
        assert_eq!(cfg.timeout, Duration::from_secs(30));
        assert_eq!(cfg.hash_algorithm, HashAlgorithm::Sha256);
        assert!(cfg.use_nonce);
        assert!(cfg.cert_req);
        assert!(cfg.username.is_none());
        assert!(cfg.password.is_none());
    }
}
