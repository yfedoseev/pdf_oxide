use super::*;

#[test]
fn encode_request_roundtrips() {
    let hash = [0xAB; 32]; // dummy SHA-256 digest
    let bytes =
        encode_request(&hash, HashAlgorithm::Sha256, Some(random_nonce().unwrap()), true).unwrap();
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
