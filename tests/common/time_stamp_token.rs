//! Builds RFC 3161 time-stamp tokens for tests: a CMS SignedData whose
//! encapsulated content is a TSTInfo, signed with a caller-supplied RSA key.
//! A throwaway token source for tests that need a TSA; it carries no trust.
//!
//! Self-contained (no `pdf_oxide` paths) so the library's own unit tests and
//! the integration tests can both include it by path.
#![allow(dead_code)]

use cms::cert::x509::Certificate;
use der::{Decode, Encode};
use rsa::pkcs8::DecodePrivateKey;
use rsa::{Pkcs1v15Sign, PrivateKey as RsaPrivateKey};
use sha1::Sha1;
use sha2::{Digest, Sha256};

/// `id-ct-TSTInfo` (RFC 3161 §2.4.2), content octets.
pub const OID_CT_TSTINFO: &[u8] = &[
    0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x10, 0x01, 0x04,
];
/// `id-data`, content octets.
pub const OID_DATA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x07, 0x01];
const OID_SIGNED_DATA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x07, 0x02];
const OID_SHA1: &[u8] = &[0x2B, 0x0E, 0x03, 0x02, 0x1A];
const OID_SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
const OID_RSA_ENC: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01];
const OID_CONTENT_TYPE: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x03];
const OID_MSG_DIGEST: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x04];
const DIGEST_INFO_SHA256: &[u8] = &[
    0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05,
    0x00, 0x04, 0x20,
];

fn len(n: usize) -> Vec<u8> {
    if n < 0x80 {
        vec![n as u8]
    } else {
        let be = n.to_be_bytes();
        let start = be.iter().position(|&b| b != 0).unwrap();
        let mut v = vec![0x80 | (be.len() - start) as u8];
        v.extend_from_slice(&be[start..]);
        v
    }
}

fn tag(t: u8, c: &[u8]) -> Vec<u8> {
    let mut v = vec![t];
    v.extend(len(c.len()));
    v.extend_from_slice(c);
    v
}

fn seq(c: &[u8]) -> Vec<u8> {
    tag(0x30, c)
}

fn oid(c: &[u8]) -> Vec<u8> {
    tag(0x06, c)
}

/// Which hash the TSTInfo's message imprint uses.
#[derive(Clone, Copy)]
pub enum ImprintHash {
    Sha256,
    Sha1,
}

/// A TSTInfo (RFC 3161 §2.4.2) whose imprint is the hash of `stamped`.
pub fn tst_info(hash: ImprintHash, stamped: &[u8]) -> Vec<u8> {
    let (alg, digest) = match hash {
        ImprintHash::Sha256 => (OID_SHA256, Sha256::digest(stamped).to_vec()),
        ImprintHash::Sha1 => (OID_SHA1, Sha1::digest(stamped).to_vec()),
    };
    let mut alg_id = oid(alg);
    alg_id.extend_from_slice(&[0x05, 0x00]);
    let mut imprint = seq(&alg_id);
    imprint.extend(tag(0x04, &digest));
    let mut c = vec![0x02, 0x01, 0x01]; // version 1
    c.extend(oid(&[0x2A, 0x03, 0x04, 0x01])); // policy 1.2.3.4.1
    c.extend(seq(&imprint));
    c.extend_from_slice(&[0x02, 0x01, 0x04]); // serial 4
    c.extend(tag(0x18, b"20230607112626Z"));
    seq(&c)
}

/// `cert_der` made a time-stamping certificate: with the critical extended key
/// usage `id-kp-timeStamping` alone (RFC 3161 §2.3). Its issuer's signature no
/// longer holds, which no test here asks about.
pub fn time_stamping(cert_der: &[u8]) -> Vec<u8> {
    let parts = |c: &[u8]| -> Vec<(u8, Vec<u8>)> {
        let mut rest = c;
        let mut out = Vec::new();
        while !rest.is_empty() {
            let (n, head) = match rest[1] {
                n if n < 0x80 => (n as usize, 2),
                n => {
                    let k = (n & 0x7F) as usize;
                    (rest[2..2 + k].iter().fold(0, |a, &b| a << 8 | b as usize), 2 + k)
                },
            };
            out.push((rest[0], rest[head..head + n].to_vec()));
            rest = &rest[head + n..];
        }
        out
    };
    const OID_EKU: &[u8] = &[0x55, 0x1D, 0x25];
    const OID_KP_TIME_STAMPING: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x08];
    let mut usage = oid(OID_EKU);
    usage.extend_from_slice(&[0x01, 0x01, 0xFF]);
    usage.extend(tag(0x04, &seq(&oid(OID_KP_TIME_STAMPING))));

    let mut cert = parts(&parts(cert_der)[0].1);
    let mut tbs = parts(&cert[0].1);
    let mut extensions = Vec::new();
    if let Some(at) = tbs.iter().position(|p| p.0 == 0xA3) {
        for (t, c) in parts(&parts(&tbs.remove(at).1)[0].1) {
            if !c.starts_with(&oid(OID_EKU)) {
                extensions.extend(tag(t, &c));
            }
        }
    }
    extensions.extend(seq(&usage));
    tbs.push((0xA3, seq(&extensions)));
    // Extensions are a version 3 certificate's.
    tbs.retain(|p| p.0 != 0xA0);
    tbs.insert(0, (0xA0, vec![0x02, 0x01, 0x02]));
    let join = |p: &[(u8, Vec<u8>)]| p.iter().flat_map(|(t, c)| tag(*t, c)).collect::<Vec<_>>();
    cert[0].1 = join(&tbs);
    seq(&join(&cert))
}

/// A TimeStampToken signed by a time-stamping authority: [`signed_token_by`]
/// with `cert_der` made [`time_stamping`].
pub fn signed_token(
    cert_der: &[u8],
    key_pkcs8: &[u8],
    econtent_type: &[u8],
    tst_info: &[u8],
) -> Vec<u8> {
    signed_token_by(&time_stamping(cert_der), key_pkcs8, econtent_type, tst_info)
}

/// A TimeStampToken: SignedData signed by `key_pkcs8`/`cert_der` over
/// `tst_info`, whose encapsulated content type is `econtent_type` (the
/// content octets of an OID; [`OID_CT_TSTINFO`] for a real token).
pub fn signed_token_by(
    cert_der: &[u8],
    key_pkcs8: &[u8],
    econtent_type: &[u8],
    tst_info: &[u8],
) -> Vec<u8> {
    let cert = Certificate::from_der(cert_der).expect("certificate");
    let issuer = cert.tbs_certificate().issuer().to_der().unwrap();
    let serial = cert.tbs_certificate().serial_number().to_der().unwrap();
    let key = RsaPrivateKey::from_pkcs8_der(key_pkcs8).expect("RSA key");

    let mut ct = oid(OID_CONTENT_TYPE);
    ct.extend(tag(0x31, &oid(econtent_type)));
    let mut md = oid(OID_MSG_DIGEST);
    md.extend(tag(0x31, &tag(0x04, &Sha256::digest(tst_info))));
    let mut attrs = seq(&ct);
    attrs.extend(seq(&md));
    let to_sign = tag(0x31, &attrs);
    let mut digest_info = DIGEST_INFO_SHA256.to_vec();
    digest_info.extend_from_slice(&Sha256::digest(&to_sign));
    let sig = key
        .sign(Pkcs1v15Sign::new_unprefixed(), &digest_info)
        .expect("signing");

    let digest_alg = seq(&oid(OID_SHA256));
    let mut sig_alg = oid(OID_RSA_ENC);
    sig_alg.extend_from_slice(&[0x05, 0x00]);
    let mut si = vec![0x02, 0x01, 0x01];
    si.extend(seq(&[issuer, serial].concat()));
    si.extend(digest_alg.clone());
    si.extend(tag(0xA0, &attrs));
    si.extend(seq(&sig_alg));
    si.extend(tag(0x04, &sig));
    let signer_info = seq(&si);

    let mut encap = oid(econtent_type);
    encap.extend(tag(0xA0, &tag(0x04, tst_info)));
    let mut sd = vec![0x02, 0x01, 0x03];
    sd.extend(tag(0x31, &digest_alg));
    sd.extend(seq(&encap));
    sd.extend(tag(0xA0, cert_der));
    sd.extend(tag(0x31, &signer_info));
    let mut ci = oid(OID_SIGNED_DATA);
    ci.extend(tag(0xA0, &seq(&sd)));
    seq(&ci)
}
