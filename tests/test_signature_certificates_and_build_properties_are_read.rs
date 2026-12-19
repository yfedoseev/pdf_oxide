//! A signature dictionary's certificates, changes and build properties are
//! read.
//!
//! ISO 32000-1 Table 252: `adbe.x509.rsa_sha1` is one of the three
//! normative `/SubFilter` values, and its certificate chain is in `/Cert`;
//! `/Changes` counts what changed since the previous signature, and
//! `/Prop_Build`, `/Prop_AuthTime` and `/Prop_AuthType` record how the
//! signature was made. The sub-filter was unknown and none of the entries
//! was read.
#![cfg(feature = "signatures")]

use pdf_oxide::signatures::{enumerate_signatures, SignatureSubFilter};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Signature1) /Rect [0 0 0 0] \
         /P 3 0 R /V 5 0 R >>",
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.x509.rsa_sha1 \
         /Cert [<3082000A> <3082000B>] /Contents <0001> /ByteRange [0 10 20 10] \
         /Changes [1 2 3] /Prop_AuthTime 30 /Prop_AuthType /PIN \
         /Prop_Build << /Filter << /Name /Adobe.PPKLite /R 131104 /Date (Jan 1 2024) >> \
         /App << /Name /Acrobat /REx (11.0.0) >> >> >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_rsa_sha1_certificates_changes_and_build_properties_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let signatures = enumerate_signatures(&doc).unwrap();
    assert_eq!(signatures.len(), 1);
    let info = &signatures[0];

    assert_eq!(info.sub_filter, Some(SignatureSubFilter::X509RsaSha1));
    assert_eq!(
        info.certificates,
        vec![vec![0x30, 0x82, 0x00, 0x0A], vec![0x30, 0x82, 0x00, 0x0B]]
    );
    assert_eq!(info.changes, Some([1, 2, 3]));
    assert_eq!(info.auth_time, Some(30));
    assert_eq!(info.auth_type.as_deref(), Some("PIN"));

    let build: Vec<(&str, Option<&str>, Option<i64>, Option<&str>)> = info
        .build
        .iter()
        .map(|c| (c.component.as_str(), c.name.as_deref(), c.revision, c.revision_text.as_deref()))
        .collect();
    assert_eq!(
        build,
        vec![
            ("Filter", Some("Adobe.PPKLite"), Some(131104), None),
            ("App", Some("Acrobat"), None, Some("11.0.0")),
        ]
    );
    assert_eq!(info.build[0].date.as_deref(), Some("Jan 1 2024"));
}
