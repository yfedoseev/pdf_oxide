use super::*;

/// A minimal valid single-page PDF (catalog→pages→page) the
/// tolerant parser accepts.
fn minimal_pdf() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"%PDF-1.7\n");
    let mut offs = [0usize; 4];
    offs[1] = p.len();
    p.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    offs[2] = p.len();
    p.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    offs[3] = p.len();
    p.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
    );
    let xref = p.len();
    p.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for o in offs.iter().skip(1) {
        p.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    p.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    p
}

#[test]
fn i2_pre_is_strict_byte_prefix_of_post() {
    let pre = minimal_pdf();
    let doc = PdfDocument::from_bytes(pre.clone()).expect("parse minimal pdf");
    let material = RevocationMaterial {
        certificates: vec![b"\x30\x03\x02\x01\x2A".to_vec()],
        ..RevocationMaterial::default()
    };
    let post = append_dss(&pre, &doc, &material, &["ABCD".to_string()]).expect("append dss");
    // I2: the original bytes are untouched (append-only) — the
    // B-T/B-B signature byte range would still verify.
    assert!(post.len() > pre.len());
    assert_eq!(&post[..pre.len()], &pre[..], "pre must be a byte prefix");
}

#[test]
fn i3_reparse_resolves_new_catalog_with_dss() {
    let pre = minimal_pdf();
    let doc = PdfDocument::from_bytes(pre.clone()).unwrap();
    let material = RevocationMaterial {
        certificates: vec![b"CERTA".to_vec(), b"CERTB".to_vec()],
        ocsp_responses: vec![b"OCSP1".to_vec()],
        ..RevocationMaterial::default()
    };
    let post = append_dss(&pre, &doc, &material, &["DEADBEEF".to_string()]).unwrap();
    // I3: re-parsing the updated file (most-recent xref wins)
    // resolves the *new* Catalog and read_dss finds the material.
    let doc2 = PdfDocument::from_bytes(post).expect("re-parse post-DSS");
    let dss = super::super::read_dss(&doc2)
        .expect("read_dss ok")
        .expect("DSS present after append");
    assert_eq!(dss.certificates, vec![b"CERTA".to_vec(), b"CERTB".to_vec()]);
    assert_eq!(dss.ocsp_responses, vec![b"OCSP1".to_vec()]);
    assert!(dss.crls.is_empty());
    assert_eq!(
        dss.vri_for("DEADBEEF").map(|e| e.certificates.len()),
        Some(2),
        "VRI entry present and references the shared cert streams"
    );
}

#[test]
fn empty_material_still_appends_a_valid_dss() {
    let pre = minimal_pdf();
    let doc = PdfDocument::from_bytes(pre.clone()).unwrap();
    let post = append_dss(&pre, &doc, &RevocationMaterial::default(), &[]).unwrap();
    assert_eq!(&post[..pre.len()], &pre[..]);
    let doc2 = PdfDocument::from_bytes(post).unwrap();
    // No material → read_dss reports None (empty store), but the
    // Catalog still resolves and the file re-parses (no corruption).
    assert!(super::super::read_dss(&doc2).is_ok());
}
