//! A signature field's lock and seed values are readable.
//!
//! ISO 32000-1 §12.7.4.5: a signature field's `/Lock` (Table 233) names the
//! fields locked when it is signed, and its `/SV` seed value dictionary
//! (Table 234), with a certificate seed value dictionary (Table 235),
//! constrains the signature that may be applied. Neither was read.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 6 0 R 7 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R 7 0 R] >>",
        // A signature field with a separate widget kid.
        "<< /FT /Sig /T (Approver) /Kids [5 0 R] \
         /Lock << /Type /SigFieldLock /Action /Include /Fields [(Amount) (Date)] >> \
         /SV << /Type /SV /Ff 6 /Filter /Adobe.PPKLite \
           /SubFilter [/ETSI.CAdES.detached /adbe.pkcs7.detached] /DigestMethod [/SHA256] \
           /Reasons [(I approve)] /MDP << /P 2 >> \
           /TimeStamp << /URL (https://tsa.example.com) /Ff 1 >> /AddRevInfo true \
           /Cert << /Type /SVCert /Ff 2 /Issuer [<3082000A>] /KeyUsage [(1X)] \
             /SubjectDN [<< /CN (Jane Doe) /O (Example) >>] >> >> >>",
        "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /Rect [0 0 50 20] /P 3 0 R >>",
        // A text field is not a signature field.
        "<< /FT /Tx /T (Amount) /Type /Annot /Subtype /Widget /Rect [0 30 50 50] /P 3 0 R >>",
        "<< /FT /Sig /T (Witness) /Type /Annot /Subtype /Widget /Rect [0 60 50 80] /P 3 0 R >>",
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
fn test_lock_and_seed_values_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fields = doc.signature_field_constraints().unwrap();
    let names: Vec<&str> = fields.iter().map(|f| f.field.as_str()).collect();
    assert_eq!(names, vec!["Approver", "Witness"]);

    let lock = fields[0].lock.as_ref().expect("/Lock was not read");
    assert_eq!(lock.action, "Include");
    assert_eq!(lock.fields, vec!["Amount", "Date"]);

    let sv = fields[0].seed.as_ref().expect("/SV was not read");
    assert_eq!(sv.flags, 6);
    assert_eq!(sv.filter.as_deref(), Some("Adobe.PPKLite"));
    assert_eq!(sv.sub_filters, vec!["ETSI.CAdES.detached", "adbe.pkcs7.detached"]);
    assert_eq!(sv.digest_methods, vec!["SHA256"]);
    assert_eq!(sv.reasons, vec!["I approve"]);
    assert_eq!(sv.mdp, Some(2));
    assert_eq!(sv.timestamp_url.as_deref(), Some("https://tsa.example.com"));
    assert!(sv.timestamp_required);
    assert!(sv.add_rev_info);
    let cert = sv.certificate.as_ref().expect("/SV /Cert was not read");
    assert_eq!(cert.flags, 2);
    assert_eq!(cert.issuers, vec![vec![0x30, 0x82, 0x00, 0x0A]]);
    assert_eq!(cert.key_usage, vec!["1X"]);
    assert_eq!(
        cert.subject_dns,
        vec![vec![
            ("CN".to_string(), "Jane Doe".to_string()),
            ("O".to_string(), "Example".to_string())
        ]]
    );
    assert_eq!(cert.url_type, "Browser");

    // **The control.** A signature field without either has neither.
    assert_eq!(fields[1].lock, None);
    assert_eq!(fields[1].seed, None);
}
