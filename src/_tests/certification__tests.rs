use super::*;

#[test]
#[cfg(feature = "signatures")]
fn test_a_lock_locks_its_fields_and_their_kids_not_their_parents() {
    let include = LockedFields::Include(vec!["grp.child".into()]);
    assert!(include.locks_field("grp.child"));
    assert!(include.locks_field("grp.child.leaf"));
    assert!(!include.locks_field("grp"), "a parent is not itself locked");
    assert!(!include.locks_field("grp.childish"));
    let exclude = LockedFields::Exclude(vec!["free".into()]);
    assert!(!exclude.locks_field("free.kid"));
    assert!(exclude.locks_field("other"));
    assert!(LockedFields::All.locks_field("anything"));
}

#[test]
fn test_locked_fields_cover_by_action() {
    assert!(LockedFields::All.covers("a"));
    let include = LockedFields::Include(vec!["a".into()]);
    assert!(include.covers("a") && !include.covers("b"));
    let exclude = LockedFields::Exclude(vec!["a".into()]);
    assert!(!exclude.covers("a") && exclude.covers("b"));
}

/// A file whose catalog has `perms` and, when `field_sig`, a signature
/// field whose `/V` is object 3 — the signature dictionary with a
/// `/ByteRange`.
fn signed(perms: &str, field_sig: bool) -> PdfDocument {
    let field = if field_sig {
        "/AcroForm << /Fields [<< /FT /Sig /T (s) /V 3 0 R >>] >>"
    } else {
        ""
    };
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {perms} {field} >>"),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
        "<< /Type /Sig /ByteRange [0 10 20 10] /Contents <00> >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

/// Table 258: a usage-rights signature is named by /Perms /UR3 and needs
/// no field; a certification named by a field and /Perms is one
/// signature.
#[test]
fn test_signatures_named_by_perms_are_counted_once() {
    assert_eq!(signed("/Perms << /UR3 3 0 R >>", false).signed_signature_count(), 1);
    assert_eq!(signed("/Perms << /DocMDP 3 0 R >>", true).signed_signature_count(), 1);
    assert_eq!(signed("", true).signed_signature_count(), 1);
    assert_eq!(signed("", false).signed_signature_count(), 0);
}

/// §12.8.2.3: a usage-rights signature enables viewer features and is not
/// one a rewrite must keep; approval and certification signatures are.
#[test]
fn test_usage_rights_are_told_apart_from_attesting_signatures() {
    let ur = signed("/Perms << /UR3 3 0 R >>", false);
    assert_eq!((ur.usage_rights_signature_count(), ur.attesting_signature_count()), (1, 0));
    let cert = signed("/Perms << /DocMDP 3 0 R >>", true);
    assert_eq!((cert.usage_rights_signature_count(), cert.attesting_signature_count()), (0, 1));
    let approval = signed("", true);
    assert_eq!(approval.attesting_signature_count(), 1);
}

/// §12.7.3.2: a partial name names the field and its descendants, and a
/// change to a parent reaches its locked kids.
#[test]
fn test_lock_on_a_parent_name_covers_its_kids() {
    let include = LockedFields::Include(vec!["grp".into()]);
    assert!(include.covers("grp.child"));
    assert!(include.covers("grp"));
    assert!(!include.covers("grpx"), "a longer partial name is another field");
    assert!(!include.covers("other.grp"));
    let kid = LockedFields::Include(vec!["grp.child".into()]);
    assert!(kid.covers("grp"), "a change to the parent reaches the locked kid");
    assert!(!kid.covers("grp.other"));
    let exclude = LockedFields::Exclude(vec!["grp".into()]);
    assert!(!exclude.covers("grp.child"));
    assert!(exclude.covers("grpx"));
}

/// A one-page document whose catalog carries `perms`, and whose form
/// has a signed signature field with signature `sig_reference`.
fn doc(perms: &str, sig_reference: &str) -> PdfDocument {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R] >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
        "<< /FT /Sig /T (s) /V 5 0 R >>".to_string(),
        format!("<< /Type /Sig {sig_reference} >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

/// Table 254: the DocMDP level is the signature's /P, 2 when absent;
/// Table 256: a FieldMDP reference locks the fields it names.
#[test]
fn test_certification_reads_the_level_and_the_locks() {
    let docmdp =
        |p: &str| format!("/Reference [<< /TransformMethod /DocMDP /TransformParams << {p} >> >>]");
    let cert = doc("/Perms << /DocMDP 5 0 R >>", &docmdp("/P 1")).certification();
    assert_eq!(cert.doc_mdp, Some(1));
    let cert = doc("/Perms << /DocMDP 5 0 R >>", &docmdp("")).certification();
    assert_eq!(cert.doc_mdp, Some(2));
    let cert = doc(
        "",
        "/Reference [<< /TransformMethod /FieldMDP /TransformParams \
             << /Action /Exclude /Fields [(free)] >> >>]",
    )
    .certification();
    assert_eq!(cert.doc_mdp, None);
    assert!(cert.locks("other") && !cert.locks("free"));
    assert_eq!(doc("", "").certification(), Certification::default());
}
