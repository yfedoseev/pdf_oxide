//! Changes after a certification signature are judged by what the certified
//! revision reaches, never by the shape of a dictionary.
//!
//! ISO 32000-1:2008 §12.8.2.2.2: after the byte-range digest holds, the
//! changes made since the certification signature must be ones its DocMDP
//! permission allows. Form fields and annotations are the objects the
//! document reaches through the interactive form's `/Fields` tree and a
//! page's `/Annots`; a page, a font, a content stream, an XObject or the
//! catalog is not one of them however many of a field's keys it carries, and
//! an object the certified revision already held is not made editable by a
//! `/DSS` entry that refers to it.

#![cfg(feature = "signatures")]

mod common;

use pdf_oxide::signatures::{
    sign_pdf_bytes_targeted, verify_all_signatures, DocMdpPermission, DocumentSignatureVerdict,
    SignOptions, SignTarget, SigningCredentials,
};
use pdf_oxide::PdfDocument;

type Verdict = DocumentSignatureVerdict;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

const CONTENT: &str = "<< /Length 8 >>\nstream\n0 0 m 1 1 l\nendstream";
const FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
const XOBJECT: &str =
    "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 4 >>\nstream\n0 0 m\nendstream";
const FIELD: &str = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (before) \
                     /Rect [10 10 100 30] /P 3 0 R >>";
const PAGE: &str = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
                    /Resources << /Font << /F1 6 0 R >> /XObject << /X1 7 0 R >> >> \
                    /Annots [5 0 R] >>";
const CATALOG: &str = "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>";

/// A one-page form: catalog 1, pages 2, page 3, content 4, field 5, font 6,
/// XObject 7, and `extra` plain objects after them.
fn base(extra: usize) -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        CATALOG.to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        PAGE.to_string(),
        CONTENT.to_string(),
        FIELD.to_string(),
        FONT.to_string(),
        XOBJECT.to_string(),
    ];
    objects.extend((0..extra).map(|n| format!("<< /N {n} >>")));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn certify(pdf: &[u8], permission: DocMdpPermission) -> Vec<u8> {
    sign_pdf_bytes_targeted(
        pdf,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().certified(permission),
    )
    .expect("certify")
}

/// Append an incremental update that replaces the given objects.
fn update(file: &[u8], objects: &[(u32, &str)]) -> Vec<u8> {
    let text = String::from_utf8_lossy(file).into_owned();
    let previous: usize = text[text.rfind("startxref").expect("startxref") + 9..]
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .expect("previous xref offset");
    let old_size = text.rfind("/Size ").map_or(0, |at| {
        text[at + 6..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
    });
    let size = objects
        .iter()
        .map(|(id, _)| *id as usize + 1)
        .max()
        .unwrap_or(0)
        .max(old_size);
    let mut out = file.to_vec();
    let mut entries = Vec::new();
    for (id, body) in objects {
        entries.push((*id, out.len()));
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n");
    for (id, offset) in &entries {
        out.extend_from_slice(format!("{id} 1\n{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {size} /Root 1 0 R /Prev {previous} >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

/// The body of the latest version of object `id` in `file`, as written.
fn latest(file: &[u8], id: u32) -> String {
    let text = String::from_utf8_lossy(file).into_owned();
    let start = text.rfind(&format!("\n{id} 0 obj\n")).expect("object") + 1;
    let body = &text[start..];
    let body = &body[body.find('\n').expect("header") + 1..];
    body[..body.find("\nendobj").expect("endobj")].to_string()
}

/// `dict` with `extra` entries added before its closing `>>`.
fn with_entry(dict: &str, extra: &str) -> String {
    let end = dict.rfind(">>").expect("closing");
    format!("{} {extra} >>", &dict[..end])
}

/// The certified catalog with `extra` entries added.
fn catalog_plus(file: &[u8], extra: &str) -> String {
    with_entry(&latest(file, 1), extra)
}

fn verdict(pdf: &[u8]) -> Verdict {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
    verify_all_signatures(&doc).expect("verify")
}

const EDITED_CONTENT: &str = "<< /Length 8 >>\nstream\n9 9 m 8 8 l\nendstream";

#[test]
fn test_a_dss_that_refers_to_a_page_content_stream_does_not_let_it_be_edited() {
    let certified = certify(&base(0), DocMdpPermission::NoChanges);
    let attack = update(
        &certified,
        &[
            (4, EDITED_CONTENT),
            (1, &catalog_plus(&certified, "/DSS << /Certs [4 0 R] >>")),
        ],
    );
    assert_eq!(verdict(&attack), Verdict::CertificationBroken);
}

#[test]
fn test_a_dss_that_refers_to_a_font_does_not_let_it_be_edited() {
    let certified = certify(&base(0), DocMdpPermission::NoChanges);
    let attack = update(
        &certified,
        &[
            (6, "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"),
            (1, &catalog_plus(&certified, "/DSS << /Certs [6 0 R] >>")),
        ],
    );
    assert_eq!(verdict(&attack), Verdict::CertificationBroken);
}

#[test]
fn test_a_dss_that_refers_to_the_catalog_does_not_let_it_be_edited() {
    let certified = certify(&base(0), DocMdpPermission::NoChanges);
    let attack = update(
        &certified,
        &[(1, &catalog_plus(&certified, "/PageMode /FullScreen /DSS << /Certs [1 0 R] >>"))],
    );
    assert_eq!(verdict(&attack), Verdict::CertificationBroken);
}

#[test]
fn test_a_genuine_dss_update_stays_permitted() {
    let certified = certify(&base(0), DocMdpPermission::NoChanges);
    let size = 100; // well past the certified file's objects
    let update_with_certificate = update(
        &certified,
        &[
            (size, "<< /Length 4 >>\nstream\nCERT\nendstream"),
            (1, &catalog_plus(&certified, &format!("/DSS << /Certs [{size} 0 R] >>"))),
        ],
    );
    assert_eq!(verdict(&update_with_certificate), Verdict::Modified);
}

#[test]
fn test_a_removed_perms_entry_does_not_remove_the_certification() {
    let certified = certify(&base(0), DocMdpPermission::NoChanges);
    let attack = update(
        &certified,
        &[
            (3, &with_entry(&latest(&certified, 3), "/Rotate 90")),
            (1, &latest(&certified, 1).replace("/Perms", "/Dropped")),
        ],
    );
    assert_eq!(verdict(&attack), Verdict::CertificationBroken);
}

#[test]
fn test_a_page_is_not_a_field_because_it_carries_a_parent() {
    // A page has /Parent; at the form-fill level it is still the page.
    let certified = certify(&base(0), DocMdpPermission::FormFill);
    let edited = update(
        &certified,
        &[
            (3, &latest(&certified, 3).replace("/Contents 4 0 R", "/Contents 100 0 R")),
            (100, EDITED_CONTENT),
        ],
    );
    assert_eq!(verdict(&edited), Verdict::CertificationBroken);
}

#[test]
fn test_an_edited_content_stream_breaks_a_form_fill_certification() {
    let certified = certify(&base(0), DocMdpPermission::FormFill);
    let edited = update(&certified, &[(4, EDITED_CONTENT)]);
    assert_eq!(verdict(&edited), Verdict::CertificationBroken);
}

#[test]
fn test_a_font_with_a_subtype_is_not_an_annotation_at_the_annotation_level() {
    let certified = certify(&base(0), DocMdpPermission::FormFillAndAnnotate);
    let edited = update(&certified, &[(6, "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")]);
    assert_eq!(verdict(&edited), Verdict::CertificationBroken);
}

#[test]
fn test_an_xobject_with_a_subtype_and_a_parent_is_not_a_field_or_an_annotation() {
    for permission in [
        DocMdpPermission::FormFill,
        DocMdpPermission::FormFillAndAnnotate,
    ] {
        let certified = certify(&base(0), permission);
        let edited = update(
            &certified,
            &[(
                7,
                "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Parent 2 0 R /T (x) \
                 /Length 4 >>\nstream\n9 9 m\nendstream",
            )],
        );
        assert_eq!(verdict(&edited), Verdict::CertificationBroken, "{permission:?}");
    }
}

#[test]
fn test_a_form_fill_stays_permitted_at_the_form_fill_level() {
    let certified = certify(&base(0), DocMdpPermission::FormFill);
    let filled = update(&certified, &[(5, &FIELD.replace("(before)", "(after)"))]);
    assert_eq!(verdict(&filled), Verdict::Modified);
}

#[test]
fn test_a_field_flag_change_is_not_a_form_fill() {
    let certified = certify(&base(0), DocMdpPermission::FormFill);
    let changed = update(&certified, &[(5, &FIELD.replace("/FT /Tx", "/FT /Tx /Ff 4096"))]);
    assert_ne!(verdict(&changed), Verdict::Modified);
}

#[test]
fn test_a_new_annotation_needs_the_annotation_level() {
    let comment = "<< /Type /Annot /Subtype /Text /Rect [0 0 10 10] /Contents (note) >>";
    let with_comment = |permission| {
        let certified = certify(&base(0), permission);
        let page = latest(&certified, 3).replace("/Annots [", "/Annots [100 0 R ");
        update(&certified, &[(3, &page), (100, comment)])
    };
    let at_form_fill = with_comment(DocMdpPermission::FormFill);
    assert_eq!(verdict(&at_form_fill), Verdict::CertificationBroken);
    let at_annotation = with_comment(DocMdpPermission::FormFillAndAnnotate);
    assert_eq!(verdict(&at_annotation), Verdict::Modified);
}

#[test]
fn test_a_large_file_is_judged_in_bounded_time() {
    let certified = certify(&base(30_000), DocMdpPermission::FormFill);
    let filled = update(&certified, &[(5, &FIELD.replace("(before)", "(after)"))]);
    let started = common::cost::thread_cpu();
    assert_eq!(verdict(&filled), Verdict::Modified);
    assert!(
        common::cost::thread_cpu().saturating_sub(started).as_secs() < 60,
        "took {:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
}

/// Append an update that defines `objects` and frees `freed` with
/// generation-0 free entries.
fn update_freeing(file: &[u8], objects: &[(u32, &str)], freed: &[u32]) -> Vec<u8> {
    let text = String::from_utf8_lossy(file).into_owned();
    let previous: usize = text[text.rfind("startxref").expect("startxref") + 9..]
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .expect("previous xref offset");
    let old_size = text.rfind("/Size ").map_or(0, |at| {
        text[at + 6..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
    });
    let mut out = file.to_vec();
    let mut entries = Vec::new();
    for (id, body) in objects {
        entries.push((*id, out.len()));
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n");
    for (id, offset) in &entries {
        out.extend_from_slice(format!("{id} 1\n{offset:010} 00000 n \n").as_bytes());
    }
    for id in freed {
        out.extend_from_slice(format!("{id} 1\n0000000000 00000 f \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {old_size} /Root 1 0 R /Prev {previous} >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

fn self_signed(pdf: &[u8]) -> Vec<u8> {
    pdf_oxide::signatures::sign_pdf_bytes(pdf, &credentials(), SignOptions::default())
        .expect("sign")
}

#[test]
fn test_a_freed_content_stream_with_a_signature_over_the_whole_file_is_not_intact() {
    for permission in [DocMdpPermission::NoChanges, DocMdpPermission::FormFill] {
        let certified = certify(&base(0), permission);
        // The old body stays in the file; the free entry deletes the object.
        let attack = self_signed(&update_freeing(&certified, &[], &[4]));
        assert_eq!(verdict(&attack), Verdict::CertificationBroken, "{permission:?}");
    }
}

/// A form with a text field `Name` (5), a certification field `Cert` (8) and
/// an approval field `Approval` (9) whose lock covers every field.
fn locked_form() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 8 0 R 9 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R 8 0 R 9 0 R] >>"
            .to_string(),
        "<< >>".to_string(),
        FIELD.to_string(),
        FONT.to_string(),
        XOBJECT.to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Cert) /Rect [0 0 0 0] /P 3 0 R >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Approval) /Rect [0 0 0 0] /P 3 0 R \
         /Lock << /Action /All >> >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_signature_that_lost_its_field_lock_in_a_later_update_is_not_reported_intact() {
    let certified = sign_pdf_bytes_targeted(
        &locked_form(),
        &credentials(),
        SignOptions::default(),
        &SignTarget::new()
            .into_field("Cert")
            .certified(DocMdpPermission::FormFill),
    )
    .expect("certify");
    let approved = sign_pdf_bytes_targeted(
        &certified,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().into_field("Approval"),
    )
    .expect("approve");
    // The approval signature's dictionary, rewritten without its /Reference
    // (same length, so its /ByteRange and /Contents are as they were).
    let text = String::from_utf8_lossy(&approved).into_owned();
    let lock_at = text
        .rfind("/TransformMethod /FieldMDP")
        .expect("a FieldMDP transform");
    let start = text[..lock_at].rfind(" 0 obj\n").expect("its object");
    let id_start = text[..start].rfind('\n').expect("line start") + 1;
    let id: u32 = text[id_start..start].parse().expect("object number");
    let body_start = start + " 0 obj\n".len();
    let body_end = body_start + text[body_start..].find("\nendobj").expect("endobj");
    let mut body = text[body_start..body_end].to_string();
    let r = body.find("/Reference [").expect("/Reference");
    let r_end = r + body[r..].find("]\n").expect("end of /Reference") + 1;
    body.replace_range(r..r_end, &" ".repeat(r_end - r));
    let attack = update_freeing(
        &approved,
        &[
            (id, &body),
            (5, &FIELD.replace("(before)", "(changed after the lock)")),
        ],
        &[],
    );
    let attack = self_signed(&attack);
    assert_ne!(verdict(&attack), Verdict::Intact);
    assert_ne!(verdict(&attack), Verdict::Modified);
}
