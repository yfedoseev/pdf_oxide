//! A certified file is held to its DocMDP permission whatever route a later
//! update takes, and the changes the permission allows stay allowed.
//!
//! ISO 32000-1:2008 §12.8.2.2.2: after the byte-range digests hold, the
//! changes made since the certification signature must be ones its
//! permission allows (1: none but signing and time-stamping, 2: form fill and
//! signing, 3: also annotations). Each test makes one kind of change in an
//! update after the certification and checks the verdict the permission
//! gives it: a change the permission does not list breaks the certification,
//! and one it lists keeps it. Each file is built in code: a certified
//! one-page form, then an incremental update written by hand.

#![cfg(feature = "signatures")]

#[path = "common/time_stamp_token.rs"]
mod time_stamp_token;

use pdf_oxide::signatures::{
    sign_pdf_bytes, sign_pdf_bytes_targeted, verify_all_signatures, DocMdpPermission,
    DocumentSignatureVerdict, PdfSigner, SignOptions, SignTarget, SigningCredentials,
};
use pdf_oxide::PdfDocument;
use time_stamp_token::{signed_token, tst_info, ImprintHash, OID_CT_TSTINFO};

type Verdict = DocumentSignatureVerdict;
use DocMdpPermission::{FormFill, FormFillAndAnnotate, NoChanges};

const ALL: [DocMdpPermission; 3] = [NoChanges, FormFill, FormFillAndAnnotate];

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

const FIELD: &str = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (before) \
                     /Rect [10 10 100 30] /P 3 0 R >>";
const NOTE: &str = "<< /Type /Annot /Subtype /Text /Rect [0 0 10 10] /Contents (note) >>";
const FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
const CONTENT: &str = "<< /Length 8 >>\nstream\n0 0 m 1 1 l\nendstream";
const XMP: &str = "<< /Type /Metadata /Subtype /XML /Length 3 >>\nstream\nxmp\nendstream";

/// A one-page form: catalog 1 (`catalog_extra` entries added), pages 2,
/// page 3 (annotations: the field 5 and the text note 7), content 4, field 5,
/// font 6, note 7, metadata 8.
fn form(catalog_extra: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> /Metadata 8 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F1 6 0 R >> >> /Annots [5 0 R 7 0 R] >>"
            .to_string(),
        CONTENT.to_string(),
        FIELD.to_string(),
        FONT.to_string(),
        NOTE.to_string(),
        XMP.to_string(),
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

fn certify(pdf: &[u8], permission: DocMdpPermission) -> Vec<u8> {
    sign_pdf_bytes_targeted(
        pdf,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().certified(permission),
    )
    .expect("certify")
}

fn text(file: &[u8]) -> String {
    String::from_utf8_lossy(file).into_owned()
}

fn previous_xref(file: &[u8]) -> usize {
    let t = text(file);
    t[t.rfind("startxref").expect("startxref") + 9..]
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .expect("previous xref offset")
}

fn old_size(file: &[u8]) -> u32 {
    let t = text(file);
    t.rfind("/Size ").map_or(0, |at| {
        t[at + 6..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|n| n.parse().ok())
            .unwrap_or(0)
    })
}

/// Append an update that defines `objects` and frees `freed` with
/// generation-0 free entries; the trailer names `root` as the catalog.
fn update_with(file: &[u8], objects: &[(u32, &str)], freed: &[u32], root: u32) -> Vec<u8> {
    let size = objects
        .iter()
        .map(|(id, _)| id + 1)
        .max()
        .unwrap_or(0)
        .max(old_size(file));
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
            "trailer\n<< /Size {size} /Root {root} 0 R /Prev {} >>\nstartxref\n{xref}\n%%EOF\n",
            previous_xref(file)
        )
        .as_bytes(),
    );
    out
}

fn update(file: &[u8], objects: &[(u32, &str)]) -> Vec<u8> {
    update_with(file, objects, &[], 1)
}

/// The body of the latest version of object `id` in `file`, as written.
fn latest(file: &[u8], id: u32) -> String {
    let t = text(file);
    let start = t.rfind(&format!("\n{id} 0 obj\n")).expect("object") + 1;
    let body = &t[start..];
    let body = &body[body.find('\n').expect("header") + 1..];
    body[..body.find("\nendobj").expect("endobj")].to_string()
}

/// The object number of the first signature dictionary in `file`.
fn first_signature_id(file: &[u8]) -> u32 {
    let t = text(file);
    let at = t.find("/ByteRange").expect("a signature");
    let header = t[..at].rfind(" 0 obj\n").expect("its object");
    let line = t[..header].rfind('\n').expect("line start") + 1;
    t[line..header].parse().expect("object number")
}

fn verdict(pdf: &[u8]) -> Verdict {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
    verify_all_signatures(&doc).expect("verify")
}

fn assert_refused_at(levels: &[DocMdpPermission], attack: impl Fn(&[u8]) -> Vec<u8>, why: &str) {
    for &permission in levels {
        let certified = certify(&form(""), permission);
        assert_eq!(
            verdict(&attack(&certified)),
            Verdict::CertificationBroken,
            "{why} at {permission:?}"
        );
    }
}

#[test]
fn test_a_redefined_signature_dictionary_breaks_the_certification() {
    assert_refused_at(
        &ALL,
        |certified| {
            let id = first_signature_id(certified);
            let rewritten = latest(certified, id).replace("/Type /Sig", "/Type /Sig /Name (x)");
            update(certified, &[(id, &rewritten)])
        },
        "a signature dictionary written again",
    );
}

#[test]
fn test_a_trailer_that_names_another_catalog_breaks_the_certification() {
    assert_refused_at(
        &ALL,
        |certified| {
            // The same catalog without the certification, under a new number.
            let swapped = latest(certified, 1).replace("/Perms", "/Dropped");
            update_with(certified, &[(50, &swapped)], &[], 50)
        },
        "a different catalog",
    );
}

#[test]
fn test_a_dropped_perms_entry_breaks_the_certification_at_every_level() {
    assert_refused_at(
        &ALL,
        |certified| {
            let catalog = latest(certified, 1).replace("/Perms", "/Dropped");
            update(certified, &[(1, &catalog)])
        },
        "a catalog without /Perms",
    );
}

#[test]
fn test_a_freed_object_breaks_the_certification_at_every_level() {
    for freed in [4, 5, 6] {
        assert_refused_at(
            &ALL,
            |certified| update_with(certified, &[], &[freed], 1),
            &format!("object {freed} freed"),
        );
    }
}

/// A signature field no signature fills yet, with `extra` entries.
fn empty_signature_field(extra: &str) -> String {
    format!(
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Later) /Rect [0 0 0 0] /P 3 0 R {extra} >>"
    )
}

/// `certified` with a new field 100 listed in the form and on the page.
fn with_new_field(certified: &[u8], field: &str) -> Vec<u8> {
    let catalog = latest(certified, 1).replace("/Fields [", "/Fields [100 0 R ");
    let page = latest(certified, 3).replace("/Annots [", "/Annots [100 0 R ");
    update(
        certified,
        &[
            (1, &catalog),
            (3, &page),
            (100, field),
            (102, "<< /Length 4 >>\nstream\nboom\nendstream"),
        ],
    )
}

#[test]
fn test_a_new_signature_field_is_allowed_to_sign_but_not_to_run_a_script() {
    let certified = certify(&form(""), FormFill);
    let plain = with_new_field(&certified, &empty_signature_field(""));
    assert_eq!(verdict(&plain), Verdict::Modified, "an empty signature field is a form change");
    for extra in [
        "/AA << /PO << /S /JavaScript /JS 102 0 R >> >>",
        "/A << /S /JavaScript /JS 102 0 R >>",
        "/Kids [5 0 R]",
    ] {
        let scripted = with_new_field(&certified, &empty_signature_field(extra));
        assert_eq!(verdict(&scripted), Verdict::CertificationBroken, "{extra}");
    }
}

#[test]
fn test_removing_a_fields_widget_breaks_a_certification_that_allows_annotating() {
    let certified = certify(&form(""), FormFillAndAnnotate);
    // The page drops the field's widget and keeps the note.
    let page = latest(&certified, 3).replace("5 0 R 7 0 R", "7 0 R");
    assert_ne!(page, latest(&certified, 3), "the page lists the field and the note");
    assert_eq!(verdict(&update(&certified, &[(3, &page)])), Verdict::CertificationBroken);
}

#[test]
fn test_removing_an_annotation_that_is_not_a_field_is_annotating() {
    let page_without_note = |certified: &[u8]| {
        let page = latest(certified, 3).replace("5 0 R 7 0 R", "5 0 R");
        assert_ne!(page, latest(certified, 3), "the page lists the field and the note");
        page
    };
    let certified = certify(&form(""), FormFillAndAnnotate);
    let removed = update(&certified, &[(3, &page_without_note(&certified))]);
    assert_eq!(verdict(&removed), Verdict::Modified);
    let certified = certify(&form(""), FormFill);
    let removed = update(&certified, &[(3, &page_without_note(&certified))]);
    assert_eq!(verdict(&removed), Verdict::CertificationBroken);
}

#[test]
fn test_an_object_the_signed_revision_only_referred_to_cannot_be_filled_in() {
    // The signed catalog names object 98 as its open action; nothing defines it.
    for permission in ALL {
        let certified = certify(&form("/OpenAction 98 0 R"), permission);
        let catalog = latest(&certified, 1)
            .replace("/OpenAction 98 0 R", "/OpenAction 98 0 R /DSS << /Certs [98 0 R] >>");
        let attack = update(&certified, &[(1, &catalog), (98, "<< /S /JavaScript /JS (boom) >>")]);
        assert_eq!(verdict(&attack), Verdict::CertificationBroken, "{permission:?}");
    }
}

// ---- hand-written signatures and time-stamps --------------------------

const HEX_WIDTH: usize = 2 * 8192;

/// Append an update with a signature-field widget 'ts' and, as its value, a
/// dictionary of `type_name`/`sub_filter` whose `/Contents` is
/// `contents(signed bytes)`; the byte range covers the whole file but that
/// string, as a signature over the file does.
fn append_signature(
    file: &[u8],
    type_name: &str,
    sub_filter: &str,
    contents: &dyn Fn(&[u8]) -> Vec<u8>,
) -> Vec<u8> {
    let field_id = old_size(file);
    let sig_id = field_id + 1;
    let catalog = latest(file, 1).replace("/Fields [", &format!("/Fields [{field_id} 0 R "));
    let page = latest(file, 3).replace("/Annots [", &format!("/Annots [{field_id} 0 R "));
    let field = format!(
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (ts) /Rect [0 0 0 0] /P 3 0 R \
         /V {sig_id} 0 R >>"
    );
    let sig = format!(
        "<< /Type /{type_name} /Filter /Adobe.PPKLite /SubFilter /{sub_filter} \
         /ByteRange [0 0000000000 0000000000 0000000000] /Contents <{}> \
         /M (D:20230607112626Z) >>",
        "0".repeat(HEX_WIDTH)
    );
    let mut out = update(
        file,
        &[
            (1, &catalog),
            (3, &page),
            (field_id, &field),
            (sig_id, &sig),
        ],
    );
    let from = file.len();
    let lt = from + text(&out[from..]).find("/Contents <").expect("contents") + "/Contents ".len();
    let gt = lt + 1 + HEX_WIDTH;
    let range = format!("[0 {lt:010} {:010} {:010}]", gt + 1, out.len() - (gt + 1));
    let at = from
        + text(&out[from..])
            .find("[0 0000000000")
            .expect("byte range");
    out[at..at + range.len()].copy_from_slice(range.as_bytes());
    let signed = [&out[..lt], &out[gt + 1..]].concat();
    let hex: String = contents(&signed)
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    assert!(hex.len() <= HEX_WIDTH, "the placeholder is wide enough");
    let padded = format!("{hex:0<HEX_WIDTH$}");
    out[lt + 1..gt].copy_from_slice(padded.as_bytes());
    out
}

fn time_stamp_token(signed: &[u8]) -> Vec<u8> {
    let creds = credentials();
    signed_token(
        &creds.certificate,
        &creds.private_key,
        OID_CT_TSTINFO,
        &tst_info(ImprintHash::Sha256, signed),
    )
}

fn plain_signature(signed: &[u8]) -> Vec<u8> {
    PdfSigner::new(credentials(), SignOptions::default())
        .sign(signed)
        .expect("signing")
}

#[test]
fn test_a_document_time_stamp_may_follow_a_no_changes_certification() {
    let certified = certify(&form(""), NoChanges);
    let stamped = append_signature(&certified, "DocTimeStamp", "ETSI.RFC3161", &time_stamp_token);
    assert_eq!(verdict(&stamped), Verdict::Intact);
}

#[test]
fn test_a_signature_that_calls_itself_a_time_stamp_is_not_one() {
    // Typed as a time-stamp, but its sub-filter says it is a signature, and
    // its signature holds: it is a signature, which a no-changes
    // certification does not allow.
    let certified = certify(&form(""), NoChanges);
    let passed_off =
        append_signature(&certified, "DocTimeStamp", "adbe.pkcs7.detached", &plain_signature);
    assert_eq!(verdict(&passed_off), Verdict::CertificationBroken);
}

#[test]
fn test_a_signature_follows_a_form_fill_certification_but_not_a_no_changes_one() {
    let signed_after = |permission| {
        let certified = certify(&form(""), permission);
        sign_pdf_bytes(&certified, &credentials(), SignOptions::default()).expect("sign")
    };
    assert_eq!(verdict(&signed_after(FormFill)), Verdict::Intact);
    assert_eq!(verdict(&signed_after(NoChanges)), Verdict::CertificationBroken);
}

// ---- changes that stay permitted --------------------------------------

#[test]
fn test_rewriting_the_xmp_metadata_is_a_form_fill_change_and_not_a_no_changes_one() {
    let rewrite = |certified: &[u8]| {
        update(
            certified,
            &[(8, "<< /Type /Metadata /Subtype /XML /Length 3 >>\nstream\nnew\nendstream")],
        )
    };
    let certified = certify(&form(""), FormFill);
    assert_eq!(verdict(&rewrite(&certified)), Verdict::Modified);
    let certified = certify(&form(""), NoChanges);
    assert_eq!(verdict(&rewrite(&certified)), Verdict::CertificationBroken);
}

#[test]
fn test_a_form_fill_and_an_annotation_stay_permitted_where_the_level_allows_them() {
    let filled =
        |certified: &[u8]| update(certified, &[(5, &FIELD.replace("(before)", "(after)"))]);
    let annotated = |certified: &[u8]| {
        let page = latest(certified, 3).replace("/Annots [", "/Annots [100 0 R ");
        update(certified, &[(3, &page), (100, NOTE)])
    };
    let level_two = certify(&form(""), FormFill);
    assert_eq!(verdict(&filled(&level_two)), Verdict::Modified);
    assert_eq!(verdict(&annotated(&level_two)), Verdict::CertificationBroken);
    let level_three = certify(&form(""), FormFillAndAnnotate);
    assert_eq!(verdict(&filled(&level_three)), Verdict::Modified);
    assert_eq!(verdict(&annotated(&level_three)), Verdict::Modified);
    let level_one = certify(&form(""), NoChanges);
    assert_eq!(verdict(&filled(&level_one)), Verdict::CertificationBroken);
}

/// Append an update that stores object `id`, unchanged, in an object stream
/// named by a cross-reference stream.
fn move_into_object_stream(file: &[u8], id: u32) -> Vec<u8> {
    let body = latest(file, id);
    let size = old_size(file);
    let (stream_id, xref_id) = (size, size + 1);
    let header = format!("{id} 0 ");
    let data = format!("{header}{body}");
    let mut out = file.to_vec();
    let stream_at = out.len();
    out.extend_from_slice(
        format!(
            "{stream_id} 0 obj\n<< /Type /ObjStm /N 1 /First {} /Length {} >>\nstream\n{data}\n\
             endstream\nendobj\n",
            header.len(),
            data.len()
        )
        .as_bytes(),
    );
    let xref_at = out.len();
    let three = |n: usize| [(n >> 16) as u8, (n >> 8) as u8, n as u8];
    let mut rows = vec![2u8];
    rows.extend(three(stream_id as usize));
    rows.push(0);
    rows.push(1);
    rows.extend(three(stream_at));
    rows.push(0);
    rows.push(1);
    rows.extend(three(xref_at));
    rows.push(0);
    out.extend_from_slice(
        format!(
            "{xref_id} 0 obj\n<< /Type /XRef /Size {} /W [1 3 1] /Index [{id} 1 {stream_id} 2] \
             /Root 1 0 R /Prev {} /Length {} >>\nstream\n",
            size + 2,
            previous_xref(file),
            rows.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&rows);
    out.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref_at}\n%%EOF\n").as_bytes());
    out
}

#[test]
fn test_an_object_moved_into_an_object_stream_is_not_a_change() {
    for permission in ALL {
        // Only dictionaries and arrays may live in an object stream.
        for id in [5, 6] {
            let certified = certify(&form(""), permission);
            let moved = move_into_object_stream(&certified, id);
            assert_eq!(verdict(&moved), Verdict::Modified, "object {id} at {permission:?}");
        }
    }
}

/// A signature added after the certification is allowed, and so is one that
/// shows itself on the page; but one drawn over what the page says could
/// change it, and nothing here can tell, so the file is not called intact.
#[test]
fn test_a_signature_drawn_over_the_certified_text_is_not_called_intact() {
    let certified = {
        let content = "BT /F1 12 Tf 20 100 Td (Pay 100) Tj ET 20 150 m 120 150 l S";
        let page_text = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
        certify(&update(&form(""), &[(4, &page_text)]), FormFill)
    };
    let appearance = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 16 >>\nstream\n\
                      1 g 0 0 1 1 re f\nendstream";
    let signed_with = |rect: &str, ap: &str| {
        let field = empty_signature_field(ap).replace("[0 0 0 0]", rect);
        assert!(field.contains(rect), "{field}");
        let grown = update(&certified, &[(61, appearance)]);
        let grown = with_new_field(&grown, &field);
        verdict(&sign_pdf_bytes(&grown, &credentials(), SignOptions::default()).expect("sign"))
    };
    let ap = "/AP << /N 61 0 R >>";
    assert_eq!(signed_with("[0 0 0 0]", ""), Verdict::Intact);
    assert_eq!(signed_with("[20 145 120 180]", ap), Verdict::Intact, "on the signature line");
    assert_eq!(signed_with("[10 90 190 120]", ap), Verdict::Unknown, "over the text");
}

/// An annotation is on one page only (§12.5.2): a signature the certified file
/// has on one page is not put on another, over what that one says.
#[test]
fn test_a_signature_field_put_on_a_second_page_breaks_the_certification() {
    let ap = "/AP << /N 61 0 R >>";
    let appearance = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 16 >>\nstream\n\
                      1 g 0 0 1 1 re f\nendstream";
    let field = empty_signature_field(ap).replace("[0 0 0 0]", "[20 145 120 180]");
    let second = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>";
    let two_pages = "<< /Type /Pages /Kids [3 0 R 60 0 R] /Count 2 >>";
    let file = update(&form(""), &[(2, two_pages), (60, second), (61, appearance)]);
    let certified = certify(&with_new_field(&file, &field), FormFill);
    let sign = |file: &[u8]| {
        verdict(&sign_pdf_bytes(file, &credentials(), SignOptions::default()).expect("sign"))
    };
    assert_eq!(sign(&certified), Verdict::Intact, "signed again as it is");
    let page = second.replace(">>", "/Annots [100 0 R] >>");
    let moved = update(&certified, &[(60, &page)]);
    assert_eq!(sign(&moved), Verdict::CertificationBroken);
}

/// What a signature covers need not be text: the bars of a code, a field's
/// value a reader draws itself, or the text of a page turned upside down.
#[test]
fn test_a_signature_over_bars_a_value_or_a_turned_page_is_not_called_intact() {
    let appearance = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 16 >>\nstream\n\
                      1 g 0 0 1 1 re f\nendstream";
    let verdict_of = |content: &str, page: &str, rect: &str| {
        let shown = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
        let turned = latest(&form(""), 3).replace("/MediaBox", &format!("{page} /MediaBox"));
        let certified = certify(&update(&form(""), &[(3, &turned), (4, &shown)]), FormFill);
        let field = empty_signature_field("/AP << /N 61 0 R >>").replace("[0 0 0 0]", rect);
        let grown = with_new_field(&update(&certified, &[(61, appearance)]), &field);
        verdict(&sign_pdf_bytes(&grown, &credentials(), SignOptions::default()).expect("sign"))
    };
    let bars = "0 g 40 100 2 30 re f 46 100 4 30 re f";
    assert_eq!(verdict_of(bars, "", "[30 95 60 135]"), Verdict::Unknown, "over bars");
    let ground = "0.9 g 20 90 150 50 re f 0 g 25 100 100 1 re f";
    assert_eq!(verdict_of(ground, "", "[25 95 160 135]"), Verdict::Intact, "on its own box");
    assert_eq!(verdict_of("", "", "[5 5 60 35]"), Verdict::Unknown, "over a field's value");
    let upright = "BT /F1 12 Tf -1 0 0 -1 180 60 Tm (Pay 100) Tj ET";
    assert_eq!(
        verdict_of(upright, "/Rotate 180", "[100 40 190 75]"),
        Verdict::Unknown,
        "over text the turn makes upright"
    );
    // The top of a letter slanted so far stands beside its box, at 76 to 85.
    let slanted = |slant: u8| format!("BT /F1 12 Tf 1 0 {slant} 1 40 100 Tm (H) Tj ET");
    assert_eq!(verdict_of(&slanted(3), "", "[60 104 90 112]"), Verdict::Unknown, "over its top");
    assert_eq!(verdict_of(&slanted(0), "", "[60 104 90 112]"), Verdict::Intact, "beside it");
    // A letter of negative size hangs from its line, its top to the left.
    let hanging = "BT /F1 -12 Tf 1 0 3 1 100 100 Tm (H) Tj ET";
    assert_eq!(verdict_of(hanging, "", "[50 86 75 98]"), Verdict::Unknown, "over its top");
    let turned = "BT /F1 12 Tf -1 0 -3 -1 150 100 Tm (H) Tj ET";
    assert_eq!(
        verdict_of(turned, "/Rotate 180", "[102 86 120 98]"),
        Verdict::Unknown,
        "over its top on a page read upside down"
    );
}

/// An edit that the certification forbids can be read back, to go on with; only saving
/// it is refused.
#[test]
fn test_a_forbidden_edit_is_refused_when_it_is_saved_and_not_when_it_is_read() {
    use pdf_oxide::editor::DocumentEditor;
    let content = "BT /F1 12 Tf 40 100 Td (Pay 100) Tj ET";
    let shown = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
    let certified = certify(&update(&form(""), &[(4, &shown)]), FormFill);
    let mut editor = DocumentEditor::from_bytes(certified).expect("open");
    assert_eq!(editor.replace_page_text(0, "Pay", "Get").expect("edit"), 1);
    for _ in 0..2 {
        editor.edit_page(0, |_| Ok(())).expect("read");
    }
    let refused = editor
        .save_to_bytes()
        .expect_err("a change the certification forbids");
    assert_eq!(
        refused.to_string(),
        "Invalid operation: the document's DocMDP certification (P 2) does not permit changes \
         beyond filling in fields, signing and annotations"
    );
}
