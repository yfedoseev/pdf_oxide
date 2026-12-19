//! Judgement of the changes after a certified revision, on small hand-built
//! files (see `doc_mdp`).

use super::doc_mdp::{changes_after, Changes, DocMdpPermission};
use crate::document::PdfDocument;

fn file(objects: &[(u32, &str)], size: usize, previous: Option<(&[u8], usize)>) -> Vec<u8> {
    let mut out = previous.map_or_else(|| b"%PDF-1.7\n".to_vec(), |(f, _)| f.to_vec());
    let mut entries = Vec::new();
    for (id, body) in objects {
        entries.push((*id, out.len()));
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n");
    if previous.is_none() {
        let _ = size;
        out.extend_from_slice(b"0 1\n0000000000 65535 f \n");
        for (id, offset) in &entries {
            out.extend_from_slice(format!("{id} 1\n{offset:010} 00000 n \n").as_bytes());
        }
    } else {
        for (id, offset) in &entries {
            out.extend_from_slice(format!("{id} 1\n{offset:010} 00000 n \n").as_bytes());
        }
    }
    let prev = previous.map_or(String::new(), |(_, p)| format!(" /Prev {p}"));
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R{prev} >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

const BASE: &[(u32, &str)] = &[
    (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>"),
    (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
    (
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R /Annots [5 0 R] >>",
    ),
    (4, "<< /Length 0 >>\nstream\n\nendstream"),
    (5, "<< /Type /Annot /Subtype /Widget /FT /Tx /T (a) /V (x) /Rect [0 0 5 5] >>"),
    (6, "<< /Fields [5 0 R] >>"),
];

fn startxref(file: &[u8]) -> usize {
    let text = String::from_utf8_lossy(file).into_owned();
    let at = text.rfind("startxref").unwrap() + 10;
    text[at..]
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn judged(objects: &[(u32, &str)], permission: DocMdpPermission) -> Changes {
    let first = file(BASE, 7, None);
    let end = first.len();
    let updated = file(objects, 200, Some((&first, startxref(&first))));
    let previous = PdfDocument::from_bytes(first[..end].to_vec()).unwrap();
    let doc = PdfDocument::from_bytes(updated).unwrap();
    changes_after(&doc, &previous, permission)
}

const TIMESTAMP_FIELD: &str =
    "<< /Type /Annot /Subtype /Widget /FT /Sig /T (ts) /Rect [0 0 0 0] /V 101 0 R >>";
const TIMESTAMP: &str =
    "<< /Type /DocTimeStamp /SubFilter /ETSI.RFC3161 /ByteRange [0 0 0 0] /Contents <00> >>";

#[test]
fn test_a_document_timestamp_may_follow_a_certification_at_every_level() {
    let objects = [
        (6, "<< /Fields [5 0 R 100 0 R] >>"),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R \
             /Annots [5 0 R 100 0 R] >>",
        ),
        (100, TIMESTAMP_FIELD),
        (101, TIMESTAMP),
    ];
    for permission in [
        DocMdpPermission::NoChanges,
        DocMdpPermission::FormFill,
        DocMdpPermission::FormFillAndAnnotate,
    ] {
        assert_eq!(judged(&objects, permission), Changes::Permitted, "{permission:?}");
    }
}

#[test]
fn test_a_visible_signature_may_not_follow_a_no_changes_certification() {
    let objects = [
        (6, "<< /Fields [5 0 R 100 0 R] >>"),
        (
            100,
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (s) /Rect [0 0 9 9] /V 101 0 R >>",
        ),
        (101, "<< /Type /Sig /ByteRange [0 0 0 0] /Contents <00> >>"),
    ];
    assert_eq!(judged(&objects, DocMdpPermission::NoChanges), Changes::NotPermitted);
    assert_eq!(judged(&objects, DocMdpPermission::FormFill), Changes::Permitted);
}

#[test]
fn test_a_document_timestamp_with_an_appearance_is_not_a_timestamp() {
    let objects = [
        (6, "<< /Fields [5 0 R 100 0 R] >>"),
        (
            100,
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (ts) /Rect [0 0 0 0] /V 101 0 R \
             /AP << /N 4 0 R >> >>",
        ),
        (101, TIMESTAMP),
    ];
    assert_eq!(judged(&objects, DocMdpPermission::NoChanges), Changes::NotPermitted);
}

#[test]
fn test_a_new_catalog_is_a_different_document() {
    let swapped = file(
        &[(
            50,
            "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /FT /Sig /Subtype /Widget >>",
        )],
        200,
        None,
    );
    let first = file(BASE, 7, None);
    let mut updated = first.clone();
    let _ = swapped;
    let start = updated.len();
    updated.extend_from_slice(
        b"50 0 obj\n<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /FT /Sig >>\nendobj\n",
    );
    let xref = updated.len();
    updated.extend_from_slice(
        format!(
            "xref\n50 1\n{start:010} 00000 n \ntrailer\n<< /Size 51 /Root 50 0 R /Prev {} >>\n\
             startxref\n{xref}\n%%EOF\n",
            startxref(&first)
        )
        .as_bytes(),
    );
    let previous = PdfDocument::from_bytes(first).unwrap();
    let doc = PdfDocument::from_bytes(updated).unwrap();
    assert_eq!(
        changes_after(&doc, &previous, DocMdpPermission::FormFillAndAnnotate),
        Changes::NotPermitted
    );
}

#[test]
fn test_a_stream_added_to_a_pages_contents_is_a_change_of_the_page() {
    let objects = [
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents [4 0 R 100 0 R] /Annots [5 0 R] >>"),
        (100, "<< /Subtype /Form /Length 0 >>\nstream\n\nendstream"),
    ];
    assert_eq!(judged(&objects, DocMdpPermission::FormFillAndAnnotate), Changes::NotPermitted);
}

#[test]
fn test_a_page_tree_node_may_not_be_reordered_or_replaced() {
    let objects = [
        (2, "<< /Type /Pages /Kids [100 0 R] /Count 1 >>"),
        (
            100,
            "<< /Type /Annot /Subtype /Widget /FT /Sig /Parent 2 0 R /Rect [0 0 0 0] >>",
        ),
    ];
    assert_eq!(judged(&objects, DocMdpPermission::FormFillAndAnnotate), Changes::NotPermitted);
}

#[test]
fn test_a_file_past_the_bounds_is_not_judged_either_way() {
    // The bound is on objects; a structure the walk cannot finish is
    // unchecked, never permitted. A page tree that is its own kid ends.
    let objects = [(2, "<< /Type /Pages /Kids [2 0 R 3 0 R] /Count 1 >>")];
    assert_ne!(judged(&objects, DocMdpPermission::FormFill), Changes::Permitted);
}

/// An incremental update of `first` that defines `objects`, frees `freed`
/// (generation 0 free entries) and adds `trailer` entries.
fn update_ex(first: &[u8], objects: &[(u32, &str)], freed: &[u32], trailer: &str) -> Vec<u8> {
    let mut out = first.to_vec();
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
            "trailer\n<< /Size 200 /Root 1 0 R /Prev {} {trailer} >>\nstartxref\n{xref}\n%%EOF\n",
            startxref(first)
        )
        .as_bytes(),
    );
    out
}

fn judged_in(
    base: &[(u32, &str)],
    objects: &[(u32, &str)],
    freed: &[u32],
    trailer: &str,
    permission: DocMdpPermission,
) -> Changes {
    let first = file(base, 100, None);
    let updated = update_ex(&first, objects, freed, trailer);
    let previous = PdfDocument::from_bytes(first).unwrap();
    let doc = PdfDocument::from_bytes(updated).unwrap();
    changes_after(&doc, &previous, permission)
}

const ALL: [DocMdpPermission; 3] = [
    DocMdpPermission::NoChanges,
    DocMdpPermission::FormFill,
    DocMdpPermission::FormFillAndAnnotate,
];

#[test]
fn test_an_object_freed_by_the_update_is_deleted_whatever_the_loader_recovers() {
    // A generation-0 free entry; the object's old body is still in the file.
    for permission in ALL {
        assert_eq!(
            judged_in(BASE, &[], &[4], "", permission),
            Changes::NotPermitted,
            "{permission:?}"
        );
    }
}

#[test]
fn test_a_timestamp_must_say_it_is_one_in_both_its_type_and_its_subfilter() {
    let objects = [
        (6, "<< /Fields [5 0 R 100 0 R] >>"),
        (100, TIMESTAMP_FIELD),
        (
            101,
            "<< /Type /DocTimeStamp /SubFilter /adbe.pkcs7.detached /ByteRange [0 0 0 0] \
             /Contents <00> >>",
        ),
    ];
    assert_eq!(judged(&objects, DocMdpPermission::NoChanges), Changes::NotPermitted);
}

#[test]
fn test_a_new_signature_field_carries_only_the_keys_of_a_signature_field() {
    let script = (102, "<< /Length 4 >>\nstream\nboom\nendstream");
    for extra in [
        "/AA << /PO << /S /JavaScript /JS 102 0 R >> >>",
        "/A << /S /JavaScript /JS 102 0 R >>",
        "/Kids [5 0 R]",
        "/OC 102 0 R",
    ] {
        let field = format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (ts) /Rect [0 0 0 0] /V 101 0 R \
             {extra} >>"
        );
        let objects = [
            (6, "<< /Fields [5 0 R 100 0 R] >>"),
            (100, field.as_str()),
            (101, TIMESTAMP),
            script,
        ];
        assert_eq!(judged(&objects, DocMdpPermission::NoChanges), Changes::NotPermitted, "{extra}");
        let signature = format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (s) /Rect [0 0 9 9] /V 101 0 R \
             {extra} >>"
        );
        let objects = [
            (6, "<< /Fields [5 0 R 100 0 R] >>"),
            (100, signature.as_str()),
            (101, "<< /Type /Sig /ByteRange [0 0 0 0] /Contents <00> >>"),
            script,
        ];
        assert_eq!(judged(&objects, DocMdpPermission::FormFill), Changes::NotPermitted, "{extra}");
    }
}

#[test]
fn test_removing_a_form_fields_widget_is_not_removing_an_annotation() {
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R /Annots [] >>";
    assert_eq!(
        judged(&[(3, page)], DocMdpPermission::FormFillAndAnnotate),
        Changes::NotPermitted
    );
    assert_eq!(
        judged_in(BASE, &[], &[5], "", DocMdpPermission::FormFillAndAnnotate),
        Changes::NotPermitted
    );
}

#[test]
fn test_an_annotation_that_is_not_a_field_may_be_removed_at_the_annotation_level() {
    let base: Vec<(u32, &str)> = BASE
        .iter()
        .map(|&(id, body)| match id {
            3 => (
                3,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R \
                 /Annots [5 0 R 7 0 R] >>",
            ),
            _ => (id, body),
        })
        .chain([(7, "<< /Type /Annot /Subtype /Text /Rect [0 0 1 1] >>")])
        .collect();
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R \
                /Annots [5 0 R] >>";
    assert_eq!(
        judged_in(&base, &[(3, page)], &[], "", DocMdpPermission::FormFillAndAnnotate),
        Changes::Permitted
    );
    assert_eq!(
        judged_in(&base, &[(3, page)], &[], "", DocMdpPermission::FormFill),
        Changes::NotPermitted
    );
}

/// The signed revision refers to object 98, which it does not define.
fn dangling_base() -> Vec<(u32, &'static str)> {
    BASE.iter()
        .map(|&(id, body)| match id {
            1 => (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /OpenAction 98 0 R >>"),
            _ => (id, body),
        })
        .collect()
}

#[test]
fn test_an_object_the_signed_revision_refers_to_cannot_be_defined_by_the_update() {
    let action = (98, "<< /S /JavaScript /JS (boom) >>");
    for permission in ALL {
        // Reached from a new /DSS.
        let catalog = (
            1,
            "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /OpenAction 98 0 R \
             /DSS << /Certs [98 0 R] >> >>",
        );
        assert_eq!(
            judged_in(&dangling_base(), &[catalog, action], &[], "", permission),
            Changes::NotPermitted,
            "{permission:?}"
        );
        // Or by a catalog whose only change is /DSS.
        let catalog = (
            1,
            "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /OpenAction 98 0 R \
             /DSS << /Certs [] >> >>",
        );
        assert_eq!(
            judged_in(&dangling_base(), &[catalog, action], &[], "", permission),
            Changes::NotPermitted,
            "{permission:?}"
        );
    }
}

fn dss_base() -> Vec<(u32, &'static str)> {
    BASE.iter()
        .map(|&(id, body)| match id {
            1 => (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /DSS 20 0 R >>"),
            _ => (id, body),
        })
        .chain([
            (20, "<< /Certs 21 0 R >>"),
            (21, "[22 0 R]"),
            (22, "<< /Length 4 >>\nstream\nCERT\nendstream"),
        ])
        .collect()
}

#[test]
fn test_a_validation_store_kept_as_indirect_arrays_grows_at_every_level() {
    let objects = [
        (21, "[22 0 R 100 0 R]"),
        (100, "<< /Length 4 >>\nstream\nCRL!\nendstream"),
    ];
    for permission in ALL {
        assert_eq!(
            judged_in(&dss_base(), &objects, &[], "", permission),
            Changes::Permitted,
            "{permission:?}"
        );
    }
}

fn with_metadata() -> Vec<(u32, &'static str)> {
    BASE.iter()
        .map(|&(id, body)| match id {
            1 => (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /Metadata 30 0 R >>"),
            _ => (id, body),
        })
        .chain([(30, "<< /Type /Metadata /Subtype /XML /Length 3 >>\nstream\nxmp\nendstream")])
        .collect()
}

#[test]
fn test_a_saver_rewrites_the_xmp_metadata_at_the_form_fill_levels_only() {
    let rewritten = (30, "<< /Type /Metadata /Subtype /XML /Length 3 >>\nstream\nnew\nendstream");
    assert_eq!(
        judged_in(&with_metadata(), &[rewritten], &[], "", DocMdpPermission::FormFill),
        Changes::Permitted
    );
    assert_eq!(
        judged_in(&with_metadata(), &[rewritten], &[], "", DocMdpPermission::NoChanges),
        Changes::NotPermitted
    );
    // A new metadata stream, named by the catalog.
    let catalog = (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R /Metadata 100 0 R >>");
    let new_stream = (100, "<< /Type /Metadata /Subtype /XML /Length 3 >>\nstream\nnew\nendstream");
    assert_eq!(
        judged_in(&with_metadata(), &[catalog, new_stream], &[], "", DocMdpPermission::FormFill),
        Changes::Permitted
    );
    // A metadata stream that carries anything else is not metadata.
    let odd = (
        30,
        "<< /Type /Metadata /Subtype /XML /Length 3 /Extra 1 0 R >>\nstream\nnew\nendstream",
    );
    assert_eq!(
        judged_in(&with_metadata(), &[odd], &[], "", DocMdpPermission::FormFill),
        Changes::NotPermitted
    );
}

#[test]
fn test_the_form_defaults_a_filler_sets_are_form_fill_but_xfa_is_not() {
    let with = |entry: &str| format!("<< /Fields [5 0 R] {entry} >>");
    for entry in ["/NeedAppearances true", "/DA (/Helv 0 Tf 0 g)", "/DR << >>"] {
        assert_eq!(
            judged(&[(6, with(entry).as_str())], DocMdpPermission::FormFill),
            Changes::Permitted,
            "{entry}"
        );
        assert_eq!(
            judged(&[(6, with(entry).as_str())], DocMdpPermission::NoChanges),
            Changes::NotPermitted,
            "{entry}"
        );
    }
    assert_eq!(
        judged(&[(6, with("/XFA 4 0 R").as_str())], DocMdpPermission::FormFillAndAnnotate),
        Changes::NotPermitted
    );
}

fn with_appearance() -> Vec<(u32, &'static str)> {
    BASE.iter()
        .map(|&(id, body)| match id {
            5 => (
                5,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (a) /V (x) /Rect [0 0 5 5] \
                 /AP 31 0 R >>",
            ),
            _ => (id, body),
        })
        .chain([
            (31, "<< /N 32 0 R >>"),
            (32, "<< /Type /XObject /Subtype /Form /BBox [0 0 5 5] /Length 1 >>\nstream\nq\nendstream"),
        ])
        .collect()
}

#[test]
fn test_a_fields_own_appearance_is_rewritten_in_place_but_a_shared_stream_is_not() {
    let rewritten = (
        32,
        "<< /Type /XObject /Subtype /Form /BBox [0 0 5 5] /Length 1 >>\nstream\nQ\nendstream",
    );
    assert_eq!(
        judged_in(&with_appearance(), &[rewritten], &[], "", DocMdpPermission::FormFill),
        Changes::Permitted
    );
    assert_eq!(
        judged_in(&with_appearance(), &[rewritten], &[], "", DocMdpPermission::NoChanges),
        Changes::NotPermitted
    );
    let indirect_ap = (31, "<< /N 32 0 R /D 32 0 R >>");
    assert_eq!(
        judged_in(&with_appearance(), &[indirect_ap], &[], "", DocMdpPermission::FormFill),
        Changes::Permitted
    );
    // The same stream is also a page's content: editing it edits the page.
    let shared: Vec<(u32, &str)> = with_appearance()
        .into_iter()
        .map(|(id, body)| match id {
            3 => (
                3,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 32 0 R \
                 /Annots [5 0 R] >>",
            ),
            _ => (id, body),
        })
        .collect();
    assert_eq!(
        judged_in(&shared, &[rewritten], &[], "", DocMdpPermission::FormFill),
        Changes::NotPermitted
    );
}

#[test]
fn test_a_field_may_gain_read_only_but_no_other_flag() {
    let field = |flags: &str| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (a) /V (x) /Rect [0 0 5 5] /Ff {flags} >>"
        )
    };
    assert_eq!(
        judged(&[(5, field("1").as_str())], DocMdpPermission::FormFill),
        Changes::Permitted
    );
    assert_eq!(
        judged(&[(5, field("4096").as_str())], DocMdpPermission::FormFill),
        Changes::NotPermitted
    );
}

#[test]
fn test_the_information_dictionary_is_not_changed_or_added_after_a_certification() {
    // A new /Info.
    assert_eq!(
        judged_in(
            BASE,
            &[(40, "<< /Title (t) >>")],
            &[],
            "/Info 40 0 R",
            DocMdpPermission::FormFill
        ),
        Changes::NotPermitted
    );
    assert_ne!(
        judged_in(
            BASE,
            &[(40, "<< /Title (t) >>")],
            &[],
            "/Info 40 0 R",
            DocMdpPermission::NoChanges
        ),
        Changes::Permitted
    );
}

/// A field's snapshot follows its references: the same field written again
/// under another object number is the same field; a changed value it
/// inherits from its parent is a change to it.
#[test]
fn test_a_field_snapshot_is_its_content_not_its_object_numbers() {
    use super::doc_mdp::field_snapshot;
    let first = file(BASE, 7, None);
    let end = first.len();
    let moved = file(
        &[
            (7, "<< /Type /Annot /Subtype /Widget /FT /Tx /T (a) /V (x) /Rect [0 0 5 5] >>"),
            (6, "<< /Fields [7 0 R] >>"),
        ],
        8,
        Some((&first, startxref(&first))),
    );
    let before = field_snapshot(&PdfDocument::from_bytes(first[..end].to_vec()).unwrap()).unwrap();
    let after = field_snapshot(&PdfDocument::from_bytes(moved).unwrap()).unwrap();
    assert_eq!(before.get("a"), after.get("a"));

    let family = |value: &str| {
        let objects = [
            (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>".to_string()),
            (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
            (
                3,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Annots [5 0 R] >>".to_string(),
            ),
            (4, format!("<< /FT /Tx /T (grp) /V ({value}) /Kids [5 0 R] >>")),
            (
                5,
                "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /T (kid) /Rect [0 0 5 5] >>".into(),
            ),
            (6, "<< /Fields [4 0 R] >>".to_string()),
        ];
        let objects: Vec<(u32, &str)> = objects.iter().map(|(i, b)| (*i, b.as_str())).collect();
        field_snapshot(&PdfDocument::from_bytes(file(&objects, 7, None)).unwrap()).unwrap()
    };
    let (one, two) = (family("one"), family("two"));
    assert!(one.contains_key("grp.kid"));
    assert_ne!(one.get("grp.kid"), two.get("grp.kid"), "the kid inherits the value");
}

/// A one-field form, the field (object 5) with `field` entries and the
/// interactive form (object 6) with `form` entries, plus `extra` objects from
/// 7 on.
fn one_field(
    field: &str,
    form: &str,
    extra: &[&str],
) -> std::collections::HashMap<String, super::doc_mdp::FieldSnapshot> {
    let head = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Annots [5 0 R] >>".to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        format!("<< /Type /Annot /Subtype /Widget /FT /Tx /T (a) /Rect [0 0 5 5] {field} >>"),
        format!("<< /Fields [5 0 R] {form} >>"),
    ];
    let mut objects: Vec<(u32, String)> = head
        .into_iter()
        .enumerate()
        .map(|(i, b)| (i as u32 + 1, b))
        .collect();
    objects.extend(
        extra
            .iter()
            .enumerate()
            .map(|(i, b)| (i as u32 + 7, b.to_string())),
    );
    let size = objects.len() + 1;
    let objects: Vec<(u32, &str)> = objects.iter().map(|(i, b)| (*i, b.as_str())).collect();
    super::doc_mdp::field_snapshot(&PdfDocument::from_bytes(file(&objects, size, None)).unwrap())
        .unwrap()
}

#[test]
fn test_a_field_snapshot_holds_the_form_entries_its_appearance_depends_on() {
    let font = |base: &str| {
        format!("/DR << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /{base} >> >> >>")
    };
    let da = "/DA (/F1 9 Tf 0 g)";
    // The /DR font the field's /DA names.
    assert_ne!(
        one_field(da, &font("Helvetica"), &[]).get("a"),
        one_field(da, &font("Courier"), &[]).get("a")
    );
    // The form's /DA, for a field without its own; not for one with it.
    assert_ne!(
        one_field("", "/DA (/F1 9 Tf 0 g)", &[]).get("a"),
        one_field("", "/DA (/F1 12 Tf 1 0 0 rg)", &[]).get("a")
    );
    assert_eq!(
        one_field(da, "/DA (/F1 9 Tf 0 g)", &[]).get("a"),
        one_field(da, "/DA (/F1 12 Tf 1 0 0 rg)", &[]).get("a")
    );
    // Whether the form asks the reader to build appearances.
    assert_ne!(
        one_field(da, "", &[]).get("a"),
        one_field(da, "/NeedAppearances true", &[]).get("a")
    );
}

#[test]
fn test_a_field_snapshot_compares_appearance_streams_by_their_bytes() {
    let ap = |data: &str| {
        let stream = format!("<< /Length {} >>\nstream\n{data}\nendstream", data.len());
        one_field("/AP << /N 7 0 R >>", "", &[&stream])
    };
    assert_ne!(
        ap("0 0 1 1 re f").get("a"),
        ap("0 0 2 2 re f").get("a"),
        "same length, other bytes"
    );
}

#[test]
fn test_an_object_shared_many_times_is_written_once() {
    // A value of many references to one long string: each reference after
    // the first is its digest.
    let refs = "7 0 R ".repeat(20_000);
    let long = format!("({})", "x".repeat(100_000));
    let snapshot = one_field(&format!("/V [{refs}]"), "", &[&long]);
    let size: usize = snapshot
        .values()
        .map(|(f, m)| {
            f.iter().map(String::len).sum::<usize>()
                + m.iter()
                    .map(|(a, b, c)| a.len() + b.len() + c.len())
                    .sum::<usize>()
        })
        .sum();
    assert!(size < 2_000_000, "the snapshot stays small: {size} bytes");
}
