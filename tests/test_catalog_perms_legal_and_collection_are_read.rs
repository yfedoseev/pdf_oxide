//! The catalog's permissions, legal attestation and collection are readable.
//!
//! ISO 32000-1 Table 28: the catalog's `/Perms` (Table 258) names the
//! signatures that grant permissions, `/Legal` (Table 259) records what a
//! certification signature attests to, and `/Collection` (Tables 155-158)
//! makes the document a portable collection with a schema, an initial
//! document, a view and a sort order. They were reachable only through the
//! raw catalog.

use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

fn pdf(catalog_extra: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
        "<< /Type /Sig /Filter /Adobe.PPKLite >>".to_string(),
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
fn test_perms_legal_and_collection_are_read() {
    let doc = PdfDocument::from_bytes(pdf("/Perms << /DocMDP 4 0 R >> \
         /Legal << /JavaScriptActions 0 /NonEmbeddedFonts 2 /Attestation (Fonts are standard) >> \
         /Collection << /Type /Collection /D (cover.pdf) /View /T \
           /Schema << /Type /CollectionSchema \
             /size << /Subtype /Size /N (Size) /O 2 /E true >> \
             /title << /Subtype /S /N (Title) /O 1 /V false >> >> \
           /Sort << /S [/title /size] /A [true false] >> >>"))
    .unwrap();
    let s = doc.viewer_settings().unwrap();

    assert_eq!(s.permissions.doc_mdp, Some(ObjectRef::new(4, 0)));
    assert_eq!(s.permissions.ur3, None);

    let legal = s.legal.expect("the /Legal dictionary was not read");
    assert_eq!(
        legal.counts,
        vec![
            ("JavaScriptActions".to_string(), 0),
            ("NonEmbeddedFonts".to_string(), 2)
        ]
    );
    assert_eq!(legal.attestation.as_deref(), Some("Fonts are standard"));

    let c = s
        .collection
        .expect("the /Collection dictionary was not read");
    assert_eq!(c.initial_document.as_deref(), Some("cover.pdf"));
    assert_eq!(c.view, "T");
    let fields: Vec<(&str, &str, &str, Option<i64>, bool, bool)> = c
        .schema
        .iter()
        .map(|f| {
            (
                f.key.as_str(),
                f.subtype.as_str(),
                f.name.as_str(),
                f.order,
                f.visible,
                f.editable,
            )
        })
        .collect();
    assert_eq!(
        fields,
        vec![
            ("title", "S", "Title", Some(1), false, false),
            ("size", "Size", "Size", Some(2), true, true),
        ]
    );
    assert_eq!(c.sort, vec![("title".to_string(), true), ("size".to_string(), false)]);
}

#[test]
fn test_a_plain_catalog_has_none_of_them() {
    let s = PdfDocument::from_bytes(pdf(""))
        .unwrap()
        .viewer_settings()
        .unwrap();
    assert_eq!(s.permissions.doc_mdp, None);
    assert!(s.legal.is_none());
    assert!(s.collection.is_none());
}
