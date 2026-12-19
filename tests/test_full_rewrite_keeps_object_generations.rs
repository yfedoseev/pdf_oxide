//! A full rewrite writes each object under the generation it had in the
//! source, so every `N G R` it copies still names a defined object, and the
//! cross-reference entry records the same generation.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::DocumentEditor;
use regex::bytes::Regex;
use std::collections::{HashMap, HashSet};

/// A one-page document whose font is object `5 2` (generation 2), named
/// from the page resources and from a second dictionary. The pages node is
/// also at generation 1, and the page at generation 3.
fn document_with_nonzero_generations() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 1 R /Extra 6 0 R >>".to_vec()),
        (2, 1, b"<< /Type /Pages /Kids [3 3 R] /Count 1 >>".to_vec()),
        (
            3,
            3,
            b"<< /Type /Page /Parent 2 1 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /Font << /F1 5 2 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"BT /F1 12 Tf 20 100 Td (hello) Tj ET")),
        (5, 2, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, b"<< /SameFont 5 2 R >>".to_vec()),
    ])
}

/// Every `N G R` found outside stream data, every `N G obj` definition and
/// every in-use cross-reference entry of `pdf`.
struct Structure {
    references: HashSet<(u32, u16)>,
    definitions: HashSet<(u32, u16)>,
    xref_generations: HashMap<u32, u16>,
}

fn scan(pdf: &[u8]) -> Structure {
    let reference = Regex::new(r"(\d+) (\d+) R\b").unwrap();
    let definition = Regex::new(r"(?m)^(\d+) (\d+) obj\b").unwrap();
    let num = |m: &[u8]| std::str::from_utf8(m).unwrap().parse::<u64>().unwrap();
    let references = reference
        .captures_iter(pdf)
        .map(|c| (num(&c[1]) as u32, num(&c[2]) as u16))
        .collect();
    let definitions = definition
        .captures_iter(pdf)
        .map(|c| (num(&c[1]) as u32, num(&c[2]) as u16))
        .collect();

    let xref_at = pdf
        .windows(6)
        .rposition(|w| w == b"\nxref\n")
        .expect("classic xref table")
        + 1;
    let text = String::from_utf8_lossy(&pdf[xref_at..]).into_owned();
    let mut lines = text.lines().skip(1);
    let header = lines.next().unwrap();
    let count: u32 = header.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut xref_generations = HashMap::new();
    for id in 0..count {
        let fields: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
        if fields[2] == "n" {
            xref_generations.insert(id, fields[1].parse().unwrap());
        }
    }
    Structure {
        references,
        definitions,
        xref_generations,
    }
}

fn assert_references_match_definitions(pdf: &[u8]) {
    let s = scan(pdf);
    let mut references: Vec<(u32, u16)> = s.references.iter().copied().collect();
    references.sort_unstable();
    for r in &references {
        assert!(
            s.definitions.contains(r),
            "reference {} {} R has no matching definition",
            r.0,
            r.1
        );
        assert_eq!(
            s.xref_generations.get(&r.0),
            Some(&r.1),
            "xref entry of object {} disagrees with the reference {} {} R",
            r.0,
            r.0,
            r.1
        );
    }
}

#[test]
fn test_full_rewrite_keeps_source_generation_in_definition_and_xref() {
    let mut editor = DocumentEditor::from_bytes(document_with_nonzero_generations()).unwrap();
    editor.set_title("edited");
    let out = editor.save_to_bytes().unwrap();

    let s = scan(&out);
    assert!(s.definitions.contains(&(5, 2)), "font must stay defined as `5 2 obj`");
    assert!(s.definitions.contains(&(3, 3)), "page must stay defined as `3 3 obj`");
    assert!(s.references.contains(&(5, 2)));
    assert_references_match_definitions(&out);
}

#[test]
fn test_full_rewrite_with_nonzero_generations_reloads_the_page_font() {
    let mut editor = DocumentEditor::from_bytes(document_with_nonzero_generations()).unwrap();
    editor.set_title("edited");
    let out = editor.save_to_bytes().unwrap();

    let doc = pdf_oxide::document::PdfDocument::from_bytes(out).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let page = doc.get_page(0).unwrap();
    let font_ref = page
        .as_dict()
        .and_then(|d| d.get("Resources"))
        .and_then(|r| doc.resolve_references(r, 3).ok())
        .and_then(|r| r.as_dict().and_then(|d| d.get("Font").cloned()))
        .and_then(|f| f.as_dict().and_then(|d| d.get("F1").cloned()))
        .expect("page resources name the font");
    let font = doc.resolve_references(&font_ref, 3).unwrap();
    assert_eq!(
        font.as_dict()
            .and_then(|d| d.get("BaseFont"))
            .and_then(|b| b.as_name()),
        Some("Helvetica"),
        "the font reference must resolve to the font dictionary"
    );
}

#[test]
fn test_full_rewrite_of_generation_zero_document_is_unchanged_in_shape() {
    let pdf = common::one_page("BT /F1 12 Tf 20 100 Td (plain) Tj ET");
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.set_title("edited");
    let out = editor.save_to_bytes().unwrap();
    let s = scan(&out);
    assert!(s.definitions.iter().all(|(_, g)| *g == 0));
    assert!(s
        .xref_generations
        .iter()
        .filter(|(id, _)| **id != 0)
        .all(|(_, g)| *g == 0));
    assert_references_match_definitions(&out);
}
