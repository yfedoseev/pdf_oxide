//! Marked content referenced from the structure tree belongs to the page of
//! its element (or the nearest ancestor that names one) when the reference
//! names none.
//!
//! ISO 32000-1:2008 §14.7.4.3, Table 324: an MCR's `/Pg` is "required if the
//! structure element containing the marked-content reference has no such
//! entry", which makes the element's page the default; §14.7.2, Table 323:
//! an element's `/Pg` holds for its content items. Element pages are
//! inherited down the tree in the same way. MCRs and integer MCIDs without a
//! `/Pg` of their own were attributed to the first page.

use pdf_oxide::structure::{StructChild, StructElem};
use pdf_oxide::PdfDocument;

/// Two pages; the structure tree's second paragraph is on page 2 (object
/// 4) and refers to its content by an MCR without `/Pg`, and a span below a
/// section with `/Pg` 4 has an integer MCID. The document element sets
/// `/Lang (en-GB)` and the section `/Lang (fr)`.
fn file() -> Vec<u8> {
    let page = |content: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> \
             /StructParents {} >>",
            content - 5
        )
    };
    let stream = |text: &str, mcids: &[u32]| {
        let body: String = mcids
            .iter()
            .enumerate()
            .map(|(k, m)| {
                format!(
                    "/P << /MCID {m} >> BDC BT /F1 12 Tf 72 {} Td ({text} {m}) Tj ET EMC ",
                    700 - 20 * k
                )
            })
            .collect();
        format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page(5),
        page(6),
        stream("First page", &[0]),
        stream("Second page", &[0, 1]),
        "<< /Type /StructTreeRoot /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Document /P 7 0 R /Lang (en-GB) /K [9 0 R 10 0 R 11 0 R] >>"
            .to_string(),
        "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /P /P 8 0 R /Pg 4 0 R /K [<< /Type /MCR /MCID 0 >>] >>"
            .to_string(),
        "<< /Type /StructElem /S /Sect /P 8 0 R /Pg 4 0 R /Lang (fr) /K [12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Span /P 11 0 R /K 1 >>".to_string(),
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
    pdf
}

/// Every (structure type, MCID, page) in document order.
fn content_refs(elem: &StructElem, out: &mut Vec<(String, u32, u32)>) {
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { mcid, page, .. } => {
                out.push((format!("{:?}", elem.struct_type), *mcid, *page));
            },
            StructChild::StructElem(e) => content_refs(e, out),
            _ => {},
        }
    }
}

#[test]
fn test_mcr_and_mcid_without_pg_take_the_elements_page() {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    let tree = doc.structure_tree().unwrap().expect("a structure tree");
    let mut refs = Vec::new();
    for e in &tree.root_elements {
        content_refs(e, &mut refs);
    }
    assert!(refs.contains(&("P".into(), 0, 0)), "page 1's paragraph: {refs:?}");
    assert!(
        refs.contains(&("P".into(), 0, 1)),
        "the MCR without /Pg is on its element's page, page 2: {refs:?}"
    );
    assert!(
        refs.contains(&("Span".into(), 1, 1)),
        "the span's MCID is on its ancestor's page, page 2: {refs:?}"
    );
}

/// (structure type, language) of every element, in document order.
fn langs(elem: &StructElem, out: &mut Vec<(String, Option<String>)>) {
    out.push((format!("{:?}", elem.struct_type), elem.lang.as_deref().map(str::to_string)));
    for child in &elem.children {
        if let StructChild::StructElem(e) = child {
            langs(e, out);
        }
    }
}

#[test]
fn test_lang_is_inherited_from_the_nearest_ancestor_that_sets_it() {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    let tree = doc.structure_tree().unwrap().expect("a structure tree");
    let mut out = Vec::new();
    for e in &tree.root_elements {
        langs(e, &mut out);
    }
    let en = Some("en-GB".to_string());
    let fr = Some("fr".to_string());
    assert_eq!(
        out,
        [
            ("Document".to_string(), en.clone()),
            ("P".to_string(), en.clone()),
            ("P".to_string(), en),
            ("Sect".to_string(), fr.clone()),
            ("Span".to_string(), fr),
        ]
    );
    // An inherited language is the ancestor's string, shared rather than
    // copied into each descendant.
    let document = &tree.root_elements[0];
    let StructChild::StructElem(first) = &document.children[0] else {
        panic!("the first child is a paragraph");
    };
    assert!(std::sync::Arc::ptr_eq(
        document.lang.as_ref().unwrap(),
        first.lang.as_ref().unwrap()
    ));
}
