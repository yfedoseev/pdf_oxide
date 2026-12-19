//! Text inside deeply nested Form XObjects is extracted, and when the depth
//! guard does stop, it says so.
//!
//! ISO 32000-1:2008 sets **no** limit on Form XObject nesting. §8.10.1 permits
//! a form XObject's content stream to invoke other form XObjects, and Annex C's
//! Table C.1 — which does enumerate architectural limits — lists no nesting
//! bound for XObjects. So the cap is ours, and its value is ours to justify.
//!
//! It was 10. A chain `X0 → … → Xn` with a `Tj` at the bottom extracted at
//! depth 10 and lost the text at exactly 11, while MuPDF recovers it at every
//! depth tested including 40. Ten was also the outlier among this crate's own
//! caps on structurally similar traversals — `MAX_PARSE_DEPTH`,
//! `MAX_SMASK_DEPTH` and `MAX_DETECTION_RECURSION` are all 32.
//!
//! It is now 32, and not unbounded, because two other guards already do most of
//! the work: `processed_xobjects` refuses to re-enter the same (XObject, CTM)
//! pair, which breaks a plain cycle outright, and `MAX_XOBJECT_DECODES` bounds
//! total work at 500 however the graph is shaped. The depth cap bounds the one
//! case those two do not — a cycle that varies its CTM at every level.

use pdf_oxide::document::PdfDocument;

/// A page painting `SHALLOWTEXT`, then invoking a chain of `depth` form
/// XObjects whose innermost member paints `DEEPTEXT`.
fn xobject_chain(depth: usize) -> Vec<u8> {
    let page_content = "BT /F1 12 Tf 1 0 0 1 50 700 Tm (SHALLOWTEXT) Tj ET\n/X0 Do\n";
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> /XObject << /X0 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{page_content}endstream", page_content.len())
            .into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    for i in 0..depth {
        let (body, resources) = if i == depth - 1 {
            (
                "BT /F1 12 Tf 1 0 0 1 50 600 Tm (DEEPTEXT) Tj ET\n".to_string(),
                "<< /Font << /F1 5 0 R >> >>".to_string(),
            )
        } else {
            (
                format!("/X{} Do\n", i + 1),
                format!("<< /XObject << /X{} {} 0 R >> >>", i + 1, 6 + i + 1),
            )
        };
        objs.push(
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {resources} \
                 /Length {} >>\nstream\n{body}endstream",
                body.len()
            )
            .into_bytes(),
        );
    }
    build(&objs)
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// `(shallow reached, deep reached, depth-cap warnings)`.
fn extract(depth: usize) -> (bool, bool, Vec<String>) {
    let doc = PdfDocument::from_bytes(xobject_chain(depth)).expect("open fixture");
    let text = doc.extract_text(0).expect("extract");
    let warnings = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("XObject nesting depth"))
        .map(|w| w.message.clone())
        .collect();
    (text.contains("SHALLOWTEXT"), text.contains("DEEPTEXT"), warnings)
}

#[test]
fn test_text_past_the_old_cap_of_ten_is_extracted() {
    for depth in [11, 15, 32] {
        let (shallow, deep, warnings) = extract(depth);
        // Premise: the page's own text must arrive, or "deep text is missing"
        // would just mean the fixture is broken.
        assert!(shallow, "premise: page-level text missing at depth {depth}");
        assert!(
            deep,
            "text nested {depth} form XObjects deep was dropped. The spec sets \
             no nesting limit (§8.10.1, Table C.1) and MuPDF recovers this at \
             every depth tested including 40.\nWarnings: {warnings:?}"
        );
    }
}

#[test]
fn test_shallow_cases_still_work() {
    // The depths that already worked must keep working: raising a cap should
    // move a boundary, not relocate it.
    for depth in [1, 5, 10] {
        let (shallow, deep, _) = extract(depth);
        assert!(shallow && deep, "depth {depth} regressed");
    }
}

#[test]
fn test_past_the_cap_the_loss_is_reported() {
    // The cap is retained, so the issue's other requirement applies: a caller
    // must be able to tell that content was dropped. `extract_text` returns
    // `Ok` with a shorter document either way.
    let (shallow, deep, warnings) = extract(40);
    assert!(shallow, "premise: page-level text missing");
    assert!(!deep, "premise: depth 40 must exceed the cap");
    assert!(
        !warnings.is_empty(),
        "content past the depth cap vanished and nothing was reported"
    );
    // Also pins the cap's value: the report names the number it stopped at, so
    // this fails loudly if 32 is ever quietly changed back.
    assert!(
        warnings.iter().any(|m| m.contains("32")),
        "the report must name the limit that was hit, and that limit must be \
         32.\nGot: {warnings:?}"
    );
}
