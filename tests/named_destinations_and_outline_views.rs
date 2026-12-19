//! A link's named destination stored as a UTF-16 string resolves, and an
//! outline item keeps the view its destination names.
//!
//! ISO 32000-1:2008 §12.3.2.3 and §7.9.6: named destinations are keyed by
//! byte strings, compared byte for byte; a name may be a text string with a
//! UTF-16BE byte order mark (§7.9.2.2). The link reader decoded such a name
//! lossily (`FE FF` became two U+FFFD), so it never resolved. §12.3.2.2,
//! Table 151: an explicit destination names a page and a view (`/XYZ left
//! top zoom`, `/Fit`, `/FitH top`, …); outline items kept only the page.

use pdf_oxide::annotations::LinkDestination;
use pdf_oxide::PdfDocument;

/// UTF-16BE with its byte order mark, as hex.
fn utf16_hex(s: &str) -> String {
    let mut out = String::from("FEFF");
    for unit in s.encode_utf16() {
        out.push_str(&format!("{unit:04X}"));
    }
    out
}

/// Two pages; page 1 has a link to the named destination `A3` (stored as a
/// UTF-16 string), which the name tree sends to page 2; the outline has two
/// items with explicit views on page 2.
fn file() -> Vec<u8> {
    let name = utf16_hex("A3");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Names << /Dests 6 0 R >> /Outlines 7 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [5 0 R] >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [72 700 200 720] /Border [0 0 0] /Dest <{name}> >>"
        ),
        format!("<< /Names [<{name}> [4 0 R /XYZ 0 700 null]] >>"),
        "<< /Type /Outlines /First 8 0 R /Last 9 0 R /Count 2 >>".to_string(),
        "<< /Title (Zoomed) /Parent 7 0 R /Next 9 0 R /Dest [4 0 R /XYZ 100 500 2] >>".to_string(),
        "<< /Title (Fit width) /Parent 7 0 R /Prev 8 0 R /Dest [4 0 R /FitH 600] >>".to_string(),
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

#[test]
fn test_link_to_a_utf16_named_destination_reads_and_resolves() {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let dest = annots
        .iter()
        .find_map(|a| a.destination.clone())
        .expect("the link's destination");
    let LinkDestination::Named(name) = dest else {
        panic!("expected a named destination, got {dest:?}");
    };
    assert_eq!(name, "A3", "the name decodes as a text string");
    assert_eq!(doc.resolve_named_destination(&name).unwrap(), Some(1));
}

#[test]
fn test_outline_items_keep_their_views() {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    let items = doc.get_outline().unwrap().expect("an outline");
    let zoomed = &items[0];
    let view = zoomed.view.as_ref().expect("the /XYZ view");
    assert_eq!(view.fit_type, "XYZ");
    assert_eq!(view.params, vec![Some(100.0), Some(500.0), Some(2.0)]);
    let fit = items[1].view.as_ref().expect("the /FitH view");
    assert_eq!(fit.fit_type, "FitH");
    assert_eq!(fit.params, vec![Some(600.0)]);
}
