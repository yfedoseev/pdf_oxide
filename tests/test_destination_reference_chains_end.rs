//! Resolving a destination follows a bounded number of steps.
//!
//! A destination may be given indirectly (§12.3.2): as a reference to the
//! array, or as a name looked up in the document's name tree. Resolution
//! followed each step by calling itself again with no limit, so objects that
//! lead back to themselves — an object whose body is a reference to another
//! that refers back — were followed until the stack ran out.

use pdf_oxide::PdfDocument;

/// A one-page document whose catalog carries `catalog_extra`, whose page
/// carries `page_extra`, and which holds the extra `objects` numbered from 10.
fn document(catalog_extra: &str, page_extra: &str, objects: &[&str]) -> Vec<u8> {
    let mut bodies: Vec<(usize, String)> = vec![
        (1, format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>")),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (
            3,
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] {page_extra} >>"),
        ),
    ];
    for (i, body) in objects.iter().enumerate() {
        bodies.push((10 + i, (*body).to_string()));
    }
    let size = 10 + objects.len();
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = vec![None; size];
    for (id, body) in &bodies {
        offsets[*id] = Some(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets[1..] {
        match off {
            Some(off) => pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_outline_destination_through_references_that_loop_ends() {
    // Outline item 11 points at 12, whose body is `13 0 R`, whose body is
    // `12 0 R`.
    let pdf = document(
        "/Outlines 10 0 R",
        "",
        &[
            "<< /Type /Outlines /First 11 0 R /Last 11 0 R /Count 1 >>",
            "<< /Title (Item) /Parent 10 0 R /Dest 12 0 R >>",
            "13 0 R",
            "12 0 R",
        ],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let _ = doc.get_outline();
}

#[test]
fn test_a_link_destination_through_references_that_loop_ends() {
    let pdf = document(
        "",
        "/Annots [10 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /Dest 11 0 R >>",
            "12 0 R",
            "11 0 R",
        ],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let _ = doc.get_annotations(0);
}
