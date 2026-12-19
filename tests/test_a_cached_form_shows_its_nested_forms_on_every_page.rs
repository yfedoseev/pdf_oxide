//! A form drawn inside another shows its text on every page that draws the
//! outer form (ISO 32000-1:2008 §8.10). On one page the nested form may be
//! skipped, already drawn at the same place by the page itself; the outer
//! form read there must not stand, through the document's cache of forms,
//! for the outer form on a page that never drew the nested one.

use pdf_oxide::page_read_options::{PageReadOptions, RunningArtifacts};
use pdf_oxide::PdfDocument;

fn pdf_of(objects: &[String]) -> Vec<u8> {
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

/// Page 1 draws form B, then form A, which draws B again at the same place;
/// page 2 draws form A alone.
fn nested_forms() -> Vec<u8> {
    let form = |content: &str, resources: &str| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {resources} \
             /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        )
    };
    let page = |contents: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /XObject << /FmA 6 0 R /FmB 7 0 R >> >> >>"
        )
    };
    let stream = |s: &str| format!("<< /Length {} >>\nstream\n{s}\nendstream", s.len());
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(8),
        page(9),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        form("q /FmB Do Q", "<< /XObject << /FmB 7 0 R >> >>"),
        form("BT /F1 12 Tf 72 700 Td (Nested form text) Tj ET", "<< /Font << /F1 5 0 R >> >>"),
        stream("q /FmB Do Q q /FmA Do Q"),
        stream("q /FmA Do Q"),
    ];
    pdf_of(&objects)
}

#[test]
fn test_a_form_nested_in_another_shows_its_text_on_a_page_that_draws_only_the_outer_form() {
    let mut doc = PdfDocument::from_bytes(nested_forms()).expect("open");
    // Both pages show the same line at the same place; the search for running
    // heads and feet is off so each page is read as it is.
    doc.set_page_read_options(
        PageReadOptions::default().with_running_artifacts(RunningArtifacts::Off),
    );
    // Page 1 first, so the outer form is first read where its nested form is
    // skipped.
    let first = doc.extract_text(0).expect("page 1");
    assert!(first.contains("Nested form text"), "page 1: {first:?}");
    let second = doc.extract_text(1).expect("page 2");
    assert!(second.contains("Nested form text"), "page 2 draws the outer form: {second:?}");
}

/// A document whose page 1 draws `page1` and page 2 draws `page2`, with the
/// form F (object 6, drawing form B, object 7, at its own origin) and B (a
/// line of text) in both pages' resources, plus `extra` forms from object 10
/// named `/W1`, `/W2`, ... in order.
fn forms_document(page1: &str, page2: &str, extra: &[String]) -> Vec<u8> {
    let names: String = (0..extra.len())
        .map(|i| format!("/W{} {} 0 R ", i + 1, 10 + i))
        .collect();
    let page = |contents: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /XObject << /FmF 6 0 R /FmB 7 0 R {names}>> >> >>"
        )
    };
    let form = |content: &str, resources: &str| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {resources} \
             /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        )
    };
    let stream = |s: &str| format!("<< /Length {} >>\nstream\n{s}\nendstream", s.len());
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(8),
        page(9),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        form("q /FmB Do Q", "<< /XObject << /FmB 7 0 R >> >>"),
        form("BT /F1 12 Tf 72 700 Td (Nested form text) Tj ET", "<< /Font << /F1 5 0 R >> >>"),
        stream(page1),
        stream(page2),
    ];
    objects.extend(extra.iter().cloned());
    pdf_of(&objects)
}

fn reading_each_page(pdf: Vec<u8>) -> (String, String) {
    let mut doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.set_page_read_options(
        PageReadOptions::default().with_running_artifacts(RunningArtifacts::Off),
    );
    (doc.extract_text(0).expect("page 1"), doc.extract_text(1).expect("page 2"))
}

#[test]
fn test_a_form_replayed_on_a_page_that_already_drew_its_nested_form_shows_it_once() {
    // Page 1 draws F, which draws B. Page 2 draws B itself and then F, at the
    // same place: F's B is already drawn there and is not shown twice.
    let (_, second) =
        reading_each_page(forms_document("q /FmF Do Q", "q /FmB Do Q q /FmF Do Q", &[]));
    assert_eq!(second.matches("Nested form text").count(), 1, "page 2: {second:?}");
}

#[test]
fn test_a_form_cut_short_by_the_nesting_limit_shows_its_text_where_drawn_shallower() {
    // Page 1 draws F at the bottom of a chain of 31 forms, so F's own nested
    // form B lies past the nesting limit there. Page 2 draws F directly, and
    // B's text is shown.
    let wrappers: Vec<String> = (0..31)
        .map(|i| {
            let next = if i == 30 {
                "/FmF".to_string()
            } else {
                format!("/W{}", i + 2)
            };
            let content = format!("q {next} Do Q");
            let mut res = String::from("<< /XObject << /FmF 6 0 R ");
            for k in 0..31 {
                res.push_str(&format!("/W{} {} 0 R ", k + 1, 10 + k));
            }
            res.push_str(">> >>");
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {res} \
                 /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            )
        })
        .collect();
    let (_, second) = reading_each_page(forms_document("q /W1 Do Q", "q /FmF Do Q", &wrappers));
    assert!(second.contains("Nested form text"), "page 2: {second:?}");
}
