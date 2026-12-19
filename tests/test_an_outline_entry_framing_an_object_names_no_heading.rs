//! An outline entry whose destination frames a rectangle names an object on
//! the page, not a heading.
//!
//! A `/FitR` destination (ISO 32000-1:2008 Table 151) asks the viewer to
//! magnify the page until a given rectangle fills the window: the place of a
//! part, a label or a figure. A drawing tool writes one such entry for every
//! part and every signal name on a sheet, and each name is also printed on the
//! sheet, alone on its line. An entry that goes to a position on the page, or
//! to the whole page, still names the heading there.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn headings(md: &str) -> Vec<&str> {
    md.lines().filter(|l| l.starts_with('#')).collect()
}

/// A sheet: a title line over a sentence, and labels set apart across it.
/// `entries` are the outline's items as (title, destination array tail).
fn sheet(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut c = String::new();
    c.push_str("BT /F2 9 Tf 72 720 Td (Overview) Tj ET\n");
    c.push_str(
        "BT /F1 9 Tf 72 706 Td (The sheet shows the parts and the signals between them.) Tj ET\n",
    );
    for (x, y, t) in [
        (100, 500, "NETA"),
        (400, 500, "NETA"),
        (100, 400, "Q7"),
        (400, 300, "R12"),
        (250, 200, "NETB"),
    ] {
        c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
    }
    let first = 7;
    let last = first + entries.len() - 1;
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 99 0 R >>"
                .to_vec(),
        ),
        (
            4,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            6,
            0,
            format!("<< /Type /Outlines /First {first} 0 R /Last {last} 0 R /Count {} >>", entries.len())
                .into_bytes(),
        ),
        (99, 0, stream_body("", c.as_bytes())),
    ];
    for (k, (title, view)) in entries.iter().enumerate() {
        let n = first + k;
        let mut d =
            format!("<< /Title ({title}) /Parent 6 0 R /A << /S /GoTo /D [3 0 R {view}] >>");
        if n > first {
            d += &format!(" /Prev {} 0 R", n - 1);
        }
        if n < last {
            d += &format!(" /Next {} 0 R", n + 1);
        }
        d += " >>";
        objects.push((n as u32, 0, d.into_bytes()));
    }
    build_pdf_from_objects(&objects)
}

#[test]
fn test_entries_framing_parts_and_signals_make_no_headings() {
    let pdf = sheet(&[
        ("NETA", "/FitR 95 495 130 512"),
        ("Q7", "/FitR 95 395 115 412"),
        ("R12", "/FitR 395 295 420 312"),
        ("NETB", "/FitR 245 195 280 212"),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let found: Vec<&str> = headings(&md)
        .into_iter()
        .filter(|h| !h.ends_with("Overview"))
        .collect();
    assert!(found.is_empty(), "a label on the sheet became a heading: {found:?}\n{md}");
    for label in ["NETA", "Q7", "R12", "NETB"] {
        assert!(md.contains(label), "{label} is gone: {md}");
    }
}

#[test]
fn test_an_entry_to_a_position_still_names_its_heading() {
    let pdf = sheet(&[
        ("Overview", "/XYZ 72 732 0"),
        ("Q7", "/FitR 95 395 115 412"),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let found = headings(&md);
    assert_eq!(found.len(), 1, "{md}");
    assert!(found[0].ends_with("Overview"), "{md}");
}
