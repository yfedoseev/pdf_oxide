//! A structure tree that types ordinary paragraph lines as `/H1` does not
//! make markdown and HTML write one heading per line.
//!
//! The element type is evidence, not proof (ISO 32000-1:2008 §14.8.4.3): the
//! lines are the page's body size and weight and the paragraph runs over
//! several lines, so the reader sees body text. A bold heading above them,
//! and a short heading a producer sets in the body size, stay headings.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// One tagged page. Each line is (y, font 1 = Times, 2 = Times-Bold, size,
/// structure type, text); MCID k is line k.
fn page(lines: &[(f32, u8, f32, &str, &str)]) -> Vec<u8> {
    let mut content = String::new();
    for (k, (y, font, size, tag, text)) in lines.iter().enumerate() {
        content.push_str(&format!(
            "/{tag} <</MCID {k}>> BDC BT /F{font} {size} Tf 1 0 0 1 72 {y} Tm ({text}) Tj ET EMC\n"
        ));
    }
    let n = lines.len();
    let kids: String = (0..n).map(|k| format!("{} 0 R ", 10 + k)).collect();
    let mut buf = Vec::new();
    let mut off = vec![0usize; 10 + n + 1];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, &format!("<< /Type /StructTreeRoot /K [{kids}] >>"));
    for (k, (_, _, _, tag, _)) in lines.iter().enumerate() {
        obj(
            &mut buf,
            &mut off,
            10 + k,
            &format!("<< /Type /StructElem /S /{tag} /P 9 0 R /Pg 3 0 R /K {k} >>"),
        );
    }
    write_xref(&mut buf, &off[..10 + n]);
    buf
}

const INTRO: &str =
    "Boats moored under the harbour rules have the option to fly the flag to show they are ready";
const BODY_1: &str =
    "For a mooring, the boat shall carry a plate or a label with the berth number as it is set out";
const BODY_2: &str =
    "in the list below. The berth number must always be easy to see when the boat is in use.";
const BODY_3: &str =
    "Painted labels must be placed on the side of the boat or inside a locker near the helm.";

fn outputs(pdf: Vec<u8>) -> [(&'static str, String); 2] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    [
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_a_tagged_heading_set_as_body_text_reads_as_a_paragraph() {
    let pdf = page(&[
        (720.0, 1, 11.0, "P", INTRO),
        (690.0, 2, 12.0, "H1", "3. CERTIFICATION"),
        (670.0, 1, 11.0, "H1", BODY_1),
        (656.0, 1, 11.0, "H1", BODY_2),
        (630.0, 1, 11.0, "H1", BODY_3),
    ]);
    for (surface, out) in outputs(pdf) {
        let heading = |text: &str| {
            if surface == "markdown" {
                format!("# {text}")
            } else {
                format!("<h1>{text}")
            }
        };
        assert!(
            out.contains(&heading("3. CERTIFICATION")),
            "{surface}: the bold heading stays: {out}"
        );
        for line in [BODY_1, BODY_2, BODY_3] {
            assert!(out.contains(line), "{surface}: {line:?} kept: {out}");
            assert!(!out.contains(&heading(line)), "{surface}: {line:?} is not a heading: {out}");
        }
    }
}

#[test]
fn test_a_short_tagged_heading_in_the_body_size_stays_a_heading() {
    let pdf = page(&[
        (720.0, 1, 11.0, "H1", "Overview"),
        (700.0, 1, 11.0, "P", BODY_1),
        (686.0, 1, 11.0, "P", BODY_2),
    ]);
    for (surface, out) in outputs(pdf) {
        let heading = if surface == "markdown" {
            "# Overview"
        } else {
            "<h1>Overview"
        };
        assert!(out.contains(heading), "{surface}: {out}");
    }
}
