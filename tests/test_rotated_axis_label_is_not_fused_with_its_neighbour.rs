//! A chart's rotated axis label must not absorb the label on the line beneath.
//!
//! A month/year axis is drawn in a rotated writing frame — `Tm [0 18 -18 0]`,
//! so the run advances along page *y* — with the year set one `1.2 Td` line
//! step from the month. ISO 32000-1:2008 §9.4.4 (`docs/spec/pdf.md`) applies a
//! glyph's displacement in text space, so which page axis a line advances
//! along is a property of the text matrix; nothing lets a consumer assume it
//! is x.
//!
//! `TextSpan::bbox` stores the axis-aligned box in page space, which for such
//! a run is transposed: the advance lands in `height` and `width` carries only
//! the font size. Measured on that box the month and the year sat 7.62 pt
//! apart in y — under every surface's half-em line threshold — where the real
//! step was 21.60 pt. All three converters therefore read the two as one line
//! and, finding no x gap either, emitted them fused as `Nov07`: a string no
//! consumer can split back apart. `extract_text` resolves the same page to
//! `Nov` and `07` on separate lines, so the surfaces disagreed.
//!
//! The page here draws its axis the way such charts do: `/Rotate 90`, the
//! font selected at size 1 with the 18 pt size folded into the text matrix,
//! and the year line reached with `Td` rather than a fresh `Tm`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica advance widths in thousandths of an em, so the `/Widths` array
/// and the extracted geometry describe the same advances.
fn advance_mille(c: char) -> u32 {
    match c {
        'M' => 833,
        'N' => 722,
        'o' | 'a' | 'v' | 'r' | 'y' | 'n' | 'e' | 'c' | 'g' => 556,
        'J' | 'S' | 'A' => 611,
        '0' | '1' | '7' | '8' | '9' => 556,
        ' ' => 278,
        _ => 556,
    }
}

fn widths_array() -> String {
    (32u8..=122)
        .map(|c| advance_mille(c as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: Vec<u8>, rotate: i32) -> Vec<u8> {
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /FirstChar 32 /LastChar 122 /Widths [{}] >>",
        widths_array()
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Rotate {rotate} \
             /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        )
        .into_bytes(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        font.into_bytes(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// The chart's ticks, month above year.
const TICKS: [(&str, &str); 4] = [("Jan", "07"), ("Mar", "07"), ("Nov", "07"), ("Jan", "08")];

/// The axis, in a rotated text frame.
///
/// `0 18 -18 0 e f Tm` makes the writing direction page +y at 18 pt, with the
/// font selected at size 1. Each tick draws the year one `1.2 Td` step off the
/// month's line and then steps back — so the two
/// labels of a tick are a real line apart and neither a fresh `Tm` nor a
/// hand-computed offset stands in for it.
fn rotated_axis(ticks: &[(&str, &str)]) -> String {
    let mut out = String::from("BT\n/F1 1 Tf\n");
    for (i, (month, year)) in ticks.iter().enumerate() {
        // A fresh line origin per tick, marching along the axis.
        let f = 120.0 + i as f32 * 66.0;
        out.push_str(&format!("0 18 -18 0 460.00 {f:.2} Tm\n"));
        // Down one line for the year, then back up for the month.
        out.push_str(&format!("0 -1.2 Td ({year}) Tj\n"));
        out.push_str(&format!("0 1.2 Td ({month}) Tj\n"));
    }
    out.push_str("ET\n");
    out
}

/// An upright caption line, set as ordinary text. This
/// is the control: `page_bbox` is the identity at rotation 0, so this text
/// must render exactly as it always has.
fn upright_caption() -> String {
    let mut out = String::from("BT\n/F1 12 Tf\n1 0 0 1 60.00 700.00 Tm\n");
    out.push_str("(Tide heights by month) Tj\n");
    out.push_str("ET\n");
    out
}

fn surfaces(pdf: &[u8]) -> (String, String, String) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open fixture");
    let opts = ConversionOptions::default();
    (
        doc.extract_text(0).expect("text"),
        doc.to_markdown(0, &opts).expect("markdown"),
        doc.to_html(0, &opts).expect("html"),
    )
}

/// One tick of the axis: the month and the year beneath it, and nothing else.
///
/// This is the minimal reproducer. With several ticks on the page the reading
/// order partitions the months from the years before the converters see them,
/// and the fusion never gets a chance to happen — so a richer fixture passes
/// on the unfixed tree and proves nothing. `MULTI_TICK` below covers that
/// arrangement separately.
const ONE_TICK: [(&str, &str); 1] = [("Nov", "07")];

/// The premise: the fixture really does reproduce the corpus geometry — two
/// labels whose stored boxes sit under the half-em line threshold while their
/// displayed boxes are a full 21.6 pt line step apart. Without this the tests
/// below could pass on a page that never had the defect.
#[test]
fn test_fixture_reproduces_the_transposed_geometry() {
    let pdf = build_pdf(rotated_axis(&ONE_TICK).into_bytes(), 90);
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let spans = doc.extract_spans(0).expect("spans");
    let nov = spans
        .iter()
        .find(|s| s.text.trim() == "Nov")
        .expect("the Nov label");
    let year = spans
        .iter()
        .find(|s| s.text.trim() == "07")
        .expect("the year under Nov");

    assert!(
        (nov.rotation_degrees - 90.0).abs() < 0.5,
        "the axis must extract as a 90-degree run, got {}",
        nov.rotation_degrees
    );
    let raw = (nov.bbox.y - year.bbox.y).abs();
    let threshold = nov.font_size * 0.5;
    assert!(
        raw < threshold,
        "the stored boxes must look like one line ({raw:.2} pt apart, threshold {threshold:.2}) \
         or the fixture does not carry the defect"
    );
    let displayed = (nov.page_bbox().y - year.page_bbox().y).abs();
    assert!(
        (displayed - 21.6).abs() < 1.0,
        "the displayed boxes must be one 1.2 em line step apart, got {displayed:.2} pt"
    );
}

/// The defect itself, on every surface that consumes span geometry.
///
/// On the unfixed tree plain text emitted `07Nov` and markdown `## Nov07`.
/// HTML already separated the two — it reaches the same question through a
/// different path — and is asserted here so it cannot regress into the others.
#[test]
fn test_no_surface_fuses_the_month_with_the_year_beneath_it() {
    let pdf = build_pdf(rotated_axis(&ONE_TICK).into_bytes(), 90);
    let (text, markdown, html) = surfaces(&pdf);
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            !out.contains("Nov07") && !out.contains("07Nov"),
            "{name} fused the month with the year beneath it:\n{out}"
        );
        assert!(
            out.contains("Nov") && out.contains("07"),
            "{name} lost one of the two labels:\n{out}"
        );
    }
}

/// Separating the two lines must not go on to split the labels themselves.
/// `Nov` is three glyphs of one run on one rotated line, and a fix that
/// measured the wrong axis in the other direction would scatter it.
#[test]
fn test_rotated_label_is_not_split_into_glyphs() {
    let pdf = build_pdf(rotated_axis(&ONE_TICK).into_bytes(), 90);
    let (text, markdown, html) = surfaces(&pdf);
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            !out.contains("N o v") && !out.contains("N ov") && !out.contains("No v"),
            "{name} split a rotated label into glyphs:\n{out}"
        );
    }
}

/// A whole axis of four ticks, which the reading order splits into a row of
/// months and a row of years. That arrangement was already correct before the
/// fix and must stay so: no tick may fuse, and no label may be lost.
#[test]
fn test_full_rotated_axis_keeps_every_label_separate() {
    let pdf = build_pdf(rotated_axis(&TICKS).into_bytes(), 90);
    let (text, markdown, html) = surfaces(&pdf);
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        for (month, year) in TICKS {
            assert!(
                !out.contains(&format!("{month}{year}"))
                    && !out.contains(&format!("{year}{month}")),
                "{name} fused the {month}/{year} tick:\n{out}"
            );
        }
        assert_eq!(
            out.matches("Nov").count(),
            1,
            "{name} must carry the Nov label exactly once:\n{out}"
        );
        assert_eq!(
            out.matches("08").count(),
            1,
            "{name} must carry the 08 label exactly once:\n{out}"
        );
    }
}

/// The upright control, on a page with no rotation at all: ordinary text must
/// be unchanged by consulting the writing frame, because `page_bbox` is the
/// identity at rotation 0. This is what bounds the change to rotated runs.
#[test]
fn test_upright_text_on_an_unrotated_page_is_untouched() {
    let pdf = build_pdf(upright_caption().into_bytes(), 0);
    let (text, markdown, html) = surfaces(&pdf);
    let expected = "Tide heights by month";
    assert!(text.contains(expected), "plain text changed:\n{text}");
    assert!(markdown.contains(expected), "markdown changed:\n{markdown}");
    assert!(html.contains(expected), "html changed:\n{html}");
}
