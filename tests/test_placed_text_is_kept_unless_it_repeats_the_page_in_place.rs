//! Text inside a `/PlacedPDF` marked-content scope is page content like any
//! other (ISO 32000-1:2008 §14.6: a marked-content tag does not change what a
//! page draws). It is left out only where it repeats text the page already
//! draws at the same place — a placed copy laid over its own galley — never
//! because its words happen to occur elsewhere on the page.
//!
//! The scope is written as a producer writes it: `/PlacedPDF /MC0 BDC … EMC`.

use pdf_oxide::PdfDocument;

/// Body lines of the page, drawn outside the placed scope, at the left.
fn body() -> String {
    let lines = [
        "The members of the board meet in the hall of the town",
        "and the work of the year is set out in the report of the board.",
        "The report of the year is read and the members vote on it.",
        "The board then sets the budget of the town for the next year.",
        "The members of the board are named for a term of the board.",
        "The hall of the town is open to the members of the public.",
    ];
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("BT /F1 10 Tf 1 0 0 1 60 {} Tm ({l}) Tj ET\n", 700 - i * 14))
        .collect()
}

/// `text` shown line by line inside a `/PlacedPDF` scope, from `(x, y)` down.
fn placed(lines: &[&str], x: f32, y: f32) -> String {
    let shown: String = lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("BT /F1 10 Tf 1 0 0 1 {x} {} Tm ({l}) Tj ET\n", y - i as f32 * 14.0))
        .collect();
    format!("/PlacedPDF /MC0 BDC\n{shown}EMC\n")
}

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 << /Name (Figure) >> >> >> \
         /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(b"xref\n0 6\n0000000000 65535 f \n");
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    out
}

fn text(content: &str) -> String {
    let doc = PdfDocument::from_bytes(page(content)).expect("open");
    doc.extract_text(0).expect("text")
}

/// A sidebar of its own sentences, made of words the body also uses, placed
/// apart from the body: its text is read. Counting shared words would call it
/// a copy of the body.
#[test]
fn test_a_placed_sidebar_of_common_words_is_read() {
    let sidebar = [
        "The year of the board is set in the hall.",
        "The town is the work of the members.",
    ];
    let out = text(&(body() + &placed(&sidebar, 360.0, 500.0)));
    for line in sidebar {
        assert!(out.contains(line), "the placed sidebar line {line:?} is read: {out}");
    }
}

/// A sentence of the body quoted again inside a placed box elsewhere on the
/// page (a pull quote) is drawn twice and read twice: it is not drawn over
/// itself.
#[test]
fn test_a_placed_pull_quote_repeating_the_body_elsewhere_is_read() {
    let quote = "The report of the year is read and the members vote on it.";
    let out = text(&(body() + &placed(&[quote], 300.0, 300.0)));
    assert_eq!(out.matches(quote).count(), 2, "the pull quote and its line: {out}");
}

/// A placed copy laid over the body at the same place is read once.
#[test]
fn test_a_placed_copy_drawn_over_the_body_is_read_once() {
    let lines = [
        "The members of the board meet in the hall of the town",
        "and the work of the year is set out in the report of the board.",
        "The report of the year is read and the members vote on it.",
        "The board then sets the budget of the town for the next year.",
        "The members of the board are named for a term of the board.",
        "The hall of the town is open to the members of the public.",
    ];
    let out = text(&(body() + &placed(&lines, 60.0, 700.0)));
    for line in lines {
        assert_eq!(out.matches(line).count(), 1, "{line:?} once: {out}");
    }
}

/// Text a placed scope draws through a form XObject is read where the form is
/// painted (§8.10.1), through a form invoked by another form as well.
#[test]
fn test_placed_text_drawn_through_nested_forms_is_read() {
    let inner = "BT /F1 10 Tf 1 0 0 1 360 400 Tm (A note set in the inner form.) Tj ET";
    let outer = "/Fm1 Do";
    let content = body() + "/PlacedPDF /MC0 BDC\n/Fm0 Do\nEMC\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R >> \
         /Properties << /MC0 << /Name (Figure) >> >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /XObject << /Fm1 7 0 R >> >> /Length {} >>\nstream\n{outer}\nendstream",
            outer.len() + 1
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{inner}\nendstream",
            inner.len() + 1
        ),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(b"xref\n0 8\n0000000000 65535 f \n");
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    let text = PdfDocument::from_bytes(out)
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("A note set in the inner form."), "{text}");
}

/// A placed copy laid over the body but set in different pieces (a word at a
/// time, as a galley typeset on its own often is) is read once too: it is the
/// same text at the same place once its pieces are joined into the line.
#[test]
fn test_a_placed_copy_set_in_other_pieces_is_read_once() {
    let line = "The members of the board meet in the hall of the town";
    // Each piece starts where its words start in the line (Helvetica at 10 pt).
    let pieces = [
        ("The members", 60.0),
        ("of the board meet", 124.46),
        ("in the hall of the town", 205.62),
    ];
    let body = format!("BT /F1 10 Tf 1 0 0 1 60 700 Tm ({line}) Tj ET\n");
    let copy: String = pieces
        .iter()
        .map(|(t, x)| format!("BT /F1 10 Tf 1 0 0 1 {x} 700 Tm ({t}) Tj ET\n"))
        .collect();
    let out = text(&format!("{body}/PlacedPDF /MC0 BDC\n{copy}EMC\n"));
    assert_eq!(out.matches("members of the board").count(), 1, "{out}");
}
