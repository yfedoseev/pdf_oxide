//! A one-line note set in the size and weight the page sets its paragraphs
//! in is body text, though more runs of a smaller size (a grid of short
//! cells) put the page's base a fifth under it. Judged by the run alone, a
//! line whose sentence does not run on into the next was made a heading.
//! Invented text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"BT /F2 16 Tf 1 0 0 1 268.00 685.00 Tm (Notice:) Tj ET\n\
    BT /F1 14 Tf 1 0 0 1 72.00 659.00 Tm (the quiet river bends past the old mill where morning light) Tj ET\n\
    BT /F1 14 Tf 1 0 0 1 72.00 642.20 Tm (falls on the stones and small boats drift slowly toward the) Tj ET\n\
    BT /F1 14 Tf 1 0 0 1 72.00 625.40 Tm (harbour while gulls circle over the water and the village wakes) Tj ET\n\
    BT /F1 14 Tf 1 0 0 1 72.00 608.60 Tm (and the lanes beyond.) Tj ET\n\
    BT /F1 14 Tf 1 0 0 1 72.00 570.00 Tm (Kept for the harbour ledger only.) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 540.00 Tm (the quiet river bends past the old mill where morning light falls on) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 526.20 Tm (past the old mill where morning light falls on the stones and small) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 512.40 Tm (where morning light falls on the stones and small boats drift slowly toward) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 498.60 Tm (on the stones and small boats drift slowly toward the harbour while gulls) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 484.80 Tm (small boats drift slowly toward the harbour while gulls circle over the water) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 471.00 Tm (toward the harbour while gulls circle over the water and the village wakes) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 457.20 Tm (gulls circle over the water and the village wakes to another ordinary day) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 443.40 Tm (water and the village wakes to another ordinary day of work and trade) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 429.60 Tm (wakes to another ordinary day of work and trade along the shore the) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 415.80 Tm (day of work and trade along the shore the quiet river bends past) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 402.00 Tm (trade along the shore the quiet river bends past the old mill where) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 388.20 Tm (the quiet river bends past the old mill where morning light falls on) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 374.40 Tm (past the old mill where morning light falls on the stones and small) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 360.60 Tm (where morning light falls on the stones and small boats drift slowly toward) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 346.80 Tm (on the stones and small boats drift slowly toward the harbour while gulls) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 333.00 Tm (small boats drift slowly toward the harbour while gulls circle over the water) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 319.20 Tm (toward the harbour while gulls circle over the water and the village wakes) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 305.40 Tm (gulls circle over the water and the village wakes to another ordinary day) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 291.60 Tm (water and the village wakes to another ordinary day of work and trade) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 277.80 Tm (wakes to another ordinary day of work and trade along the shore the) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 264.00 Tm (day of work and trade along the shore the quiet river bends past) Tj ET\n\
    BT /F1 11.5 Tf 1 0 0 1 72.00 250.20 Tm (trade along the shore the quiet river bends past the old mill where) Tj ET\n";
const STREAM_12: &[u8] = b"BT /F2 14 Tf 1 0 0 1 36.00 740.00 Tm (Yearly Tally) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 715.00 Tm (the quiet) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 715.00 Tm (quiet river) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 715.00 Tm (river bends) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 715.00 Tm (bends past) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 715.00 Tm (past the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 700.00 Tm (the old) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 700.00 Tm (old mill) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 700.00 Tm (mill where) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 700.00 Tm (where morning) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 700.00 Tm (morning light) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 685.00 Tm (light falls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 685.00 Tm (falls on) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 685.00 Tm (on the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 685.00 Tm (the stones) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 685.00 Tm (stones and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 670.00 Tm (and small) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 670.00 Tm (small boats) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 670.00 Tm (boats drift) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 670.00 Tm (drift slowly) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 670.00 Tm (slowly toward) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 655.00 Tm (toward the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 655.00 Tm (the harbour) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 655.00 Tm (harbour while) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 655.00 Tm (while gulls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 655.00 Tm (gulls circle) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 640.00 Tm (circle over) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 640.00 Tm (over the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 640.00 Tm (the water) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 640.00 Tm (water and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 640.00 Tm (and the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 625.00 Tm (the village) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 625.00 Tm (village wakes) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 625.00 Tm (wakes to) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 625.00 Tm (to another) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 625.00 Tm (another ordinary) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 610.00 Tm (ordinary day) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 610.00 Tm (day of) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 610.00 Tm (of work) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 610.00 Tm (work and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 610.00 Tm (and trade) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 595.00 Tm (trade along) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 595.00 Tm (along the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 595.00 Tm (the shore) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 595.00 Tm (shore the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 595.00 Tm (the quiet) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 580.00 Tm (quiet river) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 580.00 Tm (river bends) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 580.00 Tm (bends past) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 580.00 Tm (past the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 580.00 Tm (the old) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 565.00 Tm (old mill) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 565.00 Tm (mill where) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 565.00 Tm (where morning) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 565.00 Tm (morning light) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 565.00 Tm (light falls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 550.00 Tm (falls on) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 550.00 Tm (on the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 550.00 Tm (the stones) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 550.00 Tm (stones and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 550.00 Tm (and small) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 535.00 Tm (small boats) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 535.00 Tm (boats drift) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 535.00 Tm (drift slowly) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 535.00 Tm (slowly toward) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 535.00 Tm (toward the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 520.00 Tm (the harbour) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 520.00 Tm (harbour while) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 520.00 Tm (while gulls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 520.00 Tm (gulls circle) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 520.00 Tm (circle over) Tj ET\n\
    BT /F3 12 Tf 1 0 0 1 36.00 486.00 Tm (* Each keeps an equal share in the harbour fund.) Tj ET\n\
    BT /F2 14 Tf 1 0 0 1 36.00 450.00 Tm (Second Tally) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 425.00 Tm (the quiet) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 425.00 Tm (quiet river) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 425.00 Tm (river bends) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 425.00 Tm (bends past) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 425.00 Tm (past the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 410.00 Tm (mill where) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 410.00 Tm (where morning) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 410.00 Tm (morning light) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 410.00 Tm (light falls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 410.00 Tm (falls on) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 395.00 Tm (stones and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 395.00 Tm (and small) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 395.00 Tm (small boats) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 395.00 Tm (boats drift) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 395.00 Tm (drift slowly) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 380.00 Tm (the harbour) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 380.00 Tm (harbour while) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 380.00 Tm (while gulls) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 380.00 Tm (gulls circle) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 380.00 Tm (circle over) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 365.00 Tm (water and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 365.00 Tm (and the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 365.00 Tm (the village) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 365.00 Tm (village wakes) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 365.00 Tm (wakes to) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 350.00 Tm (ordinary day) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 350.00 Tm (day of) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 350.00 Tm (of work) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 350.00 Tm (work and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 350.00 Tm (and trade) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 335.00 Tm (the shore) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 335.00 Tm (shore the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 335.00 Tm (the quiet) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 335.00 Tm (quiet river) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 335.00 Tm (river bends) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 320.00 Tm (the old) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 320.00 Tm (old mill) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 320.00 Tm (mill where) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 320.00 Tm (where morning) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 320.00 Tm (morning light) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 305.00 Tm (on the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 305.00 Tm (the stones) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 305.00 Tm (stones and) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 305.00 Tm (and small) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 305.00 Tm (small boats) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 36.00 290.00 Tm (slowly toward) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 120.00 290.00 Tm (toward the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 220.00 290.00 Tm (the harbour) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 340.00 290.00 Tm (harbour while) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 450.00 290.00 Tm (while gulls) Tj ET\n\
    BT /F3 12 Tf 1 0 0 1 36.00 260.00 Tm (bends past the old mill where morning light falls on the stones ) Tj ET\n\
    BT /F3 12 Tf 1 0 0 1 36.00 245.00 Tm (morning light falls on the stones and small boats drift slowly toward) Tj ET\n\
    BT /F3 12 Tf 1 0 0 1 36.00 230.00 Tm (the stones and small boats drift.) Tj ET\n";

fn document() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 13];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [ 9 0 R 11 0 R ] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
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
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 612 792 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    obj(&mut buf, &mut off, 11, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 612 792 ] /Contents 12 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 12, STREAM_12);
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_line_in_the_pages_paragraph_style_is_no_heading() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let options = ConversionOptions::default();
    for page in 0..2 {
        let md = doc.to_markdown(page, &options).expect("markdown");
        assert!(
            !md.lines()
                .any(|l| l.starts_with('#') && l.contains("equal share")),
            "page {page}: the note is body text: {md}"
        );
        let html = doc.to_html(page, &options).expect("html");
        assert!(
            !html
                .lines()
                .any(|l| l.starts_with("<h") && l.contains("equal share")),
            "page {page}: the note is body text in html: {html}"
        );
    }
}

/// The page's first case: a one-line paragraph in the 14 pt lead's style,
/// over an 11.5 pt page base, is body text too.
#[test]
fn test_a_one_line_paragraph_in_the_leads_style_is_no_heading() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("harbour ledger only")),
        "the one-line paragraph is body text: {md}"
    );
}
