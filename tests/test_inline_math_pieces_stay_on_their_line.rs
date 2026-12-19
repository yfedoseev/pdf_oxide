//! Pieces of inline mathematics stay on the line of text they belong to.
//!
//! TeX producers place scripts, accents, limits and fraction parts with
//! text positioning (`Td`) rather than text rise (ISO 32000-1:2008 §9.3.7),
//! so each piece is a run of its own a fraction of an em off the line's
//! baseline. §9.4.4 moves glyphs only along the writing direction: a line's
//! runs share one baseline up to such shifts, and a piece shifted by part of
//! an em is still on its line. Read as lines of their own, the pieces broke
//! prose: a base letter dropped below its accent drawn before it. The
//! scripts beside it here stay on their lines as they did: a subscript a
//! hair past the row tolerance, a subscript under a superscript.
//!
//! The pages, Helvetica: a 10 pt line with an accent drawn above `f` before
//! the `f`; a 10.9 pt line with `x`, a superscript `2` and a subscript `i`
//! 3.06 pt below; a 10 pt line with `u`, a superscript `n` and a subscript
//! `1` under it.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

/// One run: `size` pt Helvetica at (`x`, `y`).
fn run(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// No line of the output is only `piece`: it was not set apart.
fn not_alone(out: &str, piece: &str) -> bool {
    !out.lines().any(|l| {
        let t = l
            .trim()
            .trim_start_matches("<p>")
            .trim_end_matches("</p>")
            .trim();
        t == piece
    })
}

/// An accent drawn above a letter, before the letter itself, stays with it.
#[test]
fn test_an_accent_drawn_before_its_letter_keeps_the_letter_on_the_line() {
    for base_y in [700.0f32, 698.5] {
        // The accent is drawn first on its line, before the line's text and
        // before the letter it marks, so it is the first run of its row.
        let mut c = String::new();
        c += &run("~", 10.0, 250.0, base_y + 2.7);
        c += &run("elements of the set that are good for", 10.0, 72.0, base_y);
        c += &run("f", 10.0, 250.0, base_y);
        c += &run(".", 10.0, 256.0, base_y);
        c += &run("and the next line follows here.", 10.0, 72.0, base_y - 12.0);
        for (surface, out) in surfaces(page(&c)) {
            assert!(not_alone(&out, "f"), "{surface} at {base_y}: `f` stays on its line: {out}");
            // Together: side by side, or the accent composed onto its letter.
            assert!(
                out.contains("~f") || out.contains("f~") || out.contains("f\u{303}"),
                "{surface} at {base_y}: the accent and its letter are read together: {out}"
            );
        }
    }
}

/// A subscript a little more than three points below a 10.9 pt line is a
/// script of that line, as its superscript is.
#[test]
fn test_a_subscript_three_points_below_its_line_stays_on_it() {
    let mut c = String::new();
    c += &run("for every j in the set", 10.9, 167.0, 700.0);
    c += &run("x", 10.9, 287.3, 700.0);
    c += &run("2", 8.0, 293.3, 703.96);
    c += &run("i", 8.0, 292.0, 696.94);
    c += &run(", the sum holds.", 10.9, 298.0, 700.0);
    c += &run("A second line of the paragraph.", 10.9, 72.0, 683.8);
    for (surface, out) in surfaces(page(&c)) {
        assert!(not_alone(&out, "i"), "{surface}: the subscript stays on its line: {out}");
        let line = out
            .lines()
            .find(|l| l.contains("for every"))
            .unwrap_or_default();
        assert!(line.contains("sum holds"), "{surface}: {out}");
    }
}

/// A subscript under a superscript on one letter stays on the line, and is
/// not written as a superscript.
#[test]
fn test_a_subscript_under_a_superscript_stays_on_the_line() {
    let mut c = String::new();
    c += &run("we write", 10.0, 104.0, 700.0);
    c += &run("u", 10.0, 144.4, 700.0);
    c += &run("n", 7.3, 149.4, 703.6);
    c += &run("1", 7.3, 149.8, 696.9);
    c += &run("(t) = 0 on the boundary.", 10.0, 155.1, 700.0);
    c += &run("The next line of the paragraph.", 10.0, 72.0, 684.0);
    for (surface, out) in surfaces(page(&c)) {
        assert!(not_alone(&out, "1"), "{surface}: the subscript stays on its line: {out}");
        assert!(!out.contains('\u{b9}'), "{surface}: a subscript is no superscript: {out}");
        let line = out
            .lines()
            .find(|l| l.contains("we write"))
            .unwrap_or_default();
        assert!(line.contains("(t) = 0"), "{surface}: {out}");
    }
}
