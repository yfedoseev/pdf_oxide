//! Large type is read on its own line, in its place: a title set very large
//! beside a column a gutter away, a headline drawn a word per run beside a
//! narrow column, and a drop cap under a byline. A glyph set large beside
//! lines was taken for an initial of those lines whatever stood between them,
//! and moved onto the first of them (ISO 32000-1:2008 §9.4.4: each run is
//! drawn at its own text matrix's origin).

use pdf_oxide::PdfDocument;

/// One run: font resource, size, horizontal scaling in percent, origin, text.
struct Run<'a>(&'a str, f32, f32, f32, f32, &'a str);

fn page(runs: &[Run], width: f32, height: f32) -> Vec<u8> {
    let mut content = String::new();
    for Run(font, size, tz, x, y, text) in runs {
        let text = text.replace('(', "\\(").replace(')', "\\)");
        content
            .push_str(&format!("BT /{font} {size} Tf {tz} Tz 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // Every glyph 500 units wide, so a run's width is set exactly by `Tz`.
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            vec!["500"; 95].join(" ")
        ),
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

fn text_and_markdown(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    (text, md)
}

fn position(out: &str, needle: &str) -> usize {
    out.find(needle)
        .unwrap_or_else(|| panic!("{needle:?} missing from {out:?}"))
}

/// A section title set at seven times the body's size, under a two-line
/// kicker, with a column of prose a gutter to its right and the left column
/// starting under it: the title is read after the kicker and before the left
/// column, not on the right column's first line nor after the page.
#[test]
fn test_a_large_title_beside_a_column_is_read_in_its_place() {
    let mut runs = vec![
        Run("F1", 13.0, 100.0, 9.37, 571.16, "36"),
        Run("F1", 13.0, 100.0, 9.37, 547.07, "37"),
        Run("F1", 10.0, 100.0, 140.09, 567.54, "FIELD NOTES"),
        Run("F1", 10.0, 100.0, 155.24, 553.54, "Side matters"),
        Run("F2", 72.45, 53.6, 14.17, 486.57, "PRACTICE"),
    ];
    let right = [
        (525.8, "The office for rates within the county board"),
        (513.8, "Money, the root of shared care"),
        (498.97, "The board keeps a full watch over all homes."),
        (486.97, "It is in charge, alone or with the agency, of:"),
        (474.97, "the growth of places, the move, or even the close,"),
        (462.97, "the check, the respect of the rules on the order"),
    ];
    for (y, t) in right {
        runs.push(Run("F1", 10.0, 100.0, 241.47, y, t));
    }
    let left = [
        "The local units",
        "North unit",
        "4 Main Street",
        "48200 South",
    ];
    for (k, t) in left.iter().enumerate() {
        runs.push(Run("F1", 10.0, 100.0, 28.88, 459.0 - 12.0 * k as f32, t));
    }
    let (text, md) = text_and_markdown(page(&runs, 524.4, 623.6));
    for (what, out) in [("text", &text), ("markdown", &md)] {
        let title = position(out, "PRACTICE");
        assert!(position(out, "Side matters") < title, "{what}: {out:?}");
        assert!(title < position(out, "The local units"), "{what}: {out:?}");
        assert!(!out.contains("PRACTICE The office"), "{what}: {out:?}");
    }
}

/// A headline drawn a word per run, `Out` then `look` on one baseline, beside
/// a narrow column a gutter away whose lines stand above that baseline: the
/// headline reads whole.
#[test]
fn test_a_headline_drawn_a_word_per_run_beside_a_column_reads_whole() {
    let mut runs = vec![
        Run("F1", 27.0, 100.0, 19.11, 219.4, "Out"),
        Run("F1", 27.0, 100.0, 61.22, 219.4, "look"),
    ];
    let col = [
        "of the units is still",
        "the plain one, as",
        "a rule that all of them",
        "keep in mind at the end",
        "of the trade in permits",
    ];
    for (k, t) in col.iter().enumerate() {
        runs.push(Run("F1", 7.0, 100.0, 132.23, 234.75 - 7.11 * k as f32, t));
    }
    runs.push(Run("F1", 12.74, 100.0, 20.18, 201.5, "FIRST"));
    runs.push(Run("F1", 12.74, 100.0, 20.18, 190.27, "WRITERNAME"));
    for k in 0..6 {
        runs.push(Run(
            "F1",
            7.0,
            100.0,
            20.18,
            170.0 - 7.11 * k as f32,
            "a body line of the left column",
        ));
    }
    let (text, md) = text_and_markdown(page(&runs, 622.0, 824.0));
    for (what, out) in [("text", &text), ("markdown", &md)] {
        assert!(out.contains("Outlook"), "{what}: {out:?}");
    }
}

/// A drop cap three lines deep under a byline: its paragraph's first line is
/// read first, with the initial at its start, at the body's size; it is no
/// heading and is not moved after the paragraph.
#[test]
fn test_a_drop_cap_under_a_byline_begins_its_first_line() {
    let mut runs = vec![
        Run("F2", 16.0, 100.0, 72.0, 760.0, "A Headline Over The Story"),
        Run("F1", 9.0, 100.0, 72.0, 742.0, "By A. Writer, Staff Reporter"),
        Run("F1", 36.0, 100.0, 72.0, 698.0, "T"),
    ];
    let lines = [
        "he first line of the story runs on past the",
        "initial and keeps going for a while until the",
        "third line ends the drop and the text then",
        "returns to the left margin for the rest of it",
        "and goes on in the same way for a few lines",
        "more until the end of the short paragraph.",
    ];
    for (k, t) in lines.iter().enumerate() {
        let x = if k < 3 { 97.0 } else { 72.0 };
        runs.push(Run("F1", 10.0, 100.0, x, 722.0 - 12.0 * k as f32, t));
    }
    let (text, md) = text_and_markdown(page(&runs, 612.0, 792.0));
    for (what, out) in [("text", &text), ("markdown", &md)] {
        let first = position(out, "The first line of the story");
        assert!(position(out, "Staff Reporter") < first, "{what}: {out:?}");
        assert!(first < position(out, "initial and keeps going"), "{what}: {out:?}");
    }
    assert!(!md.contains("# The first line"), "{md:?}");
}

/// A run in the even-width face `F3`, scaled to `width` points.
fn even<'a>(size: f32, x: f32, y: f32, width: f32, text: &'a str) -> Run<'a> {
    let tz = 100.0 * width / (0.5 * size * text.chars().count() as f32);
    Run("F3", size, tz, x, y, text)
}

/// A caution mark set beside a two-line notice, a word space off its text,
/// with the notice's last word raised a little off the mark's baseline: the
/// mark is read before the notice, and the notice's sentence stays whole.
#[test]
fn test_a_caution_mark_beside_a_notice_does_not_split_its_sentence() {
    let runs = vec![
        Run("F2", 10.0, 100.0, 38.08, 326.83, "Part XI"),
        Run("F2", 9.5, 100.0, 86.0, 327.18, "Secondary Listing Groups"),
        even(9.0, 79.2, 310.54, 194.37, "Keep this record when you list all your "),
        even(22.0, 50.48, 294.38, 7.04, "!"),
        even(9.0, 79.2, 300.79, 38.49, "materials."),
        even(9.0, 79.2, 278.84, 215.0, "* Output from making wood products such as"),
        even(6.5, 38.41, 284.83, 31.17, "WARNING"),
        even(9.0, 79.2, 268.0, 200.0, "a second item of the list goes on here"),
    ];
    let (text, md) = text_and_markdown(page(&runs, 612.0, 792.0));
    for (what, out) in [("text", &text), ("markdown", &md)] {
        let start = position(out, "list all your");
        let end = position(out, "materials.");
        assert!(start < end, "{what}: {out:?}");
        assert!(!out[start..end].contains('!'), "{what}: {out:?}");
    }
}
