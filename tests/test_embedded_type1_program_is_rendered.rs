//! An embedded Type 1 program (`/FontFile`) is rendered from its own
//! charstrings, not from a substitute face.
//!
//! ISO 32000-1:2008 §9.9 Table 126: `/FontFile` carries a Type 1 font
//! program. It is not an sfnt, so neither the shaper nor the TrueType reader
//! could open it, and every embedded Type 1 face was drawn with a system font
//! chosen by name. Three pages differing only in which face they embedded
//! rendered byte-identically; a Nimbus italic came out upright and
//! its `fi` ligature was followed by a gap, because the substitute
//! had neither the slant nor the ligature.
//!
//! The programs here are built in code: `A` is a filled square, `B` is a
//! narrow bar in the left third of the advance. A renderer that draws the
//! program paints exactly those shapes; a renderer that substitutes paints
//! letters, whose ink lands in different places and differs from one glyph
//! name to the next in ways a square and a bar do not.

#![cfg(feature = "rendering")]

use pdf_oxide::fonts::type1_program::synth::{build_pfa, build_pfa_with_clear_charstrings, num};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A rectangle charstring: hsbw, then the four sides.
fn rect_charstring(sbx: i32, width: i32, x0: i32, w: i32, h: i32) -> Vec<u8> {
    let mut cs = Vec::new();
    cs.extend(num(sbx));
    cs.extend(num(width));
    cs.push(13); // hsbw
    cs.extend(num(x0));
    cs.extend(num(0));
    cs.push(21); // rmoveto
    cs.extend(num(w));
    cs.push(6); // hlineto
    cs.extend(num(h));
    cs.push(7); // vlineto
    cs.extend(num(-w));
    cs.push(6); // hlineto
    cs.push(9); // closepath
    cs.push(14); // endchar
    cs
}

/// A one-page PDF drawing `text` at 100 pt in the given Type 1 program, with
/// or without a `/Widths` array.
fn page_with_program(program: &[u8], text: &str, widths: Option<&str>) -> Vec<u8> {
    page_with_font_entries(program, text, widths, 4, "")
}

/// [`page_with_program`] with these `/Flags` and more entries in the font
/// dictionary.
fn page_with_font_entries(
    program: &[u8],
    text: &str,
    widths: Option<&str>,
    flags: u32,
    entries: &str,
) -> Vec<u8> {
    let content = format!("BT /F1 100 Tf 50 100 Td ({text}) Tj ET\n");
    let widths_entry = widths
        .map(|w| format!("/FirstChar 65 /LastChar 66 /Widths {w} "))
        .unwrap_or_default();
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let last = 6usize;
    let mut off = vec![0usize; last + 1];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content.as_bytes()));
    obj(
        &mut pdf,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+TestFont {widths_entry}\
             /FontDescriptor 6 0 R {entries}>>"
        ),
        None,
    );
    obj(
        &mut pdf,
        6,
        &format!(
            "<< /Type /FontDescriptor /FontName /ABCDEF+TestFont /Flags {flags} \
             /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 /FontFile 7 0 R >>"
        ),
        None,
    );
    // Object 7: the program, with the Type 1 stream lengths.
    off.push(pdf.len());
    let clear_len = program
        .windows(5)
        .position(|w| w == b"eexec")
        .map(|p| p + 6)
        .unwrap_or(0);
    pdf.extend_from_slice(
        format!(
            "7 0 obj\n<< /Length {} /Length1 {} /Length2 {} /Length3 0 >>\nstream\n",
            program.len(),
            clear_len,
            program.len() - clear_len
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(program);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for id in 1..=7 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Fraction of dark pixels inside a PDF-space rectangle of the rendered page.
fn ink_in(png: &[u8], page_h: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f64 {
    let img = image::load_from_memory(png).expect("PNG decodes").to_rgb8();
    let (w, h) = (img.width() as f32, img.height() as f32);
    let sx = w / 400.0;
    let sy = h / page_h;
    let (px0, px1) = ((x0 * sx) as u32, (x1 * sx) as u32);
    let (py0, py1) = (((page_h - y1) * sy) as u32, ((page_h - y0) * sy) as u32);
    let (mut dark, mut n) = (0usize, 0usize);
    for y in py0..py1.min(img.height()) {
        for x in px0..px1.min(img.width()) {
            let p = img.get_pixel(x, y);
            n += 1;
            if p[0] < 128 {
                dark += 1;
            }
        }
    }
    dark as f64 / n.max(1) as f64
}

fn square_program() -> Vec<u8> {
    build_pfa(
        &[
            (".notdef", vec![13, 14]),
            ("A", rect_charstring(0, 700, 0, 600, 600)),
            ("B", rect_charstring(0, 700, 0, 200, 600)),
        ],
        &[(65, "A"), (66, "B")],
    )
}

#[test]
fn test_the_programs_own_square_is_painted() {
    let doc =
        PdfDocument::from_bytes(page_with_program(&square_program(), "A", None)).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    // `A` is a 600x600 square at the glyph origin: PDF x 50..110, y 100..160.
    let inside = ink_in(&png, 300.0, 55.0, 105.0, 105.0, 155.0);
    let outside_right = ink_in(&png, 300.0, 115.0, 105.0, 200.0, 155.0);
    let above = ink_in(&png, 300.0, 55.0, 165.0, 105.0, 250.0);
    assert!(inside > 0.95, "the square's interior is solid ink; got {inside:.3}");
    assert!(outside_right < 0.02, "nothing right of the square; got {outside_right:.3}");
    assert!(above < 0.02, "nothing above the square; got {above:.3}");
}

/// A program declaring `/lenIV -1` stores its charstrings without
/// encryption (Adobe Type 1 Font Format, §7.2): read as stored, its square is
/// painted, not specks from charstrings decrypted that were never encrypted.
#[test]
fn test_a_program_with_charstrings_in_the_clear_paints_its_square() {
    let program = build_pfa_with_clear_charstrings(
        &[
            (".notdef", vec![13, 14]),
            ("A", rect_charstring(0, 700, 0, 600, 600)),
        ],
        &[(65, "A")],
    );
    let doc = PdfDocument::from_bytes(page_with_program(&program, "A", None)).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let inside = ink_in(&png, 300.0, 55.0, 105.0, 105.0, 155.0);
    assert!(inside > 0.95, "the square's interior is solid ink; got {inside:.3}");
}

#[test]
fn test_two_glyph_names_paint_their_own_shapes() {
    // `B` is a 200-wide bar in the left third of a 700 advance: with `A`
    // first, `B` starts at x = 50 + 70 = 120 and covers 120..140.
    let doc =
        PdfDocument::from_bytes(page_with_program(&square_program(), "AB", None)).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let bar = ink_in(&png, 300.0, 122.0, 105.0, 138.0, 155.0);
    let gap = ink_in(&png, 300.0, 145.0, 105.0, 185.0, 155.0);
    assert!(bar > 0.95, "the bar is painted where B's charstring puts it; got {bar:.3}");
    assert!(gap < 0.02, "the rest of B's advance is empty; got {gap:.3}");
}

#[test]
fn test_two_programs_differing_only_in_shape_render_differently() {
    // The heart of an earlier report: three faces rendered byte-identically because none
    // of them was read. Two programs whose `A` differs must not.
    let tall = build_pfa(
        &[
            (".notdef", vec![13, 14]),
            ("A", rect_charstring(0, 700, 0, 600, 600)),
        ],
        &[(65, "A")],
    );
    let short = build_pfa(
        &[
            (".notdef", vec![13, 14]),
            ("A", rect_charstring(0, 700, 0, 600, 200)),
        ],
        &[(65, "A")],
    );
    let a = render_page(
        &PdfDocument::from_bytes(page_with_program(&tall, "A", None)).unwrap(),
        0,
        &RenderOptions::default(),
    )
    .unwrap()
    .data;
    let b = render_page(
        &PdfDocument::from_bytes(page_with_program(&short, "A", None)).unwrap(),
        0,
        &RenderOptions::default(),
    )
    .unwrap()
    .data;
    assert_ne!(a, b, "different programs, different pixels");
    let upper_tall = ink_in(&a, 300.0, 55.0, 130.0, 105.0, 155.0);
    let upper_short = ink_in(&b, 300.0, 55.0, 130.0, 105.0, 155.0);
    assert!(upper_tall > 0.95 && upper_short < 0.02, "{upper_tall:.3} vs {upper_short:.3}");
}

#[test]
fn test_pdf_widths_position_the_next_glyph() {
    // §9.2.4: the advance is the PDF's /Widths entry, not the charstring's.
    // With /Widths giving `A` 1000, `B` starts at x = 150 and its bar covers
    // 150..170 instead of 120..140.
    let doc =
        PdfDocument::from_bytes(page_with_program(&square_program(), "AB", Some("[1000 700]")))
            .expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let bar_at_widths = ink_in(&png, 300.0, 152.0, 105.0, 168.0, 155.0);
    let bar_at_hsbw = ink_in(&png, 300.0, 122.0, 105.0, 138.0, 155.0);
    assert!(bar_at_widths > 0.95, "B sits where /Widths puts it; got {bar_at_widths:.3}");
    assert!(bar_at_hsbw < 0.02, "and not where hsbw would; got {bar_at_hsbw:.3}");
}

/// WinAnsiEncoding shows its bullet for the codes it leaves unused (Annex D.2,
/// note 3), and the program has a glyph of that name.
#[test]
fn test_the_programs_bullet_is_painted_for_an_unused_win_ansi_code() {
    let program = build_pfa(
        &[
            (".notdef", vec![13, 14]),
            ("bullet", rect_charstring(0, 700, 0, 600, 600)),
            ("A", rect_charstring(0, 700, 600, 100, 100)),
        ],
        &[(149, "bullet"), (129, "A")],
    );
    let square = |encoding: &str, code: &str| {
        let entries = format!("/Encoding {encoding} ");
        let page = page_with_font_entries(&program, code, None, 32, &entries);
        let doc = PdfDocument::from_bytes(page).expect("open");
        let png = render_page(&doc, 0, &RenderOptions::default())
            .expect("render")
            .data;
        let text = doc.extract_text(0).expect("text").trim_end().to_string();
        (text, ink_in(&png, 300.0, 55.0, 105.0, 105.0, 155.0))
    };
    let based = "<< /BaseEncoding /WinAnsiEncoding /Differences [65 /A] >>";
    let bullet = ("\u{2022}".to_string(), 1.0);
    assert_eq!(square("/WinAnsiEncoding", "\\177"), bullet);
    assert_eq!(square(based, "\\235"), bullet);
    // A code of the program's own encoding is no unused one.
    assert_eq!(square("/WinAnsiEncoding", "\\201"), ("A".to_string(), 0.0));
    assert_eq!(square("/MacRomanEncoding", "\\177"), (String::new(), 0.0));
}
