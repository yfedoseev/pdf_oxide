//! A redaction places text by its font also where an entry of the font is an object of its own.
//!
//! Any value in a dictionary or an array may be written as an indirect reference (ISO 32000-1:2008
//! §7.3.10), the `/Subtype` of a font and the `/FontMatrix` of a Type 3 font too. A redaction
//! measures text with the values these references name, as the page is drawn.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::PdfDocument;

/// One page that shows `shown` from x = 100 at 20 pt in the font `font`, object 5. Object 6 is a
/// glyph of 50 units, 7 to 10 and 13 to 16 are values a font can refer to, 11 and 12 the parts of a
/// composite font, whose descendant has the subtype `descendant`.
fn page_with(shown: &str, font: &str, descendant: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 18];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>";
    obj(&mut buf, &mut off, 3, page);
    let content = format!("BT /F1 20 Tf 100 700 Td {shown} Tj ET");
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(&mut buf, &mut off, 5, font);
    stream(&mut buf, &mut off, 6, b"50 0 0 0 40 70 d1 5 0 40 70 re f");
    obj(&mut buf, &mut off, 7, "/Type3");
    obj(&mut buf, &mut off, 8, "[0.01 0 0 0.01 0 0]");
    obj(&mut buf, &mut off, 9, "0.01");
    obj(&mut buf, &mut off, 10, "/Type0");
    let descendant = format!(
        "<< /Type /Font /Subtype {descendant} /BaseFont /Made /DW 500 \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor << /Type /FontDescriptor /FontName /Made /Flags 4 \
         /FontBBox [0 0 500 700] /Ascent 700 /Descent 0 /ItalicAngle 0 \
         /CapHeight 700 /StemV 80 >> >>"
    );
    obj(&mut buf, &mut off, 11, &descendant);
    let to_unicode = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                       1 begincodespacerange <0000> <FFFF> endcodespacerange \
                       1 beginbfrange <0061> <0068> <0061> endbfrange \
                       endcmap end end";
    stream(&mut buf, &mut off, 12, to_unicode);
    obj(&mut buf, &mut off, 13, "[0 0 50 70]");
    obj(&mut buf, &mut off, 14, "/CIDFontType2");
    obj(&mut buf, &mut off, 15, "500");
    obj(&mut buf, &mut off, 16, "1");
    let cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                 1 begincodespacerange <0000> <FFFF> endcodespacerange \
                 1 begincidrange <0000> <FFFF> 0 endcidrange endcmap end end";
    let start = format!(
        "17 0 obj\n<< /Type /CMap /CMapName /Identity-H /WMode 16 0 R /Length {} >>\nstream\n",
        cmap.len()
    );
    off[17] = buf.len();
    buf.extend_from_slice(start.as_bytes());
    buf.extend_from_slice(cmap);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn page(shown: &str, font: &str) -> Vec<u8> {
    page_with(shown, font, "/CIDFontType2")
}

/// `abcdefgh` in a Type 3 font, each letter ten points wide.
fn type3_page(subtype: &str, matrix: &str) -> Vec<u8> {
    type3_page_in(subtype, matrix, "[0 0 50 70]")
}

fn type3_page_in(subtype: &str, matrix: &str, font_box: &str) -> Vec<u8> {
    let font = format!(
        "<< /Type /Font /Subtype {subtype} /FontMatrix {matrix} /FontBBox {font_box} \
         /FirstChar 97 /LastChar 104 /Widths [50 50 50 50 50 50 50 50] \
         /Encoding << /Type /Encoding /Differences [97 /a /b /c /d /e /f /g /h] >> \
         /CharProcs << /a 6 0 R /b 6 0 R /c 6 0 R /d 6 0 R /e 6 0 R /f 6 0 R /g 6 0 R /h 6 0 R >> \
         /Resources << >> >>"
    );
    page("(abcdefgh)", &font)
}

/// `abcdefgh` in a composite font of two-byte codes, each letter ten points wide.
fn composite_page(subtype: &str, descendant: &str, encoding: &str) -> Vec<u8> {
    let font = format!(
        "<< /Type /Font /Subtype {subtype} /BaseFont /Made /Encoding {encoding} \
         /DescendantFonts [11 0 R] /ToUnicode 12 0 R >>"
    );
    page_with("<00610062006300640065006600670068>", &font, descendant)
}

/// Two spaces and `abcdefgh` in a simple font whose `/Widths` begin at the `a`.
fn simple_page(subtype: &str, missing_width: &str) -> Vec<u8> {
    let font = format!(
        "<< /Type /Font {subtype} /BaseFont /Made /FirstChar 97 /LastChar 104 \
         /Widths [500 500 500 500 500 500 500 500] /Encoding /WinAnsiEncoding \
         /FontDescriptor << /Type /FontDescriptor /FontName /Made /Flags 32 \
         /FontBBox [0 0 500 700] /Ascent 700 /Descent 0 /ItalicAngle 0 /CapHeight 700 \
         /StemV 80 /MissingWidth {missing_width} >> >>"
    );
    page("(  abcdefgh)", &font)
}

const REFUSED: &str = "Unsupported feature: some text is in a font from which its place cannot be \
                       told: a composite font that is not read by Identity-H or whose descendant \
                       font cannot be read, a font that is missing, of an unknown type or has \
                       a name of more than 4,096 bytes, or a Type 3 font that does not say how far its glyphs reach; redaction is \
                       refused rather than risk leaving text";

/// The text left after a redaction of the third and the fourth letter, 120 to 140 points from the
/// left, or why it was refused.
fn text_left(file: Vec<u8>) -> String {
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    editor
        .add_redaction(0, [122.0, 695.0, 138.0, 720.0], None)
        .expect("queue");
    if let Err(refused) = editor.apply_redactions_destructive(RedactionOptions::default()) {
        return refused.to_string();
    }
    let saved = editor.save_to_bytes().expect("save");
    let text = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text");
    text.split_whitespace().collect()
}

#[test]
fn test_type3_text_is_redacted_where_it_is_drawn_whatever_entry_is_an_object_of_its_own() {
    let direct = "[0.01 0 0 0.01 0 0]";
    let left = [
        type3_page("/Type3", direct),
        type3_page("7 0 R", direct),
        type3_page("/Type3", "8 0 R"),
        type3_page("/Type3", "[9 0 R 0 0 9 0 R 0 0]"),
        type3_page_in("/Type3", direct, "13 0 R"),
    ]
    .map(text_left);
    assert_eq!(left, ["abefgh"; 5]);
    assert_eq!(text_left(type3_page("/Type3", "[99 0 R 0 0 9 0 R 0 0]")), REFUSED);
}

#[test]
fn test_composite_text_is_redacted_where_it_is_drawn_whatever_entry_is_an_object_of_its_own() {
    let (direct, horizontal) = ("/CIDFontType2", "/Identity-H");
    let left = [
        composite_page("/Type0", direct, horizontal),
        composite_page("10 0 R", direct, horizontal),
        composite_page("/Type0", "14 0 R", horizontal),
    ]
    .map(text_left);
    assert_eq!(left, ["abefgh"; 3]);
}

/// The descendant font has the widths; text down the page is not told from its horizontal ones.
#[test]
fn test_composite_text_without_its_widths_or_down_the_page_is_refused() {
    let refused = [
        composite_page("/Type0", "/Other", "/Identity-H"),
        composite_page("/Type0", "/CIDFontType2", "17 0 R"),
    ]
    .map(text_left);
    assert_eq!(refused, [REFUSED; 2]);
}

/// The width of a code that `/Widths` leaves out moves the text after it (Table 122).
#[test]
fn test_simple_text_is_redacted_where_it_is_drawn_after_a_code_without_a_width() {
    let left = ["500", "15 0 R"].map(|width| text_left(simple_page("/Subtype /Type1", width)));
    assert_eq!(left, ["cdefgh"; 2]);
}

/// Tables 110 and 111: a font of no known type does not say how many bytes a code has.
#[test]
fn test_text_in_a_font_of_no_known_type_is_refused() {
    let refused = ["", "/Subtype /OpenType", "/Subtype 99 0 R"]
        .map(|subtype| text_left(simple_page(subtype, "500")));
    assert_eq!(refused, [REFUSED; 3]);
}

/// The glyphs are drawn, on the page and on its black plate, in the same places too.
#[cfg(feature = "rendering")]
#[test]
fn test_type3_text_is_drawn_alike_whatever_entry_is_an_object_of_its_own() {
    use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};

    let direct = "[0.01 0 0 0.01 0 0]";
    let drawn = [
        type3_page("/Type3", direct),
        type3_page("7 0 R", direct),
        type3_page("/Type3", "8 0 R"),
        type3_page("/Type3", "[9 0 R 0 0 9 0 R 0 0]"),
    ]
    .map(|file| {
        let doc = PdfDocument::from_bytes(file).expect("open");
        let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("draw");
        let plates = render_separations(&doc, 0, 72).expect("plates");
        let plates: Vec<_> = plates.into_iter().map(|p| (p.ink_name, p.data)).collect();
        (page.data, plates)
    });
    let is_dark = |rgba: &[u8]| rgba[0] < 128;
    // Eight bars of 8 by 14 points.
    assert_eq!(drawn[0].0.chunks(4).filter(|rgba| is_dark(rgba)).count(), 8 * 8 * 14);
    for other in &drawn[1..] {
        assert!(*other == drawn[0], "the glyphs are drawn in other places");
    }
}
