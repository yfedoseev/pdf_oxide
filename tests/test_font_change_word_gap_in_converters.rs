//! Markdown and HTML space a word from a run in another font a tenth of an em
//! after it, as the text surface does.
//!
//! A text font meeting a mathematical one (`where` then `r`) is often set a
//! word space apart that falls under the generic 0.15 em threshold. The text
//! surface treats a change of font with a tenth of an em between the runs as a
//! word boundary; the converters did not, and wrote `wherer`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `we have` in 10 pt Times-Roman (33.04 pt wide) from x = 72, then `deg` in
/// `font` starting `gap` pt after it.
fn page(font: &str, gap: f32) -> Vec<u8> {
    page_with("we have", 33.04, "deg", font, gap)
}

/// `first` in 10 pt Times-Roman, `width` pt wide, from x = 72, then `second`
/// in `font` starting `gap` pt after it.
fn page_with(first: &str, width: f32, second: &str, font: &str, gap: f32) -> Vec<u8> {
    let content = format!(
        "BT /F1 10 Tf 72 700 Td ({first}) Tj ET\nBT /F2 10 Tf {} 700 Td ({second}) Tj ET\n",
        72.0 + width + gap
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{font} >>"),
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

fn surfaces(font: &str, gap: f32) -> [String; 3] {
    surfaces_of(page(font, gap))
}

fn surfaces_of(pdf: Vec<u8>) -> [String; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    [
        doc.extract_text(0).unwrap(),
        doc.to_markdown(0, &opts).unwrap(),
        doc.to_html(0, &opts).unwrap(),
    ]
}

#[test]
fn test_a_font_change_an_eighth_of_an_em_on_is_a_word_space_on_every_surface() {
    for s in surfaces("Helvetica", 1.3) {
        assert!(s.contains("we have deg"), "{s}");
    }
}

/// **The control.** The same gap in one font is under the word threshold
/// on every surface.
#[test]
fn test_the_same_gap_in_one_font_is_not() {
    for s in surfaces("Times-Roman", 1.3) {
        assert!(s.contains("we havedeg"), "{s}");
    }
}

/// Punctuation, brackets and hyphens across a font change are no word space,
/// on any surface: mathematics changes font at a function's bracket (`f` then
/// `(X)`), before a comma (`M` then `,`) and at a hyphen (`X` then `-module`)
/// about as far apart.
#[test]
fn test_a_font_change_at_a_bracket_or_comma_is_not_a_word_space() {
    // `ss f` is 13.61 pt and `see M` 24.16 pt wide in 10 pt Times-Roman.
    for s in surfaces_of(page_with("ss f", 13.61, "(X) holds", "Helvetica", 1.3)) {
        assert!(s.contains("ss f(X) holds"), "{s}");
    }
    for s in surfaces_of(page_with("see M", 24.16, ", then", "Helvetica", 1.3)) {
        assert!(s.contains("see M, then"), "{s}");
    }
    // `an X` is 19.16 pt wide in 10 pt Times-Roman.
    for s in surfaces_of(page_with("an X", 19.16, "-module", "Helvetica", 1.3)) {
        assert!(s.contains("an X-module"), "{s}");
    }
    // `per T` is 21.38 pt.
    for s in surfaces_of(page_with("per T", 21.38, "/c held", "Helvetica", 1.3)) {
        assert!(s.contains("per T/c held"), "{s}");
    }
    // A minus sign opening a number is a word apart. `is 0.95` is 26.67 pt.
    for s in surfaces_of(page_with("is 0.95", 26.67, "-0.02", "Helvetica", 1.3)) {
        assert!(s.contains("0.95 -0.02"), "{s}");
    }
}

/// A composite font named `name`, Identity-H, every CID a full em wide, whose
/// ToUnicode CMap maps codes 1, 2, … to `chars`.
fn cjk_font(name: &str, chars: &[u16]) -> (String, String) {
    let entries: String = chars
        .iter()
        .enumerate()
        .map(|(i, u)| format!("<{:04X}> <{u:04X}>\n", i + 1))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /{name}-UCS def /CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfchar\n{entries}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        chars.len()
    );
    let font = format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H \
         /DescendantFonts [<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 1000 /CIDToGIDMap /Identity >>] /ToUnicode TOUNICODE >>"
    );
    (font, cmap)
}

/// Writing that sets no word spaces takes none at a change of font: `分享` in
/// one font, then `！` in another 0.12 em on.
#[test]
fn test_a_font_change_in_cjk_writing_is_not_a_word_space() {
    let (f1, c1) = cjk_font("HanA", &[0x5206, 0x4EAB]);
    let (f2, c2) = cjk_font("HanB", &[0xFF01]);
    let pdf = two_font_page(
        "BT /F1 10 Tf 72 700 Td <00010002> Tj ET\nBT /F2 10 Tf 93.2 700 Td <0001> Tj ET",
        &f1,
        &f2,
        &[&c1, &c2],
    );
    for s in surfaces_of(pdf) {
        assert!(s.contains("分享！"), "{s}");
    }
}

/// A CJK character beside a Latin word is a seam the rule still spaces:
/// `string` in 10 pt Times-Roman (22.78 pt), then `的` 0.12 em on.
#[test]
fn test_a_font_change_from_latin_to_cjk_is_a_word_space() {
    let (f2, c2) = cjk_font("HanA", &[0x7684]);
    let pdf = two_font_page(
        "BT /F1 10 Tf 72 700 Td (string) Tj ET\nBT /F2 10 Tf 95.98 700 Td <0001> Tj ET",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>",
        &f2,
        &[&c2],
    );
    for s in surfaces_of(pdf) {
        assert!(s.contains("string 的"), "{s}");
    }
}

/// A page showing `content` with fonts `f1` and `f2`; each `TOUNICODE` in
/// them names the next of `cmaps`, written as streams after them.
fn two_font_page(content: &str, f1: &str, f2: &str, cmaps: &[&str]) -> Vec<u8> {
    let mut next = 7;
    let mut name = |f: &str| {
        if f.contains("TOUNICODE") {
            let r = f.replace("TOUNICODE", &format!("{next} 0 R"));
            next += 1;
            r
        } else {
            f.to_string()
        }
    };
    let (f1, f2) = (name(f1), name(f2));
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        f1,
        f2,
    ];
    for c in cmaps {
        objects.push(format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()));
    }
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
