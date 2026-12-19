//! A Type 3 font is named by its font descriptor.
//!
//! ISO 32000-1:2008 Table 112: a Type 3 font dictionary has no `/BaseFont`, and
//! its obsolete `/Name` is only the key the font goes by in the resources, no name
//! of a face. Table 122: `/FontName` is required in a font descriptor. Reading
//! only `/BaseFont` called every Type 3 font on a page by one placeholder, so
//! their characters could not be told apart.
//!
//! The name identifies the font and nothing more: a Type 3 font draws its own
//! glyphs by its own `/CharProcs`, so a descriptor that happens to name a
//! standard font brings none of that font's metrics or glyph names.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::layout::FontWeight;
use pdf_oxide::PdfDocument;

/// What makes a Type 3 font of the page differ from the others.
struct Face<'a> {
    /// The descriptor's `/FontName`; `None` leaves the descriptor out.
    descriptor_name: Option<&'a str>,
    /// The descriptor's `/FontWeight`.
    weight: Option<u32>,
    /// The obsolete `/Name` of the font dictionary.
    dictionary_name: Option<&'a str>,
    /// Glyph names for codes 1 and 2.
    glyphs: [&'a str; 2],
}

const fn named(name: &str) -> Face<'_> {
    Face {
        descriptor_name: Some(name),
        weight: None,
        dictionary_name: None,
        glyphs: ["g1", "g2"],
    }
}

/// One line per face in its own Type 3 font; codes 1 and 2 map to `H` and `i`.
fn page(faces: &[Face<'_>]) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                2 beginbfchar\n<01> <0048>\n<02> <0069>\nendbfchar\nendcmap\nend\nend";
    let glyph = "500 0 0 0 500 500 d1\n0 0 500 500 re f";
    let mut content = String::new();
    let mut resources = String::new();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (5, 0, stream_body("", cmap.as_bytes())),
        (6, 0, stream_body("", glyph.as_bytes())),
    ];
    for (i, face) in faces.iter().enumerate() {
        let (font, descriptor) = (10 + 2 * i as u32, 11 + 2 * i as u32);
        resources += &format!("/F{i} {font} 0 R ");
        content += &format!("BT /F{i} 12 Tf 72 {} Td <0102> Tj ET\n", 700 - 40 * i);
        let mut dict = format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 500 500] \
             /FontMatrix [0.001 0 0 0.001 0 0] \
             /CharProcs << /{0} 6 0 R /{1} 6 0 R >> \
             /Encoding << /Type /Encoding /Differences [1 /{0} /{1}] >> \
             /FirstChar 1 /LastChar 2 /Widths [700 260] /ToUnicode 5 0 R ",
            face.glyphs[0], face.glyphs[1]
        );
        if let Some(name) = face.dictionary_name {
            dict += &format!("/Name /{name} ");
        }
        if let Some(name) = face.descriptor_name {
            dict += &format!("/FontDescriptor {descriptor} 0 R ");
            let weight = face
                .weight
                .map_or(String::new(), |w| format!("/FontWeight {w} "));
            objects.push((
                descriptor,
                0,
                format!(
                    "<< /Type /FontDescriptor /FontName /{name} /Flags 32 {weight}\
                     /ItalicAngle 0 /FontBBox [0 0 500 500] /Ascent 500 /Descent 0 \
                     /CapHeight 500 /StemV 80 >>"
                )
                .into_bytes(),
            ));
        }
        dict += ">>";
        objects.push((font, 0, dict.into_bytes()));
    }
    objects.push((
        3,
        0,
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {resources}>> >> >>"
        )
        .into_bytes(),
    ));
    objects.push((4, 0, stream_body("", content.as_bytes())));
    build_pdf_from_objects(&objects)
}

/// The name each character and each span of the page reports, by line.
fn names_of(faces: &[Face<'_>]) -> (Vec<String>, Vec<String>) {
    let doc = PdfDocument::from_bytes(page(faces)).expect("open");
    let mut chars = doc.extract_chars(0).expect("chars");
    chars.sort_by(|a, b| b.origin_y.total_cmp(&a.origin_y));
    let char_names = chars.iter().map(|c| c.font_name.clone()).collect();
    let span_names = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.font_name.clone())
        .collect();
    (char_names, span_names)
}

#[test]
fn test_two_type3_fonts_report_the_names_in_their_descriptors() {
    let regular = "ABCDEF+SampleFace-Regular";
    let bold = "GHIJKL+SampleFace-Bold";
    let (chars, spans) = names_of(&[named(regular), named(bold)]);
    assert_eq!(chars, [regular, regular, bold, bold]);
    assert_eq!(spans, [regular, bold]);
}

#[test]
fn test_a_type3_fonts_resource_key_is_no_name() {
    let (chars, spans) = names_of(&[Face {
        descriptor_name: None,
        dictionary_name: Some("T15"),
        ..named("")
    }]);
    assert_eq!(chars, ["Unknown", "Unknown"]);
    assert_eq!(spans, ["Unknown"]);
    let (chars, _) = names_of(&[Face {
        dictionary_name: Some("T15"),
        ..named("SampleFace")
    }]);
    assert_eq!(chars, ["SampleFace", "SampleFace"]);
}

/// Words drawn in two objects of one face, as a producer splits a font it subsets
/// into several Type 3 fonts: the seam is none of a font change.
#[test]
fn test_one_face_split_into_two_type3_objects_is_one_font_at_a_seam() {
    // Advance of each glyph: 0.7 em and 0.26 em at 12 pt: `Hi` ends at 83.52.
    let doc = PdfDocument::from_bytes(two_objects_on_one_line(
        "AAAAAA+SampleFace-Regular",
        "BAAAAA+SampleFace-Regular",
        84.9,
    ))
    .expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        assert!(read.contains("HiHi"), "{surface}: {read:?}");
    }
}

/// Both a Type 3 line drawn in `first` and then, at `second_x`, in `second`.
fn two_objects_on_one_line(first: &str, second: &str, second_x: f32) -> Vec<u8> {
    let pdf = String::from_utf8_lossy(&page(&[named(first), named(second)])).into_owned();
    let moved = pdf.replacen("72 660 Td", &format!("{second_x} 700 Td"), 1);
    rebuilt(moved)
}

#[test]
fn test_a_type3_font_with_no_name_at_all_is_still_reported_unknown() {
    let (chars, spans) = names_of(&[Face {
        descriptor_name: None,
        ..named("")
    }]);
    assert_eq!(chars, ["Unknown", "Unknown"]);
    assert_eq!(spans, ["Unknown"]);
}

/// The character boxes of one line set in a Type 3 font called `name`, whose
/// descriptor gives no metrics of its own and whose dictionary gives no `/Widths`:
/// what a standard font of that name would supply is within reach.
fn boxes(name: &str) -> Vec<(f32, f32, f32, f32, f32)> {
    let file = String::from_utf8_lossy(&page(&[named(name)]))
        .replace("/FirstChar 1 /LastChar 2 /Widths [700 260] ", "")
        .replace("/Ascent 500 /Descent 0 ", "")
        .replace("/Flags 32 ", "");
    let doc = PdfDocument::from_bytes(rebuilt(file)).expect("open");
    doc.extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| (c.bbox.x, c.bbox.y, c.bbox.width, c.bbox.height, c.advance_width))
        .collect()
}

#[test]
fn test_a_type3_font_named_like_a_standard_font_keeps_its_own_metrics() {
    let own = boxes("SampleFace");
    assert_eq!(own.len(), 2);
    for name in ["Helvetica", "Courier", "ABCDEF+Times-Roman", "Symbol"] {
        assert_eq!(boxes(name), own, "a Type 3 font named {name}");
    }
}

/// A name that carries a pitch or a mapping says nothing of a Type 3 font's glyphs.
#[test]
fn test_a_type3_fonts_name_marks_no_fixed_pitch() {
    let doc = PdfDocument::from_bytes(page(&[named("SampleMono-Regular")])).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    assert!(!spans[0].is_monospace, "{:?}", spans[0].font_name);
}

#[test]
fn test_a_type3_font_named_for_dingbats_keeps_its_glyph_names_unread() {
    // `a1` is a dingbat only in that one font. Here the codes reach text through
    // the font's own `/ToUnicode`, and with it removed they must not become one.
    let pdf = page(&[Face {
        glyphs: ["a1", "A"],
        ..named("ZapfDingbats")
    }]);
    let without_map = String::from_utf8_lossy(&pdf).replace("/ToUnicode 5 0 R", "");
    let doc = PdfDocument::from_bytes(rebuilt(without_map)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains('A'), "the page read nothing: {text:?}");
    assert!(
        !text.chars().any(|c| ('\u{2700}'..='\u{27BF}').contains(&c)),
        "a dingbat from a Type 3 glyph name: {text:?}"
    );
}

/// The file, its `xref` left to be rebuilt by the reader's recovery after the
/// removal above moved the objects.
fn rebuilt(file: String) -> Vec<u8> {
    let cut = file.find("xref\n").expect("xref");
    let mut out = file.as_bytes()[..cut].to_vec();
    out.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    out
}

#[test]
fn test_a_type3_weight_comes_from_its_descriptor_and_then_its_name() {
    let doc = PdfDocument::from_bytes(page(&[
        Face {
            weight: Some(400),
            ..named("Face-Bold")
        },
        Face {
            weight: Some(700),
            ..named("Face-Regular")
        },
        named("Other-Bold"),
    ]))
    .expect("open");
    let mut chars = doc.extract_chars(0).expect("chars");
    chars.sort_by(|a, b| b.origin_y.total_cmp(&a.origin_y));
    let weights: Vec<FontWeight> = chars.iter().step_by(2).map(|c| c.font_weight).collect();
    assert_eq!(weights, [FontWeight::Normal, FontWeight::Bold, FontWeight::Bold]);
}
