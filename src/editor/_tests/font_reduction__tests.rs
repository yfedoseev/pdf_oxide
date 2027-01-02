use super::*;
use crate::document::PdfDocument;
use crate::redaction::RedactionOptions;

/// A file of `objects`, numbered from 1; the catalog is the first.
fn file(objects: &[String]) -> Vec<u8> {
    let mut pdf = String::from("%PDF-1.7\n");
    let mut xref = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, body) in objects.iter().enumerate() {
        let _ = writeln!(xref, "{:010} 00000 n ", pdf.len());
        let _ = write!(pdf, "{} 0 obj\n{body}\nendobj\n", i + 1);
    }
    let start = pdf.len();
    let size = objects.len() + 1;
    let _ = write!(
        pdf,
        "{xref}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    );
    pdf.into_bytes()
}

fn stream(entries: &str, data: &str) -> String {
    format!("<< {entries} /Length {} >>\nstream\n{data}\nendstream", data.len())
}

/// A CMap of one-byte codes, `A` to `F` as the letters themselves.
fn to_unicode(digits: usize) -> String {
    let map: String = (0x41..=0x46)
        .map(|c| format!("<{c:0digits$X}> <{c:04X}>\n"))
        .collect();
    let (none, all) = ("0".repeat(digits), "F".repeat(digits));
    stream(
        "",
        &format!(
            "1 begincodespacerange\n<{none}> <{all}>\nendcodespacerange\n\
             6 beginbfchar\n{map}endbfchar"
        ),
    )
}

/// A page that shows `(ABC)` under the region and `line` below it, in the font 5,
/// and the objects from number 5 on.
fn page(line: &str, resources: &str, rest: &[String]) -> Vec<u8> {
    let draws = if resources.contains("/X ") {
        "/X Do"
    } else {
        ""
    };
    let line = if line.is_empty() {
        String::new()
    } else {
        format!("{line} Tj")
    };
    let content = format!("BT /F 10 Tf 20 700 Td (ABC) Tj 0 -100 Td {line} ET {draws}");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << {resources} >> >>"),
        stream("", &content),
    ];
    objects.extend_from_slice(rest);
    file(&objects)
}

/// The editor after the text at the height 700 is redacted.
fn redacted(pdf: Vec<u8>) -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .add_redaction(0, [10.0, 690.0, 300.0, 715.0], None)
        .expect("region");
    let report = editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    assert_eq!(report.fonts_scrubbed, 1);
    editor
}

/// The font `/F` of the first page of a saved file, and that file.
fn font_of(saved: Vec<u8>) -> (Dictionary, PdfDocument) {
    let document = PdfDocument::from_bytes(saved).expect("reopen");
    let page = document.get_page(0).expect("page");
    let path = ["Resources", "Font", "F"];
    let font = path.iter().fold(page, |object, key| {
        let value = object.as_dict().expect("dictionary")[*key].clone();
        document.resolve_object(&value).expect("resolve")
    });
    (font.as_dict().expect("font").clone(), document)
}

fn data_of(document: &PdfDocument, stream: &Object) -> String {
    let stream = document.resolve_object(stream).expect("stream");
    String::from_utf8(stream.decode_stream_data().expect("data")).expect("ASCII")
}

const SIMPLE: &str = "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Made /FirstChar 65 \
     /LastChar 70 /Widths [501 502 503 504 505 506] /ToUnicode 6 0 R /Encoding \
     << /Type /Encoding /Differences [65 /A /B /C /D /E /F] >> >>";

fn simple(line: &str) -> Vec<u8> {
    page(line, "/Font << /F 5 0 R >>", &[SIMPLE.to_string(), to_unicode(2)])
}

fn numbers(numbers: &[i64]) -> Object {
    Object::Array(numbers.iter().map(|&n| Object::Integer(n)).collect())
}

/// `E` was never shown and `A` and `C` were removed: nothing tells the two apart.
#[test]
fn test_a_font_lists_what_is_still_shown_in_it() {
    let mut editor = redacted(simple("(DBD)"));
    for _ in 0..2 {
        let (font, document) = font_of(editor.save_to_bytes().expect("save"));
        assert_eq!(font["FirstChar"], Object::Integer(66));
        assert_eq!(font["LastChar"], Object::Integer(68));
        assert_eq!(font["Widths"], numbers(&[502, 0, 504]));
        let encoding = font["Encoding"].as_dict().expect("encoding");
        let name = |name: &str| Object::Name(name.to_string());
        assert_eq!(
            encoding["Differences"],
            Object::Array(vec![
                Object::Integer(66),
                name("B"),
                Object::Integer(68),
                name("D")
            ])
        );
        assert_eq!(
            data_of(&document, &font["ToUnicode"]),
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
             /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
             /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
             1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
             2 beginbfchar\n<42> <0042>\n<44> <0044>\nendbfchar\n\
             endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
        );
        assert_eq!(document.extract_text(0).expect("text"), "DBD");
    }
}

/// The map of the removed text is not left in the file as an object nothing names.
#[test]
fn test_what_a_font_was_written_with_before_is_not_saved() {
    let saved = redacted(simple("(D)")).save_to_bytes().expect("save");
    assert!(PdfDocument::from_bytes(saved)
        .expect("reopen")
        .load_object(ObjectRef::new(6, 0))
        .map_or(true, |object| object.is_null()));
}

/// A font that nothing is shown in any more says nothing.
#[test]
fn test_a_font_of_removed_text_only_is_written_as_a_standard_one() {
    let pdf = page("", "/Font << /F 5 0 R >>", &[SIMPLE.to_string(), to_unicode(2)]);
    let (font, _) = font_of(redacted(pdf).save_to_bytes().expect("save"));
    let name = |name: &str| Object::Name(name.to_string());
    let expected = [
        ("Type", "Font"),
        ("Subtype", "Type1"),
        ("BaseFont", "Helvetica"),
    ];
    assert_eq!(
        font,
        expected
            .map(|(key, value)| (key.to_string(), name(value)))
            .into()
    );
}

/// What a form shows counts too, whether it has resources of its own, the page's, or
/// the font it is drawn with.
#[test]
fn test_a_font_keeps_what_a_form_shows_in_it() {
    for (resources, shows) in [
        ("/Resources << /Font << /G 5 0 R >> >>", "BT /G 9 Tf 20 500 Td (E) Tj ET"),
        ("", "BT /F 9 Tf 20 500 Td (E) Tj ET"),
        ("", "BT 20 500 Td (E) Tj ET"),
        // `/F` is not among its own resources, so it is the page's.
        ("/Resources << /ProcSet [/PDF] >>", "BT /F 9 Tf 20 500 Td (E) Tj ET"),
        ("/Resources 8 0 R", "q BT /G 9 Tf 20 500 Td [(E)] TJ ET Q"),
    ] {
        let entries = format!("/Type /XObject /Subtype /Form /BBox [0 0 612 600] {resources}");
        let pdf = page(
            "(D)",
            "/Font << /F 5 0 R >> /XObject << /X 7 0 R >>",
            &[
                SIMPLE.to_string(),
                to_unicode(2),
                stream(&entries, shows),
                "<< /Font 9 0 R >>".to_string(),
                "<< /G 5 0 R >>".to_string(),
            ],
        );
        let (font, _) = font_of(redacted(pdf).save_to_bytes().expect("save"));
        assert_eq!(font["Widths"], numbers(&[504, 505]), "{resources} {shows}");
    }
}

/// A font the document uses in a way that is not followed is written whole, and the
/// document says so.
#[test]
fn test_a_font_of_the_form_fields_is_left_whole() {
    let mut objects = simple("(D)");
    let whole = b"/Type /Catalog /Pages 2 0 R";
    let at = objects
        .windows(whole.len())
        .position(|w| w == whole)
        .expect("catalog");
    let with_form =
        b"/Type /Catalog /Pages 2 0 R /AcroForm << /Fields [] /DR << /Font << /F 5 0 R >> >> >>";
    objects.splice(at..at + whole.len(), with_form.iter().copied());
    let mut editor = redacted(objects);
    let (font, _) = font_of(editor.save_to_bytes().expect("save"));
    assert_eq!(font["Widths"], numbers(&[501, 502, 503, 504, 505, 506]));
    let warnings: Vec<String> = editor
        .source()
        .structured_warnings()
        .into_iter()
        .filter(|warning| warning.category == WarningCategory::Font)
        .map(|warning| warning.message)
        .collect();
    assert_eq!(warnings, [WHOLE]);
}

/// The drawings of a Type 3 font go with the characters (§9.6.5).
#[test]
fn test_a_type_3_font_keeps_the_drawings_still_shown() {
    let glyph = |x: u32| stream("", &format!("600 0 0 0 {x} 500 d1 0 0 {x} 500 re f"));
    let font = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 600 600] \
                /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 65 /LastChar 68 \
                /Widths [600 600 600 600] /Resources << >> \
                /Encoding << /Differences [65 /one /two /three /four] >> \
                /CharProcs << /one 6 0 R /two 7 0 R /three 8 0 R /four 9 0 R >> >>";
    let pdf = page(
        "(BD)",
        "/Font << /F 5 0 R >>",
        &[
            font.to_string(),
            glyph(100),
            glyph(200),
            glyph(300),
            glyph(400),
        ],
    );
    let (font, document) = font_of(redacted(pdf).save_to_bytes().expect("save"));
    let glyphs = font["CharProcs"].as_dict().expect("glyphs");
    let glyphs: BTreeMap<&str, String> = glyphs
        .iter()
        .map(|(name, glyph)| (name.as_str(), data_of(&document, glyph)))
        .collect();
    let expected = [
        ("four", "600 0 0 0 400 500 d1 0 0 400 500 re f".to_string()),
        ("two", "600 0 0 0 200 500 d1 0 0 200 500 re f".to_string()),
    ];
    assert_eq!(glyphs, BTreeMap::from(expected));
    for gone in [6, 8] {
        let glyph = document.load_object(ObjectRef::new(gone, 0));
        assert!(glyph.map_or(true, |glyph| glyph.is_null()), "{gone}");
    }
}

/// A composite font read by Identity-H: the widths by CID and the map to glyphs.
#[test]
fn test_a_composite_font_keeps_the_widths_and_glyphs_still_shown() {
    let codes = |text: &str| text.bytes().map(|b| format!("{b:04X}")).collect::<String>();
    let glyphs: String = (0..0x47).map(|code| format!("{:04X}", code + 1)).collect();
    let rest = [
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Made /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        to_unicode(4),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Made /DW 1000 \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /W [65 [501 502 503 504 505 506]] /CIDToGIDMap 8 0 R \
         /FontDescriptor << /Type /FontDescriptor /FontName /ABCDEF+Made /Flags 4 >> >>"
            .to_string(),
        stream("/Filter /ASCIIHexDecode", &format!("{glyphs}>")),
    ];
    let pdf = page(&format!("<{}>", codes("DF")), "/Font << /F 5 0 R >>", &rest);
    let pdf = String::from_utf8(pdf).expect("ASCII");
    // The removed text in two-byte codes, over the padding of its offset.
    let pdf = pdf.replace("(ABC) Tj 0 -100 Td", "<004100420043>Tj 0 -100 Td");
    let (font, document) = font_of(redacted(pdf.into_bytes()).save_to_bytes().expect("save"));
    let descendant = font["DescendantFonts"].as_array().expect("array")[0].clone();
    let descendant = document.resolve_object(&descendant).expect("descendant");
    let descendant = descendant.as_dict().expect("dictionary");
    let widths = |object: &Object| match object {
        Object::Array(width) => width[0]
            .as_real()
            .or(width[0].as_integer().map(|n| n as f64)),
        code => code.as_integer().map(|n| n as f64),
    };
    let listed = descendant["W"].as_array().expect("widths");
    assert_eq!(
        listed.iter().map(widths).collect::<Vec<_>>(),
        [68.0, 504.0, 70.0, 506.0].map(Some)
    );
    let map = document
        .resolve_object(&descendant["CIDToGIDMap"])
        .expect("map");
    let map = map.decode_stream_data().expect("data");
    let mapped: Vec<(usize, u8)> = map
        .chunks(2)
        .enumerate()
        .filter(|(_, glyph)| *glyph != [0, 0])
        .map(|(code, glyph)| (code, glyph[1]))
        .collect();
    assert_eq!(mapped, [(68, 69), (70, 71)]);
    assert_eq!(document.extract_text(0).expect("text"), "DF");
}

/// A page that shows nothing of `/F` but what `(shows)` says, and its content.
fn second_page(id: usize, shows: &str) -> [String; 2] {
    [
        format!(
            "<< /Type /Page /Parent 2 0 R /Contents {} 0 R /Resources << /Font << /F 5 0 R >> >> >>",
            id + 1
        ),
        stream("", &format!("BT /F 10 Tf 20 700 Td {shows} Tj ET")),
    ]
}

/// `pdf` with the page `id` after its first one.
fn with_page(pdf: Vec<u8>, id: usize) -> Vec<u8> {
    let pdf = String::from_utf8(pdf).expect("ASCII");
    // The offsets after it are found again by the reader.
    pdf.replace("/Kids [3 0 R] /Count 1", &format!("/Kids [3 0 R {id} 0 R] /Count 2"))
        .into_bytes()
}

/// What another page shows in the font counts.
#[test]
fn test_a_font_keeps_what_another_page_shows_in_it() {
    let mut rest = vec![SIMPLE.to_string(), to_unicode(2)];
    rest.extend(second_page(7, "(F)"));
    let pdf = with_page(page("(D)", "/Font << /F 5 0 R >>", &rest), 7);
    let mut editor = redacted(pdf);
    let (font, document) = font_of(editor.save_to_bytes().expect("save"));
    assert_eq!(font["Widths"], numbers(&[504, 0, 506]));
    assert_eq!(document.extract_text(1).expect("text"), "F");
}

/// What a tiling pattern or the drawing of a Type 3 glyph shows counts.
#[test]
fn test_a_font_keeps_what_a_pattern_or_a_glyph_shows_in_it() {
    let shows = "BT /F 9 Tf (E) Tj ET";
    let pattern = stream(
        "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 \
         /Resources << /Font << /F 5 0 R >> >>",
        shows,
    );
    let glyphs = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 9 9] /FontMatrix [1 0 0 1 0 0] \
                  /FirstChar 65 /LastChar 65 /Widths [9] /Encoding << /Differences [65 /a] >> \
                  /CharProcs << /a 8 0 R >> /Resources << /Font << /F 5 0 R >> >> >>";
    for (resources, object, glyph) in [
        ("/Pattern << /P 7 0 R >>", pattern, String::from("null")),
        (
            "/ExtGState << >> /Other 7 0 R",
            glyphs.to_string(),
            stream("", &format!("9 0 d0 {shows}")),
        ),
    ] {
        let resources = format!("/Font << /F 5 0 R >> {resources}");
        let rest = [SIMPLE.to_string(), to_unicode(2), object, glyph];
        let (font, _) = font_of(
            redacted(page("(D)", &resources, &rest))
                .save_to_bytes()
                .expect("save"),
        );
        assert_eq!(font["Widths"], numbers(&[504, 505]), "{resources}");
    }
}

/// A part that two fonts name is reduced for both, to what each shows.
#[test]
fn test_fonts_that_share_a_part_are_reduced_together() {
    let mut rest = vec![SIMPLE.to_string(), to_unicode(2)];
    rest.extend(second_page(7, "(F)"));
    rest[2] = rest[2].replace("5 0 R", "9 0 R");
    rest.push(SIMPLE.to_string());
    let pdf = with_page(page("(D)", "/Font << /F 5 0 R >>", &rest), 7);
    let saved = redacted(pdf).save_to_bytes().expect("save");
    let (font, document) = font_of(saved);
    assert_eq!(font["Widths"], numbers(&[504]));
    let other = document.load_object(ObjectRef::new(9, 0)).expect("font");
    assert_eq!(other.as_dict().expect("font")["Widths"], numbers(&[506]));
    let old = document.load_object(ObjectRef::new(6, 0));
    assert!(old.map_or(true, |object| object.is_null()));
}

/// What is said of one font that is not reduced.
const WHOLE: &str = "fonts that redacted text was in are saved as they were (1), as it cannot be \
                     told what else is shown in them; they may list characters that only the \
                     redacted text had";

/// What a save of `editor` says of fonts that are not reduced.
fn said_of_fonts(editor: &mut DocumentEditor) -> Vec<String> {
    editor.save_to_bytes().expect("save");
    let warnings = editor.source().structured_warnings().into_iter();
    warnings
        .filter(|warning| warning.spec_section == Some("9.10.3"))
        .map(|warning| warning.message)
        .collect()
}

/// A part that a font written in the resources names too stays for that one, and that
/// is said.
#[test]
fn test_a_part_that_something_else_names_is_reported() {
    let mut rest = vec![SIMPLE.to_string(), to_unicode(2)];
    rest.extend(second_page(7, "(F)"));
    rest[2] = rest[2].replace("5 0 R", SIMPLE);
    let pdf = with_page(page("(D)", "/Font << /F 5 0 R >>", &rest), 7);
    assert_eq!(said_of_fonts(&mut redacted(pdf)), [WHOLE]);
}

/// Fonts of which each shares a part with the next only are all reduced.
#[test]
fn test_a_chain_of_fonts_with_shared_parts_is_reduced() {
    // Font 5 shares object 6 with font 9, which shares object 10 with font 11.
    let widths = "/Widths [501 502 503 504 505 506]";
    let second = SIMPLE.replace(widths, "/Widths 10 0 R");
    assert_ne!(second, SIMPLE);
    let third = second.replace("/ToUnicode 6 0 R", "");
    let mut rest = vec![SIMPLE.to_string(), to_unicode(2)];
    rest.extend(second_page(7, "(F)"));
    rest[2] = rest[2].replace("/F 5 0 R", "/F 9 0 R /G 11 0 R");
    rest.extend([second, widths.replace("/Widths ", ""), third]);
    let pdf = with_page(page("(D)", "/Font << /F 5 0 R >>", &rest), 7);
    let saved = redacted(pdf).save_to_bytes().expect("save");
    let document = PdfDocument::from_bytes(saved).expect("reopen");
    let widths = |id| {
        let font = document.load_object(ObjectRef::new(id, 0)).expect("font");
        font.as_dict().expect("font").get("Widths").cloned()
    };
    // Nothing is shown in the third.
    assert_eq!([5, 9, 11].map(widths), [Some(numbers(&[504])), Some(numbers(&[506])), None]);
}

/// A form with resources of its own whose content cannot be read may show text in a
/// font of the page.
#[test]
fn test_a_form_that_cannot_be_read_leaves_the_fonts_whole() {
    let form = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 5 5] /Resources << >> /Filter /Unknown",
        "x",
    );
    let resources = "/Font << /F 5 0 R >> /XObject << /X 7 0 R >>";
    let rest = [SIMPLE.to_string(), to_unicode(2), form];
    assert_eq!(said_of_fonts(&mut redacted(page("(D)", resources, &rest))), [WHOLE]);
}

/// A font written in the resources themselves is not reduced, and that is said.
#[test]
fn test_a_font_that_is_no_object_of_its_own_is_reported() {
    let resources = format!("/Font << /F {SIMPLE} >>");
    let mut editor = redacted(page("(D)", &resources, &["null".to_string(), to_unicode(2)]));
    assert_eq!(said_of_fonts(&mut editor), [WHOLE]);
}
