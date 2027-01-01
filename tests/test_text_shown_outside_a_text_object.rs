//! A text-showing operator shall only appear in a text object (ISO 32000-1:2008 §9.4.3). One that
//! stands outside is an error in the file, but its text is on the page: it is read and drawn.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// A page of 612 by 792 with this content. The form `/Fm` shows `Form` with no text object, and
/// `/Empty` has an empty text object.
fn file(content: &str) -> Vec<u8> {
    let object = |id, body: &str| (id, 0, body.as_bytes().to_vec());
    build_pdf_from_objects(&[
        object(
            1,
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [8 0 R] /D << /OFF [8 0 R] >> \
             >> >>",
        ),
        object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        object(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << \
             /Font << /F1 5 0 R >> /XObject << /Fm 6 0 R /Empty 7 0 R >> /Properties << /Off 8 0 R >> >> >>",
        ),
        (4, 0, stream_body("", content.as_bytes())),
        object(
            5,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        ),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 5 0 \
                 R >> >>",
                b"/F1 12 Tf 72 300 Td (Form) Tj",
            ),
        ),
        (7, 0, stream_body("/Type /XObject /Subtype /Form /BBox [0 0 612 792]", b"BT ET")),
        object(8, "<< /Type /OCG /Name (Off) >>"),
    ])
}

fn open(content: &str) -> PdfDocument {
    PdfDocument::from_bytes(file(content)).expect("open")
}

/// The words of the page with their places, rounded.
fn words(content: &str) -> Vec<(String, i32, i32)> {
    words_of(&open(content))
}

fn words_of(doc: &PdfDocument) -> Vec<(String, i32, i32)> {
    let words = doc.extract_words(0).expect("words");
    words
        .into_iter()
        .map(|word| (word.text, word.bbox.x.round() as i32, word.bbox.y.round() as i32))
        .collect()
}

/// The content of each case, without a text object and with one.
const SHOWN: [(&str, &str); 8] = [
    ("/F1 12 Tf 72 700 Td (Hello) Tj", "BT /F1 12 Tf 72 700 Td (Hello) Tj ET"),
    (
        "/F1 12 Tf 1 0 0 1 72 700 Tm [(Hel) -20 (lo)] TJ",
        "BT /F1 12 Tf 1 0 0 1 72 700 Tm [(Hel) -20 (lo)] TJ ET",
    ),
    (
        "/F1 12 Tf 14 TL 72 700 Td (Hello) '",
        "BT /F1 12 Tf 14 TL 72 700 Td (Hello) ' ET",
    ),
    (
        "/F1 12 Tf 14 TL 72 700 Td 1 2 (Hello) \"",
        "BT /F1 12 Tf 14 TL 72 700 Td 1 2 (Hello) \" ET",
    ),
    (
        "q 2 0 0 2 0 0 cm /F1 12 Tf 14 TL 36 350 Td (Hello) Tj T* (there) Tj Q",
        "q 2 0 0 2 0 0 cm BT /F1 12 Tf 14 TL 36 350 Td (Hello) Tj T* (there) Tj ET Q",
    ),
    // Text of a hidden layer stays hidden.
    (
        "/OC /Off BDC /F1 12 Tf 72 700 Td (No) Tj EMC 0 -20 Td (Hello) Tj",
        "BT /OC /Off BDC /F1 12 Tf 72 700 Td (No) Tj EMC 0 -20 Td (Hello) Tj ET",
    ),
    // `Q` brings back the place there was at `q`.
    (
        "/F1 12 Tf q BT 72 700 Td (One) Tj ET Q (two) Tj",
        "/F1 12 Tf BT 72 700 Td (One) Tj ET BT (two) Tj ET",
    ),
    // A text object that ended leaves its place; the next one begins anew.
    (
        "BT /F1 12 Tf 72 700 Td (One) Tj ET 0 -20 Td (two) Tj BT 72 600 Td (three) Tj ET",
        "BT /F1 12 Tf 72 700 Td (One) Tj 0 -20 Td (two) Tj ET BT 72 600 Td (three) Tj ET",
    ),
];

#[test]
fn test_it_is_read_as_in_a_text_object() {
    for (outside, inside) in SHOWN {
        let expected = words(inside);
        assert!(!expected.is_empty(), "{inside}");
        assert_eq!(words(outside), expected, "{outside}");
        let (outside, inside) = (open(outside), open(inside));
        assert_eq!(outside.extract_text(0).unwrap(), inside.extract_text(0).unwrap());
        let chars = |doc: &PdfDocument| -> Vec<_> {
            let chars = doc.extract_chars(0).unwrap();
            chars.into_iter().map(|c| (c.char, c.bbox)).collect()
        };
        assert_eq!(chars(&outside), chars(&inside));
        assert!(outside.has_text_layer(0).unwrap());
    }
}

/// The content of a long page is searched for its text objects first.
#[test]
fn test_it_is_read_from_a_long_page() {
    let lines = "10 10 m 20 20 l S\n".repeat(20_000);
    let shown = "/F1 12 Tf 1 0 0 1 72 688 Tm (between) Tj";
    let object = |y: u32, text: &str| format!("BT /F1 12 Tf 72 {y} Td ({text}) Tj ET\n");
    let (before, after) = (object(700, "before"), object(676, "after"));
    for (content, expected) in [
        (format!("{before}{lines}{shown}\n{lines}{after}"), "before\nbetween\nafter"),
        (format!("{lines}{before}{shown}\n{after}"), "before\nbetween\nafter"),
        (format!("{lines}{shown}"), "between"),
    ] {
        assert_eq!(open(&content).extract_text(0).unwrap().trim_end(), expected);
    }
}

/// A form has its own text position, whatever the page showed before it.
#[test]
fn test_it_is_read_from_a_form() {
    let word = |text: &str, y| (text.to_string(), 72, y);
    assert_eq!(words("/Fm Do"), [word("Form", 300)]);
    let page = "BT /F1 12 Tf 72 700 Td (Page) Tj ET /Fm Do";
    assert_eq!(words(page), [word("Page", 700), word("Form", 300)]);
}

/// What is read can be redacted where it is read: that word is gone from the saved file, and the
/// others stay in their places.
#[test]
fn test_each_word_is_removed_by_a_redaction_of_its_box() {
    use pdf_oxide::editor::DocumentEditor;
    use pdf_oxide::redaction::RedactionOptions;
    let more = [
        "/F1 12 Tf 72 700 Td (Secret) Tj 0 -100 Td (public) Tj",
        "/F1 12 Tf 1 0 0 1 72 700 Tm q BT 72 100 Td (label) Tj ET Q (Secret) Tj",
        "/F1 12 Tf 14 TL 72 700 Td q 0 -50 Td (label) Tj Q T* (Secret) Tj q 90 0 Td (more) Tj Q (end) '",
    ];
    for content in SHOWN.iter().map(|case| case.0).chain(more) {
        let all = words(content);
        for (i, word) in open(content).extract_words(0).unwrap().iter().enumerate() {
            let mut editor = DocumentEditor::from_bytes(file(content)).expect("open");
            let b = word.bbox;
            let region = [b.x, b.y, b.x + b.width, b.y + b.height];
            editor.add_redaction(0, region, None).expect("mark");
            editor
                .apply_redactions_destructive(RedactionOptions::default())
                .unwrap_or_else(|e| panic!("{content}: {} {region:?} {e}", word.text));
            let saved = editor.save_to_bytes().expect("save");
            let mut left = all.clone();
            left.remove(i);
            let doc = PdfDocument::from_bytes(saved).expect("open");
            assert_eq!(words_of(&doc), left, "{} of {content}", word.text);
        }
    }
}

/// A text to replace that is split across shows is reported, as in a text object.
#[test]
fn test_a_split_text_is_not_left_when_the_whole_one_is_replaced() {
    use pdf_oxide::editor::DocumentEditor;
    let replace = |content: &str| {
        let mut editor = DocumentEditor::from_bytes(file(content)).expect("open");
        editor
            .replace_page_text(0, "Hello", "Halo")
            .map_err(|error| error.to_string())
    };
    let split = "Invalid operation: the text \"Hello\" is split across text-showing operators or \
                 cuts a glyph that stands for several characters, so it has no single run of codes \
                 to replace in place";
    for content in [
        "/F1 12 Tf 72 700 Td (Hello ) Tj (Hel) Tj (lo) Tj",
        "BT /F1 12 Tf 72 700 Td (Hello ) Tj (Hel) Tj (lo) Tj ET",
        "/F1 12 Tf (Hel) Tj (lo) Tj BT 72 700 Td (Hello) Tj ET",
        "BT /F1 12 Tf 72 700 Td (Hello) Tj ET (Hel) Tj (lo) Tj",
        "/F1 12 Tf (Hel) Tj (lo) Tj",
    ] {
        assert_eq!(replace(content), Err(split.to_string()), "{content}");
    }
    assert_eq!(replace("/F1 12 Tf 72 700 Td (Hello) Tj BT (Hello) Tj ET (Hel) Tj"), Ok(2));
}

#[cfg(feature = "rendering")]
mod drawn {
    use super::*;
    use pdf_oxide::rendering::{render_separations, PageRenderer, RenderOptions};

    #[test]
    fn test_it_is_drawn_as_in_a_text_object() {
        let page = |content: &str| {
            let options = RenderOptions::with_dpi(72).as_raw();
            PageRenderer::new(options)
                .render_page(&open(content), 0)
                .expect("render")
                .data
        };
        let empty = page("");
        for (outside, inside) in SHOWN {
            let expected = page(inside);
            assert!(expected != empty, "{inside}");
            assert!(page(outside) == expected, "{outside}");
        }
        let form = page("/Fm Do");
        assert!(form != empty);
        assert!(page("BT 9 9 Td ET /Fm Do") == form);
    }

    #[test]
    fn test_it_is_on_the_plates_of_the_page() {
        let plates = |content: &str| -> Vec<_> {
            let plates = render_separations(&open(content), 0, 72).expect("plates");
            plates
                .into_iter()
                .map(|plate| (plate.ink_name, plate.data))
                .collect()
        };
        let empty = plates("");
        for (outside, inside) in SHOWN {
            let expected = plates(inside);
            assert!(expected != empty, "{inside}");
            assert!(plates(outside) == expected, "{outside}");
        }
    }

    /// Outlines shown in a clipping mode become the clip at `ET` (§9.3.6): with no `ET` they
    /// clip nothing, and a form between them and the `ET` has outlines of its own.
    #[test]
    fn test_outlines_clip_only_where_a_text_object_ends() {
        let drawn = |content: &str| {
            let doc = open(content);
            let options = RenderOptions::with_dpi(72).as_raw();
            let page = PageRenderer::new(options).render_page(&doc, 0).unwrap();
            let plates = render_separations(&doc, 0, 72).unwrap();
            let plates: Vec<_> = plates.into_iter().map(|plate| plate.data).collect();
            (page.data, plates)
        };
        let outlines = "/F1 99 Tf 7 Tr 72 400 Td (Hello) Tj";
        let fill = "0 0 612 792 re f";
        let (all, clipped) = (drawn(fill), drawn(&format!("BT {outlines} ET {fill}")));
        assert!(all != clipped);
        assert!(drawn(&format!("{outlines} {fill}")) == all);
        assert!(drawn(&format!("{outlines} BT ET {fill}")) == all);
        assert!(drawn(&format!("{outlines} /Empty Do ET {fill}")) == clipped);
    }
}
