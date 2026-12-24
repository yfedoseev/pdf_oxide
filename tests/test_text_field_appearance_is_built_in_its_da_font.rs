//! A filled text field's appearance is built with the font and encoding of
//! its `/DA` font in `/DR` (ISO 32000-1 §12.7.3.3): a `Type0` font with an
//! Identity CMap is written in two-byte codes (§9.7.6.2), a character the
//! font has no code for is never written as a substitute, a size of 0 is
//! fitted to the box, and `/MK /R` turns the appearance (Table 189).
//! `/NeedAppearances` is set only when a widget is left without an
//! appearance for the reader to build.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

const TO_UNICODE: &[u8] = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CMapName /Synth-UCS def /CMapType 2 def \
1 begincodespacerange <0000> <FFFF> endcodespacerange \
2 beginbfchar <0001> <0041> <0002> <0042> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end";

const GREEK: &str = "\u{3B1}\u{3B2}\u{3B3}";

/// One text field `name` (object 5) with `entries` (its /DA, /Rect, /MK).
/// `/DR` holds `/Helv` (Helvetica, WinAnsi) and `/F0`, a `Type0` font with
/// Identity-H whose codes 1 and 2 are `A` and `B`. When `signed`, the form
/// also has a signed signature field (10, signature 11).
fn form_with(entries: &str, signed: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; if signed { 12 } else { 10 }];
    let (fields, annots) = if signed {
        ("[5 0 R 10 0 R]", "[5 0 R 10 0 R]")
    } else {
        ("[5 0 R]", "[5 0 R]")
    };
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields {fields} \
             /DR << /Font << /Helv 6 0 R /F0 7 0 R >> >> >> >>"
        ),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Annots {annots} >>"
        ),
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(
        &mut buf,
        &mut off,
        5,
        &format!("<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /P 3 0 R {entries} >>"),
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type0 /BaseFont /Synth /Encoding /Identity-H \
         /DescendantFonts [8 0 R] /ToUnicode 9 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Synth \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 1000 /W [1 [600 700]] >>",
    );
    stream(&mut buf, &mut off, 9, TO_UNICODE);
    if signed {
        obj(
            &mut buf,
            &mut off,
            10,
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /P 3 0 R /Rect [0 0 0 0] \
             /V 11 0 R >>",
        );
        obj(
            &mut buf,
            &mut off,
            11,
            "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
             /ByteRange [0 100 200 100] /Contents <0000> >>",
        );
    }
    write_xref(&mut buf, &off);
    buf
}

fn form(entries: &str) -> Vec<u8> {
    form_with(entries, false)
}

/// What a fill of `name` saved.
struct Filled {
    /// The normal appearance stream (dictionary and content), if any.
    ap: Option<(std::collections::HashMap<String, Object>, String)>,
    /// `flatten_warnings()` after the save.
    warnings: Vec<String>,
    /// The source document's `Font` structured warnings.
    font_warnings: Vec<String>,
    /// Whether the saved form has `/NeedAppearances true`.
    need_appearances: bool,
}

/// Fill `name` with `value`, save and reopen.
fn fill(entries: &str, value: &str) -> Filled {
    let mut editor = DocumentEditor::from_bytes(form(entries)).expect("open");
    editor
        .set_form_field_value("name", FormFieldValue::Text(value.into()))
        .expect("fill");
    let saved = editor.save_to_bytes().expect("save");
    let warnings = editor.flatten_warnings().to_vec();
    let font_warnings = editor
        .source()
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::Font)
        .map(|w| w.message)
        .collect();
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let widget = doc
        .load_object(ObjectRef::new(5, 0))
        .expect("widget")
        .as_dict()
        .cloned()
        .expect("a dictionary");
    let ap = widget.get("AP").map(|ap| {
        let ap = doc.resolve_object(ap).expect("/AP");
        let Some(Object::Reference(n)) = ap.as_dict().and_then(|d| d.get("N")).cloned() else {
            panic!("the normal appearance is a stream reference");
        };
        let stream = doc.load_object(n).expect("/AP /N");
        let dict = stream.as_dict().cloned().unwrap_or_default();
        let content =
            String::from_utf8_lossy(&stream.decode_stream_data().expect("decode")).into_owned();
        (dict, content)
    });
    let catalog = doc.catalog().expect("catalog");
    let form = catalog
        .as_dict()
        .and_then(|c| c.get("AcroForm"))
        .map(|f| doc.resolve_object(f).expect("/AcroForm"))
        .expect("the form");
    let need_appearances =
        form.as_dict().and_then(|f| f.get("NeedAppearances")) == Some(&Object::Boolean(true));
    Filled {
        ap,
        warnings,
        font_warnings,
        need_appearances,
    }
}

fn numbers(o: Option<&Object>) -> Vec<f64> {
    o.and_then(Object::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| match v {
                    Object::Integer(i) => Some(*i as f64),
                    Object::Real(r) => Some(*r),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn test_composite_da_font_is_shown_in_its_two_byte_codes() {
    let (_, content) = fill("/Rect [100 700 300 720] /DA (/F0 12 Tf 0 g)", "AB")
        .ap
        .expect("an appearance");
    assert!(
        content.contains("<00010002> Tj"),
        "one-byte codes select the wrong glyphs of an Identity-H font: {content}"
    );
}

#[test]
fn test_value_the_da_font_cannot_encode_is_not_written_as_question_marks() {
    let filled = fill("/Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g)", GREEK);
    if let Some((_, content)) = &filled.ap {
        assert!(
            !content.contains('?'),
            "the appearance shows substitutes for the value: {content}"
        );
    }
    assert!(filled.ap.is_none(), "the field is left for the reader to draw");
    assert!(filled.need_appearances, "the reader is asked to draw it");
    assert!(
        filled.warnings.iter().any(|w| w.contains("name")),
        "the save reports the field it could not draw: {:?}",
        filled.warnings
    );
    assert!(
        filled.font_warnings.iter().any(|w| w.contains("name")),
        "and so does a structured warning: {:?}",
        filled.font_warnings
    );
}

#[test]
fn test_fill_its_font_shows_does_not_set_need_appearances() {
    let filled = fill("/Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g)", "Shown");
    assert!(filled.ap.is_some());
    assert!(
        !filled.need_appearances,
        "every widget shows the value: the reader is not asked to redraw the form"
    );
}

#[test]
fn test_signed_form_refuses_a_value_its_font_cannot_show() {
    let pdf = form_with("/Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g)", true);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .set_form_field_value("name", FormFieldValue::Text(GREEK.into()))
        .expect("fill");
    let err = editor
        .save_to_bytes()
        .expect_err("a reader-drawn appearance would change a signed form");
    assert!(err.to_string().contains("signed"), "{err}");
}

#[test]
fn test_auto_sized_value_fits_the_width_of_its_box() {
    let (_, content) = fill("/Rect [100 700 160 720] /DA (/Helv 0 Tf 0 g)", "ABCDEFGHIJ")
        .ap
        .expect("an appearance");
    let size: f64 = content
        .split(" Tf")
        .next()
        .and_then(|head| head.split_whitespace().last())
        .and_then(|s| s.parse().ok())
        .expect("a Tf size");
    // Helvetica's advance widths of A..J sum to 6.634 em.
    assert!(
        size > 0.0 && size * 6.634 <= 60.0,
        "{size} pt makes the ten capitals {} pt wide in a 60 pt box",
        size * 6.634
    );
}

/// A size of 0 fills the box: the widest cell of a comb field (`/Ff` bit 25),
/// the box less its padding for a line, and the height where that is less.
#[test]
fn test_an_auto_size_fills_the_cell_or_the_line() {
    // Helvetica: `W` is 0.944 em wide.
    for (entries, value, expected) in [
        ("/Rect [100 700 160 750] /Ff 16777216 /MaxLen 6", "WIW", (10.0 - 2.0) / 0.944),
        ("/Rect [100 700 160 750]", "WWW", (60.0 - 4.0) / (3.0 * 0.944)),
        ("/Rect [100 700 160 720]", "W", 20.0 * 0.66),
    ] {
        let entries = format!("{entries} /DA (/Helv 0 Tf 0 g)");
        let (_, content) = fill(&entries, value).ap.expect("an appearance");
        let head = content.split(" Tf").next().unwrap();
        let size: f64 = head.split_whitespace().last().unwrap().parse().unwrap();
        assert!((size - expected).abs() < 0.05, "{entries}: {size}, not {expected}");
    }
}

#[test]
fn test_rotated_widget_gets_a_rotated_appearance() {
    let (dict, _) = fill("/Rect [100 600 120 700] /DA (/Helv 12 Tf 0 g) /MK << /R 90 >>", "Up")
        .ap
        .expect("an appearance");
    assert_eq!(
        numbers(dict.get("Matrix")),
        vec![0.0, 1.0, -1.0, 0.0, 20.0, 0.0],
        "no /Matrix on a widget rotated by /MK /R: {dict:?}"
    );
    assert_eq!(numbers(dict.get("BBox")), vec![0.0, 0.0, 100.0, 20.0]);
}

#[test]
fn test_winansi_value_is_still_written_in_one_byte_codes() {
    let (_, content) = fill("/Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g)", "Caf\u{E9}")
        .ap
        .expect("an appearance");
    assert!(content.contains("(Caf\\351) Tj"), "{content}");
}
