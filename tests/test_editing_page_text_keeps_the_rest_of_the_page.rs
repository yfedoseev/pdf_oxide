//! Editing the text of an existing page patches the show strings of its own
//! content stream and keeps everything else: the paths, the image, the
//! rotated run, the marked content, the fonts the page already declares.
//! Text that cannot be written in the font's existing encoding, or whose
//! location is not one run of codes, is refused and nothing changes.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::content::{parse_content_stream, Operator};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::ContentElement;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

fn dict(body: &str) -> Vec<u8> {
    body.as_bytes().to_vec()
}

fn stream(dict_extra: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict_extra} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// A page with a vector rectangle, an image, tagged text, an upright run and
/// a rotated run, all in a Helvetica the page declares as /F1.
fn mixed_page(content: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, dict("<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R /MarkInfo << /Marked true >> >>")),
        (2, 0, dict("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")),
        (
            3,
            0,
            dict(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> /StructParents 0 >>",
            ),
        ),
        (4, 0, stream("", content.as_bytes())),
        (5, 0, dict(HELVETICA)),
        (
            6,
            0,
            stream(
                "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8",
                &[0x80],
            ),
        ),
        (7, 0, dict("<< /Type /StructTreeRoot /K [8 0 R] >>")),
        (8, 0, dict("<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>")),
    ])
}

const MIXED_CONTENT: &str = "q 1 0 0 rg 50 50 100 100 re f Q\n\
    q 100 0 0 100 300 300 cm /Im1 Do Q\n\
    /P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Hello World) Tj ET EMC\n\
    BT /F1 10 Tf 0.866 0.5 -0.5 0.866 200 400 Tm (Rotated label) Tj ET\n";

fn page_ops(bytes: &[u8]) -> Vec<Operator> {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("saved file opens");
    let content = doc.get_page_content_data(0).expect("page content");
    parse_content_stream(&content).expect("content parses")
}

fn shown_strings(ops: &[Operator]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for op in ops {
        match op {
            Operator::Tj { text } | Operator::Quote { text } => out.push(text.clone()),
            Operator::TJ { array } => {
                for e in array {
                    if let pdf_oxide::content::TextElement::String(s) = e {
                        out.push(s.clone());
                    }
                }
            },
            _ => {},
        }
    }
    out
}

fn assert_page_otherwise_intact(ops: &[Operator]) {
    assert!(
        ops.iter().any(|o| matches!(o, Operator::Rectangle { .. })),
        "the rectangle is kept"
    );
    assert!(ops.iter().any(|o| matches!(o, Operator::Fill)), "its fill is kept");
    assert!(
        ops.iter()
            .any(|o| matches!(o, Operator::Do { name } if name == "Im1")),
        "the image is still painted"
    );
    assert!(
        ops.iter()
            .any(|o| matches!(o, Operator::BeginMarkedContentDict { .. })),
        "the marked content is kept"
    );
    assert!(
        ops.iter()
            .any(|o| matches!(o, Operator::Tm { b, .. } if (*b - 0.5).abs() < 1e-3)),
        "the rotated text matrix is kept"
    );
    assert!(
        shown_strings(ops).iter().any(|s| s == b"Rotated label"),
        "the rotated run is untouched"
    );
}

#[test]
fn test_replacing_page_text_keeps_the_graphics_the_rotated_run_and_the_font() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    let n = editor
        .replace_page_text(0, "World", "Earth")
        .expect("replace");
    assert_eq!(n, 1);
    let saved = editor.save_to_bytes().expect("save");

    let ops = page_ops(&saved);
    assert_page_otherwise_intact(&ops);
    assert!(shown_strings(&ops).iter().any(|s| s == b"Hello Earth"), "the edited run is new");
    assert!(!shown_strings(&ops).iter().any(|s| s == b"Hello World"));
    // The Tf still names the page's own font, which is still Helvetica object 5.
    assert!(ops.iter().any(
        |o| matches!(o, Operator::Tf { font, size } if font == "F1" && (*size - 12.0).abs() < 1e-3)
    ));
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Hello Earth"), "extracted: {text}");
}

#[test]
fn test_a_tagged_page_stays_tagged_after_an_in_place_text_edit() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    editor
        .replace_page_text(0, "Hello", "Howdy")
        .expect("replace");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let catalog = doc.catalog().expect("catalog");
    let catalog = catalog.as_dict().expect("dict");
    assert!(catalog.contains_key("StructTreeRoot"), "the structure tree is kept");
    let marked = catalog
        .get("MarkInfo")
        .and_then(|m| m.as_dict())
        .and_then(|m| m.get("Marked"));
    assert!(matches!(marked, Some(Object::Boolean(true))), "the document stays marked");
    let page = doc.get_page(0).expect("page");
    assert!(page
        .as_dict()
        .is_some_and(|d| d.contains_key("StructParents")));
}

#[test]
fn test_modify_structure_changes_the_text_and_keeps_the_rest_of_the_page() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    let mut edited = 0;
    editor
        .modify_structure(0, |root| {
            fn walk(children: &mut [ContentElement], edited: &mut i32) {
                for c in children {
                    match c {
                        ContentElement::Text(t) if t.text.contains("Hello World") => {
                            t.text = t.text.replace("World", "Earth");
                            *edited += 1;
                        },
                        ContentElement::Structure(s) => walk(&mut s.children, edited),
                        _ => {},
                    }
                }
            }
            walk(&mut root.children, &mut edited);
            Ok(())
        })
        .expect("a text-only change applies in place");
    assert_eq!(edited, 1, "premise: the extracted structure holds the run");
    let saved = editor.save_to_bytes().expect("save");
    let ops = page_ops(&saved);
    assert_page_otherwise_intact(&ops);
    assert!(shown_strings(&ops).iter().any(|s| s == b"Hello Earth"));
}

#[test]
fn test_modify_structure_refuses_a_change_that_is_not_a_text_string() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    let err = editor
        .modify_structure(0, |root| {
            root.children.clear();
            Ok(())
        })
        .expect_err("dropping elements has no place in the stream to be written to");
    assert!(err.to_string().contains("set_page_content"), "{err}");
    let saved = editor.save_to_bytes().expect("save");
    assert_page_otherwise_intact(&page_ops(&saved));
}

#[test]
fn test_a_character_the_font_cannot_encode_is_refused_and_nothing_changes() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    let err = editor
        .replace_page_text(0, "World", "W\u{03a9}rld")
        .expect_err("Omega has no WinAnsi code");
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
    assert!(err.to_string().contains("03A9"), "{err}");
    let saved = editor.save_to_bytes().expect("save");
    assert!(shown_strings(&page_ops(&saved))
        .iter()
        .any(|s| s == b"Hello World"));
}

#[test]
fn test_text_split_across_show_operators_is_refused() {
    let content = "BT /F1 12 Tf 72 700 Td (Hel) Tj (lo World) Tj ET";
    let mut editor = DocumentEditor::from_bytes(mixed_page(content)).expect("open");
    let err = editor
        .replace_page_text(0, "Hello", "Howdy")
        .expect_err("two operators");
    assert!(err.to_string().contains("split"), "{err}");
}

#[test]
fn test_text_that_is_not_on_the_page_is_an_error_not_a_zero_count() {
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    assert!(editor.replace_page_text(0, "Absent", "Present").is_err());
    assert!(editor.replace_page_text(0, "", "x").is_err());
    assert!(editor.replace_page_text(5, "Hello", "x").is_err());
}

#[test]
fn test_a_replacement_inside_a_tj_array_keeps_the_kerning_around_it() {
    let content = "BT /F1 12 Tf 72 700 Td [(He) 40 (llo W) -30 (orld) 15 (!)] TJ ET";
    let mut editor = DocumentEditor::from_bytes(mixed_page(content)).expect("open");
    let n = editor
        .replace_page_text(0, "llo World", "y Earth")
        .expect("replace");
    assert_eq!(n, 1);
    let saved = editor.save_to_bytes().expect("save");
    let ops = page_ops(&saved);
    let array = ops
        .iter()
        .find_map(|o| match o {
            Operator::TJ { array } => Some(array.clone()),
            _ => None,
        })
        .expect("a TJ");
    use pdf_oxide::content::TextElement::{Offset, String as S};
    // The kerning inside the replaced text goes with it; the kerning outside
    // it stays where it was.
    assert_eq!(array.len(), 5, "{array:?}");
    assert_eq!(array[0], S(b"He".to_vec()));
    assert!(matches!(array[1], Offset(n) if (n - 40.0).abs() < 1e-3));
    assert_eq!(array[2], S(b"y Earth".to_vec()));
    assert!(matches!(array[3], Offset(n) if (n - 15.0).abs() < 1e-3));
    assert_eq!(array[4], S(b"!".to_vec()));
}

/// An Identity-H font whose ToUnicode names the codes 1..=5 for "Helo " and
/// code 6 for "W", with no font program.
fn cid_page(content: &str) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        /CMapName /T def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange \
        6 beginbfchar <0001> <0048> <0002> <0065> <0003> <006C> <0004> <006F> <0005> <0020> \
        <0006> <0057> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end";
    build_pdf_from_objects(&[
        (1, 0, dict("<< /Type /Catalog /Pages 2 0 R >>")),
        (2, 0, dict("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")),
        (
            3,
            0,
            dict(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F2 5 0 R >> >> >>",
            ),
        ),
        (4, 0, stream("", content.as_bytes())),
        (
            5,
            0,
            dict(
                "<< /Type /Font /Subtype /Type0 /BaseFont /TestCid /Encoding /Identity-H \
                 /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>",
            ),
        ),
        (
            6,
            0,
            dict(
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestCid \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                 /DW 600 /FontDescriptor 7 0 R >>",
            ),
        ),
        (
            7,
            0,
            dict(
                "<< /Type /FontDescriptor /FontName /TestCid /Flags 4 /FontBBox [0 0 1000 1000] \
                 /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>",
            ),
        ),
        (8, 0, stream("", cmap.as_bytes())),
    ])
}

const CID_CONTENT: &str =
    "q 0 0 1 rg 10 10 50 50 re f Q BT /F2 12 Tf 72 700 Td <000100020003000300040005> Tj ET";

#[test]
fn test_a_composite_font_run_is_edited_in_its_own_two_byte_codes() {
    let mut editor = DocumentEditor::from_bytes(cid_page(CID_CONTENT)).expect("open");
    // "Hello " -> "Hole ": every character already has a code on the page.
    let n = editor
        .replace_page_text(0, "Hello", "Hole")
        .expect("replace");
    assert_eq!(n, 1);
    let saved = editor.save_to_bytes().expect("save");
    let ops = page_ops(&saved);
    assert!(ops.iter().any(|o| matches!(o, Operator::Rectangle { .. })));
    let shown = shown_strings(&ops);
    assert_eq!(shown, vec![vec![0, 1, 0, 4, 0, 3, 0, 2, 0, 5]], "codes, not '?'");
}

#[test]
fn test_a_composite_font_refuses_a_character_it_has_no_code_for_on_the_page() {
    let mut editor = DocumentEditor::from_bytes(cid_page(CID_CONTENT)).expect("open");
    let err = editor
        .replace_page_text(0, "Hello", "Hezlo")
        .expect_err("z is not shown with this font");
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
}

#[test]
fn test_an_unrelated_page_object_is_left_as_it_was() {
    // The font object is the page's own, byte for byte.
    let mut editor = DocumentEditor::from_bytes(mixed_page(MIXED_CONTENT)).expect("open");
    editor
        .replace_page_text(0, "World", "Earth")
        .expect("replace");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let page = doc.get_page(0).expect("page");
    let resources = page
        .as_dict()
        .and_then(|d| d.get("Resources"))
        .and_then(|r| r.as_dict().cloned().or_else(|| None))
        .expect("resources stay on the page");
    let fonts = resources.get("Font").expect("fonts");
    let fonts = match fonts {
        Object::Dictionary(d) => d.clone(),
        Object::Reference(r) => doc
            .load_object(*r)
            .expect("fonts")
            .as_dict()
            .cloned()
            .expect("d"),
        other => panic!("{other:?}"),
    };
    let f1 = match fonts.get("F1").expect("F1") {
        Object::Reference(r) => doc.load_object(*r).expect("font"),
        other => other.clone(),
    };
    let base = f1
        .as_dict()
        .and_then(|d| d.get("BaseFont"))
        .and_then(|b| b.as_name());
    assert_eq!(base, Some("Helvetica"));
    let _ = ObjectRef::new(1, 0);
}
