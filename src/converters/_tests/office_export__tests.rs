use super::*;
use crate::geometry::Point;

/// A file of objects numbered from 1.
fn file(objects: &[Vec<u8>]) -> PdfDocument {
    PdfDocument::from_bytes(bytes_of(objects)).expect("a small file")
}

fn bytes_of(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n", i + 1).bytes());
        out.extend(body);
        out.extend(b"\nendobj\n");
    }
    let start = out.len();
    let size = objects.len() + 1;
    out.extend(format!("xref\n0 {size}\n0000000000 65535 f \n").bytes());
    for offset in offsets {
        out.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    let trailer = format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF");
    out.extend(trailer.bytes());
    out
}

fn stream(entries: &str, data: &[u8]) -> Vec<u8> {
    let head = format!("<< {entries} /Length {} >>\nstream\n", data.len());
    [head.as_bytes(), data, b"\nendstream"].concat()
}

/// `pages` pages of 200 points that share their content and their resources.
fn document(pages: usize, content: &str, resources: &str, rest: &[Vec<u8>]) -> PdfDocument {
    let kids = "5 0 R ".repeat(pages);
    let mut objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes(),
        stream("", content.as_bytes()),
        format!("<< {resources} >>").into_bytes(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 3 0 R \
          /Resources 4 0 R >>"
            .to_vec(),
    ];
    objects.extend_from_slice(rest);
    file(&objects)
}

fn messages(doc: &PdfDocument) -> Vec<String> {
    let warnings = doc.structured_warnings();
    warnings.into_iter().map(|w| w.message).collect()
}

const GREY: &str = "/Type /XObject /Subtype /Image /Width 32 /Height 32 /ColorSpace /DeviceGray \
                    /BitsPerComponent 8";

/// An image painted many times is taken as long as there is room for its copies.
#[test]
fn test_the_pictures_of_a_document_are_bounded() {
    let content = "q 20 0 0 20 5 5 cm /I Do Q ".repeat(10);
    let doc = document(1, &content, "/XObject << /I 6 0 R >>", &[stream(GREY, &[90; 1024])]);
    let all = Pictures::of(&doc).images_on(0);
    assert_eq!(all.len(), 10);
    assert_eq!(all[0].samples, (32, 32));
    let of_one = all[0].png.len() + PICTURE_OVERHEAD;
    assert_eq!(messages(&doc), [""; 0]);
    let some = Pictures::within(&doc, 4 * of_one);
    assert_eq!(some.images_on(0).len(), 4);
    assert!(some.images_on(0).is_empty());
    let expected = format!(
        "the pictures from here on are not in the Office document: together they take more than \
         {} bytes",
        4 * of_one
    );
    assert_eq!(messages(&doc), [expected]);
}

/// A form drawn again in one place is one picture there, and one in another place its own.
#[cfg(feature = "rendering")]
#[test]
fn test_a_place_where_a_form_is_drawn_again_is_one_picture() {
    let content = format!("{}1 0 0 1 50 50 cm /F Do", "/F Do ".repeat(300));
    let form =
        stream("/Type /XObject /Subtype /Form /BBox [0 0 30 20]", b"1 0 0 rg 0 0 30 20 re f");
    let doc = document(1, &content, "/XObject << /F 6 0 R >>", &[form]);
    let places = |images: &[(f32, f32, f32, f32)]| -> Vec<(f32, f32, f32, f32)> {
        let regions = Pictures::of(&doc).regions_on(0, 200.0, images);
        regions.into_iter().map(|(place, _)| place).collect()
    };
    assert_eq!(places(&[]), [(0.0, 0.0, 30.0, 20.0), (50.0, 50.0, 30.0, 20.0)]);
    assert_eq!(places(&[(0.0, 0.0, 30.0, 20.0)]), [(50.0, 50.0, 30.0, 20.0)]);
}

/// A page of more places than are drawn as pictures says so.
#[cfg(feature = "rendering")]
#[test]
fn test_the_places_of_a_page_are_bounded() {
    let content: String = (0..4_200)
        .map(|i| format!("q 1 0 0 1 {} {} cm /F Do Q ", i % 150, i / 150))
        .collect();
    let form = stream("/Type /XObject /Subtype /Form /BBox [0 0 5 5]", b"");
    let doc = document(1, &content, "/XObject << /F 6 0 R >>", &[form]);
    assert_eq!(Pictures::of(&doc).regions_on(0, 200.0, &[]).len(), 4_096);
    let expected = "forms are drawn in more than 4096 places; the rest of them are not in the \
                    Office document";
    assert_eq!(messages(&doc), [expected]);
}

#[test]
fn test_what_xml_cannot_hold_is_left_out() {
    assert_eq!(xml_text("a\tb\u{FFFD}\u{10FFFF}"), "a\tb\u{FFFD}\u{10FFFF}");
    assert_eq!(xml_text("\0a\u{1}b\u{1F}\u{FFFE}c\u{FFFF}"), "abc");
}

fn letter(x: f32, y: f32, turned: f32) -> TextChar {
    TextChar {
        origin_x: x,
        origin_y: y,
        rotation_degrees: turned,
        ..TextChar::default()
    }
}

fn span(x: f32, y: f32) -> TextSpan {
    TextSpan {
        bbox: Rect::new(x, y, 10.0, 10.0),
        ..TextSpan::default()
    }
}

/// A span goes with the letter nearest to its corner, whatever square that stands in.
#[test]
fn test_spans_of_turned_letters_are_dropped() {
    let mut letters: Vec<TextChar> = (0..40)
        .map(|i| letter(i as f32 * 7.0, 100.0, 0.0))
        .collect();
    letters.extend([
        letter(4.9, 50.0, 90.0),
        letter(-3.0, -3.0, 45.0),
        letter(50.0, 50.0, 4.0),
    ]);
    let mut spans = vec![
        span(5.1, 50.0),
        span(4.9, 54.9),
        span(4.9, 55.1),
        span(-5.5, -5.5),
        span(50.0, 52.0),
        span(7.0, 100.0),
    ];
    drop_turned_spans(&mut spans, &letters);
    let corners: Vec<Point> = spans
        .iter()
        .map(|s| Point::new(s.bbox.x, s.bbox.y))
        .collect();
    let kept = [(4.9, 55.1), (50.0, 52.0), (7.0, 100.0)].map(|(x, y)| Point::new(x, y));
    assert_eq!(corners, kept);
    // The angles of a page with most letters turned are not believed.
    let mut all = vec![span(0.0, 0.0)];
    drop_turned_spans(&mut all, &[letter(0.0, 0.0, 90.0), letter(9.0, 0.0, 0.0)]);
    assert_eq!(all.len(), 1);
}

/// A document of more paths than are placed one by one is not laid out, and one of as
/// many is.
#[test]
fn test_a_layout_of_too_many_objects_is_not_made() {
    let content: String = (0..50).map(|i| format!("{i} 5 3 3 re f ")).collect();
    let doc = document(2, &content, "", &[]);
    let made = |most| crate::converters::docx_layout::docx_bytes_of_at_most(&doc, most);
    assert!(made(100).expect("read").is_some());
    assert!(made(99).expect("read").is_none());
}

/// A rule drawn again over itself is one.
#[test]
fn test_a_rule_drawn_again_is_one_rule() {
    let text = "BT /F 10 Tf 20 20 Td (Below) Tj ET";
    let content = format!("{}0 50 200 1 re f {text}", "0 80 200 1 re f ".repeat(200));
    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec();
    let doc = document(1, &content, "/Font << /F 6 0 R >>", &[font]);
    let options = crate::converters::pdf_to_ir::PdfToIrOptions::default();
    let format = office_oxide::DocumentFormat::Docx;
    let ir = crate::converters::pdf_to_ir::pdf_to_ir(&doc, format, &options).expect("converted");
    let is_rule =
        |e: &&office_oxide::ir::Element| matches!(e, office_oxide::ir::Element::ThematicBreak);
    assert_eq!(ir.sections[0].elements.iter().filter(is_rule).count(), 2);
}

/// Letters and names that XML cannot hold are not written into any part.
#[test]
fn test_every_part_of_an_export_is_well_formed() {
    let map = b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                3 beginbfchar\n<41> <FFFF>\n<42> <0042>\n<43> <FFFE>\nendbfchar";
    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Na#01me /FirstChar 65 /LastChar 67 \
                 /Widths [500 500 500] /ToUnicode 7 0 R >>";
    let content = "BT /F 12 Tf 20 100 Td (BABCB) Tj ET";
    let doc = document(1, content, "/Font << /F 6 0 R >>", &[font.to_vec(), stream("", map)]);
    let exports = [
        doc.to_docx_bytes(),
        doc.to_docx_bytes_flow(),
        doc.to_pptx_bytes(),
        doc.to_pptx_bytes_flow(),
        doc.to_xlsx_bytes(),
        doc.to_xlsx_bytes_flow(),
    ];
    for export in exports {
        let export = export.expect("exported");
        let parts = xml_parts(&export);
        assert!(parts.len() > 2, "{}", parts.len());
        let text: String = parts.concat();
        assert!(text.contains('B'));
        assert!(text.chars().all(is_xml_char));
    }
}

/// The XML parts of a zip package, inflated.
fn xml_parts(package: &[u8]) -> Vec<String> {
    use std::io::Read;
    let number = |at: usize, size: usize| {
        let bytes = package[at..at + size].iter().rev();
        bytes.fold(0usize, |n, &b| n << 8 | usize::from(b))
    };
    let end = (0..package.len())
        .rev()
        .find(|&i| package[i..].starts_with(b"PK\x05\x06"));
    let end = end.expect("a zip package");
    let mut at = number(end + 16, 4);
    let mut parts = Vec::new();
    for _ in 0..number(end + 10, 2) {
        let (method, size, name) = (number(at + 10, 2), number(at + 20, 4), number(at + 28, 2));
        let (local, next) = (number(at + 42, 4), number(at + 30, 2) + number(at + 32, 2));
        let is_xml = package[at + 46..at + 46 + name].ends_with(b".xml");
        let data = local + 30 + number(local + 26, 2) + number(local + 28, 2);
        let data = &package[data..data + size];
        if is_xml {
            let mut part = String::new();
            match method {
                0 => part.push_str(std::str::from_utf8(data).expect("UTF-8")),
                _ => {
                    let mut inflated = flate2::read::DeflateDecoder::new(data);
                    inflated.read_to_string(&mut part).expect("UTF-8");
                },
            }
            parts.push(part);
        }
        at += 46 + name + next;
    }
    parts
}

/// The fonts of pages that share them are read once, and their names are one table.
#[test]
fn test_fonts_that_pages_share_are_read_once() {
    let program = include_bytes!("../../../tests/fixtures/fonts/DejaVuSansMono.ttf");
    let font = b"<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Made /FirstChar 65 \
                 /LastChar 65 /Widths [602] /FontDescriptor 7 0 R /ToUnicode 9 0 R >>";
    let descriptor = b"<< /Type /FontDescriptor /FontName /ABCDEF+Made /Flags 4 \
                       /FontFile2 8 0 R >>";
    let map = b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                1 beginbfchar\n<41> <0041>\nendbfchar";
    let names: String = (0..50).map(|i| format!("/F{i} 6 0 R ")).collect();
    let rest = [
        font.to_vec(),
        descriptor.to_vec(),
        stream("", program),
        stream("", map),
    ];
    let doc = document(40, "", &format!("/Font << {names} >>"), &rest);
    let fonts = doc.extract_embedded_fonts().expect("read");
    assert_eq!(fonts, [("Made".to_string(), program.to_vec())]);
    crate::work::reset();
    let with_maps = doc.extract_embedded_fonts_with_unicode_maps_and_widths();
    let with_maps = with_maps.expect("read");
    assert_eq!(with_maps.len(), 1);
    assert_eq!(with_maps[0].0, "Made");
    assert_eq!(crate::work::count(crate::work::Work::FontsTakenOut), 1);
    let faces = doc.font_faces_of_pages().expect("read");
    assert_eq!(faces.len(), 40);
    assert!(faces
        .iter()
        .all(|page| std::sync::Arc::ptr_eq(page, &faces[0])));
    assert_eq!(faces[0].len(), 50);
    assert_eq!(faces[0]["F7"], "Made");
    assert_eq!(doc.page_font_face_lookups().expect("read")[39], *faces[39]);
}

/// The pages are drawn from the document itself: one opened anew for each page would read
/// the whole file for each.
#[cfg(feature = "rendering")]
#[test]
fn test_no_document_is_opened_for_the_places_of_a_page() {
    let form =
        stream("/Type /XObject /Subtype /Form /BBox [0 0 30 20]", b"1 0 0 rg 0 0 30 20 re f");
    let doc = document(1, "/F Do", "/XObject << /F 6 0 R >>", &[form]);
    crate::work::reset();
    assert_eq!(Pictures::of(&doc).regions_on(0, 200.0, &[]).len(), 1);
    assert_eq!(crate::work::count(crate::work::Work::DocumentsOpened), 0);
}

/// The middle pixel of each picture of the forms on the first page.
#[cfg(feature = "rendering")]
fn middles_of_forms(doc: &PdfDocument) -> Vec<[u8; 3]> {
    Pictures::of(doc)
        .regions_on(0, 200.0, &[])
        .iter()
        .map(|(_, png)| {
            let picture = image::load_from_memory(png).expect("a PNG").to_rgb8();
            picture
                .get_pixel(picture.width() / 2, picture.height() / 2)
                .0
        })
        .collect()
}

/// A page is drawn as the document is read: with the password given to it, and without what
/// was erased from it.
#[cfg(feature = "rendering")]
#[test]
fn test_forms_are_drawn_as_the_document_is_read() {
    use crate::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
    let form =
        stream("/Type /XObject /Subtype /Form /BBox [0 0 30 20]", b"1 0 0 rg 0 0 30 20 re f");
    let doc = document(1, "/F Do", "/XObject << /F 6 0 R >>", std::slice::from_ref(&form));
    assert_eq!(middles_of_forms(&doc), [[255, 0, 0]]);

    let source = doc.source_bytes().unwrap().to_vec();
    let config = EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let locked = DocumentEditor::from_bytes(source)
        .and_then(|mut e| e.save_to_bytes_with_options(SaveOptions::with_encryption(config)))
        .and_then(PdfDocument::from_bytes)
        .unwrap();
    assert!(locked.authenticate(b"user").unwrap());
    assert_eq!(middles_of_forms(&locked), [[255, 0, 0]]);

    doc.erase_region(0, crate::geometry::Rect::new(0.0, 0.0, 40.0, 40.0))
        .unwrap();
    assert_eq!(middles_of_forms(&doc), [[255, 255, 255]]);
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_page_that_cannot_be_drawn_is_reported_once() {
    let doc = document(1, "", "", &[]);
    let error = crate::error::Error::InvalidPdf("no such page".to_string());
    report_undrawn(&doc, 0, &error);
    report_undrawn(&doc, 0, &error);
    let said: Vec<(Option<usize>, String)> = doc
        .structured_warnings()
        .into_iter()
        .map(|w| (w.page, w.message))
        .collect();
    let message = format!(
        "the page cannot be drawn, and its drawings are not in the Office document: {error}"
    );
    assert_eq!(said, [(Some(0), message)]);
}
