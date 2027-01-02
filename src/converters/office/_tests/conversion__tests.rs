use super::*;
use crate::converters::office::{ir_to_pdf_bytes, resolve_font_name, OfficeConfig};
use crate::PdfDocument;
use office_oxide::ir::{
    DocumentIR, Element, InlineContent, Paragraph, Section, Table, TableCell, TableRow, TextSpan,
};
use std::io::Write;

const DEJAVU: &[u8] = include_bytes!("../../../../tests/fixtures/fonts/DejaVuSans.ttf");

/// A word-processing document of one paragraph.
fn docx(text: &str) -> Vec<u8> {
    let w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    let package = "http://schemas.openxmlformats.org/package/2006";
    let office = "application/vnd.openxmlformats-officedocument.wordprocessingml";
    let parts = [
        (
            "[Content_Types].xml",
            format!(
                "<Types xmlns=\"{package}/content-types\"><Default Extension=\"rels\" \
                 ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
                 <Override PartName=\"/word/document.xml\" \
                 ContentType=\"{office}.document.main+xml\"/></Types>"
            ),
        ),
        (
            "_rels/.rels",
            format!(
                "<Relationships xmlns=\"{package}/relationships\"><Relationship Id=\"rId1\" \
                 Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\
                 /officeDocument\" Target=\"word/document.xml\"/></Relationships>"
            ),
        ),
        (
            "word/document.xml",
            format!(
                "<w:document xmlns:w=\"{w}\"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p>\
                 </w:body></w:document>"
            ),
        ),
    ];
    package_of(&parts)
}

/// A zip package of deflated parts.
fn package_of(parts: &[(&str, String)]) -> Vec<u8> {
    let (mut out, mut directory) = (Vec::new(), Vec::new());
    for (name, part) in parts {
        let mut crc = flate2::Crc::new();
        crc.update(part.as_bytes());
        let mut encoder =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(part.as_bytes()).expect("deflated");
        let data = encoder.finish().expect("deflated");
        let size = |bytes: usize| u32::try_from(bytes).expect("a small part").to_le_bytes();
        // Version 2.0, no flags, method 8, no time; the sums; one name and no extra field.
        let mut entry = vec![20, 0, 0, 0, 8, 0, 0, 0, 0x21, 0];
        entry.extend(crc.sum().to_le_bytes());
        entry.extend(size(data.len()));
        entry.extend(size(part.len()));
        entry.extend(&size(name.len())[..2]);
        entry.extend([0, 0]);
        let at = size(out.len());
        out.extend(b"PK\x03\x04");
        out.extend(&entry);
        out.extend(name.as_bytes());
        out.extend(data);
        directory.extend(b"PK\x01\x02\x14\0");
        directory.extend(&entry);
        directory.extend([0; 10]);
        directory.extend(at);
        directory.extend(name.as_bytes());
    }
    let at = u32::try_from(out.len()).expect("a small package");
    let count = u16::try_from(parts.len()).expect("few parts").to_le_bytes();
    out.extend(&directory);
    out.extend(b"PK\x05\x06\0\0\0\0");
    out.extend(count);
    out.extend(count);
    out.extend(u32::try_from(directory.len()).expect("small").to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    out
}

fn text_of(pdf: Vec<u8>, page: usize) -> String {
    let document = PdfDocument::from_bytes(pdf).expect("a PDF");
    document.extract_text(page).expect("text")
}

/// A package that inflates to far more than its own size is refused, and not read first.
#[test]
fn test_a_package_that_inflates_too_far_is_refused() {
    let converter = crate::converters::office::OfficeConverter::new();
    let read = converter
        .convert_docx_bytes(&docx("Some text"))
        .expect("converted");
    assert_eq!(text_of(read, 0), "Some text");
    let package = docx(&"a".repeat(16 << 20));
    assert!(package.len() < 100_000, "{}", package.len());
    assert!(open_within(16 << 20, &package, DocumentFormat::Docx).is_err());
    assert!(open(&package, DocumentFormat::Docx).is_ok());
}

fn png(red: u8) -> Vec<u8> {
    let picture = image::RgbImage::from_pixel(8, 8, image::Rgb([red, 0, 0]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    picture
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("encoded");
    bytes.into_inner()
}

/// A picture is decoded once, and its repeats are counted: past their limit they are
/// left out, and that is said once.
#[test]
fn test_a_repeated_picture_is_read_once_and_bounded() {
    let messages = || -> Vec<String> {
        let warnings = crate::extractors::warnings::drain_global_warnings();
        warnings
            .into_iter()
            .map(|warning| warning.message)
            .collect()
    };
    messages();
    let mut drawn = Drawn::default();
    let data_of = |drawn: &mut Drawn, red| {
        let picture = drawn.picture(&png(red)).expect("read");
        picture.map(|picture| picture.data)
    };
    let first = data_of(&mut drawn, 1).expect("drawn");
    assert_eq!(data_of(&mut drawn, 1), Some(first.clone()));
    let second = data_of(&mut drawn, 2);
    assert_eq!(drawn.pictures.len(), 2);
    drawn.repeated = Allowance::of(2 * first.len());
    assert_eq!(data_of(&mut drawn, 1), Some(first));
    assert_eq!(data_of(&mut drawn, 2), second);
    assert_eq!(messages(), Vec::<String>::new());
    assert_eq!(data_of(&mut drawn, 1), None);
    assert_eq!(data_of(&mut drawn, 2), None);
    assert_eq!(
        messages(),
        ["the document's repeated pictures take more than 1073741824 bytes; the rest of them are \
          left out"]
    );
    // One not seen before is still drawn.
    assert!(data_of(&mut drawn, 3).is_some());
}

/// The fonts of a document are registered as far as the memory for them goes.
#[test]
fn test_the_fonts_of_a_document_are_bounded() {
    let font = |name: &str| (name.to_string(), DEJAVU.to_vec());
    let fonts = [font("A"), font(&"n".repeat(128)), font("B"), font("C")];
    let one = EmbeddedFont::from_data(None, DEJAVU.to_vec()).expect("a font");
    let left = Allowance::of(2 * (one.heap_bytes() + LEAST_PER_OFFICE_FONT));
    let (_, registered) = register_fonts_within(&left, DocumentBuilder::new(), &fonts);
    let mut names: Vec<String> = registered.into_iter().collect();
    names.sort_unstable();
    assert_eq!(names, ["A", "B"]);
}

/// A font name that is no name of a PDF is not kept with each line of text.
#[test]
fn test_a_font_name_too_long_for_a_pdf_is_not_kept() {
    let longest = "n".repeat(MAX_FACE_NAME_BYTES);
    assert_eq!(resolve_font_name(&longest), longest);
    assert_eq!(resolve_font_name(&format!("{longest}n")), "Helvetica");
}

fn paragraph(text: &str) -> Element {
    Element::Paragraph(Paragraph {
        content: vec![InlineContent::Text(TextSpan {
            text: text.to_string(),
            ..TextSpan::default()
        })],
        ..Paragraph::default()
    })
}

fn document(elements: Vec<Element>) -> DocumentIR {
    DocumentIR {
        sections: vec![Section {
            elements,
            ..Section::default()
        }],
        ..DocumentIR::default()
    }
}

fn convert(ir: &DocumentIR, max_pages: usize) -> Result<Vec<u8>> {
    ir_to_pdf_bytes(ir, &OfficeConfig::default(), &[], max_pages)
}

fn pages_of(pdf: Vec<u8>) -> usize {
    let document = PdfDocument::from_bytes(pdf).expect("a PDF");
    document.page_count().expect("pages")
}

/// A document of more pages than its file allows is refused, one of as many is not.
#[test]
fn test_the_pages_of_a_document_are_bounded() {
    let ir = document((0..200).map(|i| paragraph(&format!("Line {i}"))).collect());
    let pages = pages_of(convert(&ir, usize::MAX).expect("converted"));
    assert!(pages > 2, "{pages}");
    assert_eq!(pages_of(convert(&ir, pages).expect("as many")), pages);
    let error = convert(&ir, pages - 1).expect_err("one less").to_string();
    let limit = pages - 1;
    let invalid = Error::InvalidOperation(String::new()).to_string();
    let expected = format!("{invalid}PDF build: {invalid}the document has more than {limit} pages");
    assert_eq!(error, expected);
    assert_eq!(most_pages(1_000), 20_000);
    assert_eq!(most_pages(1 << 24), 1 << 20);
}

fn row(cells: impl Iterator<Item = String>) -> TableRow {
    TableRow {
        cells: cells
            .map(|text| TableCell {
                content: vec![paragraph(&text)],
                col_span: 1,
                row_span: 1,
                ..TableCell::default()
            })
            .collect(),
        is_header: false,
        height_twips: None,
        height_rule: None,
        allow_break: true,
        repeat_as_header: false,
    }
}

/// Where a wide table goes on over further pages, only the rows that have cells there
/// are on them.
#[test]
fn test_a_short_row_is_not_repeated_for_the_columns_of_others() {
    let short = || (0..400).map(|i| row(std::iter::once(format!("r{i}"))));
    let wide = || row((0..120).map(|i| format!("c{i}")));
    let table = |rows: Vec<TableRow>| {
        let table = Table {
            rows,
            ..Table::default()
        };
        pages_of(convert(&document(vec![Element::Table(table)]), usize::MAX).expect("converted"))
    };
    let alone = table(vec![wide()]);
    let of_short_rows = table(short().collect());
    let both = table(short().chain(std::iter::once(wide())).collect());
    assert!(both < 2 * (alone + of_short_rows), "{both} pages, {alone} and {of_short_rows}");
}
