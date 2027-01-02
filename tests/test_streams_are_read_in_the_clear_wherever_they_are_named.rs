//! What a stream holds is the same wherever it is named: where the file is encrypted it is
//! decrypted (ISO 32000-1:2008 §7.6.1), and its filters and their parameters may be objects
//! of their own (§7.3.10).

mod common;

#[cfg(feature = "rendering")]
use common::build_pdf_from_objects;
use common::stream_body;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;
use std::io::Write;

/// `data` in rows of `columns` bytes, each after the tag of a PNG predictor, compressed.
fn predicted(data: &[u8], columns: usize) -> Vec<u8> {
    let rows: Vec<u8> = data
        .chunks(columns)
        .flat_map(|row| [&[0], row].concat())
        .collect();
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    encoder.write_all(&rows).unwrap();
    encoder.finish().unwrap()
}

fn encrypted(pdf: &[u8]) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf.to_vec()).expect("editor");
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let saved = editor.save_to_bytes_with_options(SaveOptions::with_encryption(config));
    saved.expect("encrypted")
}

#[cfg(feature = "rendering")]
/// How the parameters of a filter are written: in place, or as objects of their own.
#[derive(Clone, Copy, PartialEq)]
enum Parameters {
    InPlace,
    ByReference,
}

#[cfg(feature = "rendering")]
fn filtered(data: &[u8], columns: usize, how: Parameters, entries: &str) -> Vec<u8> {
    let parameters = match how {
        Parameters::InPlace => format!("<< /Predictor 15 /Columns {columns} >>"),
        // Objects 20 on hold these, by their columns.
        Parameters::ByReference => format!("{} 0 R", 20 + columns),
    };
    let filters = format!("{entries} /Filter /FlateDecode /DecodeParms {parameters}");
    stream_body(&filters, &predicted(data, columns))
}

#[cfg(feature = "rendering")]
/// A page with an image, a spot colour, two shadings and a soft mask, which all need data
/// of streams that the page's own objects name.
fn painted(how: Parameters) -> Vec<u8> {
    let mut mesh = Vec::new();
    for (x, y, t) in [(0u8, 0u8, 0u8), (255, 0, 128), (0, 255, 255)] {
        mesh.extend_from_slice(&[0, x, y, t]);
    }
    let tint = b"{ dup 0.2 mul exch dup 0.7 mul exch 0.9 mul }";
    let samples = [[250, 10, 30], [20, 40, 200]].concat();
    let sampled = "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [2] /BitsPerSample 8";
    let inverted = "/FunctionType 0 /Domain [0 1] /Range [0 1] /Size [2] /BitsPerSample 8";
    let content = b"q 40 0 0 40 10 10 cm /Im Do Q /Spot cs 1 scn 60 10 40 40 re f \
                    q 1 0 0 1 110 10 cm /Mesh sh Q q 160 10 40 40 re W n /Axial sh Q \
                    q /Toned gs 1 0 0 rg 60 52 40 6 re f Q \
                    /Masked gs 0 0.5 0 rg 210 10 40 40 re f";
    let objects = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 260 60] /Contents 4 0 R /Resources << \
              /XObject << /Im 5 0 R >> /ColorSpace << /Spot [/Separation /Ink /DeviceRGB 7 0 R] >> \
              /Shading << /Mesh 8 0 R /Axial 9 0 R >> /ExtGState << /Masked 11 0 R /Toned << /TR2 13 0 R >> >> >> >>"
                .to_vec(),
        ),
        (4, stream_body("", content)),
        (
            5,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace [/Indexed /DeviceRGB 1 6 0 R]",
                &[0, 1],
            ),
        ),
        (6, filtered(&samples, 3, how, "")),
        (7, filtered(tint, 5, how, "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]")),
        (
            8,
            filtered(
                &mesh,
                4,
                how,
                "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 8 /BitsPerComponent 8 \
                 /BitsPerFlag 8 /Decode [0 40 0 40 0 1] /Function 10 0 R",
            ),
        ),
        (
            9,
            b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [160 0 200 0] /Function << \
              /FunctionType 3 /Domain [0 1] /Bounds [0.5] /Encode [0 1 1 0] \
              /Functions [10 0 R 10 0 R] >> >>"
                .to_vec(),
        ),
        (10, filtered(&samples, 3, how, sampled)),
        (11, b"<< /SMask << /S /Luminosity /G 12 0 R /TR 13 0 R >> >>".to_vec()),
        (
            12,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 260 60] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                b"0.25 g 210 10 20 40 re f",
            ),
        ),
        (13, filtered(&[255, 0], 1, how, inverted)),
        (21, b"<< /Predictor 15 /Columns 1 >>".to_vec()),
        (23, b"<< /Predictor 29 0 R /Columns 3 >>".to_vec()),
        (24, b"<< /Predictor 15 /Columns 4 >>".to_vec()),
        (25, b"<< /Predictor 29 0 R /Columns 5 >>".to_vec()),
        (29, b"15".to_vec()),
    ];
    let objects: Vec<_> = objects
        .into_iter()
        .map(|(id, body)| (id, 0, body))
        .collect();
    build_pdf_from_objects(&objects)
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_page_is_painted_alike_however_its_streams_are_stored() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let render = |pdf: Vec<u8>| {
        let document = PdfDocument::from_bytes(pdf).expect("document");
        let image = render_page(&document, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page");
        (image.width, image.height, image.data)
    };
    let plain = render(painted(Parameters::InPlace));
    let (width, height, data) = &plain;
    assert_eq!((*width, *height, data.len()), (260, 60, 260 * 60 * 4));
    let at = |x: usize, y: usize| {
        let at = ((59 - y) * 260 + x) * 4;
        [data[at], data[at + 1], data[at + 2]]
    };
    assert_eq!(at(15, 30), [250, 10, 30], "image");
    assert_eq!(at(80, 30), [51, 179, 230], "spot colour");
    assert_eq!(at(80, 55), [0, 255, 255], "toned");
    for (x, y, what) in [(115, 15, "mesh"), (180, 30, "axial"), (220, 30, "masked")] {
        assert_ne!(at(x, y), [255; 3], "{what}");
    }
    let by_reference = painted(Parameters::ByReference);
    assert!(render(by_reference.clone()) == plain, "by reference");
    assert!(render(encrypted(&painted(Parameters::InPlace))) == plain, "encrypted");
    assert!(render(encrypted(&by_reference)) == plain, "encrypted, by reference");
}

/// A document whose object 5 is in an object stream with this entry for its parameters.
fn packed(parameters: &str, number: &str) -> PdfDocument {
    let body = b"5 0 (kept)";
    let entries =
        format!("/Type /ObjStm /N 1 /First 4 /Filter [/FlateDecode] /DecodeParms {parameters}");
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [] /Count 0 >>".to_vec(),
        stream_body(&entries, &predicted(body, 5)),
        number.as_bytes().to_vec(),
    ];
    let mut rows = vec![[0, 0, 0, 0]];
    for (number, body) in (1..).zip(bodies) {
        let at = u16::try_from(pdf.len()).unwrap().to_be_bytes();
        rows.push([1, at[0], at[1], 0]);
        pdf.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
        pdf.extend_from_slice(&body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    rows.push([2, 0, 3, 0]);
    let at = pdf.len();
    let table = u16::try_from(at).unwrap().to_be_bytes();
    rows.push([1, table[0], table[1], 0]);
    pdf.extend_from_slice(b"6 0 obj\n");
    let entries = "/Type /XRef /Size 7 /W [1 2 1] /Root 1 0 R";
    pdf.extend_from_slice(&stream_body(entries, &rows.concat()));
    pdf.extend_from_slice(format!("\nendobj\nstartxref\n{at}\n%%EOF\n").as_bytes());
    PdfDocument::from_bytes(pdf).expect("document")
}

#[test]
fn test_an_object_stream_is_read_with_the_parameters_it_refers_to() {
    let five = ObjectRef::new(5, 0);
    let whole = "<< /Predictor 15 /Columns 5 >>";
    for (parameters, number) in [
        (format!("[{whole}]"), "0"),
        ("4 0 R".to_string(), &format!("[{whole}]") as &str),
        ("[4 0 R]".to_string(), whole),
        ("[<< /Predictor 4 0 R /Columns 5 >>]".to_string(), "15"),
    ] {
        let read = packed(&parameters, number)
            .load_object(five)
            .expect("object");
        assert_eq!(read, Object::String(b"kept".to_vec()), "{parameters}");
    }
}

/// Decoded as if there were no parameters, the data would be other data. (An object that is
/// not in the file is null, §7.3.10, which is that there are none.)
#[test]
fn test_parameters_that_cannot_be_read_are_refused() {
    for parameters in ["[3 0 R]", "3 0 R", "[<< /Predictor 3 0 R /Columns 5 >>]"] {
        let document = packed(parameters, "0");
        let read = document.load_object(ObjectRef::new(5, 0));
        assert!(!matches!(read, Ok(Object::String(_))), "{parameters}: {read:?}");
    }
}

/// The crypt filters of a document may be objects of their own (§7.3.10), which are not
/// encrypted (§7.6.1).
#[test]
fn test_crypt_filters_are_read_by_reference() {
    let page = common::one_page("BT /F1 12 Tf 20 700 Td (in the clear) Tj ET");
    let encrypted = encrypted(&page);
    // Without a table of its objects, which moving them would make wrong.
    let text: String = encrypted.iter().map(|&byte| char::from(byte)).collect();
    let (objects, rest) = text.split_once("\nxref\n").expect("table");
    let trailer =
        &rest[rest.find("trailer").expect("trailer")..rest.find("startxref").expect("end")];
    let filters = "<</CF <</StdCF <</AuthEvent /DocOpen/CFM /AESV3/Length 32>>>>";
    let in_place = format!("{objects}\n{trailer}%%EOF\n");
    let by_reference = |method: &str| {
        let moved = format!(
            "\n90 0 obj\n<< /StdCF 91 0 R >>\nendobj\n91 0 obj\n<< /AuthEvent /DocOpen \
             /CFM 92 0 R /Length 32 >>\nendobj\n92 0 obj\n{method}\nendobj\n"
        );
        let (before, after) = objects.split_once(filters).expect("filters");
        format!("{before}<</CF 90 0 R{after}{moved}{trailer}%%EOF\n")
    };
    let read = |file: String| {
        let bytes: Vec<u8> = file.chars().map(|c| c as u8).collect();
        let document = PdfDocument::from_bytes(bytes).map_err(|e| e.to_string())?;
        document.extract_text(0).map_err(|e| e.to_string())
    };
    assert_eq!(read(in_place), Ok("in the clear".to_string()));
    assert_eq!(read(by_reference("/AESV3")), Ok("in the clear".to_string()));
    // A filter that nothing uses keeps nobody from the rest of the file.
    let unused =
        by_reference("/AESV3").replace("<< /StdCF 91 0 R >>", "<< /StdCF 91 0 R /Other 93 0 R >>");
    let unused = unused.replace("trailer", "93 0 obj\n<< /CFM (none) >>\nendobj\ntrailer");
    assert_eq!(read(unused), Ok("in the clear".to_string()));
    let refused = read(by_reference("(AESV3)")).expect_err("no name of a method");
    assert_eq!(
        refused,
        "Invalid PDF: the crypt filter /StdCF has a String for a method, not a name"
    );
}
