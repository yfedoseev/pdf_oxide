//! An image's stored bytes are read the way a reader reads any stream:
//! decrypted first (ISO 32000-1 §7.6.2), with `/Filter`, `/Length` and
//! `/BitsPerComponent` read through indirect references (§7.3.10). The
//! encoded form undoes every filter but a trailing image codec, so a JPEG
//! under Flate comes back as the JPEG. The flags a caller needs to judge the
//! stored codec data (`/Decode`, `/SMask`, `/Mask`, `/ImageMask`) are
//! reported, and a stencil mask is not reported as RGB.
#![cfg(not(feature = "fips"))]

use std::io::Write;

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::elements::{ContentElement, ImageContent, ImageFormat};
use pdf_oxide::extractors::images::PdfFilter;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;

// A valid 1×1 baseline JPEG.
const JPEG: &[u8] = &[
    0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08,
    0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
    0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20,
    0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27,
    0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01,
    0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04,
    0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xD9,
];

const PASSWORD: &str = "user-secret";

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// A one-page PDF from numbered object bodies (object 1 is the catalog). The
/// page's content stream paints each `/Im<i>` the resources name.
fn pdf_from_objects(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut body = format!("<< {dict} >>\nstream\n").into_bytes();
    body.extend_from_slice(data);
    body.extend_from_slice(b"\nendstream");
    body
}

/// Page objects 1–4 (catalog, pages, page, content) painting `/Im0`…; the
/// images follow from object 5.
fn page_with_images(names: &[(&str, u32)]) -> Vec<Vec<u8>> {
    let xobjects: String = names
        .iter()
        .map(|(n, id)| format!("/{n} {id} 0 R "))
        .collect();
    let content: String = names
        .iter()
        .map(|(n, _)| format!("q 20 0 0 20 0 0 cm /{n} Do Q\n"))
        .collect();
    vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /Resources << /XObject << {xobjects}>> >> >>"
        )
        .into_bytes(),
        stream(&format!("/Length {}", content.len()), content.as_bytes()),
    ]
}

#[test]
fn test_an_encrypted_document_s_jpeg_comes_back_decrypted() {
    let mut writer = PdfWriter::with_config(PdfWriterConfig::default());
    let image =
        ImageContent::new(Rect::new(0.0, 0.0, 50.0, 50.0), ImageFormat::Jpeg, JPEG.to_vec(), 1, 1);
    let mut page = writer.add_a4_page();
    page.add_element(&ContentElement::Image(image));
    page.finish();
    let plain = writer.finish().expect("write");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open");
    let config =
        EncryptionConfig::new(PASSWORD, "owner-secret").with_algorithm(EncryptionAlgorithm::Aes128);
    let encrypted = editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt");

    let doc = PdfDocument::from_bytes(encrypted).expect("parse");
    assert!(doc.is_encrypted());
    assert!(doc.authenticate(PASSWORD.as_bytes()).expect("authenticate"));
    let handles = doc.page_image_handles(0).expect("handles");
    assert_eq!(handles.len(), 1);
    assert_eq!(
        handles[0].raw_compressed_bytes().expect("raw"),
        JPEG,
        "the stored bytes came back encrypted"
    );
    let encoded = handles[0].encoded_bytes().expect("encoded");
    assert_eq!(encoded.data, JPEG);
    assert_eq!(encoded.codec, Some(PdfFilter::DCTDecode));
}

#[test]
fn test_a_jpeg_under_flate_with_indirect_entries_comes_back_as_its_jpeg() {
    let compressed = deflate(JPEG);
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 7 0 R /Filter 6 0 R /Length 8 0 R",
        &compressed,
    ));
    objects.push(b"[/FlateDecode /DCTDecode]".to_vec());
    objects.push(b"4".to_vec());
    objects.push(compressed.len().to_string().into_bytes());
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");

    let handles = doc.page_image_handles(0).expect("handles");
    assert_eq!(handles.len(), 1);
    let h = &handles[0];
    assert_eq!(h.filter_chain, vec![PdfFilter::FlateDecode, PdfFilter::DCTDecode]);
    assert_eq!(h.byte_size_compressed, compressed.len() as u64);
    assert_eq!(h.bits_per_component, 4, "the indirect /BitsPerComponent was not read");
    assert_eq!(h.raw_compressed_bytes().expect("raw"), compressed);
    let encoded = h.encoded_bytes().expect("encoded");
    assert_eq!(encoded.data, JPEG, "the JPEG under Flate");
    assert_eq!(encoded.codec, Some(PdfFilter::DCTDecode));
}

#[test]
fn test_a_single_predictor_dictionary_goes_to_the_flate_filter_it_belongs_to() {
    // Two 2-sample rows under the PNG predictor, each row tagged "None" (0).
    let samples = [10u8, 20, 30, 40];
    let predicted = [0u8, 10, 20, 0, 30, 40];
    let hex: String = deflate(&predicted)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        + ">";
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        &format!(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Filter [/ASCIIHexDecode /FlateDecode] \
             /DecodeParms << /Predictor 12 /Columns 2 >> /Length {}",
            hex.len()
        ),
        hex.as_bytes(),
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let encoded = doc.page_image_handles(0).expect("handles")[0]
        .encoded_bytes()
        .expect("encoded");
    assert_eq!(encoded.data, samples, "the predictor was not undone");
    assert_eq!(encoded.codec, None);
}

#[test]
fn test_the_codec_s_own_parameters_come_back_with_its_data() {
    let compressed = deflate(JPEG);
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        &format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode] \
             /DecodeParms [null << /ColorTransform 0 >>] /Length {}",
            compressed.len()
        ),
        &compressed,
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let encoded = doc.page_image_handles(0).expect("handles")[0]
        .encoded_bytes()
        .expect("encoded");
    assert_eq!(encoded.data, JPEG);
    let parms = encoded.codec_parms.expect("the DCTDecode parameters");
    assert_eq!(
        parms
            .as_dict()
            .and_then(|d| d.get("ColorTransform"))
            .and_then(|v| v.as_integer()),
        Some(0)
    );
}

#[test]
fn test_a_single_parameter_dictionary_belongs_to_a_trailing_codec_with_no_flate_before_it() {
    let hex: String = JPEG.iter().map(|b| format!("{b:02x}")).collect::<String>() + ">";
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        &format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Filter [/ASCIIHexDecode /DCTDecode] \
             /DecodeParms << /ColorTransform 0 >> /Length {}",
            hex.len()
        ),
        hex.as_bytes(),
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let encoded = doc.page_image_handles(0).expect("handles")[0]
        .encoded_bytes()
        .expect("encoded");
    assert_eq!(encoded.data, JPEG);
    assert_eq!(encoded.codec, Some(PdfFilter::DCTDecode));
    let parms = encoded
        .codec_parms
        .expect("the single dictionary is the codec's");
    assert_eq!(
        parms
            .as_dict()
            .and_then(|d| d.get("ColorTransform"))
            .and_then(|v| v.as_integer()),
        Some(0)
    );
}

#[test]
fn test_an_image_with_no_codec_gives_its_samples() {
    let samples = [0u8, 64, 128, 255];
    let compressed = deflate(&samples);
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        &format!(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Filter /FlateDecode /Length {}",
            compressed.len()
        ),
        &compressed,
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let encoded = doc.page_image_handles(0).expect("handles")[0]
        .encoded_bytes()
        .expect("encoded");
    assert_eq!(encoded.data, samples);
    assert_eq!(encoded.codec, None);
}

#[test]
fn test_mask_and_decode_entries_are_reported_and_a_stencil_mask_is_not_rgb() {
    let mut objects = page_with_images(&[("Im0", 5), ("Im1", 6)]);
    // A stencil mask: no /ColorSpace, no /BitsPerComponent, an inverting /Decode.
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 8 /Height 1 /ImageMask true /Decode [1 0] /Length 1",
        &[0b1010_1010],
    ));
    // An image with a soft mask and a colour-key mask.
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /SMask 7 0 R /Mask [0 10] /Length 1",
        &[200],
    ));
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1",
        &[255],
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let handles = doc.page_image_handles(0).expect("handles");
    assert_eq!(handles.len(), 2);
    let stencil = &handles[0];
    assert!(stencil.image_mask);
    assert_eq!(stencil.bits_per_component, 1);
    assert_eq!(format!("{:?}", stencil.color_space), "DeviceGray");
    assert_eq!(stencil.decode_array, Some(vec![1.0, 0.0]));
    assert!(!stencil.has_smask && !stencil.has_mask);
    let masked = &handles[1];
    assert!(!masked.image_mask);
    assert!(masked.has_smask && masked.has_mask);
    assert_eq!(masked.decode_array, None);
}

#[test]
fn test_a_stream_kept_in_an_external_file_is_refused() {
    let mut objects = page_with_images(&[("Im0", 5)]);
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /F (image.bin) /Length 1",
        &[0],
    ));
    let doc = PdfDocument::from_bytes(pdf_from_objects(&objects)).expect("parse");
    let handles = doc.page_image_handles(0).expect("handles");
    assert_eq!(handles.len(), 1);
    let refused = handles[0].raw_compressed_bytes();
    assert!(matches!(refused, Err(pdf_oxide::Error::Unsupported(_))), "{refused:?}");
}
