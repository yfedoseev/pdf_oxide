#![no_main]

use libfuzzer_sys::fuzz_target;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

// Fuzzed bytes straight into an image decoder.
//
// The page-level targets reach a codec only when a mutation keeps a page, its
// resources, an image XObject, a filter name and a decodable bitstream all
// valid at once, which a run seldom manages. This target writes that
// scaffolding itself: the input is a four-byte header choosing the filter, the
// image size and the decode parameters, and the rest of the input is the
// image's stream, so every mutation lands in the decoder. The decoders reached
// this way are the ones that read the most complex untrusted formats a PDF
// carries: `DCTDecode` (JPEG), `CCITTFaxDecode` (Group 3 and Group 4),
// `JBIG2Decode` with and without a globals stream, and `JPXDecode` (JPEG 2000).
//
// Each image is decoded twice, once for extraction and once for rendering, so
// both of the library's decode paths for that filter run. The contract is the
// other targets': no input may panic, overflow or hang, and the page renders
// to the same pixels twice.
//
// Header, all bytes taken modulo their range:
//   0  filter: 0 DCT, 1 CCITT, 2 JBIG2, 3 JBIG2 with globals, 4 JPX
//   1  width - 1 (1..=64)
//   2  height - 1 (1..=64)
//   3  parameters: for CCITT bits 0-1 pick /K from -1, 0, 1, 4, bit 2 is
//      /BlackIs1, bit 3 /EncodedByteAlign, bit 4 clears /EndOfBlock, bit 5
//      /EndOfLine; for DCT and JPX bits 0-1 pick the colour space; for JBIG2
//      with globals bits 0-7 are how many payload bytes go to the globals
fuzz_target!(|data: &[u8]| {
    let Some((header, payload)) = data.split_first_chunk::<4>() else {
        return;
    };
    let [filter, width, height, parameters] = *header;
    let width = 1 + u32::from(width % 64);
    let height = 1 + u32::from(height % 64);

    let mut globals = None;
    let mut image = payload;
    let dictionary = match filter % 5 {
        0 => format!(
            "/Filter /DCTDecode /BitsPerComponent 8 /ColorSpace {}",
            ["/DeviceGray", "/DeviceRGB", "/DeviceCMYK", "/DeviceGray"]
                [usize::from(parameters & 3)]
        ),
        1 => format!(
            "/Filter /CCITTFaxDecode /BitsPerComponent 1 /ColorSpace /DeviceGray \
             /DecodeParms << /K {} /Columns {width} /Rows {height} /BlackIs1 {} \
             /EncodedByteAlign {} /EndOfBlock {} /EndOfLine {} >>",
            [-1, 0, 1, 4][usize::from(parameters & 3)],
            parameters & 4 != 0,
            parameters & 8 != 0,
            parameters & 16 == 0,
            parameters & 32 != 0,
        ),
        2 => "/Filter /JBIG2Decode /BitsPerComponent 1 /ColorSpace /DeviceGray".to_string(),
        3 => {
            let split = usize::from(parameters).min(payload.len());
            globals = Some(&payload[..split]);
            image = &payload[split..];
            "/Filter /JBIG2Decode /BitsPerComponent 1 /ColorSpace /DeviceGray \
             /DecodeParms << /JBIG2Globals 6 0 R >>"
                .to_string()
        },
        _ => format!(
            "/Filter /JPXDecode{}",
            [
                "",
                " /ColorSpace /DeviceGray",
                " /ColorSpace /DeviceRGB",
                ""
            ][usize::from(parameters & 3)]
        ),
    };

    let Ok(doc) = PdfDocument::from_bytes(document(width, height, &dictionary, image, globals))
    else {
        return;
    };

    if let Ok(images) = doc.extract_images(0) {
        for image in images {
            let _ = image.to_png_bytes();
        }
    }

    let options = RenderOptions::with_dpi(72).as_raw();
    let first = render_page(&doc, 0, &options);
    let second = render_page(&doc, 0, &options);
    match (first, second) {
        (Ok(a), Ok(b)) => assert!(a.data == b.data, "the same image rendered differently twice"),
        (Err(_), Err(_)) => {},
        (a, b) => panic!(
            "rendering the same image succeeded once and failed once: {} then {}",
            if a.is_ok() { "ok" } else { "err" },
            if b.is_ok() { "ok" } else { "err" }
        ),
    }
});

/// A one-page document painting one image over the whole page, with an
/// optional JBIG2 globals stream as object 6.
fn document(
    width: u32,
    height: u32,
    image_dictionary: &str,
    image: &[u8],
    globals: Option<&[u8]>,
) -> Vec<u8> {
    let content = format!("q {width} 0 0 {height} 0 0 cm /Im0 Do Q");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] \
             /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
        )
        .into_bytes(),
        stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} {image_dictionary}"
            ),
            image,
        ),
        stream("", content.as_bytes()),
    ];
    if let Some(globals) = globals {
        objects.push(stream("", globals));
    }

    let mut out = b"%PDF-1.7\n".to_vec();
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
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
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

fn stream(dictionary: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dictionary} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}
