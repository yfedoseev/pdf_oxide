//! CCITT `/DecodeParms` cannot drive an unbounded allocation.
//!
//! An 800-byte PDF reached **1,493 MB of peak RSS**. `/DecodeParms /Columns`
//! and `/Rows` sized the decode buffer with no cross-check against the image's
//! own `/Width`/`/Height` and no absolute cap. The two DCT controls in the same
//! measurement stayed at 6 MB, which isolates it to CCITT parameter handling;
//! four reference implementations stayed between 14 MB and 52 MB on all four
//! fixtures.
//!
//! ## The guards that existed protected the arithmetic, not the machine
//!
//! `packed_output_buffer` already used `checked_mul` and `try_reserve_exact`,
//! so it was overflow-safe and allocation-failure-safe. That is precisely why
//! it failed: a 1.5 GB reserve on a 14 GB box *succeeds*.
//!
//! ## Two guards, and they are different in kind
//!
//! **The cross-check is the spec's.** ISO 32000-1:2008 Table 11
//! (`docs/spec/pdf.md:2692`) calls `/Columns` "**The** width of the image in
//! pixels" and `/Rows` "**The** height of the image in scan lines". Definite
//! article, singular referent: `/Columns` and `/Width` name one quantity. A
//! disagreement is a malformed file, not a legal variation.
//!
//! **The cap is ours.** Table 11 sets no ceiling, and Annex C.3
//! (`docs/spec/pdf.md:41253`) puts implementation limits on the
//! implementation. `MAX_CCITT_PACKED_BYTES` is 128 MiB, with its arithmetic
//! written out at the constant: a 600 dpi A4 bilevel page packs to 4.4 MB, a
//! 1200 dpi A4 to 17.4 MB, a 600 dpi A0 to 69.7 MB.
//!
//! ## Why the cross-check had to move rather than be written
//!
//! It already existed — as `PageRenderer::validate_ccitt_mask_dimension`,
//! reached only for CCITT `/ImageMask`s through the renderer. Every
//! extraction-path caller skipped it. That is an earlier report's shape: one question, two
//! answers, depending on which surface asks. It now lives beside
//! `extract_ccitt_params` in `src/object.rs`, and both surfaces call it.
//!
//! The cap lives *inside* `packed_output_buffer` for the same reason: a guard
//! at the callers is a guard a future caller can route around, which is exactly
//! how the renderer came to be the only protected surface.

use pdf_oxide::decoders::CcittParams;
use pdf_oxide::extractors::ccitt_bilevel::decompress_ccitt;
use pdf_oxide::PdfDocument;

/// A 600 dpi A4 bilevel page, in pixels. The size the cap must clear easily.
const A4_600DPI: (u32, u32) = (4_960, 7_016);

/// The `image_rejected` warnings a document has raised.
fn rejections(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category.as_str() == "image_rejected")
        .map(|w| w.message)
        .collect()
}

/// A one-page PDF whose only XObject is a CCITT image with the given
/// dimensions and `/DecodeParms`.
fn ccitt_page(width: u32, height: u32, decode_parms: &str, stream: &[u8]) -> Vec<u8> {
    let content = b"q 100 0 0 100 50 600 cm /Im0 Do Q".to_vec();
    let image = [
        format!(
            "<< /Type /XObject /Subtype /Image /Width {width} /Height {height} \
             /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode \
             /DecodeParms {decode_parms} /Length {} >>\nstream\n",
            stream.len()
        )
        .into_bytes(),
        stream.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        image,
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The reporter's shape: a tiny stream, and `/Rows` with no relation to
/// `/Height`. The whole file is under a kilobyte.
#[test]
fn test_row_starvation_is_rejected_rather_than_reserved() {
    let pdf = ccitt_page(64, 64, "<< /K -1 /Columns 64 /Rows 4000000 >>", &[0x00; 8]);
    assert!(
        pdf.len() < 1024,
        "the premise is that a sub-kilobyte file drives the allocation; this \
         fixture is {} bytes",
        pdf.len()
    );
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    // `extract_images` deliberately skips an image it cannot decode rather than
    // failing the whole page, so the refusal shows as an absent image plus the
    // out-of-band warning — never as a 1,493 MB reserve.
    let images = doc.extract_images(0).expect("the page still extracts");
    assert!(
        images.is_empty(),
        "a /Rows of 4,000,000 against a /Height of 64 must be refused, not \
         reserved; {} image(s) came back",
        images.len()
    );
    assert!(
        rejections(&doc).iter().any(|m| m.contains("Rows")),
        "the refusal must be reported: {:?}",
        rejections(&doc)
    );
}

/// The other half of the same disagreement.
#[test]
fn test_column_mismatch_is_rejected() {
    let pdf = ccitt_page(64, 64, "<< /K -1 /Columns 80000 /Rows 64 >>", &[0x00; 8]);
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let images = doc.extract_images(0).expect("the page still extracts");
    assert!(
        images.is_empty(),
        "a /Columns of 80,000 against a /Width of 64 must be refused; \
         {} image(s) came back",
        images.len()
    );
    assert!(
        rejections(&doc).iter().any(|m| m.contains("Columns")),
        "the refusal must be reported: {:?}",
        rejections(&doc)
    );
}

/// The caller can see *why* the image is missing.
///
/// Without this the image is simply absent from the extracted output, which is
/// indistinguishable from a page that never had one.
#[test]
fn test_a_rejected_image_emits_a_structured_warning() {
    let pdf = ccitt_page(64, 64, "<< /K -1 /Columns 64 /Rows 4000000 >>", &[0x00; 8]);
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let _ = doc.extract_images(0);
    let warnings = doc.structured_warnings();
    let rejected: Vec<_> = warnings
        .iter()
        .filter(|w| w.category.as_str() == "image_rejected")
        .collect();
    assert!(
        !rejected.is_empty(),
        "the rejection must be reported out of band. Warnings raised: {:?}",
        warnings
            .iter()
            .map(|w| w.category.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        rejected[0].message.contains("Rows"),
        "the warning must name the parameter that was wrong: {:?}",
        rejected[0].message
    );
}

/// **The control that makes the three above a fix rather than a blanket
/// refusal.** Same shape, agreeing dimensions: the image is not rejected.
///
/// The stream is not a valid codestream, so decoding it may still fail — what
/// this asserts is that it fails *later and differently*, not at the parameter
/// check.
#[test]
fn test_agreeing_dimensions_are_not_rejected_at_the_parameter_check() {
    let pdf = ccitt_page(64, 64, "<< /K -1 /Columns 64 /Rows 64 >>", &[0x00; 8]);
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let _ = doc.extract_images(0);
    assert!(
        rejections(&doc).is_empty(),
        "a file whose /Columns and /Rows agree with /Width and /Height must \
         not be refused by the cross-check: {:?}",
        rejections(&doc)
    );
}

/// The cap, measured directly on the allocation helper's own entry point.
///
/// `/Columns` and `/Rows` agree with each other here, so the cross-check has
/// nothing to say — this is the second guard on its own, which is the one that
/// stops a caller that never consults an image dictionary at all.
#[test]
fn test_the_decoder_caps_its_packed_buffer() {
    // 60,000 columns is inside the decoder's u16 row geometry, so the cap is
    // what fires rather than the width check below. 7,500 bytes per row x
    // 200,000 rows = 1.5 GB — the reporter's measured peak, near enough.
    let params = CcittParams {
        k: -1,
        columns: 60_000,
        rows: Some(200_000),
        ..Default::default()
    };
    let error = decompress_ccitt(&[0x00; 8], &params)
        .expect_err("60,000 x 200,000 packs to 1.5 GB and must be refused");
    let text = format!("{error}");
    assert!(
        text.contains("cap"),
        "the refusal must say it is a cap rather than read as a decode failure: {text}"
    );
}

/// **The headroom control.** A build that capped at 1 MB would pass every
/// assertion above and be useless, so the cap is measured from the other side:
/// a legitimate 600 dpi A4 bilevel scan — what CCITT is *for* — must not hit
/// it.
#[test]
fn test_a_600dpi_a4_scan_is_within_the_cap() {
    let (columns, rows) = A4_600DPI;
    let params = CcittParams {
        k: -1,
        columns,
        rows: Some(rows),
        ..Default::default()
    };
    // The stream is not a real codestream, so this will not decode. The point
    // is which failure it is: anything but the cap.
    if let Err(error) = decompress_ccitt(&[0x00; 8], &params) {
        let text = format!("{error}");
        assert!(
            !text.contains("cap"),
            "a 600 dpi A4 page packs to 4.4 MB and must be far inside the cap, \
             but was refused by it: {text}"
        );
    }
}

/// The an earlier report differential, at the only level it can be asserted here: there is
/// **one** implementation of the cross-check.
///
/// The renderer's `validate_ccitt_mask_dimension` used to *be* the rule and now
/// delegates. Asserting the two surfaces agree behaviourally would need a
/// rendered page, which is behind the `rendering` feature; asserting there is
/// only one rule to disagree with holds in every build, and is what actually
/// broke — the renderer never disagreed with `object.rs`, it was the only place
/// the question was asked.
#[test]
fn test_the_cross_check_has_one_implementation() {
    let renderer = include_str!("../src/rendering/page_renderer.rs");
    assert!(
        renderer.contains("crate::object::validate_ccitt_dimension"),
        "the renderer must route through the shared cross-check, not keep its \
         own copy"
    );
    assert_eq!(
        renderer.matches("does not match image dimension").count(),
        0,
        "the comparison is implemented in src/object.rs; a second copy in the \
         renderer is how one surface came to be protected and the other not \
        "
    );
    let object = include_str!("../src/object.rs");
    assert_eq!(
        object.matches("does not match image dimension").count(),
        1,
        "src/object.rs must hold exactly one implementation of the cross-check"
    );
}
