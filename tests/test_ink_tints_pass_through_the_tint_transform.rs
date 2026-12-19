//! A `/DeviceN` or `/Separation` image's samples are ink tints, not colour.
//!
//! ISO 32000-1:2008 §8.6.6.5, DeviceN Colour Spaces:
//!
//! > `[/DeviceN names alternateSpace tintTransform]` … During subsequent
//! > painting operations, an application calls this function to transform a
//! > tint value into colour component values in the alternate space.
//!
//! §8.6.6.4 says the same of `/Separation`. So the samples of such an image
//! are *tints*: painting them directly is not an approximation of the colour,
//! it is a different colour space. Nothing in the image path evaluated the
//! tint transform — `src/extractors/images.rs` held zero references to
//! `crate::functions` — so the samples reached the rasteriser as literal CMYK
//! or literal grey.
//!
//! ## Two failures, one cause
//!
//! **`/DeviceN`.** `ColorSpace::DeviceN` is a unit variant, so
//! `color_space_to_pixel_format` answers `CMYK` for every ink count. A 3-ink
//! space therefore declared a 4-byte stride over a 3-byte buffer,
//! `representable` was false, the samples were left packed, and
//! `ImageBuffer::from_raw` rejected the short buffer — so `render_image`
//! returned `Err` and **the page rendered blank**. Four rasterisers paint it.
//!
//! **`/Separation`.** One component, `PixelFormat::Grayscale`: representable,
//! so it rendered — as raw grey, with tint 1.0 (full ink, dark) painted as
//! byte 255 (white). The exact inverse of the picture, silently.
//!
//! ## Why the obvious repair is the wrong one, and is not made here
//!
//! Giving `ColorSpace::DeviceN` its ink count makes
//! `color_space_to_pixel_format` answer `RGB` for a 3-ink space, which makes
//! the samples representable, which paints the three inks as literal red,
//! green and blue. pdf.js's `colorspace_sin.pdf` — the document this
//! was found on — has a tint transform ending `dup dup`, one value fanned out
//! to three, so its correct output is **grey**. The ink-count change alone
//! turns a blank page into a confidently wrong one. It is not made: the count
//! sets the unpacker's geometry and must not reach the pixel format.
//!
//! ## The fixtures
//!
//! Synthetic, in-code (CONTRIBUTING §2), and chosen so that the transformed
//! answer and the raw-ink answer cannot be confused:
//!
//! | ink sample | `{ pop pop 1 exch sub dup dup }` | painted raw |
//! |---|---|---|
//! | `X=0, Y=255, Z=255` | grey 255 — white | cyan |
//! | `X=255, Y=0, Z=0` | grey 0 — black | red |
//!
//! The transform discards Y and Z and fans `1 − X` to three components, which
//! is the shape `colorspace_sin.pdf` uses and the shape that makes the
//! difference legible.

use pdf_oxide::extractors::images::{ColorSpace, ImageData};
use pdf_oxide::PdfDocument;

/// `{ pop pop 1 exch sub dup dup }` — drop Z, drop Y, return `1 − X` three
/// times. Inputs arrive bottom-up, so the two `pop`s take Z then Y.
const INVERT_FIRST_INK: &str = "{ pop pop 1 exch sub dup dup }";

/// The fixture image is `SIDE × SIDE`. Below 8 × 8 `extract_images` filters
/// the image out as a glyph fragment (`ImageExtractFilter::min_width`), which
/// would make every assertion here vacuous.
const SIDE: usize = 8;

/// `SIDE × SIDE` samples: the left half of every row carries `left`, the right
/// half `right`. Two tints are enough to tell a transform from a pass-through,
/// and a flat image would not show a stride error.
fn checker(left: &[u8], right: &[u8]) -> Vec<u8> {
    let mut row = Vec::new();
    for x in 0..SIDE {
        row.extend_from_slice(if x < SIDE / 2 { left } else { right });
    }
    row.repeat(SIDE)
}

/// Build a one-page document whose only content is a `SIDE × SIDE` image in
/// `color_space`, drawn over the whole page.
///
/// `function` is the complete body of object 5 (a stream for Type 4, a plain
/// dictionary for Type 2 and Type 0); `samples` is the raw, unfiltered image
/// data.
fn document(color_space: &str, function: Vec<u8>, samples: &[u8]) -> Vec<u8> {
    document_with_bpc(color_space, function, samples, 8)
}

/// As [`document`], with an explicit `/BitsPerComponent`.
fn document_with_bpc(color_space: &str, function: Vec<u8>, samples: &[u8], bpc: u8) -> Vec<u8> {
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q".to_vec();
    let image = [
        format!(
            "<< /Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} \
             /ColorSpace 6 0 R /BitsPerComponent {bpc} /Length {} >>\nstream\n",
            samples.len()
        )
        .into_bytes(),
        samples.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat();

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 7 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        function,
        color_space.as_bytes().to_vec(),
        image,
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// Object 5 as a Type 4 function stream over `inputs` inks.
fn type4(program: &str, inputs: usize, outputs: usize) -> Vec<u8> {
    let domain = "0 1 ".repeat(inputs);
    let range = "0 1 ".repeat(outputs);
    [
        format!(
            "<< /FunctionType 4 /Domain [{}] /Range [{}] /Length {} >>\nstream\n",
            domain.trim_end(),
            range.trim_end(),
            program.len()
        )
        .into_bytes(),
        program.as_bytes().to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// The first extracted image's colour space, and the two distinct pixels of
/// its first row — the left half's and the right half's.
fn extracted(pdf: Vec<u8>, out_components: usize) -> (ColorSpace, Vec<u8>, Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).expect("the fixture must parse");
    let images = doc.extract_images(0).expect("extract images");
    let image = images.first().expect("the page has exactly one image");
    let pixels = match image.data() {
        ImageData::Raw { pixels, .. } => pixels.clone(),
        ImageData::Jpeg(_) => panic!("the fixture stores raw samples, not JPEG"),
    };
    assert_eq!(
        pixels.len(),
        SIDE * SIDE * out_components,
        "the stored buffer must hold {out_components} bytes per pixel"
    );
    let at = |x: usize| pixels[x * out_components..(x + 1) * out_components].to_vec();
    (*image.color_space(), at(0), at(SIDE / 2))
}

/// A 3-ink `/DeviceN` over `/DeviceRGB`. Today the buffer is left packed and
/// labelled CMYK, which every consumer rejects — the page renders blank.
#[test]
fn test_devicen_image_is_converted_into_its_alternate_space() {
    let (space, left, right) = extracted(
        document(
            "[/DeviceN [/X /Y /Z] /DeviceRGB 5 0 R]",
            type4(INVERT_FIRST_INK, 3, 3),
            &checker(&[0, 255, 255], &[255, 0, 0]),
        ),
        3,
    );
    assert_eq!(
        space,
        ColorSpace::DeviceRGB,
        "the tint transform maps into /DeviceRGB, so that is the space the \
         stored samples are in"
    );
    assert_eq!(
        (left, right),
        (vec![255, 255, 255], vec![0, 0, 0]),
        "the transform discards Y and Z and returns 1 − X three times, so the \
         halves are white and black; the inks painted raw would be cyan and \
         red"
    );
}

/// A `/Separation` over `/DeviceRGB`. This one always rendered — as the
/// inverse of itself, because tint 1.0 means *full ink* and byte 255 means
/// *white*.
#[test]
fn test_separation_image_is_converted_into_its_alternate_space() {
    let (space, left, right) = extracted(
        document(
            "[/Separation /Spot /DeviceRGB 5 0 R]",
            type4("{ 1 exch sub dup dup }", 1, 3),
            &checker(&[0], &[255]),
        ),
        3,
    );
    assert_eq!(
        space,
        ColorSpace::DeviceRGB,
        "a /Separation's samples are tints; §8.6.6.4 makes the alternate space \
         the one they resolve into"
    );
    assert_eq!(
        (left, right),
        (vec![255, 255, 255], vec![0, 0, 0]),
        "tint 0 is no ink (white) and tint 255 is full ink (black); painting \
         the tints as grey gives exactly the opposite picture"
    );
}

/// Type 2 exponential interpolation, the shape most real `/Separation` spaces
/// use: `C0 + x^N · (C1 − C0)` (§7.10.3). `C0` is white and `C1` a saturated
/// blue, so full tint must come out blue rather than white.
#[test]
fn test_type2_tint_transform_is_evaluated() {
    let (space, left, right) = extracted(
        document(
            "[/Separation /Spot /DeviceRGB 5 0 R]",
            b"<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0 0 1] /N 1 >>".to_vec(),
            &checker(&[0], &[255]),
        ),
        3,
    );
    assert_eq!(space, ColorSpace::DeviceRGB);
    assert_eq!(
        (left, right),
        (vec![255, 255, 255], vec![0, 0, 255]),
        "C0 is white and C1 is blue, so tint 0 is white and full tint is blue \
        "
    );
}

/// **The premise.** An ordinary `/DeviceRGB` image must come through
/// unchanged, or none of the assertions above is about tint transforms — they
/// would only be about a fixture whose image path never worked.
#[test]
fn test_plain_rgb_image_is_untouched() {
    let samples = checker(&[10, 20, 30], &[200, 210, 220]);
    let (space, left, right) = extracted(
        document("/DeviceRGB", b"<< /FunctionType 2 /Domain [0 1] /N 1 >>".to_vec(), &samples),
        3,
    );
    assert_eq!(space, ColorSpace::DeviceRGB);
    assert_eq!((left, right), (vec![10, 20, 30], vec![200, 210, 220]));
}

/// **What the change must not pick up** (CONTRIBUTING §4), part one: a tint
/// transform this path cannot evaluate.
///
/// Type 0 (sampled) and Type 3 (stitching) are not implemented here. The
/// renderer's `ColorResolver` handles all four function types, but it is
/// behind the `rendering` feature and image extraction is not, so there is
/// nothing to share. An unevaluable transform must leave the image exactly as
/// it was — the alternative is not a better colour, it is a guess.
#[test]
fn test_unsupported_tint_function_leaves_the_image_alone() {
    let (space, ..) = extracted(
        document(
            "[/DeviceN [/X /Y /Z /W] /DeviceCMYK 5 0 R]",
            b"<< /FunctionType 0 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1] \
               /Size [2 2 2 2] /BitsPerSample 8 /Length 0 >>\nstream\n\nendstream"
                .to_vec(),
            &checker(&[0, 0, 0, 255], &[255, 255, 255, 0]),
        ),
        4,
    );
    assert_eq!(
        space,
        ColorSpace::DeviceN,
        "a Type 0 tint transform is not evaluated here, so the image must be \
         reported exactly as it was before this path existed"
    );
}

/// **What the change must not pick up**, part two: more inks than the memo key
/// holds. `MAX_MEMOISED_INKS` is 8; a 9-ink `/DeviceN` is left alone rather
/// than converted through a slower path nothing has asked for.
#[test]
fn test_devicen_beyond_the_memo_key_width_is_left_alone() {
    let names = "/A /B /C /D /E /F /G /H /I";
    let inks: Vec<u8> = vec![0; 9];
    let (space, ..) = extracted(
        document(
            &format!("[/DeviceN [{names}] /DeviceRGB 5 0 R]"),
            type4("{ pop pop pop pop pop pop pop pop 1 exch sub dup dup }", 9, 3),
            &checker(&inks, &inks),
            // The buffer is 9 bytes per pixel, which no `PixelFormat`
            // describes; `components()` is consulted only for the report.
        )
        .clone(),
        9,
    );
    assert_eq!(
        space,
        ColorSpace::DeviceN,
        "a 9-ink /DeviceN exceeds MAX_MEMOISED_INKS and must be untouched"
    );
}

/// The case that *already* rendered, and rendered wrong: a 4-ink `/DeviceN`
/// over `/DeviceCMYK` is representable, so its samples were painted as literal
/// CMYK — correct only when the tint transform happens to be near-identity.
/// This one is not: it swaps cyan and black.
///
/// Red before the fix and green after, like the three gates above; it is here
/// rather than in the test commit because it was found while writing the
/// controls.
#[test]
fn test_four_ink_devicen_over_cmyk_is_converted() {
    let (space, left, right) = extracted(
        document(
            "[/DeviceN [/X /Y /Z /W] /DeviceCMYK 5 0 R]",
            // `n j roll` circularly shifts the top n elements by j, so
            // `4 1 roll` turns C M Y K into K C M Y — a rotation no
            // pass-through can imitate.
            type4("{ 4 1 roll }", 4, 4),
            &checker(&[255, 0, 0, 0], &[0, 0, 0, 255]),
        ),
        4,
    );
    assert_eq!(space, ColorSpace::DeviceCMYK);
    assert_eq!(
        (left, right),
        (vec![0, 255, 0, 0], vec![255, 0, 0, 0]),
        "`4 1 roll` rotates C M Y K to K C M Y, so pure cyan comes out magenta \
         and pure black comes out cyan; painting the inks raw would leave both \
         where they were"
    );
}

/// Sub-byte samples take the unpacking path, which is where the ink count sets
/// the row geometry. At 4 bits per component a 3-ink row is 12 bits wide and
/// pads to a byte boundary, so a wrong stride shifts every row after the
/// first — hence the assertion on the *last* row as well as the first.
///
/// Also red before the fix, for the same reason as the three gates in the test
/// commit: a 3-ink space was not representable, so nothing was unpacked at
/// all.
#[test]
fn test_four_bit_devicen_samples_unpack_at_the_ink_count() {
    // Two pixels per byte-and-a-half: (X=0, Y=15, Z=15) then (X=15, Y=0, Z=0),
    // repeated across a row of 8 and padded to a whole byte.
    let mut row = Vec::new();
    let mut nibbles: Vec<u8> = Vec::new();
    for x in 0..SIDE {
        nibbles.extend_from_slice(if x < SIDE / 2 {
            &[0, 15, 15]
        } else {
            &[15, 0, 0]
        });
    }
    for pair in nibbles.chunks(2) {
        row.push((pair[0] << 4) | pair.get(1).copied().unwrap_or(0));
    }
    let samples = row.repeat(SIDE);

    let doc = PdfDocument::from_bytes(document_with_bpc(
        "[/DeviceN [/X /Y /Z] /DeviceRGB 5 0 R]",
        type4(INVERT_FIRST_INK, 3, 3),
        &samples,
        4,
    ))
    .expect("parse");
    let images = doc.extract_images(0).expect("extract");
    let image = images.first().expect("one image");
    assert_eq!(*image.color_space(), ColorSpace::DeviceRGB);
    let ImageData::Raw { pixels, .. } = image.data() else {
        panic!("raw samples");
    };
    assert_eq!(pixels.len(), SIDE * SIDE * 3);
    assert_eq!(&pixels[..3], &[255, 255, 255], "X = 0 transforms to white");
    assert_eq!(
        &pixels[(SIDE / 2) * 3..(SIDE / 2) * 3 + 3],
        &[0, 0, 0],
        "X = 15 is full tint and transforms to black"
    );
    // The last row must still be the same pattern: a wrong stride walks off
    // the row boundary and the image degrades down the page.
    let last = (SIDE - 1) * SIDE * 3;
    assert_eq!(&pixels[last..last + 3], &[255, 255, 255], "the last row is the first row");
}
