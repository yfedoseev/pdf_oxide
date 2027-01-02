//! Where the data of an inline image ends decides what the rest of the page is
//! (ISO 32000-1:2008 §8.9.7). Samples that are white space themselves are data
//! like any other, and where the end cannot be known a page is not redacted.

mod common;

use common::one_page;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;

const REFUSED: &str = "Unsupported feature: the page has an inline image whose data is not of the \
                       size it declares, so where the image ends and the content goes on is \
                       uncertain; redaction is refused rather than risk leaving text";

/// An image of one pixel with these samples, the text, and another image.
fn page(dictionary: &str, samples: &[u8]) -> Vec<u8> {
    let image = |samples: &[u8]| {
        let mut image = format!("q 10 0 0 10 20 20 cm BI {dictionary} ID ").into_bytes();
        image.extend_from_slice(samples);
        image.extend_from_slice(b"\nEI Q\n");
        image
    };
    let mut content = image(samples);
    content.extend_from_slice(b"BT /F1 12 Tf 50 150 Td (SECRET7731) Tj 0 -50 Td (public) Tj ET\n");
    content.extend(image(&[0xFF, 0xFF, 0xFF]));
    // The samples are bytes, and the builder takes text: one each.
    let latin: String = content.iter().map(|&b| b as char).collect();
    let mut pdf = one_page(&"~".repeat(content.len()));
    let at = pdf
        .windows(content.len())
        .position(|w| w.iter().all(|&b| b == b'~'))
        .expect("the place of the content");
    assert_eq!(latin.chars().count(), content.len());
    pdf[at..at + content.len()].copy_from_slice(&content);
    pdf
}

fn redacted(pdf: Vec<u8>) -> Result<(usize, String), String> {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .add_redaction(0, [40.0, 140.0, 260.0, 170.0], None)
        .expect("queue");
    let report = editor
        .apply_redactions_destructive(RedactionOptions::default())
        .map_err(|e| e.to_string())?;
    let saved = editor.save_to_bytes().expect("save");
    let held = saved.windows(6).any(|w| w == b"SECRET");
    assert!(!held, "the text is still in the file");
    let text = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text");
    Ok((report.glyphs_removed, text))
}

#[test]
fn test_an_image_of_blank_samples_ends_at_its_own_end() {
    for samples in [
        [0x21; 3], [0x20; 3], [0x0A; 3], [0x0D; 3], [0x09; 3], [0x00; 3],
    ] {
        assert_eq!(
            redacted(page("/W 1 /H 1 /BPC 8 /CS /RGB", &samples)),
            Ok((10, "public".to_string())),
            "{samples:02x?}"
        );
    }
}

/// The samples begin with what looks like the end of the image.
#[test]
fn test_samples_that_spell_the_end_operator_are_samples() {
    assert_eq!(
        redacted(page("/W 1 /H 1 /BPC 8 /CS /RGB", b"EI ")),
        Ok((10, "public".to_string()))
    );
}

#[test]
fn test_a_page_with_an_image_of_unknown_length_is_not_redacted() {
    let refused = Err(REFUSED.to_string());
    // Seven bytes of data for three samples, and a colour space nobody defines.
    assert_eq!(redacted(page("/W 1 /H 1 /BPC 8 /CS /RGB", b"abcdefg")), refused);
    assert_eq!(redacted(page("/W 1 /H 1 /BPC 8 /CS /Nowhere", b"abc")), refused);
}

/// The samples of an indexed image are indices, one for each pixel, whatever
/// colours the table has (§8.6.6.3).
#[test]
fn test_an_indexed_image_has_one_sample_for_each_pixel() {
    let indexed = "/W 3 /H 1 /BPC 8 /CS [/I /RGB 1 <000000FFFFFF>]";
    for samples in [[0x20; 3], *b"EI "] {
        assert_eq!(redacted(page(indexed, &samples)), Ok((10, "public".to_string())));
    }
    for (dictionary, samples) in [
        (indexed, &b"abcdefg"[..]),
        // Not a colour space an inline image can have: how many samples is unknown.
        ("/W 1 /H 1 /BPC 8 /CS [/DeviceN [/A /B /C] /RGB 9 0 R]", b"abc"),
    ] {
        assert_eq!(redacted(page(dictionary, samples)), Err(REFUSED.to_string()));
    }
}
