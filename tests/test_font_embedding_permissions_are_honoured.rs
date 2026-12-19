//! A font's embedding permissions (OS/2 fsType) are honoured.
//!
//! §9.9: a font whose licence forbids embedding "should not be incorporated
//! into a PDF file". The OS/2 fsType bits say what the licence allows:
//! 0x0002 restricted (no embedding), 0x0200 bitmap-only (outlines may not be
//! embedded), 0x0100 no subsetting (embed the whole font or nothing). None
//! was read: every font was embedded, and subset. ReportLab and LibreOffice
//! refuse a restricted font the same way.

use pdf_oxide::writer::{EmbeddedFont, PdfWriter};

const DEJAVU_SANS: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
const NOTO_EMOJI: &[u8] = include_bytes!("../src/fonts/assets/NotoEmoji-Regular.ttf");

/// `font` with its OS/2 fsType set to `fs_type`.
fn with_fs_type(font: &[u8], fs_type: u16) -> Vec<u8> {
    let mut data = font.to_vec();
    let tables = u16::from_be_bytes([data[4], data[5]]) as usize;
    for i in 0..tables {
        let rec = 12 + 16 * i;
        if &data[rec..rec + 4] == b"OS/2" {
            let off = u32::from_be_bytes(data[rec + 8..rec + 12].try_into().unwrap()) as usize;
            data[off + 8..off + 10].copy_from_slice(&fs_type.to_be_bytes());
            return data;
        }
    }
    panic!("no OS/2 table");
}

/// The error `from_data` refuses `data` with (the font itself is not
/// printed when it is accepted).
fn refused(data: Vec<u8>) -> String {
    match EmbeddedFont::from_data(None, data) {
        Ok(_) => panic!("the font was accepted"),
        Err(e) => e,
    }
}

#[test]
fn test_a_restricted_licence_font_is_refused() {
    let err = refused(with_fs_type(DEJAVU_SANS, 0x0002));
    assert!(err.contains("embedding"), "{err}");
    // A caller holding a licence that permits embedding says so.
    EmbeddedFont::from_data_ignoring_license(None, with_fs_type(DEJAVU_SANS, 0x0002))
        .expect("embedding a font the caller is licensed for");
}

#[test]
fn test_a_bitmap_only_font_is_refused() {
    let err = refused(with_fs_type(NOTO_EMOJI, 0x0200));
    assert!(err.contains("bitmap"), "{err}");
}

#[test]
fn test_an_editable_font_is_embedded() {
    EmbeddedFont::from_data(None, with_fs_type(DEJAVU_SANS, 0x0008)).expect("editable");
    EmbeddedFont::from_data(None, with_fs_type(DEJAVU_SANS, 0x0004)).expect("preview & print");
}

/// A no-subsetting font is embedded whole, and so without a subset tag
/// (§9.9.2: the tag names a subset).
#[test]
fn test_a_no_subsetting_font_is_embedded_whole() {
    let font = EmbeddedFont::from_data(Some("Emoji".into()), with_fs_type(NOTO_EMOJI, 0x0100))
        .expect("a no-subsetting font may be embedded");
    let mut writer = PdfWriter::new();
    let name = writer.register_embedded_font(font);
    writer
        .add_letter_page()
        .add_embedded_text("\u{2764}", 72.0, 720.0, &name, 24.0);
    let pdf = writer.finish().expect("finish");
    let text = String::from_utf8_lossy(&pdf);
    assert!(text.contains("/BaseFont /Emoji"), "BaseFont is the font's own name");
    assert!(!text.contains("+Emoji"), "no subset tag on a whole font");
    assert!(
        pdf.len() > NOTO_EMOJI.len() / 10,
        "the whole font is in the file ({} bytes)",
        pdf.len()
    );
}
