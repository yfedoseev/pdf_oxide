//! A `q` saves the graphics state (ISO 32000-1:2008 §8.4.2) so that `Q` can
//! restore it. The state's rarely changed parts — colour-space names, the
//! rendering intent, the blend mode, the dash array, the soft mask — are the
//! same before and after most saves; text extraction shares them across a
//! save instead of copying them for every `q`.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const BLOCKS: usize = 1_000;

/// One page of `BLOCKS` saved blocks, each moving the origin and setting the
/// font inside its save; `wrapped`: the blocks inside one page-wide save that
/// sets a font and a colour space first; `layered`: a catalog with a layer
/// hidden by default, so every operator is interpreted.
fn page_of_saved_blocks(wrapped: bool, layered: bool) -> Vec<u8> {
    let mut content = String::new();
    if wrapped {
        content.push_str("q /F1 9 Tf /DeviceRGB cs 0 0 1 sc\n");
    }
    for k in 0..BLOCKS {
        content.push_str(&format!(
            "q 1 0 0 1 0 {} cm BT /F1 12 Tf 72 700 Td (a{k}) Tj ET Q\n",
            -((k % 50) as f32) * 0.5
        ));
    }
    if wrapped {
        content.push_str("Q\n");
    }
    let catalog = if layered {
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>"
    } else {
        "<< /Type /Catalog /Pages 2 0 R >>"
    };
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, catalog.as_bytes().to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /OCG /Name (Hidden notes) >>".to_vec()),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_text_block_of_saves_and_restores_copies_no_graphics_state_style() {
    // A style is copied once for each distinct style saved: the page's
    // default, and in the wrapped page the wrapper's font and colour space,
    // which every block's save shares.
    for (wrapped, layered, styles) in [(false, false, 1), (true, false, 2), (false, true, 1)] {
        let doc = PdfDocument::from_bytes(page_of_saved_blocks(wrapped, layered)).expect("open");
        pdf_oxide::work::reset();
        let text = doc.extract_text(0).expect("text");
        assert!(text.contains("a999"), "the last block is read");
        let copies = pdf_oxide::work::count(pdf_oxide::work::Work::StateStyleCopies);
        assert_eq!(
            copies, styles,
            "wrapped {wrapped}, layered {layered}: graphics-state styles copied for {BLOCKS} saves"
        );
    }
}
