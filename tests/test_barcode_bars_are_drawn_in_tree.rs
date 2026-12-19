//! A 1-D barcode's bars are drawn by the crate itself, not through a second
//! image stack.
//!
//! The barcode generator turned a symbol's modules into pixels by asking the
//! barcode crate's image generator for a PNG and decoding it again; that
//! generator needs the barcode crate's `image` feature, which switches on
//! every image format the image crate has (AVIF, EXR and their encoders)
//! for a picture of black and white bars. The bars are drawn here from the
//! modules, as the 2-D symbols already were, and the feature is off.
#![cfg(feature = "barcodes")]

use pdf_oxide::writer::{BarcodeGenerator, BarcodeOptions, BarcodeType};

#[test]
fn test_the_barcode_crate_is_used_without_its_image_generator() {
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with("barcoders"))
        .expect("barcoders is declared");
    assert!(!line.contains("\"image\""), "barcoders is declared as {line}");
}

#[test]
fn test_a_1d_barcode_is_bars_of_its_two_colours() {
    let options = BarcodeOptions {
        width: 300,
        height: 40,
        foreground: [0, 0, 0, 255],
        background: [255, 255, 255, 255],
        show_text: false,
    };
    let png = BarcodeGenerator::generate_1d(BarcodeType::Code128, "ABC123", &options).unwrap();
    let img = image::load_from_memory(&png).unwrap().to_rgba8();
    assert_eq!((img.width(), img.height()), (300, 40));
    // Only the two colours; every column one colour top to bottom; the
    // symbol opens with a bar.
    for x in 0..img.width() {
        let top = img.get_pixel(x, 0).0;
        assert!(top == [0, 0, 0, 255] || top == [255, 255, 255, 255], "column {x}: {top:?}");
        assert!((0..img.height()).all(|y| img.get_pixel(x, y).0 == top), "column {x} varies");
    }
    assert_eq!(img.get_pixel(0, 0).0, [0, 0, 0, 255]);
}
