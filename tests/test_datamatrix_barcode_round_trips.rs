//! A Data Matrix (ECC 200) barcode the library draws decodes to what was
//! encoded.
//!
//! The image is sampled back at each module's centre and handed to a Data
//! Matrix decoder, so what is checked is that a reader recovers the data —
//! the symbol, its placement, its quiet zone and the module grid the image
//! is drawn on — not merely that some image came out.

#![cfg(feature = "barcodes")]

use pdf_oxide::writer::{BarcodeGenerator, DataMatrixOptions};

const DATA: &str = "PDF-OXIDE DM 0042 https://example.com/x?y=1";

/// Module count and module size of a square symbol drawn with a quiet zone of
/// `quiet` modules, found from the image's dark bounding box.
fn grid(img: &image::GrayImage, quiet: u32) -> (usize, f32, f32) {
    let (w, h) = img.dimensions();
    let dark = |x: u32, y: u32| img.get_pixel(x, y)[0] < 128;
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            if dark(x, y) {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    assert!(x1 > x0 && y1 > y0, "no symbol drawn");
    // The bottom row of a Data Matrix is its solid finder edge and its top
    // row alternates dark and light: count the top row's dark runs.
    let mut modules_on_top = 0;
    let mut prev = false;
    for x in x0..=x1 {
        let d = dark(x, y0 + 1);
        if d && !prev {
            modules_on_top += 1;
        }
        prev = d;
    }
    let n = modules_on_top * 2;
    let module = (x1 - x0 + 1) as f32 / n as f32;
    assert!(
        (x0 as f32 - module * quiet as f32).abs() <= module,
        "the quiet zone is {} px, a module {module} px",
        x0
    );
    (n, x0 as f32, module)
}

#[test]
fn test_datamatrix_png_decodes_to_its_data() {
    let opts = DataMatrixOptions::new().size(240);
    let png = BarcodeGenerator::generate_datamatrix(DATA, &opts).expect("encode");
    let img = image::load_from_memory(&png).expect("png").to_luma8();
    assert_eq!(img.width(), img.height(), "a square symbol");
    let (n, origin, module) = grid(&img, opts.quiet_zone);
    let mut pixels = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            let x = origin + (col as f32 + 0.5) * module;
            let y = origin + (row as f32 + 0.5) * module;
            pixels.push(img.get_pixel(x as u32, y as u32)[0] < 128);
        }
    }
    let decoded = datamatrix::DataMatrix::decode(&pixels, n).expect("a decodable symbol");
    assert_eq!(decoded, DATA.as_bytes());
}

#[test]
fn test_datamatrix_svg_draws_the_same_modules() {
    let opts = DataMatrixOptions::new().size(240);
    let svg = BarcodeGenerator::generate_datamatrix_svg(DATA, &opts).expect("encode");
    let code = datamatrix::DataMatrix::encode_str(
        DATA,
        datamatrix::SymbolList::default().enforce_square(),
    )
    .expect("reference encode");
    let dark = code.bitmap().pixels().count();
    assert_eq!(svg.matches("<rect x=").count(), dark, "one rect per dark module");
    assert!(svg.starts_with("<svg"));
}

#[test]
fn test_datamatrix_refuses_what_it_cannot_encode() {
    let huge = "9".repeat(5000);
    assert!(BarcodeGenerator::generate_datamatrix(&huge, &DataMatrixOptions::new()).is_err());
}
