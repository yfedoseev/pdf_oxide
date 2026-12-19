//! An `/ICCBased` stream whose `/N` is not 1, 3 or 4 does not size an
//! allocation, and the page still renders.
//!
//! ISO 32000-1:2008 §8.6.5.5 Table 66 (`docs/spec/pdf.md:10521`): "**N**
//! shall be 1, 3, or 4." The `cs` operator sets the current colour to the
//! space's initial value (§8.6.8 Table 74, `docs/spec/pdf.md:12181`: "In a
//! **Lab** or **ICCBased** colour space, the initial colour shall have all
//! components equal to 0.0"), and the renderer built that initial colour as a
//! vector of `/N` zeros with `/N` read straight from the file. A stream
//! declaring `/N 9223372036854775807` asked for that many components — a
//! capacity-overflow panic, or on a smaller value an allocation the size of
//! the machine — from a dictionary of a few dozen bytes.
//!
//! A value outside Table 66 is malformed, and the fix treats it the way an
//! absent `/N` is already treated: the space is read as three components,
//! whose initial colour is black. The page paints that square black and the
//! DeviceRGB square that follows it red, which shows the malformed space
//! neither crashed the render nor disturbed the operators after it.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 100x100 page: a 40x40 square at the lower left filled with the initial
/// colour of `/CS0`, an ICCBased space whose stream declares `/N n`, then a
/// 40x40 DeviceRGB red square at the upper right.
fn page_with_iccbased_n(n: &str) -> Vec<u8> {
    let content: &[u8] = b"/CS0 cs 10 10 40 40 re f 1 0 0 rg 50 50 40 40 re f";

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /ColorSpace << /CS0 [/ICCBased 5 0 R] >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    // No profile bytes: the reader that "does not understand the ICC profile
    // data" is exactly the case Table 66's /Alternate rule speaks to.
    objs.push(format!("<< /N {n} /Length 0 >>\nstream\n\nendstream").into_bytes());

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn render(pdf: Vec<u8>) -> image::RgbaImage {
    let doc = PdfDocument::from_bytes(pdf).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("decode png")
        .to_rgba8()
}

fn assert_squares(img: &image::RgbaImage, n: &str) {
    // PDF y is bottom-up; the lower-left square's centre (30, 30) is image
    // row 70, the upper-right square's centre (70, 70) is image row 30.
    let initial = img.get_pixel(30, 70).0;
    let red = img.get_pixel(70, 30).0;
    assert!(
        initial[0] < 16 && initial[1] < 16 && initial[2] < 16,
        "/N {n}: the initial colour of an ICCBased space has every component at 0.0, \
         which is black (got {initial:?})"
    );
    assert!(
        red[0] > 240 && red[1] < 16 && red[2] < 16,
        "/N {n}: the DeviceRGB square after the ICCBased fill must still paint red \
         (got {red:?})"
    );
}

#[test]
fn test_an_n_of_i64_max_does_not_size_the_initial_colour() {
    let n = "9223372036854775807";
    assert_squares(&render(page_with_iccbased_n(n)), n);
}

#[test]
fn test_an_n_of_two_is_outside_table_66_and_still_renders() {
    // Not a resource problem, but the same rule: Table 66 admits 1, 3 and 4
    // and nothing else, so 2 takes the same path as any other bad value.
    let n = "2";
    assert_squares(&render(page_with_iccbased_n(n)), n);
}

#[test]
fn test_a_legal_n_of_three_paints_the_same_squares() {
    // Control: the fixture's expectations hold for a well-formed space too,
    // so the tests above cannot be passing on some accident of the bad value.
    let n = "3";
    assert_squares(&render(page_with_iccbased_n(n)), n);
}
