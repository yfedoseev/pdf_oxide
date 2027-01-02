//! A sampled function whose `/Size` array declares many inputs, each of one
//! sample, is evaluated in time bounded by its data — not in 2^n steps.
//!
//! ISO 32000-1:2008 §7.10.2 Table 39 (`docs/spec/pdf.md:6900`) defines
//! `/Size` as "An array of _m_ positive integers that shall specify the number
//! of samples in each input dimension of the sample table." The evaluator
//! interpolates among the 2^m grid points surrounding the input, and computed
//! that count as `1usize << n_in` with `n_in` taken from the `/Domain` length.
//! A `/Size` of thirty-two 1s, as many as a colour may have components
//! (Annex C, Table C.1), passes the sample-count check (the table holds one
//! sample) and drives 2^32 iterations of the interpolation loop. Of more
//! components no colour is asked of the function.
//!
//! An input dimension with a single sample has nothing to interpolate: its
//! floor index is 0, its fraction 0, and the "upper" corner is clamped back to
//! sample 0 with weight 0. So the number of corners that carry weight is
//! 2^(dimensions with at least two samples), and since every such dimension
//! doubles the sample count, that is at most the number of samples in the
//! stream. The bound is the data, not the declaration.
//!
//! The fixture reaches the evaluator through the only multi-input caller: a
//! luminosity soft mask whose `/BC` names its tints against a 32-colorant
//! `/DeviceN` group (§11.6.5.2 Table 144). The tint transform's single sample
//! is 0xFF, so the backdrop is white, the mask is 1 everywhere, and the masked
//! black band must paint in full.

#![cfg(feature = "rendering")]

use std::sync::mpsc;
use std::time::Duration;

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 200x200 page: one black 200x40 band at y 80..120 painted under a
/// luminosity soft mask whose group paints nothing and whose `/BC` carries
/// `inputs` tints for a `/DeviceN` group of that many colorants. The tint
/// transform is a Type 0 function of `inputs` inputs, each `/Size` 1, whose
/// only sample is `sample`.
fn masked_band_with_devicen_backdrop(inputs: usize, sample: u8) -> Vec<u8> {
    let content: &[u8] = b"/GS1 gs 0 0 0 rg 0 80 200 40 re f";
    let mask_form: &[u8] = b"q Q";

    let names: String = (0..inputs).map(|i| format!("/Ink{i} ")).collect();
    let domain: String = "0 1 ".repeat(inputs);
    let sizes: String = "1 ".repeat(inputs);
    let backdrop: String = "0.5 ".repeat(inputs);

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << /ExtGState << /GS1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(
        format!(
            "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R \
             /BC [{backdrop}] >> >>"
        )
        .into_bytes(),
    );
    let mut o6 = format!(
        "<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 200] \
         /Resources << >> /Group << /Type /Group /S /Transparency \
         /CS [/DeviceN [{names}] /DeviceGray 7 0 R] >> /Length {} >>\nstream\n",
        mask_form.len()
    )
    .into_bytes();
    o6.extend_from_slice(mask_form);
    o6.extend_from_slice(b"\nendstream");
    objs.push(o6);
    let mut o7 = format!(
        "<< /FunctionType 0 /Domain [{domain}] /Range [0 1] /Size [{sizes}] \
         /BitsPerSample 8 /Length 1 >>\nstream\n"
    )
    .into_bytes();
    o7.push(sample);
    o7.extend_from_slice(b"\nendstream");
    objs.push(o7);

    assemble(&objs)
}

fn assemble(objs: &[Vec<u8>]) -> Vec<u8> {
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

/// Render on a worker thread so a runaway evaluator fails the test with a
/// message instead of hanging the suite. The budget is generous because the
/// page is trivial: a correct evaluator finishes in well under a second.
fn render_within(pdf: Vec<u8>, budget: Duration) -> image::RgbaImage {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(pdf).expect("open synthetic pdf");
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        let png = render_page(&doc, 0, &opts).expect("render").data;
        let _ = tx.send(png);
    });
    let png = rx
        .recv_timeout(budget)
        .expect("the render did not finish: the sampled-function evaluator is looping in 2^n");
    image::load_from_memory(&png)
        .expect("decode png")
        .to_rgba8()
}

fn assert_band_painted(img: &image::RgbaImage) {
    // The band spans PDF y 80..120, which is rows 80..120 from the top of a
    // 200-row image; its centre row is 100. Row 40 is above it.
    let inside = img.get_pixel(100, 100).0;
    let outside = img.get_pixel(100, 40).0;
    assert!(
        inside[0] < 16 && inside[1] < 16 && inside[2] < 16,
        "the tint transform's one sample is 0xFF, so /BC is white and the mask is 1: \
         the black band must paint in full (got {inside:?} at its centre)"
    );
    assert!(
        outside[0] > 240 && outside[1] > 240 && outside[2] > 240,
        "nothing is painted above the band, which must stay white (got {outside:?})"
    );
}

#[test]
fn test_as_many_single_sample_inputs_as_colorants_evaluate_promptly() {
    let img = render_within(masked_band_with_devicen_backdrop(32, 0xFF), Duration::from_secs(120));
    assert_band_painted(&img);
}

#[test]
fn test_a_backdrop_of_more_colorants_than_allowed_is_grey() {
    // Seventy is past the bit width of `usize` on every supported target, so
    // a corner count computed as `1 << n_in` cannot even be formed.
    for sample in [0x00, 0xFF] {
        let pdf = masked_band_with_devicen_backdrop(70, sample);
        let img = render_within(pdf, Duration::from_secs(120));
        assert_eq!(img.get_pixel(100, 100).0, [127, 127, 127, 255], "half of the band");
        assert_eq!(img.get_pixel(100, 40).0, [255; 4], "nothing above it");
    }
}

#[test]
fn test_the_sample_value_is_what_reaches_the_backdrop() {
    // Control for the fixture: with the one sample at 0x00 the backdrop is
    // black, the mask is 0, and the band must not paint. Without this, a
    // renderer that ignored /BC and painted the band regardless would pass
    // the two tests above.
    let img = render_within(masked_band_with_devicen_backdrop(32, 0x00), Duration::from_secs(120));
    let inside = img.get_pixel(100, 100).0;
    assert!(
        inside[0] > 240 && inside[1] > 240 && inside[2] > 240,
        "a black /BC backdrop masks the band out entirely (got {inside:?})"
    );
}
