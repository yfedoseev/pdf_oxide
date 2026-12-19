//! A tagged illustration's extent (ISO 32000-1:2008 §14.8.5.4.3 Table 344,
//! §14.8.5.4.6): `BBox` is its rectangle on the page, and with
//! `Placement Block` a numeric `Height` is the sole source of its extent in the
//! block direction (`Auto`, the default, takes it from the content).

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{assemble, build, stream_body, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// Body text, then a Figure whose declared box spans y 500..572 holding a
/// 10 pt square path at its top, then a paragraph drawn just below the box.
fn figure(figure_attrs: &str) -> Vec<u8> {
    let content =
        "BT /F1 12 Tf /P <</MCID 0>> BDC 1 0 0 1 100 620 Tm (Text before the figure.) Tj EMC ET\n\
        /Figure <</MCID 1>> BDC 100 560 10 10 re f EMC\n\
        BT /F1 12 Tf /P <</MCID 2>> BDC 1 0 0 1 100 488 Tm (Text after the figure.) Tj EMC ET\n";
    build(&Doc {
        content,
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                format!(
                    "<< /Type /StructElem /S /Figure /P 8 0 R /Pg 3 0 R /K 1 /Alt (A square) \
                     /A << /O /Layout {figure_attrs} >> >>"
                ),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_paragraph_below_a_declared_figure_box_stays_after_the_figure() {
    let doc =
        PdfDocument::from_bytes(figure("/Placement /Block /Height 72 /BBox [100 500 220 572]"))
            .unwrap();
    for (kind, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts()).unwrap()),
        ("html", doc.to_html(0, &opts()).unwrap()),
    ] {
        let before = out.find("Text before the figure.").unwrap_or(usize::MAX);
        let after = out.find("Text after the figure.").unwrap_or(0);
        assert!(before < after, "{kind}: {out:?}");
    }
}

/// A tagged Figure holding a 40 x 40 image drawn 40 pt square, declaring a 120
/// by 72 box: the HTML image takes the declared size; an inline one declaring
/// only `Width 40` takes that width.
fn image_figure(figure_attrs: &str) -> Vec<u8> {
    let content =
        "BT /F1 12 Tf /P <</MCID 0>> BDC 1 0 0 1 100 620 Tm (Text before the figure.) Tj EMC ET\n\
        /Figure <</MCID 1>> BDC q 40 0 0 40 100 532 cm /Im1 Do Q EMC\n";
    let image = format!(
        "<< /Type /XObject /Subtype /Image /Width 40 /Height 40 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length 1600 >>\nstream\n{}\nendstream",
        "\u{7f}".repeat(1600)
    );
    assemble(&[
        (
            1,
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
                .into(),
        ),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 12 0 R >> >> \
             /Contents 4 0 R /StructParents 0 >>"
                .into(),
        ),
        (4, stream_body(content)),
        (
            5,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .into(),
        ),
        (7, "<< /Type /StructTreeRoot /K [8 0 R] >>".into()),
        (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
        (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
        (
            10,
            format!(
                "<< /Type /StructElem /S /Figure /P 8 0 R /Pg 3 0 R /K 1 /Alt (A square) \
                 /A << /O /Layout {figure_attrs} >> >>"
            ),
        ),
        (12, image),
    ])
}

fn embedded() -> ConversionOptions {
    ConversionOptions {
        include_images: true,
        embed_images: true,
        ..ConversionOptions::default()
    }
}

#[test]
fn test_a_figures_declared_box_is_its_html_image_size() {
    let html = PdfDocument::from_bytes(image_figure("/Placement /Block /BBox [100 500 220 572]"))
        .unwrap()
        .to_html(0, &embedded())
        .unwrap();
    assert!(html.contains("width: 120pt; aspect-ratio: 120 / 72; height: auto"), "{html}");
}

#[test]
fn test_an_inline_figures_declared_width_is_its_html_image_width() {
    let html = PdfDocument::from_bytes(image_figure("/Placement /Inline /Width 40"))
        .unwrap()
        .to_html(0, &embedded())
        .unwrap();
    assert!(html.contains("width: 40pt") && !html.contains("height: 72pt"), "{html}");
}

#[test]
fn test_an_auto_extent_keeps_the_drawn_size() {
    let html = PdfDocument::from_bytes(image_figure("/Placement /Block /Height /Auto"))
        .unwrap()
        .to_html(0, &embedded())
        .unwrap();
    assert!(html.contains("<img") && !html.contains("height: "), "{html}");
}
