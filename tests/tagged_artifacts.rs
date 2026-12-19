//! Content marked as an artifact is not part of the logical structure; asking
//! for the text without artifacts leaves out generic and typed ones alike.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn page() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /Artifact BMC 1 0 0 1 72 760 Tm (Running header) Tj EMC\n\
            /Artifact <</Type /Layout>> BDC 1 0 0 1 72 40 Tm (Layout rule) Tj EMC\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Body paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn generic_artifact_is_left_out_with_the_typed_ones() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions {
        include_artifacts: false,
        ..ConversionOptions::default()
    };
    let text = doc.to_plain_text(0, &opts).unwrap();
    let md = doc.to_markdown(0, &opts).unwrap();
    for (what, out) in [("text", &text), ("markdown", &md)] {
        assert!(out.contains("Body paragraph."), "{what}: {out:?}");
        assert!(!out.contains("Running header"), "{what} kept the generic artifact: {out:?}");
        assert!(!out.contains("Layout rule"), "{what} kept the typed artifact: {out:?}");
    }
}

#[test]
fn artifacts_stay_when_asked_for() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.to_plain_text(0, &ConversionOptions::default()).unwrap();
    assert!(text.contains("Running header") && text.contains("Layout rule"), "{text:?}");
}
