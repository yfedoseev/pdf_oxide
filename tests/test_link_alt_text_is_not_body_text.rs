//! A link's alternate description is not page text on any surface.
//!
//! `append_non_widget_annotation_text` runs only on a page that draws no text
//! of its own — all three of its callers gate on that — so a link's
//! `/Contents` was never emitted *beside* prose, as the issue first put it.
//! It was emitted *instead* of prose: a page whose only text-bearing object
//! was a `/Link` (the isartor `6-6-1-t01-fail-*` action fixtures, each a
//! link over an empty page) extracted its description — `Launch action`,
//! `Sound action`, `Movie action` — where six reference engines extract
//! nothing. The `"link"` arm included the string, and the `_` arm after it
//! included every unlisted subtype's, which made the allowlist above them a
//! list of exceptions to a permissive default.
//!
//! Table 164 (`docs/spec/pdf.md:26078`) gives `/Contents` two readings —
//! text the annotation displays, or, for an annotation that displays none,
//! *an alternate description of the annotation's contents* — and Table 173
//! (`pdf.md:26672`) gives a link `/A`, `/Dest`, `/H`, `/PA`, `/QuadPoints`
//! and `/BS`, nothing it displays. So a link's `/Contents` is the second
//! reading: a description *of the annotation*, and Table 164 says it is
//! useful "in support of accessibility", the channel §14.9.3 describes. That
//! channel is `Annotation::contents`, where it stays reachable; the body
//! text surfaces, which say what the page shows, no longer carry it — nor
//! any unlisted subtype's. A free text annotation displays its `/Contents`
//! on the page (§12.5.6.6); its arm, and the stamp arm beside it, are
//! untouched.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const BODY: &str = "Body text the page actually draws.";
const ALT: &str = "ZZALTDESCRIPTIONZZ";

/// One page carrying a single `/Link` annotation whose `/Contents` is `ALT`,
/// drawing either `BODY` or a rectangle that contains no text at all.
fn link_page(draws_text: bool) -> Vec<u8> {
    let content = if draws_text {
        format!("BT /F1 12 Tf 1 0 0 1 72 700 Tm ({BODY}) Tj ET\n").into_bytes()
    } else {
        b"0 0 1 rg 10 10 100 100 re f\n".to_vec()
    };
    assemble(
        vec![format!(
            "<< /Type /Annot /Subtype /Link /Rect [72 600 400 640] \
             /Contents ({ALT}) /A << /S /URI /URI (https://example.invalid/) >> >>"
        )
        .into_bytes()],
        content,
        None,
    )
}

/// Page, font, content stream and annotations, in one object table.
///
/// `extra` is appended after the annotations, so an annotation may reference
/// object 7 and up.
fn assemble(annots: Vec<Vec<u8>>, content: Vec<u8>, extra: Option<Vec<u8>>) -> Vec<u8> {
    let first_annot = 6;
    let refs: Vec<String> = (0..annots.len())
        .map(|i| format!("{} 0 R", first_annot + i))
        .collect();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [{}] >>",
            refs.join(" ")
        )
        .into_bytes(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    objects.extend(annots);
    if let Some(extra) = extra {
        objects.push(extra);
    }

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

fn text_of(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    doc.extract_text(0).expect("extract")
}

/// With body text on the page the description was never emitted; it stays so.
#[test]
fn test_the_description_is_absent_from_a_page_that_draws_text() {
    let out = text_of(link_page(true));
    assert!(out.contains("Body text"), "the page's own content must survive:\n{out:?}");
    assert!(!out.contains(ALT), "a link's alternate description is not page text:\n{out:?}");
}

/// A page whose only text-bearing object is a link yields nothing, as every
/// engine on the panel does; the description is the annotation API's.
#[test]
fn test_a_page_that_draws_no_text_yields_no_link_description() {
    let out = text_of(link_page(false));
    assert_eq!(
        out.trim(),
        "",
        "a link's /Contents is an alternate description of the link, not text \
         the page shows (Table 164, Table 173); it is not page text even where \
         the page has none"
    );
}

/// An annotation subtype the extractor does not list — a `/Screen` here —
/// is not an invitation to emit its `/Contents`: the default is to skip.
#[test]
fn test_an_unlisted_subtype_does_not_contribute_its_description() {
    let pdf = assemble(
        vec![format!(
            "<< /Type /Annot /Subtype /Screen /Rect [72 600 400 640] /Contents ({ALT}) >>"
        )
        .into_bytes()],
        b"0 0 1 rg 10 10 100 100 re f\n".to_vec(),
        None,
    );
    let out = text_of(pdf);
    assert_eq!(
        out.trim(),
        "",
        "an unlisted annotation subtype's /Contents is a description, not page \
         text"
    );
}

/// Every surface agrees. Markdown and HTML have their own assembly paths, and
/// this release found four separate defects that were two surfaces disagreeing.
#[test]
fn test_the_surfaces_agree_about_the_description() {
    let opts = ConversionOptions::default();
    let doc = PdfDocument::from_bytes(link_page(true)).expect("parses");
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(
            !out.contains(ALT),
            "{surface} emitted a link's alternate description beside body text \
            :\n{out}"
        );
    }
}

/// The description stays reachable on the API that says what it is —
/// `Annotation::contents`, the channel Table 164 describes.
#[test]
fn test_the_description_is_reachable_through_the_annotation_api() {
    let doc = PdfDocument::from_bytes(link_page(true)).expect("parses");
    let annots = doc.get_annotations(0).expect("annotations");
    assert!(
        annots.iter().any(|a| a.contents.as_deref() == Some(ALT)),
        "the alternate description must be reachable as one. Got: {:?}",
        annots
            .iter()
            .map(|a| (&a.subtype, &a.contents))
            .collect::<Vec<_>>()
    );
}

/// **A record of what is still broken, not an assertion that it is right.**
///
/// A link that paints text in its `/AP/N` does not yield it, and neither does a
/// square. Measured on one fixture with one appearance stream, changing only
/// the `/Subtype`:
///
/// ```text
/// Stamp  -> "QQPAINTEDQQ"
/// Link   -> nothing
/// Square -> nothing
/// ```
///
/// The appearance stream is fine — the same bytes extract under `Stamp`. What
/// stops the `/AP/N` fallback reaching these subtypes is not `/Contents`
/// handling and is not an earlier report; it is a question about whether what a link or
/// shape annotation *draws* is page content, which needs §12.5.6.x read per
/// subtype.
///
/// **When that is fixed this test will fail. That is the signal to delete it,
/// not to revert anything.**
#[test]
fn test_an_appearance_stream_on_a_link_or_square_is_still_not_extracted() {
    const PAINTED: &str = "QQPAINTEDBYTHEAPPEARANCEQQ";
    let ap = format!("BT /F1 12 Tf 1 0 0 1 2 4 Tm ({PAINTED}) Tj ET\n").into_bytes();
    let build = |subtype: &str| -> Vec<u8> {
        assemble(
            vec![format!(
                "<< /Type /Annot /Subtype /{subtype} /Rect [72 600 400 640] \
                 /AP << /N 7 0 R >> >>"
            )
            .into_bytes()],
            format!("BT /F1 12 Tf 1 0 0 1 72 700 Tm ({BODY}) Tj ET\n").into_bytes(),
            Some(
                [
                    format!(
                        "<< /Type /XObject /Subtype /Form /BBox [0 0 328 40] \
                         /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n",
                        ap.len()
                    )
                    .into_bytes(),
                    ap.clone(),
                    b"\nendstream".to_vec(),
                ]
                .concat(),
            ),
        )
    };

    // The control that makes this a finding rather than a broken fixture.
    assert!(
        text_of(build("Stamp")).contains(PAINTED),
        "the fixture's appearance stream must be extractable under some \
         subtype, or this test records nothing"
    );
    for subtype in ["Link", "Square"] {
        assert!(
            !text_of(build(subtype)).contains(PAINTED),
            "a /{subtype} annotation's /AP/N text is now extracted — delete \
             this test, it exists only to record that it was not"
        );
    }
}
