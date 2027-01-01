//! Forms of any length, for tests of how work grows with a document.

use super::raw_pdf::{raw_pdf, stream_body, HELVETICA};

/// A document of `pages` pages, each with a line of text and one text field,
/// `field0` onwards. All use the font `/F1`, which the form's default
/// resources name.
pub fn form_of_pages(pages: usize) -> Vec<u8> {
    const FIRST: usize = 4;
    let page = |n: usize| FIRST + 3 * n;
    let refs = |offset: usize| -> String {
        (0..pages)
            .map(|n| format!("{} 0 R ", page(n) + offset))
            .collect()
    };
    let mut bodies = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/F1 10 Tf 0 g) \
             /DR << /Font << /F1 3 0 R >> >> >> >>",
            refs(2)
        )
        .into_bytes(),
        format!("<< /Type /Pages /Count {pages} /Kids [{}] >>", refs(0)).into_bytes(),
        HELVETICA.as_bytes().to_vec(),
    ];
    for n in 0..pages {
        let (content, field) = (page(n) + 1, page(n) + 2);
        bodies.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R \
                 /Resources << /Font << /F1 3 0 R >> >> /Annots [{field} 0 R] >>"
            )
            .into_bytes(),
        );
        let text = format!("BT /F1 12 Tf 72 700 Td (Page {n}) Tj ET");
        bodies.push(stream_body("", text.as_bytes()));
        bodies.push(
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (field{n}) /F 4 \
                 /Rect [72 600 300 620] /P {} 0 R >>",
                page(n)
            )
            .into_bytes(),
        );
    }
    raw_pdf(&bodies, 0)
}
