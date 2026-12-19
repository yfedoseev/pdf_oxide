//! The running-head and running-foot bands are measured from the page's own
//! box, wherever its origin lies.
//!
//! Page: US-Letter-sized pages whose `/MediaBox` is `[0 200 612 992]` — the
//! same 612 × 792 page with its lower-left corner at y = 200. Each page has a
//! running head near its top edge (y = 975), a running foot near its bottom
//! edge (y = 215), body text, and a body line 142 pt below the top edge
//! (y = 850). The same layout on a `[0 0 612 792]` page (everything 200 pt
//! lower) is the control.
//!
//! Expected: both frames give the same result. The foot and the head are
//! found and removed (or, for a lone folio, marked as pagination); the body
//! line at y = 850 is kept. ISO 32000-1:2008 §7.7.3.3 (Table 30) and §14.11.2:
//! `/MediaBox` is a rectangle `[llx lly urx ury]` in default user space, so
//! the page's height is `ury − lly` and its bottom edge is `lly`, not 0.
//! Reading `ury` as the height puts the foot band below the page and widens
//! the head band into the body.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A PDF of `pages` pages, each with `media_box` and content from `content`.
fn pdf(media_box: &str, pages: usize, content: impl Fn(usize) -> String) -> Vec<u8> {
    let mut objects: Vec<String> = Vec::new();
    // 1 catalog, 2 pages, 3 font, then (page, content) pairs.
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
    let kids: Vec<String> = (0..pages).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")));
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
    for i in 0..pages {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox {media_box} \
             /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
            5 + 2 * i
        ));
        let c = content(i);
        objects.push(format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn line(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x:.1} {y:.1} Tm ({text}) Tj ET\n")
}

/// The two frames: (media box, the y the page's bottom edge stands at).
const FRAMES: [(&str, f32); 2] = [("[0 200 612 992]", 200.0), ("[0 0 612 792]", 0.0)];

/// Three pages: a running head, a running foot carrying the page number, a
/// body line repeated on every page 142 pt below the top edge, and a body
/// paragraph of the page's own.
fn three_pages(media_box: &str, bottom: f32) -> Vec<u8> {
    pdf(media_box, 3, |p| {
        let mut c = String::new();
        c.push_str(&line(72.0, bottom + 775.0, "Northern field survey report"));
        c.push_str(&line(72.0, bottom + 650.0, "Measured values follow in the table"));
        c.push_str(&line(
            72.0,
            bottom + 500.0,
            &format!("Body paragraph number {} with words of its own", p + 1),
        ));
        c.push_str(&line(72.0, bottom + 15.0, &format!("Field notes page {}", p + 1)));
        c
    })
}

#[test]
fn test_head_and_foot_are_stripped_and_body_kept_on_an_offset_page_box() {
    let options = ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    for (media_box, bottom) in FRAMES {
        let doc = PdfDocument::from_bytes(three_pages(media_box, bottom)).expect("opens");
        for page in 0..3 {
            let md = doc.to_markdown(page, &options).expect("markdown");
            assert!(
                md.contains(&format!("Body paragraph number {}", page + 1)),
                "{media_box} page {page}: body paragraph missing:\n{md}"
            );
            assert!(
                md.contains("Measured values follow in the table"),
                "{media_box} page {page}: a body line 142 pt below the top edge was \
                 stripped as a running head:\n{md}"
            );
            assert!(
                !md.contains("Northern field survey report"),
                "{media_box} page {page}: running head not stripped:\n{md}"
            );
            assert!(
                !md.contains("Field notes page"),
                "{media_box} page {page}: running foot not stripped:\n{md}"
            );
        }
    }
}

/// One page: a lone folio 15 pt above the bottom edge, a lone number 117 pt
/// below the top edge (body content), and two body lines.
fn folio_page(media_box: &str, bottom: f32) -> Vec<u8> {
    pdf(media_box, 1, |_| {
        let mut c = String::new();
        c.push_str(&line(300.0, bottom + 675.0, "4"));
        c.push_str(&line(72.0, bottom + 600.0, "A body line set in the middle of the page"));
        c.push_str(&line(72.0, bottom + 400.0, "A second body line further down the page"));
        c.push_str(&line(300.0, bottom + 15.0, "7"));
        c
    })
}

#[test]
fn test_a_lone_folio_at_the_foot_of_an_offset_page_box_is_pagination() {
    for (media_box, bottom) in FRAMES {
        let doc = PdfDocument::from_bytes(folio_page(media_box, bottom)).expect("opens");
        let spans = doc.extract_spans(0).expect("spans");
        let find = |t: &str| {
            spans
                .iter()
                .find(|s| s.text.trim() == t)
                .unwrap_or_else(|| panic!("{media_box}: span {t:?} missing"))
        };
        assert!(
            find("7").artifact_type.is_some(),
            "{media_box}: the folio 15 pt above the bottom edge is not marked as pagination"
        );
        assert!(
            find("4").artifact_type.is_none(),
            "{media_box}: a number 117 pt below the top edge is body text, not pagination"
        );
    }
}
