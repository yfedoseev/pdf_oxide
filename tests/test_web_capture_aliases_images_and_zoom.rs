//! Web Capture keeps URL aliases, image-set members, and page zoom.
//!
//! ISO 32000-1 §14.10: a source's `/AU` is an ASCII URL or a URL alias
//! dictionary whose `/U` is the destination URL and whose `/C` lists the
//! chains of URLs that led there (Tables 355, 356); an image set's `/O` is
//! its image XObjects (Table 354); a captured page's `/ID` names its
//! content set and its `/PZ` is the zoom that undoes the capture's
//! downscaling (§14.10.6). An alias dictionary gave no URL, an image set's
//! `/O` was dropped, and page `/ID` and `/PZ` were not read.

mod common;

use pdf_oxide::object::ObjectRef;
use pdf_oxide::web_capture::ContentSetKind;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 9];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /SpiderInfo << /V 1.0 >> \
         /Names << /URLS << /Names [(http://example.com/a) 5 0 R] >> \
         /IDS << /Names [<0A0B> 7 0 R] >> >> >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 8 0 R] /Count 2 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /ID <0102> /PZ 2 >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /SpiderContentSet /S /SPS /ID <0102> /O [3 0 R] \
         /SI << /AU << /U (http://example.com/a) \
         /C [[(http://example.com/redirect) (http://example.com/a)]] >> >> >>",
    );
    common::stream(&mut buf, &mut off, 6, b"\xff");
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /SpiderContentSet /S /SIS /ID <0A0B> /O [6 0 R] \
         /SI [<< /AU (http://example.com/i.png) >>] >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_url_alias_dictionary_gives_its_destination() {
    let capture = PdfDocument::from_bytes(pdf())
        .unwrap()
        .web_capture()
        .unwrap()
        .expect("web capture");
    let set = capture
        .content_sets
        .iter()
        .find(|s| s.kind == ContentSetKind::Pages)
        .expect("page set");
    assert_eq!(set.urls, vec!["http://example.com/a".to_string()]);
    assert_eq!(
        set.url_chains,
        vec![vec![
            "http://example.com/redirect".to_string(),
            "http://example.com/a".to_string()
        ]]
    );
    assert_eq!(set.pages, vec![0]);
}

#[test]
fn test_image_set_lists_its_images() {
    let capture = PdfDocument::from_bytes(pdf())
        .unwrap()
        .web_capture()
        .unwrap()
        .expect("web capture");
    let set = capture
        .content_sets
        .iter()
        .find(|s| s.kind == ContentSetKind::Images)
        .expect("image set");
    assert_eq!(set.images, vec![ObjectRef { id: 6, gen: 0 }]);
    assert_eq!(set.urls, vec!["http://example.com/i.png".to_string()]);
    assert!(set.pages.is_empty());
}

#[test]
fn test_captured_pages_report_id_and_zoom() {
    let capture = PdfDocument::from_bytes(pdf())
        .unwrap()
        .web_capture()
        .unwrap()
        .expect("web capture");
    assert_eq!(capture.pages.len(), 1, "only the page with /ID or /PZ");
    let page = &capture.pages[0];
    assert_eq!(page.index, 0);
    assert_eq!(page.id.as_deref(), Some(&[0x01u8, 0x02][..]));
    assert_eq!(page.preferred_zoom, Some(2.0));
}

/// Indirect chains shared by many entries are copied only up to a bound.
#[test]
fn test_shared_url_chains_are_bounded() {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /SpiderInfo << /V 1.0 >> \
         /Names << /URLS << /Names [(http://example.com/a) 5 0 R] >> >> >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    let chains = "6 0 R ".repeat(2000);
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /SpiderContentSet /S /SPS /ID <01> \
             /SI << /AU << /U (http://example.com/a) /C [{chains}] >> >> >>"
        ),
    );
    let url = format!("({})", "u".repeat(4000));
    common::obj(&mut buf, &mut off, 6, &format!("[{}]", vec![url; 4].join(" ")));
    common::write_xref(&mut buf, &off);

    let capture = PdfDocument::from_bytes(buf)
        .unwrap()
        .web_capture()
        .unwrap()
        .expect("web capture");
    let copied: usize = capture.content_sets[0]
        .url_chains
        .iter()
        .flatten()
        .map(String::len)
        .sum();
    assert!(copied > 0);
    assert!(copied <= 4 << 20, "{copied} bytes copied");
}
