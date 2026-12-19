//! Print one document's `.text` surface, for the order instrument.
fn main() {
    let p = std::env::args().nth(1).expect("pdf");
    let doc = pdf_oxide::PdfDocument::open(&p).expect("open");
    let _ = doc.authenticate(b"");
    let n = doc.page_count().unwrap_or(0);
    for i in 0..n {
        if let Ok(t) = doc.extract_text(i) {
            println!("{t}");
        }
    }
}
