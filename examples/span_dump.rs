//! Dump a page's span geometry, including the rotated-frame quantities.
//!
//! Usage: span_dump <pdf> <page> [substring-filter]
//!
//! Prints, per span: raw bbox, `page_bbox`, rotation, and the text. Written
//! because two attempts to diagnose a rotated-run defect from commit messages
//! and doc comments produced confident wrong mechanisms; the geometry is the
//! only thing that settles which frame carries a run's advance.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: span_dump <pdf> <page> [filter]");
        std::process::exit(2);
    }
    let page: usize = args[2].parse().expect("page index");
    let filter = args.get(3).cloned().unwrap_or_default();
    let doc = pdf_oxide::PdfDocument::open(&args[1]).expect("open");
    let _ = doc.authenticate(b"");
    let spans = doc.extract_spans(page).expect("spans");
    println!(
        "{:>4} {:>8} {:>8} {:>7} {:>7} | {:>8} {:>8} {:>7} {:>7} | {:>5} {:>4} {:>3} | text",
        "i", "bx", "by", "bw", "bh", "px", "py", "pw", "ph", "rot", "fs", "mir"
    );
    for (i, s) in spans.iter().enumerate() {
        if !filter.is_empty() && !s.text.contains(&filter) {
            continue;
        }
        let b = s.bbox;
        let p = s.page_bbox();
        println!(
            "{i:>4} {:>8.2} {:>8.2} {:>7.2} {:>7.2} | {:>8.2} {:>8.2} {:>7.2} {:>7.2} | {:>5.1} {:>4.1} {:>3} | {:?}",
            b.x, b.y, b.width, b.height,
            p.x, p.y, p.width, p.height,
            s.rotation_degrees, s.font_size, s.mirrored, s.text
        );
    }
}
