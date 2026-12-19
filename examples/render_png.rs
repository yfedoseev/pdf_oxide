//! Render one page to a PNG, for eyes rather than statistics.
//!
//! Usage: render_png <pdf> <page> <out.png> [dpi]
#[cfg(feature = "rendering")]
fn run() -> i32 {
    use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
    use pdf_oxide::PdfDocument;
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: render_png <pdf> <page> <out.png> [dpi]");
        return 2;
    }
    let page: usize = args[2].parse().expect("page");
    let dpi: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(144);
    let doc = PdfDocument::open(&args[1]).expect("open");
    let _ = doc.authenticate(b"");
    let mut opts = RenderOptions::default();
    opts.dpi = dpi;
    opts.format = ImageFormat::Png;
    let img = render_page(&doc, page, &opts).expect("render");
    img.save(&args[3]).expect("save");
    println!("{} {}x{} {} bytes", args[3], img.width, img.height, img.data.len());
    0
}

#[cfg(not(feature = "rendering"))]
fn run() -> i32 {
    eprintln!("render_png needs --features rendering");
    2
}

fn main() {
    std::process::exit(run());
}
