//! Print page counts for the round-trip output PDFs.
//!
//! Usage: `time_one <name>:<round-trip output dir>:<source page count>...`,
//! where each directory holds `via_docx_back_to.pdf`, `via_pptx_back_to.pdf`
//! and `via_xlsx_back_to.pdf` for the named source document.
use pdf_oxide::api::Pdf;

fn main() {
    let cases: Vec<(String, String, usize)> = std::env::args()
        .skip(1)
        .map(|arg| {
            let mut parts = arg.rsplitn(3, ':');
            let src = parts.next().and_then(|s| s.parse().ok());
            let dir = parts.next();
            let name = parts.next();
            match (name, dir, src) {
                (Some(n), Some(d), Some(s)) => (n.to_string(), d.to_string(), s),
                _ => {
                    eprintln!("usage: time_one <name>:<dir>:<source pages>...");
                    std::process::exit(2);
                },
            }
        })
        .collect();
    for (name, dir, src) in cases {
        let docx = format!("{dir}/via_docx_back_to.pdf");
        let pptx = format!("{dir}/via_pptx_back_to.pdf");
        let xlsx = format!("{dir}/via_xlsx_back_to.pdf");
        let p = |path: &str| -> usize {
            match Pdf::open(path) {
                Ok(mut p) => p.page_count().unwrap_or(0),
                Err(_) => 0,
            }
        };
        let dp = p(&docx);
        let pp = p(&pptx);
        let xp = p(&xlsx);
        println!(
            "{name}: src={src}  docx={dp} ({:.2}×)  pptx={pp} ({:.2}×)  xlsx={xp} ({:.2}×)",
            dp as f32 / src as f32,
            pp as f32 / src as f32,
            xp as f32 / src as f32,
        );
    }
}
