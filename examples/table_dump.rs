//! Dump a page's detected table regions: bbox, row/column shape, and the
//! first cell of each row.
//!
//! Usage: table_dump <pdf> <page>
//!
//! Written to answer "which detector claimed this region?" from the output
//! rather than from the code, after two diagnoses made by reading commit
//! messages turned out to be wrong.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: table_dump <pdf> <page>");
        std::process::exit(2);
    }
    let page: usize = args[2].parse().expect("page index");
    let doc = pdf_oxide::PdfDocument::open(&args[1]).expect("open");
    let _ = doc.authenticate(b"");
    let tables = doc.extract_tables(page).expect("tables");
    println!("page {page}: {} table(s)", tables.len());
    for (t, table) in tables.iter().enumerate() {
        let bb = table.bbox;
        println!(
            "  table {t}: rows={} bbox={:?}",
            table.rows.len(),
            bb.map(|b| (b.x, b.y, b.width, b.height))
        );
        for (r, row) in table.rows.iter().enumerate() {
            let cells: Vec<String> = row
                .cells
                .iter()
                .map(|c| {
                    let t = c.text.replace('\n', " ");
                    t.chars().take(28).collect::<String>()
                })
                .collect();
            println!("    r{r:>2}: {cells:?}");
            if r >= 8 {
                println!("    … {} more rows", table.rows.len() - r - 1);
                break;
            }
        }
    }
}
