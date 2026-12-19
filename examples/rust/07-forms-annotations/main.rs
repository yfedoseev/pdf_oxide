// List the form fields of a PDF and the annotations of each page.
// Run: cargo run --example tutorial_forms_annotations -- tests/fixtures/forms_annotations.pdf

use pdf_oxide::extractors::forms::{FieldValue, FormExtractor};
use pdf_oxide::PdfDocument;
use std::env;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args()
        .nth(1)
        .expect("Usage: tutorial_forms_annotations <file.pdf>");
    let doc = PdfDocument::open(&path)?;
    println!("Opened: {}", path);

    // Form fields belong to the document, not to a page.
    let fields = FormExtractor::extract_fields(&doc)?;
    println!("\n--- Form Fields ({}) ---", fields.len());
    for f in &fields {
        let value = match &f.value {
            FieldValue::Text(s) | FieldValue::Name(s) => s.clone(),
            FieldValue::Boolean(b) => b.to_string(),
            FieldValue::Array(v) => v.join(", "),
            FieldValue::None => String::new(),
        };
        println!("  Name: {:<20} Value: \"{}\"", f.full_name, value);
    }

    let pages = doc.page_count()?;
    for page in 0..pages {
        let annotations = doc.get_annotations(page)?;
        if !annotations.is_empty() {
            println!("\n--- Annotations (page {}) ---", page + 1);
            for a in &annotations {
                println!(
                    "  Type: {:<14}  Contents: \"{}\"",
                    format!("{:?}", a.annotation_type),
                    a.contents.as_deref().unwrap_or("")
                );
            }
        }
    }
    println!("Done.");
    Ok(())
}
