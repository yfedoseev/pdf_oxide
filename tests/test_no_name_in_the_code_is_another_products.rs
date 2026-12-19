//! No function, type, constant or module in the library or its tests is named
//! after another PDF or document product. A name says what the item does: a
//! preset named after another tool says nothing about what it configures, and
//! ties the API to a product it does not belong to.
//!
//! Names are split into words (at `_` and at a lower-to-upper case change), so
//! `FfiTextLine` is the words `ffi`, `text`, `line` and does not match the
//! product name hidden across two of them.

use std::path::{Path, PathBuf};

/// Product names, lower case, as whole words of an identifier.
const PRODUCTS: &[&str] = &[
    "borb",
    "camelot",
    "docling",
    "fitz",
    "ghostscript",
    "grobid",
    "itext",
    "kreuzberg",
    "llamaparse",
    "mupdf",
    "nougat",
    "olmocr",
    "pdfbox",
    "pdfium",
    "pdfjs",
    "pdfminer",
    "pdfplumber",
    "pdfrw",
    "pdftotext",
    "poppler",
    "pymupdf",
    "pypdf",
    "pypdfium",
    "qpdf",
    "reportlab",
    "tabula",
    "verapdf",
    "xpdf",
];

/// Names that may keep a product's name, each with its reason.
const ALLOWED: &[(&str, &str, &str)] = &[
    (
        "src/pipeline/config.rs",
        "pdfplumber_compatible",
        "the deprecated former name of `simple_reading_order`, removal planned for 0.4.0",
    ),
    (
        "tests/test_a_written_pdf_reads_in_independent_readers.rs",
        "*",
        "runs those tools on the files the library writes",
    ),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The words of an identifier: split at `_` and where a lower-case letter or
/// digit is followed by an upper-case one, then lower-cased.
fn words(ident: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in ident.split('_').filter(|p| !p.is_empty()) {
        let mut word = String::new();
        let mut prev_lower = false;
        for c in part.chars() {
            if c.is_uppercase() && prev_lower && !word.is_empty() {
                out.push(std::mem::take(&mut word).to_lowercase());
            }
            prev_lower = c.is_lowercase() || c.is_ascii_digit();
            word.push(c);
        }
        if !word.is_empty() {
            out.push(word.to_lowercase());
        }
    }
    out
}

/// The identifiers `line` declares: the name after `fn`, `struct`, `enum`,
/// `trait`, `const`, `static`, `type` or `mod`.
fn declared(line: &str) -> Vec<String> {
    const KEYWORDS: &[&str] = &[
        "fn", "struct", "enum", "trait", "const", "static", "type", "mod",
    ];
    let tokens: Vec<&str> = line
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .collect();
    tokens
        .windows(2)
        .filter(|w| KEYWORDS.contains(&w[0]))
        .map(|w| w[1].to_string())
        .collect()
}

#[test]
fn test_no_declared_name_carries_another_products_name() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    rust_files(&root.join("tests"), &mut files);
    let mut found = Vec::new();
    for file in &files {
        let rel = file
            .strip_prefix(root)
            .expect("under the crate")
            .to_string_lossy()
            .replace('\\', "/");
        let text = std::fs::read_to_string(file).expect("read");
        for (n, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") {
                continue;
            }
            for ident in declared(code) {
                let allowed = ALLOWED
                    .iter()
                    .any(|(f, name, _)| *f == rel && (*name == "*" || *name == ident));
                if allowed {
                    continue;
                }
                if let Some(product) = words(&ident)
                    .iter()
                    .find(|w| PRODUCTS.contains(&w.as_str()))
                {
                    found.push(format!("{rel}:{}: `{ident}` names `{product}`", n + 1));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "name these by what they do, not after another product:\n{}",
        found.join("\n")
    );
}

#[test]
fn test_a_name_is_split_into_its_words() {
    assert_eq!(words("pdfplumber_compatible"), ["pdfplumber", "compatible"]);
    assert_eq!(words("FfiTextLineList"), ["ffi", "text", "line", "list"]);
    assert_eq!(words("PyPdfDocument"), ["py", "pdf", "document"]);
    assert_eq!(words("PDFJS"), ["pdfjs"]);
    assert_eq!(declared("pub fn simple_reading_order() -> Self {"), ["simple_reading_order"]);
    assert_eq!(declared("const REPO_URL: &str = \"\";"), ["REPO_URL"]);
}
