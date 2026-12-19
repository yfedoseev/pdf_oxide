//! Native Rust regression-sweep signature tool.
//!
//! Prints one line per PDF in a corpus directory:
//!
//! ```text
//! <relpath>\t<text_hash>\t<nchars>\t<max_word_len>\t<page_rotations>
//! ```
//!
//! Build once per version and diff the outputs to find extraction regressions:
//!
//! ```text
//! cargo build --release --bin corpus_sig --jobs 3
//! ./target/release/corpus_sig <corpus_dir> > head.txt
//! # (in a v0.3.71 worktree) ./target/release/corpus_sig <corpus_dir> > base.txt
//! diff base.txt head.txt
//! ```
//!
//! Single process, release speed — no Python, no per-doc subprocess.
//!
//! `corpus_sig --sketch <corpus_dir>` adds a sixth column: a bottom-k sketch
//! of the document's word set. It is the [`SKETCH_K`] smallest distinct
//! 48-bit word hashes, comma-separated hex, or `-` for a document with no
//! words. Two sketches estimate the word-Jaccard of the two texts, and the
//! estimate is exact when both documents have at most `SKETCH_K` distinct
//! words. A committed baseline can then be compared by word overlap without
//! holding any document's text (`scripts/public_corpus.py compare`).
//!
//! `<text_hash>` is FNV-1a 64 over the UTF-8 bytes of the extracted text: a
//! fixed algorithm, so a signature does not change with the compiler that
//! built the tool. (It was `DefaultHasher`, whose algorithm the standard
//! library may change between releases; signatures made before the switch
//! differ from those made after it, once.)

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use pdf_oxide::document::PdfDocument;

/// FNV-1a 64 of `bytes` (offset basis `0xcbf29ce484222325`, prime
/// `0x100000001b3`).
fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// How many word hashes a sketch keeps.
const SKETCH_K: usize = 128;

/// The bottom-[`SKETCH_K`] sketch of `text`'s whitespace-separated words:
/// the smallest distinct FNV-1a 64 hashes, each cut to its top 48 bits, in
/// ascending order. Words are compared exactly as extracted, so two words
/// glued together, or one split apart, count as different words.
fn word_sketch(text: &str) -> Vec<u64> {
    let mut smallest = BTreeSet::new();
    for word in text.split_whitespace() {
        smallest.insert(fnv1a_64(word.as_bytes()) >> 16);
        if smallest.len() > SKETCH_K {
            smallest.pop_last();
        }
    }
    smallest.into_iter().collect()
}

fn sketch_column(text: &str) -> String {
    let sketch = word_sketch(text);
    if sketch.is_empty() {
        return "-".to_string();
    }
    sketch
        .iter()
        .map(|h| format!("{h:012x}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn collect_pdfs(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_pdfs(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("pdf") {
                out.push(p);
            }
        }
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let sketch = args.first().is_some_and(|a| a == "--sketch");
    if sketch {
        args.remove(0);
    }
    let root = match args.as_slice() {
        [dir] => PathBuf::from(dir),
        _ => {
            eprintln!("usage: corpus_sig [--sketch] <corpus_dir>");
            std::process::exit(2);
        },
    };
    let mut pdfs = Vec::new();
    collect_pdfs(&root, &mut pdfs);
    eprintln!("corpus: {} pdfs", pdfs.len());

    for pdf in &pdfs {
        let rel = pdf.strip_prefix(&root).unwrap_or(pdf).display();
        let doc = match PdfDocument::open(pdf) {
            Ok(d) => d,
            Err(_) => {
                if sketch {
                    println!("{rel}\tOPEN_ERR\t0\t0\t[]\t-");
                } else {
                    println!("{rel}\tOPEN_ERR\t0\t0\t[]");
                }
                continue;
            },
        };
        let n = doc.page_count().unwrap_or(0);
        let mut all_text = String::new();
        let mut rots: Vec<i32> = Vec::with_capacity(n);
        let mut max_word = 0usize;
        for i in 0..n {
            rots.push(doc.get_page_rotation(i).unwrap_or(0));
            if let Ok(t) = doc.extract_text(i) {
                all_text.push_str(&t);
                all_text.push('\n');
            }
            if let Ok(words) = doc.extract_words(i) {
                for w in &words {
                    max_word = max_word.max(w.text.chars().count());
                }
            }
        }
        let line = format!(
            "{rel}\t{:016x}\t{}\t{}\t{:?}",
            fnv1a_64(all_text.as_bytes()),
            all_text.chars().count(),
            max_word,
            rots
        );
        if sketch {
            println!("{line}\t{}", sketch_column(&all_text));
        } else {
            println!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{fnv1a_64, sketch_column, word_sketch, SKETCH_K};

    #[test]
    fn test_a_sketch_keeps_the_smallest_distinct_word_hashes() {
        let text: String = (0..1000).map(|i| format!("w{i} w{i} ")).collect();
        let sketch = word_sketch(&text);
        assert_eq!(sketch.len(), SKETCH_K);
        assert!(sketch.windows(2).all(|w| w[0] < w[1]), "not ascending and distinct");
        let mut all: Vec<u64> = (0..1000)
            .map(|i| fnv1a_64(format!("w{i}").as_bytes()) >> 16)
            .collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(sketch, all[..SKETCH_K]);
    }

    #[test]
    fn test_glued_words_change_the_sketch() {
        assert_ne!(word_sketch("one two three"), word_sketch("one twothree"));
        assert_eq!(word_sketch("one  two\nthree"), word_sketch("three two one"));
    }

    #[test]
    fn test_a_document_without_words_has_an_empty_sketch() {
        assert_eq!(sketch_column(" \n\t"), "-");
        assert_eq!(sketch_column("a").len(), 12);
    }

    /// The published FNV-1a 64 test values, and a non-ASCII string's: the
    /// hash is a fixed function of the text's bytes.
    #[test]
    fn test_the_text_hash_is_fnv1a_64_of_the_utf8_bytes() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(b"abc"), 0xe71f_a219_0541_574b);
        assert_eq!(fnv1a_64("日本語 ✓ é".as_bytes()), 0x2c47_e80a_e5ed_1388);
    }
}
